"""Reviewer-facing, single-process research service. No persistent chat or prompt logs."""

import asyncio, hashlib, hmac, json, os, secrets, time
from pathlib import Path
from starlette.applications import Starlette
from starlette.requests import Request
from starlette.responses import FileResponse, JSONResponse, Response
from starlette.routing import Route
from starlette.staticfiles import StaticFiles
from activation import Activation
from conversation import plan_chat
from chat_history import previous_turns, local_turns, compact
import ipguard, video_call, re
from research import answer, loop, config, SOCKET


def secret(name):
    value = Path("/run/secrets/" + name).read_text().strip()
    if not value or (name == "access" and len(value) < 20):
        raise RuntimeError("Missing credential: " + name)
    return value


os.environ["CC_API_KEY"] = secret("router")

signing = secrets.token_bytes(32)
jobs = {}
agent = Activation(SOCKET)
limits = ipguard.Limits()
https = os.getenv("CC_HTTPS") == "1"
feed_path = Path("/reviewer/feeds.json")
rules = ipguard.Blocklist(json.loads(feed_path.read_text())) if https else None
cookie = "__Host-cc" if https else "cc"


def sign(value):
    return hmac.new(signing, value.encode(), hashlib.sha256).hexdigest()


def owner(req):
    sid, _, sig = req.cookies.get(cookie, "").partition(".")
    return (
        sid
        if len(sid) == 40 and all(c in "0123456789abcdef" for c in sid)
        and sig.isascii()
        and hmac.compare_digest(sign(sid + req.state.visitor), sig)
        and int(sid[:8], 16) > time.time()
        else None
    )


def state():
    return Path(SOCKET).is_socket() and config.DEFAULT_CORPUS.is_file()


async def health(req):
    return JSONResponse({"ready": state(), "authenticated": bool(owner(req))})


async def body(req):
    if req.headers.get("content-type", "").split(";")[0] != "application/json":
        return {}
    data = bytearray()
    async for chunk in req.stream():
        data.extend(chunk)
        if len(data) > (262144 if req.url.path == "/ask" else 16384):
            return {}
    try:
        obj = json.loads(data)
        return obj if isinstance(obj, dict) else {}
    except (ValueError, RecursionError):
        return {}


async def session(req):
    if owner(req):
        return JSONResponse({"ok": True})
    if not limits.admit(("session", req.state.visitor), 20, 600):
        return Response(status_code=429)
    sid = f"{int(time.time()) + 43200:08x}" + secrets.token_hex(16)
    res = JSONResponse({"ok": True})
    res.set_cookie(
        cookie,
        sid + "." + sign(sid + req.state.visitor),
        httponly=True,
        samesite="strict",
        secure=https,
        max_age=43200,
    )
    return res


async def video(req):
    sid = owner(req)
    if not sid:
        return Response(status_code=401)
    if req.method == "GET":
        return JSONResponse({"available": bool(video_call.config())})
    data = await body(req)
    handle = data.get("handle")
    if not isinstance(handle, str) or not re.fullmatch(r"[a-f0-9-]{36}", handle):
        return Response(status_code=400)
    if data.get("action") == "end":
        video_call.record_end(sid, handle, data.get("reason"))
        await video_call.close(sid, handle)
        return JSONResponse({"ok": True})
    if data.get("action") != "start":
        return Response(status_code=400)
    if agent.status(sid)["phase"] != "ready" or sid in video_call.rooms:
        return Response(status_code=409)
    if not limits.admit(("video",req.state.visitor),3,3600) or not limits.admit("video",12,3600):
        return Response(status_code=429)
    try:
        parent = data.get("parent")
        # Tavus needs only a short topic handoff. Its tool uses the full Qwen thread.
        context = [t["question"] for t in previous_turns(jobs, sid, parent)
                   if t.get("topic")]
        context = "\n".join(context)[-2000:]
        language = "de" if data.get("lang") == "de" else "en"
        room = await video_call.start(sid, handle, language, json.dumps(context, ensure_ascii=False))
        if await req.is_disconnected() or agent.status(sid)["phase"] != "ready":
            await video_call.close(sid, handle)
            return Response(status_code=409)
        return JSONResponse(room)
    except Exception as exc:
        status = video_call.failure_status(exc)
        print("Video startup failed:", status, flush=True)
        return Response(status_code=status)


async def activation(req):
    sid = owner(req)
    if not sid:
        return Response(status_code=401)
    if req.method == "GET":
        return JSONResponse(agent.status(sid))
    action = (await body(req)).get("action")
    if action == "stop":
        await video_call.close(sid)
        return JSONResponse(agent.stop(sid))
    if action != "start":
        return Response(status_code=400)
    if not state():
        return Response(status_code=503)
    if agent.status(sid)["phase"] not in ("loading", "ready"):
        if not limits.admit(("start", req.state.visitor), 6, 3600):
            return Response(status_code=429)
        if agent.phase in ("off", "failed") and not limits.admit("starts", 8, 3600):
            return Response(status_code=429)
    return JSONResponse(agent.start(sid))


async def work(job, question):
    event_loop = asyncio.get_running_loop()

    def notify(phase):
        if isinstance(phase, dict) and phase.get("status") == "writing":
            job.update(partial=phase)
        elif isinstance(phase, dict):
            job["activity"].append(phase)
        else:
            if phase == "formatting":
                job.pop("partial", None)
            job["phase"] = phase
        job["changed"].set()

    try:
        job["history"] = await compact(job["history"])
        plan = {}
        if job.get("chat") and not job["video"]:
            plan = await plan_chat(question, job["history"], job["locale"])
        if "social" in plan:
            result = dict(status="introduction", text=plan["social"])
        else:
            if "example" in plan:
                question = plan["example"]
                job.update(question=question, example=question)
                job["changed"].set()
            result = await asyncio.to_thread(
                answer, question, lambda phase: event_loop.call_soon_threadsafe(notify,phase),
                job["history"], job["video"]
            )
        result["server_ms"] = round((time.monotonic() - job["submitted"]) * 1000)
        job.update(result=result)
    except Exception as exc:
        print("Request failed", type(exc).__name__, flush=True)
        job.update(result={"status": "error", "reason": "service"})
    finally:
        job.update(finished=time.monotonic())
        job["changed"].set()
        agent.finish(job["owner"])


def expire():
    for key, j in list(jobs.items()):
        if time.monotonic() - j.get("finished", time.monotonic()) > 3600:
            jobs.pop(key, None)


async def sweep():
    while True:
        await asyncio.sleep(3)
        agent.expire()
        expire()

async def refresh_feeds():
    global rules
    while True:
        await asyncio.sleep(3600)
        if time.time() - rules.updated >= 6 * 3600:
            try:
                rules = await asyncio.to_thread(ipguard.refresh, feed_path)
            except Exception as exc:
                print("Reputation refresh failed", type(exc).__name__, flush=True)


async def ask(req):
    sid = owner(req)
    if not sid:
        return Response(status_code=401)
    data = await body(req)
    q = data.get("question")
    if not isinstance(q, str) or not 1 <= len(q.strip()) <= 3000 or "\0" in q:
        return Response(status_code=400)
    if not state():
        return Response(status_code=503)
    expire()
    active = [j["owner"] for j in jobs.values() if "result" not in j]
    if sid in active or len(active) >= 4 or len(jobs) >= 300:
        return Response(status_code=429)
    if agent.status(sid)["phase"] != "ready":
        return Response(status_code=409)
    if not limits.admit(("ask", req.state.visitor), 30, 3600) or not limits.admit("questions", 100, 3600):
        return Response(status_code=429)
    if not agent.begin(sid):
        return Response(status_code=409)
    # Resolve references only inside a chain owned by this browser session.
    parent = data.get("parent")
    history = previous_turns(jobs, sid, parent)
    history.extend(local_turns(data.get("localTurns")))
    key = secrets.token_hex(16)
    job = jobs[key] = {"owner": sid, "phase": "starting", "activity": [], "submitted": time.monotonic(), "changed": asyncio.Event()}
    job.update(history=history, original=q.strip(), question=q.strip(), video=sid in video_call.rooms)
    job.update(chat=data.get("chat") is True, locale="de" if data.get("locale")=="de" else "en")
    job["task"] = asyncio.create_task(work(job, q.strip()))
    return JSONResponse({"id": key}, status_code=202)


focus_lock = asyncio.Semaphore(2)

async def result(req):
    job = jobs.get(req.path_params["key"])
    if not job or job["owner"] != owner(req):
        return Response(status_code=404)
    if "pid" not in req.path_params:
        # Wake the waiting client immediately on progress or completion. A
        # disconnected HTTP request must never cancel the research task.
        live = req.query_params.get("live") == "1"
        cursor = f'{job["phase"]}-{len(job["activity"])}'
        if live and "partial" in job:
            cursor = f'writing-{len(job["activity"])}-{len(job["partial"]["claims"])}'
        if "result" not in job and req.query_params.get("after") == cursor:
            job["changed"].clear()
            try:
                await asyncio.wait_for(job["changed"].wait(), timeout=8)
            except TimeoutError:
                pass
        pending = job.get("partial") if live else None
        payload = job.get("result") or pending or {"status": job["phase"]}
        if "example" in job:
            payload = {**payload, "example": job["example"]}
        return JSONResponse({**payload, "activity": job["activity"]})
    pid = req.path_params["pid"]
    if pid not in job.get("result", job.get("partial", {})).get("sources", {}):
        return Response(status_code=404)
    corpus = loop.Corpus(config.DEFAULT_CORPUS, repo_root=config.REPO_ROOT)
    try:
        page = corpus.get_page(pid)
        if req.query_params.get("mode") == "text":
            return JSONResponse({"text": page.content_md})
        src = page.image_path.resolve()
        if not src.is_relative_to(Path("/app/data/images")):
            return Response(status_code=404)
        if req.query_params.get("mode") == "focus":
            from page_focus import focus_spec
            try:
                index = int(req.query_params.get("claim", ""))
                claims = job.get("result", {}).get("claims", [])
                if not 0 <= index < len(claims):
                    return JSONResponse(None)
            except ValueError:
                return JSONResponse(None)
            claim = claims[index]
            if pid not in claim.get("pages", []):
                return JSONResponse(None)
            notes = claim.get("passages", {})
            note = notes.get(pid) or {}
            alternatives = [other["quote"] for key,other in notes.items()
                            if key != pid and key in claim["pages"] and other.get("quote")]
            cache = job.setdefault("focus", {})
            key = (pid, index)
            if key not in cache:
                async with focus_lock:
                    if key not in cache:
                        cache[key] = await asyncio.to_thread(focus_spec, src, note, claim.get("focus", {}).get(pid, {}), alternatives)
            return JSONResponse(cache[key])
        return FileResponse(src, media_type="image/webp")
    finally:
        corpus.close()


from contextlib import asynccontextmanager


@asynccontextmanager
async def lifetime(app):
    task = asyncio.create_task(sweep())
    feeds = asyncio.create_task(refresh_feeds()) if https else None
    try:
        yield
    finally:
        task.cancel()
        if feeds:
            feeds.cancel()
        await asyncio.gather(*(video_call.close(sid) for sid in list(video_call.rooms)))
        await agent.close()


app = Starlette(
    lifespan=lifetime,
    routes=[
        Route("/health", health),
        Route("/session", session, methods=["POST"]),
        Route("/agent", activation, methods=["GET","POST"]),
        Route("/video", video, methods=["GET","POST"]),
        Route("/ask", ask, methods=["POST"]),
        Route("/result/{key}", result),
        Route("/result/{key}/{pid}", result),
    ],
)
app.mount("/", StaticFiles(directory="web", html=True))
from starlette.middleware.base import BaseHTTPMiddleware


async def guard(req, call_next):
    if (
        req.method == "POST"
        and req.headers.get("sec-fetch-site", "same-origin") != "same-origin"
    ):
        return Response(status_code=403)
    req.state.visitor = "local"
    if https:
        if req.url.path == "/health" and req.client and req.client.host == "127.0.0.1":
            return JSONResponse({"ready": state()})
        ip = ipguard.visitor(req.headers)
        if time.time() - rules.updated > ipguard.MAX_AGE:
            return Response("Access checks temporarily unavailable.", status_code=503)
        if ip is None or not rules.allowed(ip):
            return Response("Access unavailable from this network.", status_code=403)
        if req.method == "POST" and req.headers.get("origin") != "https://" + req.headers.get("host", ""):
            return Response(status_code=403)
        req.state.visitor = sign(str(ip) if ip.version == 4 else str(int(ip) >> 64) + "/64")
        if not limits.admit(("request", req.state.visitor), 300, 60):
            return Response(status_code=429, headers={"Retry-After": "60"})
    r = await call_next(req)
    if https:
        r.headers["Strict-Transport-Security"] = "max-age=86400"
    r.headers.update(
        {
            "Cache-Control": "no-store",
            "Referrer-Policy": "no-referrer",
            "X-Content-Type-Options": "nosniff",
            "Content-Security-Policy": (
                f"default-src 'self'; script-src 'self' blob: {video_call.DAILY_SCRIPTS}; "
                f"connect-src 'self' {video_call.DAILY_CONNECT}; "
                "worker-src 'self' blob:; media-src 'self' blob:; base-uri 'none'; "
                "frame-ancestors 'none'; form-action 'self'; object-src 'none'"
            ),
        }
    )
    return r


app.add_middleware(BaseHTTPMiddleware, dispatch=guard)
