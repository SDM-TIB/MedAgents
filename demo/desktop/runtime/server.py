"""Private, single-process research service. No persistent chat or prompt logs."""

import asyncio, hashlib, hmac, json, os, secrets, time
from pathlib import Path
from starlette.applications import Starlette
from starlette.requests import Request
from starlette.responses import FileResponse, JSONResponse, Response
from starlette.routing import Route
from starlette.staticfiles import StaticFiles
from activation import Activation
from research import answer, loop, config


def secret(name):
    value = Path("/run/secrets/" + name).read_text().strip()
    if not value or (name == "access" and len(value) < 20):
        raise RuntimeError("Missing credential: " + name)
    return value


os.environ["CC_API_KEY"] = secret("router")
import desktop
demo = not config.DEFAULT_CORPUS.is_file()
if demo:
    config.DEFAULT_CORPUS = desktop.example()
desktop.index(config.DEFAULT_CORPUS)
access = secret("access")
signing = secrets.token_bytes(32)
jobs = {}
agent = Activation()
attempts = {}
https = os.getenv("CC_HTTPS") == "1"
cookie = "__Host-cc" if https else "cc"


def sign(value):
    return hmac.new(signing, value.encode(), hashlib.sha256).hexdigest()


def owner(req):
    sid, _, sig = req.cookies.get(cookie, "").partition(".")
    return (
        sid
        if len(sid) == 40
        and sig.isascii()
        and hmac.compare_digest(sign(sid), sig)
        and int(sid[:8], 16) > time.time()
        else None
    )


def state():
    return config.DEFAULT_CORPUS.is_file()


async def health(req):
    return JSONResponse({"ready": state(), "demo": demo, "model": os.getenv("CC_MODEL"), "authenticated": bool(owner(req))})


async def body(req):
    if req.headers.get("content-type", "").split(";")[0] != "application/json":
        return {}
    data = bytearray()
    async for chunk in req.stream():
        data.extend(chunk)
        if len(data) > 16384:
            return {}
    try:
        obj = json.loads(data)
        return obj if isinstance(obj, dict) else {}
    except (ValueError, RecursionError):
        return {}


async def login(req):
    ip = req.headers.get("cf-connecting-ip", req.client.host if req.client else "local")
    now = time.monotonic()
    key = sign(ip)
    count, end = attempts.get(key, (0, 0))
    if now >= end:
        count, end = 0, now + 60
    if count >= 10:
        return Response(status_code=429, headers={"Retry-After": "60"})
    value = str((await body(req)).get("code", ""))
    if not hmac.compare_digest(value.encode(), access.encode()):
        attempts[key] = (count + 1, end)
        await asyncio.sleep(0.6)
        return Response(status_code=401)
    attempts.pop(key, None)
    sid = f"{int(time.time()) + 43200:08x}" + secrets.token_hex(16)
    res = JSONResponse({"ok": True})
    res.set_cookie(
        cookie,
        sid + "." + sign(sid),
        httponly=True,
        samesite="strict",
        secure=https,
        max_age=43200,
    )
    return res


async def activation(req):
    sid = owner(req)
    if not sid:
        return Response(status_code=401)
    if req.method == "GET":
        return JSONResponse(agent.status(sid))
    action = (await body(req)).get("action")
    if action == "stop":
        return JSONResponse(agent.stop(sid))
    if action != "start":
        return Response(status_code=400)
    if not state():
        return Response(status_code=503)
    return JSONResponse(agent.start(sid))


async def work(job, question):
    event_loop = asyncio.get_running_loop()

    def notify(phase):
        if isinstance(phase, dict):
            job["activity"].append(phase)
        else:
            job["phase"] = phase
        job["changed"].set()

    try:
        result = await asyncio.to_thread(
            answer, question, lambda phase: event_loop.call_soon_threadsafe(notify,phase), job["history"]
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
        for k, (_, end) in list(attempts.items()):
            if end <= time.monotonic():
                attempts.pop(k, None)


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
    if not agent.begin(sid):
        return Response(status_code=409)
    # Resolve references only inside a chain owned by this browser session.
    parent = data.get("parent")
    previous = jobs.get(parent) if isinstance(parent, str) else None
    history = []
    if previous and previous["owner"] == sid and "result" in previous:
        history = previous["history"][-2:] + [{
            "question": previous["question"][:650],
            "answer": " ".join(c["text"] for c in previous["result"].get("claims", []))[:900],
        }]
    key = secrets.token_hex(16)
    job = jobs[key] = {"owner": sid, "phase": "starting", "activity": [], "submitted": time.monotonic(), "changed": asyncio.Event()}
    job.update(history=history, question=q.strip())
    job["task"] = asyncio.create_task(work(job, q.strip()))
    return JSONResponse({"id": key}, status_code=202)


async def result(req):
    job = jobs.get(req.path_params["key"])
    if not job or job["owner"] != owner(req):
        return Response(status_code=404)
    if "pid" not in req.path_params:
        # Wake the waiting client immediately on progress or completion. A
        # disconnected HTTP request must never cancel the research task.
        if "result" not in job and req.query_params.get("after") == f'{job["phase"]}-{len(job["activity"])}':
            job["changed"].clear()
            try:
                await asyncio.wait_for(job["changed"].wait(), timeout=8)
            except TimeoutError:
                pass
        return JSONResponse({**job.get("result", {"status": job["phase"]}), "activity": job["activity"]})
    pid = req.path_params["pid"]
    if pid not in job.get("result", {}).get("sources", {}):
        return Response(status_code=404)
    corpus = loop.Corpus(config.DEFAULT_CORPUS, repo_root=config.REPO_ROOT)
    try:
        page = corpus.get_page(pid)
        if req.query_params.get("mode") == "text":
            return JSONResponse({"text": page.content_md})
        src = page.image_path.resolve()
        if demo and src == Path("/example/abstract.png"):
            return FileResponse(src, media_type="image/png")
        if not src.is_relative_to(Path("/app/data/images")):
            return Response(status_code=404)
        return FileResponse(src, media_type="image/webp")
    finally:
        corpus.close()


from contextlib import asynccontextmanager


@asynccontextmanager
async def lifetime(app):
    task = asyncio.create_task(sweep())
    try:
        yield
    finally:
        task.cancel()
        await agent.close()


app = Starlette(
    lifespan=lifetime,
    routes=[
        Route("/health", health),
        Route("/login", login, methods=["POST"]),
        Route("/agent", activation, methods=["GET","POST"]),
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
    if https and req.headers.get("x-forwarded-proto") == "http":
        return Response("HTTPS required", status_code=403)
    r = await call_next(req)
    if https:
        r.headers["Strict-Transport-Security"] = "max-age=86400"
    r.headers.update(
        {
            "Cache-Control": "no-store",
            "Referrer-Policy": "no-referrer",
            "X-Content-Type-Options": "nosniff",
            "Content-Security-Policy": "default-src 'self'; base-uri 'none'; frame-ancestors 'none'; form-action 'self'; object-src 'none'",
        }
    )
    return r


app.add_middleware(BaseHTTPMiddleware, dispatch=guard)
