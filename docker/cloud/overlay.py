"""Apply the cloud bindings to an isolated build copy, never to the study tree."""
from pathlib import Path


def replace(file, first, until, text):
    f = Path(file)
    data = f.read_text()
    start = data.index(first)
    end = data.index(until, start) if until else len(data)
    updated = data[:start]+text+data[end:]
    if file!="chat_history.py" or first.startswith("words"):
        compile(updated, str(f), "exec")
    f.write_text(updated)


replace("server.py","def secret(name):","signing =", "")
replace("server.py",'        if req.query_params.get("mode") == "text":','        src = page.image_path.resolve()', '')
replace("modal_bridge.py","INDEX =","LOCK =",'''PAGES = json.loads((HERE / "build/index.json").read_text())
''')
replace("ipguard.py","def visitor(headers):","def refresh(path):",'''def visitor(headers):
    # Direct run.app URL only. Never trust a client-supplied prefix of the chain.
    if headers.get("x-forwarded-proto") != "https":
        return None
    try:
        addr = ipaddress.ip_address(headers.getlist("x-forwarded-for")[-1].split(",")[-1].strip())
        return getattr(addr,"ipv4_mapped",None) or addr
    except (ValueError, IndexError):
        return None


''')
replace("agent/harness/adapters/__init__.py",'    if harness == "codex_cli":','    if harness == "codex_cli":','''    if harness == "vertex":
        from vertex_adapter import VertexAdapter
        return VertexAdapter()
''')
replace("research.py",'def answer(question, progress, history=(), video=False):','    with tempfile.TemporaryDirectory() as work:', """def answer(question, progress, history=(), video=False):
    from routes import generate
    return generate(_attempt, question, progress, history, video)


def _attempt(question, progress, history, video, model):
""")
replace("research.py",'            print("Research failed"', '            return dict(', """            if row["error_type"] in ("provider_error", "timeout", "empty_output"):
                error = row.get("error")
                code = error if error in ("400","401","403","404","408","429","500","502","503","504") else row["error_type"]
                if model["harness"] == "vertex":
                    from routes import deny
                    deny("stream", model["model_id"], code)
                print("Provider failure", model["model_id"], code, flush=True)
                return dict(status="error", reason="provider")
""")
replace("conversation.py",'    model = config.load_model("compatible")','    data = {', '''    from vertex import complete
''')
replace("conversation.py",'    payload = dict(model=', '    except (TimeoutError,', '''    try:
        async with asyncio.timeout(7):
            content = await complete(PLAN, json.dumps(data,ensure_ascii=False), 512, True)
            return validate(json.loads(content))
''')
replace("chat_history.py",'    model = config.load_model("compatible")','                "Summarize earlier dialogue', '''    from vertex import complete
    system = (
''')
replace("chat_history.py",'words.")),','                return [dict(question=', '''words.")
    try:
        async with asyncio.timeout(45):
            text = await complete(system,json.dumps(history[:cut],ensure_ascii=False),3000)
            if text.strip() and len(text)<=24000:
''')
replace("video_call.py","/run/secrets/cardiocite-pal", '").read_text()', "/run/tavus/cardiocite-pal")

replace("server.py", '        return JSONResponse(agent.status(sid))','    action = (await body(req)).get("action")','''        for _ in range(20):
            if agent.status(sid)["phase"] != "loading":
                break
            await asyncio.sleep(.1)
        return JSONResponse(agent.status(sid))
''')
