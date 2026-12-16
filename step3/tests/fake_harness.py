"""Scripted stand-in for a native harness, for offline tests of the loop only.

It calls no model. Each mode plays a fixed sequence of tool calls against the
tool service and prints JSON Lines that ``ScriptedAdapter`` (conftest.py)
relays into the trace. The prompt arrives on standard input, as it does for
the real harnesses.
"""
import argparse
import json
import os
import re
import subprocess
import sys
import time
from pathlib import Path

sys.path.insert(0, str(Path(__file__).resolve().parents[2]))
from step3.s3_agent_loop.tools.client import ToolClient  # noqa: E402

PAGE_ID = re.compile(r"\b[0-9a-f]{64}:\d{4}\b")


def out(event: str, **fields) -> None:
    print(json.dumps({"event": event, **fields}), flush=True)


def text_of(reply: dict) -> str:
    return "\n".join(p["text"] for p in reply["content"] if p["type"] == "text")


def main() -> None:
    parser = argparse.ArgumentParser()
    parser.add_argument("--mode", required=True)
    parser.add_argument("--socket")
    parser.add_argument("--probe", action="append", default=[])
    args = parser.parse_args()
    prompt = sys.stdin.read()
    client = ToolClient(args.socket, client="scripted") if args.socket else None
    final = {"status": "insufficient", "claims": []}
    mode = args.mode

    if mode == "agent":
        found = text_of(client.call("search_corpus", {"query": "Amber tier review interval Lumen syndrome"}))
        page_id = PAGE_ID.search(found).group(0)
        page = client.call("read_page", {"page_id": page_id, "crop": [120, 420, 1120, 760], "neighbors": 1})
        out("tool", images=sum(1 for p in page["content"] if p["type"] == "image"))
        client.call("bash", {"command": "echo note > note.txt && python -c 'import PIL, numpy; print(PIL.__name__)'"})
        final = {"status": "answered", "claims": [{"text": "Scripted claim about the Amber tier.", "pages": [page_id]}]}
    elif mode == "exhaust":
        statuses = []
        for index in range(int(os.environ.get("FAKE_SEARCHES", "5"))):
            reply = client.call("search_corpus", {"query": f"Lumen syndrome {index}"})
            statuses.append("refused" if "budget exhausted" in text_of(reply) else "ok")
        out("message", text=json.dumps(statuses))
    elif mode == "skills":
        reply = client.call("bash", {"command": "cat .agents/skills/*/SKILL.md | head -c 200"})
        out("message", text=text_of(reply))
    elif mode == "probe":
        command = "env; ls -la /home 2>&1; ls / ; " + " ".join(f"cat {p} 2>&1;" for p in args.probe) + \
                  " python -c \"import socket; socket.create_connection(('1.1.1.1', 53), 3)\" 2>&1 | tail -1"
        out("message", text=text_of(client.call("bash", {"command": command})))
        out("message", text="tools: " + ",".join(t["name"] for t in client.list_tools()))
    elif mode == "render":
        packet, _ = json.JSONDecoder().raw_decode(prompt, prompt.index("{", prompt.index("Input packet")))
        if client and os.environ.get("FAKE_READ_SKILL"):
            for command in client.list_tools()[0]["parameters"]["properties"]["command"]["enum"]:
                client.call("bash", {"command": command})
        final = {"status": packet["status"],
                 "claims": [{"text": "Rewritten: " + c["text"], "pages": c["pages"]} for c in packet["claims"]]}
        if os.environ.get("FAKE_DROP_CLAIM"):
            final["claims"] = final["claims"][:-1]
    elif mode == "uncited":
        final = {"status": "answered", "claims": [{"text": "Blue.", "pages": json.loads(os.environ["PAGES"])}]}
    elif mode == "hang":
        child = subprocess.Popen(["sleep", "600"])
        Path("pids.txt").write_text(f"{os.getpid()} {child.pid}")
        if client:
            client.call("bash", {"command": "sleep 600", "timeout_s": 300})
        time.sleep(600)
    elif mode == "garbage":
        out("final", text="I believe the answer is 47 days.")
        return
    elif mode == "inconsistent":
        out("final", text='{"status": "answered", "claims": []}')
        return
    elif mode == "crash":
        sys.exit(3)
    elif mode == "silent":
        return
    elif mode != "closed":
        raise SystemExit(f"unknown mode {mode}")

    out("usage", usage={"input_tokens": 11, "output_tokens": 7, "cost": 0.5, "cost_details": {"usd": 0.5}})
    out("final", text=json.dumps(final))


if __name__ == "__main__":
    main()
