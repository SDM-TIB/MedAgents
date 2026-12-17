"""stdio MCP front end of the tool service (used by the Codex and Pi harnesses).

    python step3/s3_agent_loop/tools/mcp_server.py --socket <path>

The process is started by the harness. It owns no state and no data: every
call is forwarded to the tool service of the harness loop, and image results
are passed on as native MCP image content.

The server implements the part of the Model Context Protocol that a tool
server needs (``initialize``, ``ping``, ``tools/list``, ``tools/call``) as
newline-delimited JSON-RPC 2.0 on standard input and output. It uses the
standard library only, so it does not depend on the version of an MCP package.
"""
from __future__ import annotations

import argparse
import base64
import json
import sys
from pathlib import Path

if __package__ in (None, ""):  # started by path: make the repository root importable
    sys.path.insert(0, str(Path(__file__).resolve().parents[3]))

from step3.s3_agent_loop.tools import SERVER_NAME  # noqa: E402
from step3.s3_agent_loop.tools.client import ToolClient  # noqa: E402

PROTOCOL_VERSIONS = ("2024-11-05", "2025-03-26", "2025-06-18", "2025-11-25")
DEFAULT_PROTOCOL = "2025-06-18"
INSTRUCTIONS = ("Tools for answering questions over a corpus of guideline pages: search_corpus finds pages, "
                "read_page returns a page's text and image, bash runs code in an isolated workspace.")


class McpServer:
    def __init__(self, client: ToolClient, out=None):
        self.client = client
        self.out = out or sys.stdout

    def send(self, message: dict) -> None:
        self.out.write(json.dumps(message, ensure_ascii=False) + "\n")
        self.out.flush()

    def reply(self, request_id, result=None, error=None) -> None:
        message = {"jsonrpc": "2.0", "id": request_id}
        if error is not None:
            message["error"] = error
        else:
            message["result"] = result if result is not None else {}
        self.send(message)

    def handle(self, message: dict) -> None:
        method, request_id, params = message.get("method"), message.get("id"), message.get("params") or {}
        if request_id is None:          # notification
            return
        if method is None:              # response to a request we never send
            return
        try:
            if method == "initialize":
                wanted = params.get("protocolVersion")
                self.reply(request_id, {
                    "protocolVersion": wanted if wanted in PROTOCOL_VERSIONS else DEFAULT_PROTOCOL,
                    "capabilities": {"tools": {"listChanged": False}},
                    "serverInfo": {"name": SERVER_NAME, "version": "1"},
                    "instructions": INSTRUCTIONS,
                })
            elif method == "ping":
                self.reply(request_id, {})
            elif method == "tools/list":
                tools = [{"name": s["name"], "description": s["description"], "inputSchema": s["parameters"]}
                         for s in self.client.list_tools()]
                self.reply(request_id, {"tools": tools})
            elif method == "tools/call":
                self.reply(request_id, self.call(params.get("name"), params.get("arguments") or {}))
            elif method in ("resources/list", "prompts/list", "resources/templates/list"):
                key = {"resources/list": "resources", "prompts/list": "prompts",
                       "resources/templates/list": "resourceTemplates"}[method]
                self.reply(request_id, {key: []})
            else:
                self.reply(request_id, error={"code": -32601, "message": f"method not found: {method}"})
        except Exception as exc:  # the tool service is unreachable or misbehaved
            self.reply(request_id, error={"code": -32603, "message": f"{type(exc).__name__}: {exc}"})

    def call(self, name, arguments: dict) -> dict:
        reply = self.client.call(str(name), arguments)
        content = []
        for part in reply["content"]:
            if part["type"] == "text":
                content.append({"type": "text", "text": part["text"]})
            elif part["type"] == "image":
                data = base64.b64encode(Path(part["path"]).read_bytes()).decode("ascii")
                content.append({"type": "image", "data": data, "mimeType": part["mime"]})
        return {"content": content, "isError": bool(reply.get("is_error"))}

    def serve(self, stream=None) -> None:
        for line in stream or sys.stdin:
            line = line.strip()
            if not line:
                continue
            try:
                message = json.loads(line)
            except ValueError:
                self.send({"jsonrpc": "2.0", "id": None, "error": {"code": -32700, "message": "parse error"}})
                continue
            for item in message if isinstance(message, list) else [message]:
                if isinstance(item, dict):
                    self.handle(item)


def main() -> None:
    parser = argparse.ArgumentParser(description=__doc__, formatter_class=argparse.RawDescriptionHelpFormatter)
    parser.add_argument("--socket", required=True, help="Unix socket of the tool service")
    args = parser.parse_args()
    sys.stdin.reconfigure(encoding="utf-8")
    sys.stdout.reconfigure(encoding="utf-8")
    McpServer(ToolClient(args.socket, client="mcp")).serve()


if __name__ == "__main__":
    main()
