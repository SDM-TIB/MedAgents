"""Client of the tool service socket. Standard library only, so every front end can use it."""
from __future__ import annotations

import json
import socket


class ToolClient:
    def __init__(self, socket_path: str, client: str = "socket", timeout_s: float | None = None):
        self.socket_path = socket_path
        self.client = client
        self.timeout_s = timeout_s
        self._sock: socket.socket | None = None
        self._file = None

    def _connect(self) -> None:
        sock = socket.socket(socket.AF_UNIX, socket.SOCK_STREAM)
        sock.settimeout(self.timeout_s)
        sock.connect(self.socket_path)
        self._sock, self._file = sock, sock.makefile("rwb")

    def _request(self, payload: dict) -> dict:
        if self._sock is None:
            self._connect()
        self._file.write((json.dumps(payload, ensure_ascii=False) + "\n").encode("utf-8"))
        self._file.flush()
        line = self._file.readline()
        if not line:
            self.close()
            raise ConnectionError("tool service closed the connection")
        reply = json.loads(line)
        if not reply.get("ok"):
            raise RuntimeError(reply.get("error", "tool service error"))
        return reply

    def list_tools(self) -> list[dict]:
        return self._request({"op": "list"})["tools"]

    def call(self, tool: str, arguments: dict) -> dict:
        return self._request({"op": "call", "tool": tool, "arguments": arguments, "client": self.client})

    def close(self) -> None:
        if self._sock is not None:
            try:
                self._file.close()
                self._sock.close()
            finally:
                self._sock = self._file = None
