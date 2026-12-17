"""One bounded search connection shared across authenticated team sessions.

The bridge sends READY only after the actual encoder warm-up. The connection
does not send queries. Research jobs retain separate sockets and budgets.
"""

import asyncio
import time
import math


class Activation:
    idle_seconds = 15 * 60

    def __init__(self, path, clock=time.monotonic):
        self.path = path
        self.clock = clock
        self.users = {}
        self.task = None
        self.phase = "off"
        self.started = 0
        self.load_ms = None
        self.active = set()

    def expire(self):
        now = self.clock()
        for sid, until in list(self.users.items()):
            if sid not in self.active and until <= now:
                self.users.pop(sid)
        if self.phase in ("loading", "ready"):
            if not self.users and not self.active:
                self.users.clear()
                self.phase = "off"
                self.task.cancel()

    def status(self, sid):
        self.expire()
        phase = self.phase if sid in self.users else "off"
        if not self.users and self.active:
            phase = "finishing"
        left = self.users.get(sid, 0) - self.clock()
        return dict(
            phase=phase,
            load_ms=self.load_ms if phase == "ready" else None,
            remaining=max(0, math.ceil(left)) if phase == "ready" else 0,
            elapsed=int(self.clock() - self.started) if phase == "loading" else 0,
        )

    def start(self, sid):
        self.expire()
        if not self.users and self.active:
            return self.status(sid)
        if self.phase not in ("loading", "ready"):
            self.started = self.clock()
            self.users.clear()
            self.phase = "loading"
            self.task = asyncio.create_task(self.connect())
        # Repeated starts and status reads never extend a paid reservation.
        self.users.setdefault(
            sid,
            self.clock() + 400
            if self.phase == "loading"
            else self.clock() + self.idle_seconds,
        )
        return self.status(sid)

    def stop(self, sid):
        self.users.pop(sid, None)
        self.expire()
        return self.status(sid)

    def begin(self, sid):
        if self.status(sid)["phase"] != "ready":
            return False
        self.users[sid] = self.clock() + self.idle_seconds
        self.active.add(sid)
        return True

    def finish(self, sid):
        self.active.discard(sid)
        if sid in self.users and self.phase == "ready":
            self.users[sid] = self.clock() + self.idle_seconds
        self.expire()

    async def connect(self):
        writer = None
        try:
            async with asyncio.timeout(390):
                reader, writer = await asyncio.open_unix_connection(self.path)
                if await reader.readline() != b"READY\n":
                    raise ConnectionError
            if self.task is not asyncio.current_task():
                return
            self.load_ms = round((self.clock() - self.started) * 1000)
            self.phase = "ready"
            for sid in self.users:
                self.users[sid] = self.clock() + self.idle_seconds
            # A vanished bridge must invalidate the ready indicator.
            await reader.read(1)
        except (OSError, ValueError):
            pass
        finally:
            if self.task is asyncio.current_task() and self.phase != "off":
                self.phase = "failed"
            if writer:
                writer.close()
                await writer.wait_closed()

    async def close(self):
        if self.task:
            self.phase = "off"
            self.task.cancel()
            await asyncio.gather(self.task, return_exceptions=True)
