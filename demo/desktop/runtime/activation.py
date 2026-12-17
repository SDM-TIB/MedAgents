"""Desktop session lifetime for authenticated research requests."""

import asyncio
import time


class Activation:
    idle_seconds = 120
    admission_seconds = 780

    def __init__(self, clock=time.monotonic):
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
            if not self.users or now >= self.started + self.admission_seconds:
                self.users.clear()
                self.phase = "off"
                self.task.cancel()

    def status(self, sid):
        self.expire()
        phase = self.phase if sid in self.users else "off"
        if self.phase == "off" and self.active:
            phase = "finishing"
        left = (
            min(self.users.get(sid, 0), self.started + self.admission_seconds)
            - self.clock()
        )
        return dict(
            phase=phase,
            load_ms=self.load_ms if phase == "ready" else None,
            remaining=max(0, int(left)) if phase == "ready" else 0,
            elapsed=int(self.clock() - self.started) if phase == "loading" else 0,
        )

    def start(self, sid):
        self.expire()
        if self.phase == "off" and self.active:
            return self.status(sid)
        if self.phase not in ("loading", "ready"):
            self.started = self.clock()
            self.users.clear()
            self.phase = "loading"
            self.task = asyncio.create_task(self.connect())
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
        self.active.add(sid)
        return True

    def finish(self, sid):
        self.active.discard(sid)
        if sid in self.users and self.phase == "ready":
            self.users[sid] = self.clock() + self.idle_seconds
        self.expire()

    async def connect(self):
        try:
            self.load_ms = round((self.clock() - self.started) * 1000)
            self.phase = "ready"
            for sid in self.users:
                self.users[sid] = self.clock() + self.idle_seconds
            await asyncio.Event().wait()
        finally:
            if self.task is asyncio.current_task() and self.phase != "off":
                self.phase = "failed"

    async def close(self):
        if self.task:
            self.phase = "off"
            self.task.cancel()
            await asyncio.gather(self.task, return_exceptions=True)
