"""Simulate provider responses without creating a room or sending patient data."""
import asyncio
from pathlib import Path
import sys
import pytest

sys.path.insert(0,str(Path(__file__).resolve().parents[1]/"runtime"))
import video_call as video


def test_full_pal_only(monkeypatch):
    async def run():
        events = []
        mode = "echo"
        async def service(path, data=None):
            events.append((path,data))
            if path.startswith("pals/"):
                return {"pipeline_mode":mode,"default_face_id":"face","tool_ids":["one","two"],"system_prompt":video.PROMPT}
            if path=="conversations":
                return {"conversation_id":"room","conversation_url":"https://demo.daily.co/abc","meeting_token":"test"}
            return {}
        monkeypatch.setattr(video,"config",lambda:("secret","test",{"one","two"}))
        monkeypatch.setattr(video,"remote",service)
        with pytest.raises(RuntimeError):
            await video.start("client","first")
        assert not video.rooms and len(events)==1
        mode="full"
        result=await video.start("client","second")
        assert "secret" not in str(result) and result["seconds"]==300
        assert events[-1][1]["require_auth"] and not events[-1][1]["properties"]["enable_recording"]
        with pytest.raises(RuntimeError):
            await video.start("client","duplicate")
        await video.close("client","first")
        assert "client" in video.rooms
        await video.close("client","second")
        assert events[-1][0]=="conversations/room/end"
        assert not video.rooms
    asyncio.run(run())


def test_cancel_during_create(monkeypatch):
    async def run():
        events=[]
        async def service(path,data=None):
            events.append(path)
            if path.startswith("pals/"):
                return {"pipeline_mode":"full","default_face_id":"face","tool_ids":["one","two"],"system_prompt":video.PROMPT}
            if path=="conversations":
                await video.close("client")
                return {"conversation_id":"late"}
            return {}
        monkeypatch.setattr(video,"config",lambda:("secret","test",{"one","two"}))
        monkeypatch.setattr(video,"remote",service)
        with pytest.raises(RuntimeError):
            await video.start("client","pending")
        assert not video.rooms and events[-1]=="conversations/late/end"
    asyncio.run(run())


def test_video_failure_codes_and_log_privacy(monkeypatch, capsys):
    import httpx
    assert video.failure_status(httpx.ReadTimeout("details")) == 504
    assert video.failure_status(RuntimeError("cancelled")) == 409
    assert video.failure_status(RuntimeError("unavailable")) == 503
    assert video.failure_status(ValueError("invalid meeting")) == 502
    for status in (401, 403, 429, 500):
        exc = httpx.HTTPStatusError("details", request=httpx.Request("GET", "https://example.org"),
                                    response=httpx.Response(status))
        assert video.failure_status(exc) == (429 if status == 429 else 502)
    monkeypatch.setattr(video, "rooms", {"member": {"handle": "private"}})
    for reason in ("untrusted", "join_error\nmore", {}, None):
        video.record_end("member", "private", reason)
    video.record_end("member", "other", "join_error")
    video.record_end("member", "private", "sdk_error")
    assert capsys.readouterr().out == "Video ended: sdk_error\n"


def test_cancel_before_room_creation(monkeypatch):
    async def run():
        async def service(path, data=None):
            assert path == "pals/test"
            await video.close("client", "pending")
            return {"pipeline_mode":"full","default_face_id":"face",
                    "tool_ids":["one","two"],"system_prompt":video.PROMPT}
        monkeypatch.setattr(video,"config",lambda:("secret","test",{"one","two"}))
        monkeypatch.setattr(video,"remote",service)
        with pytest.raises(RuntimeError, match="cancelled"):
            await video.start("client", "pending")
        assert not video.rooms
    asyncio.run(run())
