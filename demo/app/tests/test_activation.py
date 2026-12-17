"""Simulate the GPU bridge over a local socket, without credentials or network."""

import asyncio
import sys
from pathlib import Path

sys.path.insert(0, str(Path(__file__).resolve().parents[1] / "runtime"))
from activation import Activation


def test_team(tmp_path):
    async def run():
        now = [0]
        connections = []

        async def bridge(reader, writer):
            connections.append(writer)
            writer.write(b"READY\n")
            await reader.read()
            writer.close()

        path = tmp_path / "test.sock"
        agent = Activation(path, lambda: now[0])
        async with await asyncio.start_unix_server(bridge, path):
            assert not agent.begin("a")
            assert agent.start("a")["phase"] == "loading"
            assert agent.status("a")["load_ms"] is None
            now[0] = 4
            assert not agent.begin("a")
            agent.start("b")
            await asyncio.sleep(0.035)
            assert agent.begin("a") and len(connections) == 1
            assert agent.status("a")["load_ms"] == agent.status("b")["load_ms"] == 4000
            assert not agent.begin("unauthenticated")
            assert agent.stop("b")["phase"] == "off"
            now[0] = 200
            assert agent.status("a")["phase"] == "ready"
            agent.finish("a")
            now[0] = 1070
            assert agent.start("a")["remaining"] == 30
            now[0] = 1100
            assert agent.status("a")["phase"] == "off"
            await agent.close()
            agent.start("c")
            await asyncio.sleep(0.035)
            assert agent.begin("c")
            for _ in range(4):
                now[0] += 905
                assert agent.status("c")["phase"] == "ready"
                agent.finish("c")
                assert agent.status("c")["remaining"] == 900
                now[0] += 899
                assert agent.status("c")["remaining"] == 1
                assert agent.begin("c")
                assert agent.status("c")["remaining"] == 900
            agent.stop("c")
            assert agent.start("d")["phase"] == "finishing"
            agent.finish("c")
            await agent.close()
            assert agent.status("d")["phase"] == "off"
        agent.start("e")
        await agent.task
        assert agent.status("e")["phase"] == "failed"
        await agent.close()

    asyncio.run(run())


def test_stop_during_warmup_and_disconnect(tmp_path):
    async def run():
        path = tmp_path / "agent.sock"
        accepted = asyncio.Queue()
        closed = asyncio.Event()

        async def bridge(reader, writer):
            await accepted.put(writer)
            await reader.read()
            writer.close()
            closed.set()

        async with await asyncio.start_unix_server(bridge, path):
            agent = Activation(path)
            agent.start("first")
            await asyncio.wait_for(accepted.get(), 1)
            assert agent.stop("first")["phase"] == "off"
            await asyncio.wait_for(closed.wait(), 1)
            agent.start("second")
            connection = await asyncio.wait_for(accepted.get(), 1)
            connection.write(b"READY\n")
            await connection.drain()
            connection.close()
            await asyncio.wait_for(agent.task, 1)
            assert agent.status("second")["phase"] == "failed"
            assert not agent.begin("second")
            await agent.close()

    asyncio.run(run())


def test_independent_idle_expiry(tmp_path):
    async def run():
        now = [0]
        path = tmp_path / "shared.sock"
        agent = Activation(path, lambda: now[0])
        connected = asyncio.Event()
        async def bridge(reader, writer):
            writer.write(b"READY\n")
            connected.set()
            await reader.read()
            writer.close()
        async with await asyncio.start_unix_server(bridge, path):
            agent.start("a")
            await asyncio.wait_for(connected.wait(), 1)
            await asyncio.sleep(.035)
            assert agent.status("a")["remaining"] == 900
            now[0] = 895
            assert agent.start("b")["remaining"] == 900
            assert agent.status("a")["remaining"] == 5
            now[0] = 900
            assert agent.status("a")["phase"] == "off"
            assert agent.status("b")["remaining"] == 895
            assert agent.begin("b")
            now[0] = 960
            agent.finish("b")
            now[0] = 1859
            assert agent.status("b")["remaining"] == 1
            now[0] += 1
            assert agent.status("b")["phase"] == "off"
            await agent.close()
    asyncio.run(run())
