import json
import asyncio
from unittest.mock import patch
import httpx
import chat_history as h


def test_isolated_chain():
    jobs = {}
    parent = None
    for i in range(12):
        history = h.previous_turns(jobs, "alice", parent)
        assert len(history) == i
        parent = str(i)
        jobs[parent] = dict(owner="alice", question=str(i)+"Q"*800, history=history,
                            result=dict(status="answered", claims=[dict(text=str(i)+"A"*1400)]))
    rows = h.previous_turns(jobs, "alice", parent)
    assert rows[0]["question"].endswith("Q"*800)
    assert rows[0]["answer"].endswith("A"*1400)
    assert len(rows)==12 and len(jobs[parent]["history"])==11
    assert not h.previous_turns(jobs, "bob", parent)
    assert not h.previous_turns(jobs, "alice", None)
    assert h.local_turns([dict(question="Hi",answer="Hello",role="system")]) == [
        dict(question="Hi", answer="Hello", local=True, topic="")]


def test_compaction():
    history=[dict(question="Test?",answer="Test answer.") for _ in range(10)]
    assert asyncio.run(h.compact(history)) is history
    async def summarize(self,url,**kwargs):
        return httpx.Response(200, request=httpx.Request("POST",url),json={
            "choices":[{"finish_reason":"stop","message":{"content":"Prior topics"}}]})
    with patch.object(h,"LIMIT",160), patch.object(h,"KEEP",80):
        with patch.object(httpx.AsyncClient,"post",summarize):
            result=asyncio.run(h.compact(history))
            assert result[0]["summary"] and result[0]["answer"]=="Prior topics"
            assert 1<len(result)<len(history)
            assert result[1:]==history[-(len(result)-1):]
        with patch.object(httpx.AsyncClient,"post",side_effect=httpx.ReadTimeout("offline")):
            assert asyncio.run(h.compact(history)) is history


def test_native_qwen_history(tmp_path, monkeypatch):
    """Exercise FnCallAgent.run; only the network-facing model call is stubbed."""
    monkeypatch.chdir(tmp_path)
    import io
    import sys
    from contextlib import redirect_stdout
    from qwen_agent.agents import FnCallAgent
    from qwen_agent.llm.schema import Message
    from agent.harness.adapters import qwen_runner
    history = [dict(question=f"Q{i}", answer=f"A{i}") for i in range(12)]
    observed = []
    def respond(self, messages, **kwargs):
        observed.extend(messages)
        yield [Message(role="assistant",content='{"status":"insufficient","claims":[]}')]
    request = dict(history=history, model="stub", base_url="http://localhost/v1",
                   prompt="Follow up?",use_raw_api=True)
    with patch.object(FnCallAgent, "_call_llm", respond), patch.object(
            sys, "stdin", io.StringIO(json.dumps(request))), redirect_stdout(io.StringIO()):
        assert qwen_runner.main()==0
    assert [m.role for m in observed] == ["system"] + ["user","assistant"]*12 + ["user"]
    assert observed[1].content=="Q0" and observed[-2].content=="A11"
    assert observed[-1].content[0].text=="Follow up?"
