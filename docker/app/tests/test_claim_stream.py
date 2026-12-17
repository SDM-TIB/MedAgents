"""Offline regression for partial answers, including the native Qwen adapter."""
import io
import json
import sys
from contextlib import redirect_stdout
from types import SimpleNamespace as Obj
from unittest.mock import patch
from pathlib import Path
sys.path.insert(0, str(Path(__file__).resolve().parents[1] / "runtime"))
from claim_stream import prefix
from agent.harness.adapters import qwen_runner, qwen
from research import Research


def test_stream():
    claims = [dict(text='One "quoted" sentence.', pages=["a"]), dict(text="Another.", pages=["b"])]
    raw = json.dumps(dict(status="answered", claims=[dict(c, evidence=[dict(quote="private")]) for c in claims]))
    assert prefix(raw[:raw.index('"pages"')]) == []
    assert prefix(raw[:raw.index('"private"')]) == claims[:1]
    assert prefix(raw.replace('"a"', '')) == []
    assert prefix(raw.replace("answered","insufficient")) == []
    assert prefix("noise" + raw) == []
    assert prefix(raw) == claims
    packets = []
    page = Obj(doc_type="guideline", title="Example", year=2020, issuer="Example",
               printed_page=12, page_num=14)
    run = Obj(provided_pages=["a"], service=Obj(ctx=Obj(state=Obj(pages_read=["b"]))),
              progress=packets.append, corpus=Obj(get_page=lambda pid:page))
    Research.publish(run,[dict(text="No",pages=["unopened"])])
    assert not packets
    adapter = qwen.QwenAgentAdapter()
    adapter.publish = lambda partial: Research.publish(run,partial)
    class Output(io.StringIO):
        def write(self, data):
            adapter.handle_line(data, lambda *args,**kwargs: None)
            return super().write(data)
    history = [dict(question=f"Question {i}",answer="Answer " + str(i)*1100) for i in range(8)]
    def generate(**kwargs):
        messages = kwargs["messages"]
        assert len(messages) == 17
        for i, t in enumerate(history):
            assert messages[2*i].role=="user" and messages[2*i].content==t["question"]
            assert messages[2*i+1].role=="assistant" and messages[2*i+1].content==t["answer"]
        assert messages[-1].role=="user"
        for end in range(1,len(raw)+1):
            yield [dict(role="assistant",content=raw[:end])]
            if end == raw.index('"private"'):
                assert packets[0]["claims"] == claims[:1]
    request = dict(history=history,live_claims=True,model="stub",base_url="http://localhost",prompt="Example")
    with patch("qwen_agent.agents.FnCallAgent", return_value=Obj(run=generate)), \
         patch.object(sys,"stdin",io.StringIO(json.dumps(request))),redirect_stdout(Output()):
        assert qwen_runner.main() == 0
    assert len(packets)==2 and packets[-1]["claims"]==claims
    assert "private" not in json.dumps(packets)
    assert adapter.result().final_text == raw


if __name__ == "__main__":
    test_stream()
    print("Incremental Qwen output and source checks passed")
