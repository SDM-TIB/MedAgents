from types import SimpleNamespace as Record

from infra.refine.qwen.native import complete_fields


def event(name, args):
    return Record(
        choices=[Record(delta=Record(tool_calls=[Record(function=Record(name=name, arguments=args))]))]
    )


def test_name_first_stream_preserves_every_argument():
    chunks = [
        event("record_color", None),
        event(None, '{"color": "'),
        event(None, "red"),
        event(None, '"}'),
    ]
    fields = [e.choices[0].delta.tool_calls[0].function for e in complete_fields(chunks)]
    assert fields[0].arguments == ""
    assert "".join(f.arguments for f in fields) == '{"color": "red"}'


def test_complete_arguments_and_non_tools_unchanged():
    chunks = [
        Record(choices=[]),
        Record(choices=[Record(delta=Record(tool_calls=None))]),
        event("read_page", "{}"),
    ]
    assert list(complete_fields(chunks)) == chunks
    assert chunks[-1].choices[0].delta.tool_calls[0].function.arguments == "{}"


def many_rounds():
    """Execute the installed native loop, substituting only the model and tool outputs."""
    from qwen_agent.agents import fncall_agent
    from qwen_agent.llm.schema import FunctionCall, Message

    from infra.refine.qwen.native import no_round_cap

    class Script(fncall_agent.FnCallAgent):
        def __init__(self):
            self.function_map = {}
            self.calls = 0

        def _call_llm(self, **kwargs):
            self.calls += 1
            if self.calls <= 126:
                yield [
                    Message(
                        role="assistant",
                        content="",
                        function_call=FunctionCall(name="search", arguments="{}"),
                        extra={"function_id": str(self.calls)},
                    )
                ]
            else:
                yield [Message(role="assistant", content="done")]

        def _call_tool(self, *args, **kwargs):
            return "results"

    saved = fncall_agent.MAX_LLM_CALL_PER_RUN
    agent = Script()
    with no_round_cap():
        result = list(agent._run([]))[-1]
    assert agent.calls == 127
    assert result[-1].content == "done"
    assert fncall_agent.MAX_LLM_CALL_PER_RUN == saved


def test_native_loop_has_no_turn_limit():
    import subprocess
    from pathlib import Path

    import pytest

    native = Path("build/harness-env/venv/bin/python")
    if not native.exists():
        pytest.skip("Install the native agent environment")
    subprocess.run(
        [
            str(native),
            "-B",
            "-c",
            "import runpy; runpy.run_path('tests/test_refine_stream.py')['many_rounds']()",
        ],
        check=True,
        timeout=60,
    )
