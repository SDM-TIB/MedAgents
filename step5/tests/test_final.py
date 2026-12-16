"""Public synthetic checks and an optional full replay of the restricted bundle."""

import pytest

from step5.s2_generation import chat, generate
from step5.s3_correctness import replay, review


def test_structured_decisions_and_manual_review():
    qs = [
        {
            "question_id": str(i),
            "answerable": i < 2,
            "audience": "expert",
            "family_id": "f",
            "question": "Example",
            "reference": "Blue",
            "criteria": ["Colour"],
        }
        for i in range(4)
    ]
    answers = [
        {"question_id": str(i), "model": "synthetic", "status": status, "claims": []}
        for i, status in enumerate(["answered", "error", "insufficient", "answered"])
    ]
    for i in (0, 3):
        answers[i]["claims"] = [{"text": "Blue", "pages": ["p1"]}]
    answers[1]["error_type"] = "format"
    forms = review.evaluate(qs, answers)
    assert len(forms) == 1 and "model" not in forms[0]
    with pytest.raises(ValueError):
        review.evaluate(qs, answers, forms)
    for verdict in ["met", "missing", "wrong", "uncertain"]:
        forms[0]["verdicts"] = [verdict]
        assert [x["correct"] for x in review.evaluate(qs, answers, forms)] == [
            verdict == "met",
            False,
            True,
            False,
        ]
    answers[0]["claims"][0]["text"] = "Changed"
    with pytest.raises(ValueError):
        review.evaluate(qs, answers, forms)


def test_portable_tool_round_trip(monkeypatch):
    events = []
    monkeypatch.setattr(chat, "emit", events.append)

    class Fake:
        def list_tools(self):
            return [{"name": "read_page"}, {"name": "disabled"}]

        def call(self, name, args):
            assert name == "read_page" and args == {"page_id": "p1"}
            return {"content": [{"type": "text", "text": "page"}]}

        def complete(self, messages, tools):
            assert len(tools) == 1
            if len(messages) == 2:
                return {
                    "message": {
                        "role": "assistant",
                        "tool_calls": [
                            {"id": "a", "function": {"name": "read_page", "arguments": '{"page_id":"p1"}'}}
                        ],
                    }
                }
            assert messages[-1] == {"role": "tool", "tool_call_id": "a", "content": "page"}
            return {"message": {"role": "assistant", "content": "done"}}

    chat.converse(
        {"tools": ["read_page"], "system_suffix": "skills", "prompt": "Example", "images": []},
        Fake(),
        Fake(),
    )
    assert events[-1] == {"type": "done", "final_text": "done"}


def test_prompt_excludes_hint_and_reference(monkeypatch):
    from types import SimpleNamespace

    from step3.s2_answer_stages import prompts

    page = SimpleNamespace(
        header=lambda: "header", content_md="body", image_path="", image_sha256="", page_id="p"
    )
    run = SimpleNamespace(
        _retrieve_once=lambda: [page] * 10,
        staged=[1, 2],
        audience="patient",
        delivery_dir="",
        q={"question": "Example", "reference": "NEVER_EXPOSE"},
    )
    monkeypatch.setattr(generate.images, "prepare", lambda *a, **k: page)
    prompt, images = generate.TestRun._compose(run, generate.SETTINGS["budget"])
    assert len(images) == 3 and generate.INSTRUCTION in prompt
    assert prompts.reader_line("patient") not in prompt and "NEVER_EXPOSE" not in prompt


def test_release_numbers():
    data = replay.summary()
    assert [sum(x[name] for x in data) for name in replay.ARMS] == [108, 111]


@pytest.mark.skipif(
    not (replay.GEN / "records/astra/responses.jsonl").exists(), reason="Restricted bundle absent"
)
def test_full_replay():
    assert len(replay.replay()) == 112
