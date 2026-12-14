"""Offline checks for Qwen session isolation, verification and teardown."""

from unittest.mock import MagicMock, patch

import pytest

from agent.harness import config
from infra.record import write
from infra.refine.qwen import serve, session, worker


@pytest.fixture
def live(tmp_path, monkeypatch):
    folder = tmp_path / "runs" / "20261214T000000Z-refine-qwen-0000000000"
    folder.mkdir(parents=True)
    monkeypatch.setattr(session, "ROOT", tmp_path)
    monkeypatch.setenv(session.LOCATOR, folder.name)
    monkeypatch.delenv("CARDIOCITE_PROVIDER_PORT", raising=False)
    monkeypatch.delenv("CARDIOCITE_PROVIDER_TOKEN", raising=False)
    write(folder / "start.json", {"run_id": folder.name, "models": {"qwen": worker.snapshot()}})
    write(folder / "probe.json", {"model": worker.MODEL, "tool": "record_color", "color": "red"})
    return folder


def ready(folder, url="http://127.0.0.1:8080/v1", length=worker.CONTEXT):
    write(
        folder / "ready.json",
        {
            "server": {"snapshot": worker.snapshot()},
            "url": url,
            "model": {"id": worker.MODEL, "max_model_len": length},
        },
    )


def test_native_session(live):
    ready(live)
    model = config.load_model("qwen4")
    assert len(session.attach(model)) == 3
    assert config.endpoint(model)["base_url"] == "http://127.0.0.1:8080/v1"
    assert "api_key_env" not in config.endpoint(model)
    assert model["revision"]["commit"] == worker.REVISION
    assert model["model_id"] == worker.MODEL
    assert model["qwen_agent"]["generate_cfg"]["max_input_tokens"] == 1_000_000


@pytest.mark.parametrize("reason", ["closed", "relay", "remote", "short"])
def test_foreign_endpoints_rejected(live, monkeypatch, reason):
    if reason == "closed":
        write(live / "stopped.json", {})
    if reason == "relay":
        monkeypatch.setenv("CARDIOCITE_PROVIDER_PORT", "8080")
    ready(
        live,
        "https://outside.invalid/v1" if reason == "remote" else "http://127.0.0.1:8080/v1",
        32768 if reason == "short" else worker.CONTEXT,
    )
    with pytest.raises(ValueError):
        session.attach(config.load_model("qwen4"))


def test_private_boot_and_context():
    opts = worker.options(43210, 20)
    assert opts[opts.index("--host") + 1] == "127.0.0.1"
    assert opts[opts.index("--max-model-len") + 1] == "1048576"
    assert opts[opts.index("--tool-call-parser") + 1] == "qwen4"
    assert set(serve.files()) == {"worker.py", "support.py", "requirements.lock", "checkpoint.json", "uv"}


def test_child_only_gets_locator(live, monkeypatch):
    monkeypatch.setenv("TEST_PRIVATE_FIELD", "never")
    child = MagicMock()
    child.wait.return_value = 0
    with patch.object(serve.subprocess, "Popen", return_value=child) as started:
        serve.execute(live, ["test"], 1e10)
    env = started.call_args.kwargs["env"]
    assert env[session.LOCATOR] == live.name and "TEST_PRIVATE_FIELD" not in env
    assert not any("KEY" in name or "TOKEN" in name for name in env)


def test_failed_probe_exits_both_contexts(live):
    lease, tunnel = MagicMock(), MagicMock()
    with (
        patch.object(serve.record, "run") as run,
        patch.object(serve.vast, "lease", return_value=lease),
        patch.object(serve, "endpoint", return_value=tunnel),
        patch.object(serve, "check_tool", side_effect=ValueError),
        patch.object(serve, "execute") as execute,
        pytest.raises(ValueError),
    ):
        run.return_value.__enter__.return_value = live
        serve.host(["true"], 600, [])
    for context in (lease, tunnel):
        context.__exit__.assert_called_once()
    execute.assert_not_called()


@pytest.mark.parametrize("seconds, expected", [(1650, 3), (1651, 2)])
def test_comparison_respects_lease_and_keeps_each_question_separate(seconds, expected):
    from unittest.mock import patch

    from infra.refine.qwen import batch

    with (
        patch.object(batch, "commands", return_value=(["open"], ["frontier"])),
        patch.object(batch.time, "monotonic", side_effect=[0, seconds]),
        patch.object(batch.subprocess, "Popen") as start,
        patch.object(batch.subprocess, "run") as call,
    ):
        start.return_value.__enter__.return_value.wait.return_value = 0
        batch.pair()
    start.assert_called_once_with(["open", "--focused"])
    assert [r.args[0] for r in call.call_args_list] == [["frontier"], ["frontier", "--focused"], ["open"]][
        :expected
    ]
    assert all(r.kwargs == {"check": True} for r in call.call_args_list)
