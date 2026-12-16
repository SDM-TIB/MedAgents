"""The sandbox of the bash tool: no secrets, no network, no file outside the workspace."""

import json
import os
import shlex
import shutil
from pathlib import Path

import pytest

from step3.s3_agent_loop import config
from step3.s3_agent_loop.sandbox import Sandbox


@pytest.fixture
def box(tmp):
    workspace = tmp / "ws"
    workspace.mkdir()
    return Sandbox(workspace, config.SANDBOX_PYTHON_ENV, max_file_bytes=1 << 20)


def test_python_and_libraries(box):
    result = box.run("python -c 'import PIL, numpy, sys; print(sys.prefix)' && python3 -c 'print(6*7)'", 60)
    assert result.exit_code == 0, result.output
    assert str(config.SANDBOX_PYTHON_ENV) in result.output and "42" in result.output


def test_environment_is_cleared(box, monkeypatch):
    monkeypatch.setenv("OPENROUTER_API_KEY", "sk-canary-value")
    monkeypatch.setenv("CARDIOCITE_SECRET_CANARY", "canary-value")
    result = box.run("env", 30)
    names = {line.split("=", 1)[0] for line in result.output.splitlines() if "=" in line}
    assert names <= {
        "HOME",
        "LANG",
        "PATH",
        "PWD",
        "PYTHONDONTWRITEBYTECODE",
        "SHLVL",
        "TMPDIR",
        "_",
        "OLDPWD",
    }
    assert "canary" not in result.output


def test_no_home_no_repo_no_dotenv(box, tmp):
    outside = tmp / "outside.txt"
    outside.write_text("OUTSIDE-CANARY")
    # Probe names only, never read or print a credential file if the isolation regresses.
    root, home = config.REPO_ROOT, Path.home()
    hidden = [
        outside,
        root.parent / ".env",
        root / "data",
        root / "step3",
        root / ".git",
        home / ".codex",
        home / ".ssh",
    ]
    # Check every intermediate directory under the real home, even when a ZIP is
    # unpacked several levels deep. uv can use an alias for the Python installation.
    expected = {str(home): set(), str(root): {"build"}, "/etc": {"ld.so.cache"}}
    interpreter = config.SANDBOX_PYTHON_ENV / "bin/python"
    python_roots = []
    while interpreter.is_symlink():
        interpreter = Path(os.path.normpath(interpreter.parent / interpreter.readlink()))
        assert len(python_roots) < 16
        python_roots.append(interpreter.parent.parent)
    for leaf in (box.workspace, config.SANDBOX_PYTHON_ENV, *python_roots):
        while home in leaf.parents:
            expected.setdefault(str(leaf.parent), set()).add(leaf.name)
            leaf = leaf.parent
    probe = """
import json, os, sys
expected = json.loads(sys.argv[1])
def visible(path):
    return set(os.listdir(path)) if os.path.isdir(path) else set()
assert not any(os.path.lexists(p) for p in sys.argv[2:])
for path, entries in expected.items():
    assert visible(path) == set(entries), path
print("isolated")
"""
    allowed = json.dumps({k: sorted(v) for k, v in expected.items()})
    result = box.run(shlex.join(["python", "-c", probe, allowed, *map(str, hidden)]), 30)
    assert result.exit_code == 0 and result.output.strip() == "isolated", result.output


def test_no_network(box):
    result = box.run(
        "python - <<'E'\nimport socket\ntry:\n    socket.create_connection(('1.1.1.1', 53), 3)\n"
        "    print('CONNECTED')\nexcept OSError as exc:\n    print('blocked', exc)\n"
        "try:\n    socket.getaddrinfo('openrouter.ai', 443)\n    print('RESOLVED')\n"
        "except OSError as exc:\n    print('no dns')\nE",
        30,
    )
    assert "CONNECTED" not in result.output and "RESOLVED" not in result.output
    assert "blocked" in result.output and "no dns" in result.output


def test_writes_stay_in_workspace(box, tmp):
    result = box.run(
        f"echo a > inside.txt; echo b > {tmp}/escape.txt; echo c > /usr/escape.txt; "
        "ln -s /etc/hostname link; echo rc=$?",
        30,
    )
    assert result.exit_code == 0 and "rc=0" in result.output
    assert (box.workspace / "inside.txt").read_text() == "a\n"
    assert not (tmp / "escape.txt").exists() and not Path("/usr/escape.txt").exists()
    assert box.resolve_inside("inside.txt") == box.workspace / "inside.txt"
    assert box.resolve_inside("../outside.txt") is None
    assert box.resolve_inside("/etc/hostname") is None
    assert box.resolve_inside("link") is None, "a symlink leaving the workspace is not followed"
    assert box.resolve_inside("missing.png") is None


def test_timeout_kills_the_command(box):
    result = box.run("echo start; sleep 60; echo end", 2)
    assert (
        result.timed_out
        and result.exit_code is None
        and "start" in result.output
        and "end" not in result.output
    )
    assert result.duration_s < 10


def test_file_size_limit_and_output_truncation(box):
    result = box.run(
        "head -c 3000000 /dev/zero > big.bin; echo rc=$?; python -c \"print('x' * 50000)\"", 30, 2000
    )
    assert (box.workspace / "big.bin").stat().st_size <= 1 << 20
    assert "characters omitted" in result.output and len(result.output) < 2200


def test_interpreter_behind_alias_directory(tmp):
    """A venv whose interpreter link passes through an alias directory (as uv creates it).

    venv/bin/python -> store/cpython-3.12-x/bin/python3.12, where cpython-3.12-x is itself a
    symlink to cpython-3.12.16-x. Every hop has to exist inside the sandbox.
    """
    real = tmp / "store" / "cpython-3.12.16-x" / "bin"
    real.mkdir(parents=True)
    shutil.copy2(os.path.realpath("/usr/bin/python3"), real / "python3.12")
    os.symlink("cpython-3.12.16-x", tmp / "store" / "cpython-3.12-x")
    venv = tmp / "venv"
    (venv / "bin").mkdir(parents=True)
    os.symlink(tmp / "store" / "cpython-3.12-x" / "bin" / "python3.12", venv / "bin" / "python")
    workspace = tmp / "ws"
    workspace.mkdir()
    box = Sandbox(workspace, venv)
    result = box.run("python -c 'import sys; print(\"alias-ok\", sys.executable)'", 30)
    assert result.exit_code == 0 and "alias-ok" in result.output, result.output
    assert str(venv / "bin" / "python") in result.output


def test_repo_venv_if_present(tmp):
    venv = config.REPO_ROOT / ".venv"
    if not (venv / "bin" / "python").exists():
        pytest.skip("no .venv in the repository")
    workspace = tmp / "ws"
    workspace.mkdir()
    result = Sandbox(workspace, venv).run("python -c 'print(6*7)'", 30)
    assert result.exit_code == 0 and "42" in result.output, result.output
