"""Isolated execution of model-written shell and Python code.

Commands run under bubblewrap in fresh user, mount, PID, IPC, UTS and network
namespaces. Inside the sandbox only these paths exist:

* ``/usr`` and the dynamic linker cache, read-only
* the sandbox Python environment (Pillow, NumPy) and its interpreter, read-only
* the question workspace, read-write, at its real absolute path
* private ``/tmp``, ``/proc`` and ``/dev``

There is no home directory, no repository, no benchmark file, no corpus
database, no credential file and no network. The environment is cleared; only
``PATH``, ``HOME`` (the workspace), ``LANG`` and ``TMPDIR`` are set.

No fallback exists: without a working bubblewrap the bash tool refuses to run.
"""
from __future__ import annotations

import os
import resource
import shutil
import signal
import subprocess
import time
from dataclasses import dataclass
from pathlib import Path


class SandboxError(RuntimeError):
    pass


@dataclass
class SandboxResult:
    exit_code: int | None
    output: str
    timed_out: bool
    duration_s: float


class Sandbox:
    def __init__(self, workspace: str | Path, python_env: str | Path | None, max_file_bytes: int = 1 << 28):
        self.workspace = Path(workspace).resolve()
        self.bwrap = shutil.which("bwrap")
        if not self.bwrap:
            raise SandboxError("bubblewrap (bwrap) is not installed; the bash tool cannot run")
        self.max_file_bytes = max_file_bytes
        self.ro_binds: list[tuple[Path, Path]] = []   # (source on host, path inside the sandbox)
        self.path_entries: list[str] = []
        if python_env:
            env = Path(python_env).absolute()
            interpreter = env / "bin" / "python"
            if not interpreter.exists():
                raise SandboxError(f"sandbox Python environment not found: {env}")
            self.ro_binds.append((env.resolve(), env))
            # The venv interpreter is a symlink, possibly through alias directories
            # (uv links cpython-3.12-... to cpython-3.12.16-...). Every hop of the chain must
            # resolve inside the sandbox, so each hop's installation root is mounted at the
            # path the link names.
            hop = interpreter
            for _ in range(16):
                if not hop.is_symlink():
                    break
                target = Path(os.readlink(hop))
                hop = target if target.is_absolute() else hop.parent / target
                hop = Path(os.path.normpath(hop))
                root = hop.parent.parent
                if not str(root).startswith("/usr/") and root != Path("/usr"):
                    self.ro_binds.append((root.resolve(), root))
            self.path_entries.append(str(env / "bin"))
        self.path_entries.append("/usr/bin")

    def argv(self, command: str) -> list[str]:
        args = [
            self.bwrap, "--unshare-all", "--die-with-parent", "--new-session", "--clearenv",
            "--ro-bind", "/usr", "/usr",
            "--symlink", "usr/bin", "/bin", "--symlink", "usr/sbin", "/sbin",
            "--symlink", "usr/lib", "/lib", "--symlink", "usr/lib64", "/lib64",
            "--proc", "/proc", "--dev", "/dev", "--tmpfs", "/tmp",
        ]
        if os.path.exists("/etc/ld.so.cache"):
            args += ["--ro-bind", "/etc/ld.so.cache", "/etc/ld.so.cache"]
        seen = set()
        for source, dest in self.ro_binds:
            if dest not in seen and dest != self.workspace:
                seen.add(dest)
                args += ["--ro-bind", str(source), str(dest)]
        args += [
            "--bind", str(self.workspace), str(self.workspace),
            "--chdir", str(self.workspace),
            "--setenv", "PATH", ":".join(self.path_entries),
            "--setenv", "HOME", str(self.workspace),
            "--setenv", "LANG", "C.UTF-8",
            "--setenv", "TMPDIR", "/tmp",
            "--setenv", "PYTHONDONTWRITEBYTECODE", "1",
            "--hostname", "sandbox",
            "/usr/bin/bash", "-c", command,
        ]
        return args

    def _limits(self) -> None:
        resource.setrlimit(resource.RLIMIT_FSIZE, (self.max_file_bytes, self.max_file_bytes))
        resource.setrlimit(resource.RLIMIT_CORE, (0, 0))

    def run(self, command: str, timeout_s: float, max_output_chars: int = 20000) -> SandboxResult:
        start = time.monotonic()
        proc = subprocess.Popen(
            self.argv(command), stdin=subprocess.DEVNULL, stdout=subprocess.PIPE, stderr=subprocess.STDOUT,
            env={"PATH": "/usr/bin"}, start_new_session=True, preexec_fn=self._limits,
        )
        timed_out = False
        try:
            raw, _ = proc.communicate(timeout=timeout_s)
        except subprocess.TimeoutExpired:
            timed_out = True
            try:
                os.killpg(proc.pid, signal.SIGKILL)
            except ProcessLookupError:
                pass
            raw, _ = proc.communicate()
        text = raw.decode("utf-8", "replace")
        if len(text) > max_output_chars:
            half = max_output_chars // 2
            text = (text[:half] + f"\n... [{len(text) - 2 * half} characters omitted] ...\n" + text[-half:])
        return SandboxResult(None if timed_out else proc.returncode, text, timed_out, time.monotonic() - start)

    def resolve_inside(self, path: str) -> Path | None:
        """Resolve a model-supplied path; ``None`` unless it is a file inside the workspace."""
        candidate = Path(path)
        if not candidate.is_absolute():
            candidate = self.workspace / candidate
        try:
            resolved = candidate.resolve(strict=True)
        except (OSError, RuntimeError):
            return None
        if resolved != self.workspace and self.workspace not in resolved.parents:
            return None
        return resolved if resolved.is_file() else None
