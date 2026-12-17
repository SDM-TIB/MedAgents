"""Probe the four project routes without a network, credentials, inference or benchmark data."""

from __future__ import annotations

import hashlib
import json
import shlex
import subprocess
import sys
from pathlib import Path

from step3.s3_agent_loop import config
from step3.s3_agent_loop.sandbox import Sandbox
from step4.s1_skills import skills

# Only public runtimes, the installed dependencies and a fresh staged fixture are visible.
BASE = shlex.split("""timeout 25 bwrap --die-with-parent --unshare-all --clearenv
--setenv PATH /usr/bin --setenv LANG C.UTF-8 --setenv HOME /tmp/research-home
--setenv CODEX_HOME /tmp/research-home/.codex --ro-bind /usr /usr
--symlink usr/bin /bin --symlink usr/lib /lib --symlink usr/lib64 /lib64
--proc /proc --dev /dev --tmpfs /tmp --tmpfs /home --dir /tmp/research-home/.codex
--chdir /work""")

# Replace only the generator executable. The project's JavaScript runner and SDK stay unchanged.
SDK_CAPTURE = """#!/usr/bin/python3
import hashlib, json, sys
args = sys.argv
assert args[args.index('--cd')+1]=='/work'
assert args[args.index('--image')+1]=='/sample.png'
print(json.dumps({'type':'probe', 'sha256':hashlib.sha256(sys.stdin.buffer.read()).hexdigest()}))
"""


def _sdk_transport(base, stub, staged):
    runner = config.HARNESS_DIR / "adapters" / "codex_sdk_runner.mjs"
    command = [
        *base,
        "--ro-bind",
        str(stub),
        "/capture",
        "--ro-bind",
        str(runner),
        "/runner.mjs",
        "node",
        "/runner.mjs",
    ]
    prompt = "Offline fixture.\n" + "\n".join(item.file.read_text() for item in staged)
    params = {
        "nodeModules": "/node_modules",
        "codexPath": "/capture",
        "model": "offline",
        "workingDirectory": "/work",
        "configOverrides": [],
        "prompt": prompt,
        "images": ["/sample.png"],
    }
    seen = json.loads(subprocess.check_output(command, input=json.dumps(params), text=True))
    if seen != {"type": "probe", "sha256": hashlib.sha256(prompt.encode()).hexdigest()}:
        raise ValueError("The SDK runner changed the prompt")


QWEN = """
import json, sys
from importlib.metadata import version
from qwen_agent.agent import Agent
class Capture(Agent):
    def _run(self, messages, **kwargs):
        assert self.llm is None
        assert messages[0].role == 'system'
        print(json.dumps([version('qwen-agent'), messages[0].content]))
        yield []
list(Capture(system_message=sys.stdin.read()).run([{'role':'user','content':'fixture'}]))
"""

PI = """
import {DefaultResourceLoader} from '/node_modules/@earendil-works/pi-coding-agent/dist/core/resource-loader.js';
import {readFileSync} from 'node:fs';
const version=JSON.parse(readFileSync('/node_modules/@earendil-works/pi-coding-agent/package.json')).version;
const loader = new DefaultResourceLoader({cwd:'/work', agentDir:'/tmp/pi', noExtensions:true,
  noPromptTemplates:true, noContextFiles:true, noThemes:true});
await loader.reload({resolveProjectTrust:async()=>true});
const {skills, diagnostics}=loader.getSkills();
if (diagnostics.length) throw Error(JSON.stringify(diagnostics));
console.log(JSON.stringify([version,skills.map(s=>[s.name,s.description])]));
"""


def _probe_codex(base, binary):
    """Use only the local skills/list RPC. Never create a thread or turn."""
    with subprocess.Popen(
        [*base, binary, "app-server", "--listen", "stdio://"],
        text=True,
        stdin=subprocess.PIPE,
        stdout=subprocess.PIPE,
    ) as process:

        def rpc(message):
            print(json.dumps(message), file=process.stdin, flush=True)
            if "id" in message:
                for line in process.stdout:
                    reply = json.loads(line)
                    if reply.get("id") == message["id"]:
                        return reply["result"]
                raise RuntimeError("Discovery RPC closed without a reply")
            return None

        info = rpc(
            {
                "method": "initialize",
                "id": 1,
                "params": {
                    "clientInfo": {"name": "skill-probe", "title": "Skill probe", "version": "1"},
                    "capabilities": {"experimentalApi": True},
                },
            }
        )
        rpc({"method": "initialized", "params": {}})
        listing = rpc(
            {"method": "skills/list", "id": 2, "params": {"cwds": ["/work"], "forceReload": True}}
        )
        discovered = listing["data"][0]
        if discovered.get("errors"):
            raise ValueError("Skill discovery returned errors")
        project = {
            s["name"]: s["description"]
            for s in discovered["skills"]
            if s["enabled"] and (s["path"].startswith("/work/") or s["name"].startswith("writing-for-"))
        }
        return info["userAgent"].split()[0].split("/")[-1], project


def _probe_qwen(base, staged):
    env = config.ENV_DIR / "venv"
    exe = (env / "bin/python").resolve()
    (site,) = (env / "lib").glob("python*/site-packages")
    catalog = skills.catalogue_xml(staged)
    for skill in staged:
        catalog = catalog.replace(str(skill.file), "/work/.agents/skills/" + skill.name + "/SKILL.md")
        if skill.name not in catalog or skill.description not in catalog:
            raise ValueError("Incomplete adapter catalogue")
    system = "Offline fixture.\n" + catalog
    command = [
        *base,
        "--ro-bind",
        str(exe.parent.parent),
        "/python",
        "--ro-bind",
        str(site),
        "/site",
        "--setenv",
        "PYTHONPATH",
        "/site",
        f"/python/bin/{exe.name}",
        "-B",
        "-c",
        QWEN,
    ]
    version, seen = json.loads(subprocess.check_output(command, input=system, text=True))
    if seen != system:
        raise ValueError("Qwen-Agent changed the supplied catalogue")
    return version


def check(directory: Path):
    directory.mkdir(mode=0o700, exist_ok=False)
    stub = directory / "capture"
    stub.write_text(SDK_CAPTURE)
    stub.chmod(0o700)
    discovered = skills.discover(config.SKILLS_DIR)
    deps = config.NODE_MODULES
    (sdk_cli,) = (deps / "@openai").glob("codex-linux-*/vendor/*/bin/codex")
    for mode in ("auto", "off"):
        workspace = directory / mode
        workspace.mkdir()
        staged = skills.stage(skills.select_for_mode(mode, discovered), workspace)
        expected = {s.name: s.description for s in staged}
        base = [*BASE, "--ro-bind", str(workspace), "/work", "--ro-bind", str(deps), "/node_modules"]
        pi_version, pi = json.loads(
            subprocess.check_output([*base, "node", "--input-type=module", "-e", PI], text=True)
        )
        _sdk_transport(base, stub, staged)
        cli_version, cli = _probe_codex(base, "/usr/bin/codex")
        bundled_version, bundled = _probe_codex(base, "/node_modules/" + str(sdk_cli.relative_to(deps)))
        qwen_version = _probe_qwen(base, staged)
        for label, catalogue in (("pi", dict(pi)), ("system CLI", cli), ("SDK CLI", bundled)):
            if catalogue != expected:
                raise ValueError(f"{label} project catalogue differs in {mode} mode")
        sandbox = Sandbox(workspace, config.SANDBOX_PYTHON_ENV)
        watcher = skills.SkillAccessWatcher(staged)
        try:
            for package in staged:
                expected_sha = package.sha256
                watcher.drain()
                read = sandbox.run(f"cat .agents/skills/{package.name}/SKILL.md", timeout_s=10)
                if read.exit_code != 0 or hashlib.sha256(read.output.encode()).hexdigest() != expected_sha:
                    raise ValueError("Sandboxed file read changed the instructions")
                if {s.name for s, _ in watcher.drain()} != {package.name}:
                    raise ValueError("File observer did not attribute the staged read")
        finally:
            watcher.close()
        print(
            json.dumps(
                {
                    "mode": mode,
                    "skills": {s.name: s.sha256 for s in staged},
                    "qwen_agent_system_message": qwen_version,
                    "pi_resource_loader": pi_version,
                    "codex_cli_discovery": cli_version,
                    "sdk_bundled_cli_discovery": bundled_version,
                    "codex_sdk_package": json.loads((deps / "@openai/codex-sdk/package.json").read_text())[
                        "version"
                    ],
                },
                sort_keys=True,
            )
        )


if __name__ == "__main__":
    check(Path(sys.argv[1]).resolve())
