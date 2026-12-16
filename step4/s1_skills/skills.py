"""Agent Skills support that is common to all harnesses.

Skills follow the open Agent Skills format (https://agentskills.io/specification):
one directory per skill with a ``SKILL.md`` that starts with YAML frontmatter
(``name``, ``description``) followed by the instructions.

The skill sources are maintained elsewhere (``step4/s1_skills``). For a
run the selected skill directories are copied unchanged into
``<workspace>/.agents/skills/<name>/``, the location that Codex and Pi discover
natively. Qwen-Agent has no skill mechanism of its own, so its adapter
publishes the same catalogue (name, description, path) in the system message,
as the specification recommends for clients.

What is logged
--------------
* *available*: name, source path and SHA-256 of every staged ``SKILL.md``
  (``run_start`` event and run manifest).
* *loaded* (measured): every read access to a staged skill file by a sandboxed
  command, observed with inotify while that command runs (``skill_loaded``
  event). The harness itself reads skill frontmatter at start-up; those reads
  happen outside a command window and are therefore not counted.
* *self-report*: the skill name the model states in its final answer.

``expected_skill`` maps the audience of a question to the skill that fits it;
evaluation code can compare it with the measured selection.
"""
from __future__ import annotations

import ctypes
import ctypes.util
import os
import re
import shutil
import struct
from dataclasses import dataclass
from pathlib import Path

import yaml

from step3.s3_agent_loop.tracer import sha256_file

SKILL_FILE = "SKILL.md"
WORKSPACE_SKILL_DIR = Path(".agents") / "skills"

AUDIENCE_SKILL = {"expert": "writing-for-experts", "patient": "writing-for-patients"}
_NAME = re.compile(r"^[a-z0-9]+(-[a-z0-9]+)*$")


class SkillError(RuntimeError):
    pass


@dataclass
class Skill:
    name: str
    description: str
    directory: Path
    sha256: str

    @property
    def file(self) -> Path:
        return self.directory / SKILL_FILE

    def describe(self) -> dict:
        return {"name": self.name, "description": self.description, "file": str(self.file), "sha256": self.sha256}


def parse_skill(directory: str | Path) -> Skill:
    directory = Path(directory)
    path = directory / SKILL_FILE
    if not path.is_file():
        raise SkillError(f"no {SKILL_FILE} in {directory}")
    text = path.read_text(encoding="utf-8")
    match = re.match(r"^---\s*\n(.*?)\n---\s*(?:\n|$)", text, re.DOTALL)
    if not match:
        raise SkillError(f"{path} does not start with YAML frontmatter")
    try:
        meta = yaml.safe_load(match.group(1)) or {}
    except yaml.YAMLError as exc:
        raise SkillError(f"{path} has invalid frontmatter: {exc}") from exc
    name, description = meta.get("name"), meta.get("description")
    if not isinstance(name, str) or not _NAME.match(name) or len(name) > 64:
        raise SkillError(f"{path}: invalid skill name {name!r}")
    if not isinstance(description, str) or not description.strip() or len(description) > 1024:
        raise SkillError(f"{path}: description missing or longer than 1024 characters")
    if name != directory.name:
        raise SkillError(f"{path}: skill name {name!r} differs from directory name {directory.name!r}")
    return Skill(name, " ".join(description.split()), directory, sha256_file(path))


def discover(source_dir: str | Path) -> dict[str, Skill]:
    """All valid skills below ``source_dir`` keyed by name."""
    source_dir = Path(source_dir)
    skills: dict[str, Skill] = {}
    if not source_dir.is_dir():
        return skills
    for child in sorted(source_dir.iterdir()):
        if (child / SKILL_FILE).is_file():
            skill = parse_skill(child)
            skills[skill.name] = skill
    return skills


def normalise_audience(value: str | None) -> str:
    """Map the ``audience`` field of a benchmark record to ``expert`` or ``patient``."""
    text = (value or "").strip().lower()
    if any(token in text for token in ("patient", "lay", "laie", "public")):
        return "patient"
    if any(token in text for token in ("expert", "physician", "clinician", "doctor", "professional", "arzt",
                                       "ärzt", "aerzt", "fach", "cardiolog", "kardiolog", "hcp")):
        return "expert"
    raise SkillError(f"audience {value!r} is neither an expert nor a patient audience")


def expected_skill(audience: str) -> str:
    return AUDIENCE_SKILL[audience]


def select_for_mode(mode: str, available: dict[str, Skill]) -> list[Skill]:
    """Skills to stage for a run.

    ``off``   no skill is present in the workspace
    ``auto``  both audience skills are present; the agent chooses
    ``<name>`` exactly this skill is present (forced condition)
    """
    if mode == "off":
        return []
    if mode == "auto":
        missing = [n for n in AUDIENCE_SKILL.values() if n not in available]
        if missing:
            raise SkillError(f"skills mode 'auto' needs {missing}, found only {sorted(available)}")
        return [available[n] for n in sorted(AUDIENCE_SKILL.values())]
    if mode in available:
        return [available[mode]]
    raise SkillError(f"unknown skills mode or skill: {mode!r} (available: {sorted(available)})")


def stage(skills: list[Skill], workspace: str | Path) -> list[Skill]:
    """Copy skills unchanged into the workspace and return the staged copies."""
    staged = []
    for skill in skills:
        target = Path(workspace) / WORKSPACE_SKILL_DIR / skill.name
        shutil.copytree(skill.directory, target, symlinks=False)
        copy = parse_skill(target)
        if copy.sha256 != skill.sha256:
            raise SkillError(f"staged copy of {skill.name} differs from its source")
        staged.append(copy)
    return staged


def catalogue_xml(skills: list[Skill]) -> str:
    """Skill catalogue in the layout recommended by the Agent Skills specification."""
    if not skills:
        return ""
    lines = [
        "The following skills provide specialized instructions for specific tasks.",
        "When a task matches a skill's description, read the skill file at its location "
        "and follow the instructions it contains before you continue.",
        "",
        "<available_skills>",
    ]
    for skill in skills:
        lines += ["  <skill>", f"    <name>{skill.name}</name>",
                  f"    <description>{skill.description}</description>",
                  f"    <location>{skill.file}</location>", "  </skill>"]
    lines.append("</available_skills>")
    return "\n".join(lines)


# -- measured skill access (inotify) ----------------------------------------
_IN_ACCESS = 0x00000001
_IN_OPEN = 0x00000020
_IN_NONBLOCK = 0o4000
_IN_CLOEXEC = 0o2000000
_EVENT = struct.Struct("iIII")


class SkillAccessWatcher:
    """Observes read access to staged skill files.

    ``drain()`` returns the files accessed since the previous call. The tool
    service calls it immediately before and after each sandboxed command, so an
    access is attributed to the command during which it happened.
    """

    def __init__(self, skills: list[Skill]):
        self._fd = -1
        self._watch: dict[int, tuple[Skill, Path]] = {}
        self.available = False
        if not skills:
            return
        libc_name = ctypes.util.find_library("c")
        if not libc_name:
            return
        libc = ctypes.CDLL(libc_name, use_errno=True)
        fd = libc.inotify_init1(_IN_NONBLOCK | _IN_CLOEXEC)
        if fd < 0:
            return
        self._fd = fd
        for skill in skills:
            for path in sorted(p for p in skill.directory.rglob("*") if p.is_file()):
                wd = libc.inotify_add_watch(fd, os.fsencode(str(path)), _IN_ACCESS | _IN_OPEN)
                if wd >= 0:
                    self._watch[wd] = (skill, path)
        self.available = bool(self._watch)

    def drain(self) -> list[tuple[Skill, Path]]:
        if self._fd < 0:
            return []
        seen: dict[Path, Skill] = {}
        while True:
            try:
                data = os.read(self._fd, 65536)
            except BlockingIOError:
                break
            except OSError:
                break
            if not data:
                break
            offset = 0
            while offset + _EVENT.size <= len(data):
                wd, _mask, _cookie, length = _EVENT.unpack_from(data, offset)
                offset += _EVENT.size + length
                if wd in self._watch:
                    skill, path = self._watch[wd]
                    seen.setdefault(path, skill)
        return [(skill, path) for path, skill in seen.items()]

    def close(self) -> None:
        if self._fd >= 0:
            os.close(self._fd)
            self._fd = -1
