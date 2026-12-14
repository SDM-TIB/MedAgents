"""Guard rails. A hard guard always stops the build, a soft guard only outside draft mode."""

from __future__ import annotations

from dataclasses import dataclass, field


class GuardError(ValueError):
    """A result is incomplete, altered or would be misleading in the paper."""

    def __init__(self, code: str, message: str):
        super().__init__(f"[{code}] {message}")
        self.code = code


@dataclass
class Guards:
    """Collect every relaxed guard so a draft table can name what it is missing."""

    draft: bool = False
    relaxed: list[dict] = field(default_factory=list)

    def hard(self, ok, code: str, message: str) -> None:
        if not ok:
            raise GuardError(code, message)

    def soft(self, ok, code: str, message: str) -> None:
        if ok:
            return
        if not self.draft:
            raise GuardError(code, message + " (use --draft only for a watermarked working copy)")
        self.relaxed.append({"code": code, "message": message})
