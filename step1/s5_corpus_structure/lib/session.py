"""S5 · One model turn with receipts, and the pins that bind captions and figure transcription to the study.

Every turn stores its request (model, effort, prompt, prompt digest, image digests) and its response,
so the publication steps can replay a figure without calling the model.
"""

from __future__ import annotations

import hashlib
import time

from core.llm import ChatClient, TransportError
from core.record import ROOT, now, sha, write
from step1.s5_corpus_structure.lib.records import check


def submit(client: ChatClient, folder, turn, prompt, images):
    """Send the full prompt with all images; store request and response in the figure's receipt folder."""
    write(
        folder / f"turn-{turn}-request.json",
        {
            "model": client.model,
            "effort": client.effort,
            "prompt": prompt,
            "prompt_sha256": hashlib.sha256(prompt.encode()).hexdigest(),
            "images": [sha(p) for p in images],
        },
    )
    start, stamp = time.monotonic(), now()
    try:
        answer, usage = client.send(prompt, images)
    except TransportError as exc:
        write(folder / f"turn-{turn}-error.json", {"start": stamp, "seconds": time.monotonic() - start, "error": str(exc)})
        raise
    write(
        folder / f"turn-{turn}-response.json",
        {"start": stamp, "seconds": time.monotonic() - start, "text": answer, "usage": usage},
    )
    return answer


def pinned(pin, study_name, local):
    """The local prompt must have the digest that the study protocol lock records under its study path."""
    listed = dict(reversed(line.split(maxsplit=1)) for line in pin.read_text().splitlines())
    check(sha(local) == listed[study_name], "prompt differs from the study protocol: " + str(local.relative_to(ROOT)))


def compatible(meta, model, effort, pin, rows, inventory):
    """A batch counts only if it finished, used this model and effort, this protocol and this inventory."""
    check(
        not meta["abort"]
        and meta["models"]["id"] == model
        and meta["models"]["effort"] == effort
        and meta["parameters"]["protocol"] == sha(pin)
        and inventory == rows,
        "batch integrity or changed model",
    )
