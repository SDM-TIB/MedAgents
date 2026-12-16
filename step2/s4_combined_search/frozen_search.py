"""S2 · Slide 20 → Step 3 · One persistent search object for identical retrieval across all answer stages."""

import re
import threading
from pathlib import Path

from step2.s2_text_search.contextual_prefix import Job, enrich
from step2.s4_combined_search.fusion import rrf
from step2.s4_combined_search.metrics import SINGLES
from step2.s4_combined_search.search_jobs import LiveGPU, lexical_files, lexical_indices, lexical_rankings
from step2.shared.records import DB, ROOT, checked_dir, code_hashes, read, require, run, stamp, verify
from step2.shared.study_map import study_code

_GERMAN = re.compile(
    r"[äöüß]|\b(welche[rmns]?|warum|wann|wie|bei|sind|ist|werden|und|oder|"
    r"mit|soll(?:te)?n?|empfohlen|einer?|dem|den|der|das|nicht|herzinsuffizienz)\b",
    re.IGNORECASE,
)


def query_language(query: str, language: str | None) -> str:
    if language is not None:
        require(language in ("en", "de"), "Unsupported search language")
        return language
    return "de" if _GERMAN.search(query) else "en"


def _configuration(root: Path, worker: bool):
    frozen = read(root / "step2/s4_combined_search/FROZEN.yaml")
    expected = frozen.pop("integrity_sha256")
    require(expected == stamp(frozen), "Frozen configuration digest mismatch")
    require(frozen["schema"] == "cardiocite-p2-freeze-v1" and frozen["phase"] == "dev", "Invalid freeze")
    code = frozen["inputs_sha256"]["code"]
    require(code == code_hashes() or code == study_code(root), "Search code changed after freeze")
    if not worker:
        verify(root / DB, frozen["inputs_sha256"]["files"][DB])
    index = checked_dir(root, Path(frozen["index"]), "build")
    verify(index / "index.json", frozen["index_sha256"])
    channels = frozen["channels"]
    require(
        channels and len(channels) == len(set(channels)) and set(channels) <= set(SINGLES),
        "Invalid channel selection",
    )
    require(
        frozen["selected"] == (channels[0] if len(channels) == 1 else "rrf+" + "+".join(channels)),
        "Inconsistent search selection",
    )
    return index, read(index / "index.json"), frozen


def _translate(root, index_meta, query, local_port):
    local = index_meta["parameters"]["local_port"] is not None
    if local:
        require(local_port is not None, "A local translator port is required by this configuration")
    else:
        require(local_port is None, "The frozen translation provider cannot change")
    job = Job(
        "translation",
        "live",
        1,
        {"question": query},
        local_port,
        index_meta["parameters"]["local_revision"],
    )
    hashes = {"request": job.request_id(), "index": stamp(index_meta)}
    with run(root, "translate", {"provider": job.provider}, hashes) as folder:
        _, translations, _, _ = enrich(root, folder, [job], 1, 1, index_meta["versions"])
    return translations["live"]


def translation_for(query, language=None, *, root=ROOT, local_port=None):
    """Host-side helper for an optional translation field in a private worker request."""
    _, meta, frozen = _configuration(root, worker=False)
    if (
        any(c.startswith("bm25_en_") for c in frozen["channels"])
        and query_language(query, language) == "de"
    ):
        return _translate(root, meta, query.strip(), local_port)
    return None


class FrozenSearch:
    """Load once, query repeatedly, then close. The worker never requests credentials."""

    def __init__(self, *, root=ROOT, worker=False, local_port=None):
        self.root, self.worker, self.local_port = root, worker, local_port
        self.lock = threading.Lock()
        self.closed = False
        index, self.meta, frozen = _configuration(root, worker)
        self.channels = tuple(frozen["channels"])
        verify(index / "items.json", self.meta["files"]["items.json"])
        self.items = read(index / "items.json")
        for path in lexical_files(self.channels):
            verify(index / path, self.meta["files"][path])
        self.lexical = lexical_indices(index, self.items, self.channels)
        self.gpu = LiveGPU(index, frozen["gpu"], self.channels, self.items)

    def __call__(self, query: str, k: int = 10, *, language=None, translation=None) -> list[dict]:
        require(isinstance(query, str) and query.strip(), "Expected non-empty search query")
        require(type(k) is int and 1 <= k <= 10, "Search budget is one to ten unique pages")
        query = query.strip()
        with self.lock:
            require(not self.closed, "Closed search object")
            translated = query
            if (
                any(c.startswith("bm25_en_") for c in self.channels)
                and query_language(query, language) == "de"
            ):
                if self.worker:
                    require(
                        isinstance(translation, str) and translation.strip(), "Host translation missing"
                    )
                    translated = translation.strip()
                else:
                    require(translation is None, "Only the private worker accepts external translations")
                    translated = _translate(self.root, self.meta, query, self.local_port)
            results = lexical_rankings(self.lexical, self.items, query, translated, self.channels)
            results.update(self.gpu.rankings(query))
            require(set(results) == set(self.channels), "Missing live channel")
            rankings = [results[name] for name in self.channels]
            hits = rankings[0] if len(rankings) == 1 else rrf(rankings)
            return [
                {"page_id": hit.page_id, "image_sha256": hit.image_sha256, "score": hit.score, "rank": rank}
                for rank, hit in enumerate(hits[:k], 1)
            ]

    search = __call__

    def close(self):
        with self.lock:
            if not self.closed:
                self.gpu.close()
                self.closed = True

    def __enter__(self):
        return self

    def __exit__(self, *_):
        self.close()
