"""S5 · Step 3 of 3 · Install the sealed edition as the active corpus database.

Input:  build/astra-native-v1/publication-v1.1 (step 2)
Output: build/corpus/corpus.sqlite (read-only); the previous database is kept under
        build/corpus/editions/<sha256>.sqlite; build/astra-native-v1/installed.json
Run:    python -m step1.s5_corpus_structure.step3_activate

Search (step 2) and the question set (S6) read build/corpus/corpus.sqlite. Nothing is
overwritten silently: the prior file is archived by its digest before the swap, and the
swap is checked byte for byte.
"""

from __future__ import annotations

import os
import shutil
import tempfile
from pathlib import Path

from core.record import ROOT, run, sha, write
from step1.s4_vlm_merge.prepare_packets import AREA
from step1.s5_corpus_structure.lib.records import BACKUP, CATALOG, DB, check, load, manifest, provenance
from step1.s5_corpus_structure.step2_add_figure_text import EDITION, FINAL


def main():
    os.umask(0o077)
    archive = FINAL.resolve(strict=True)
    pub = load(provenance(archive, manifest(archive), "publication.json"))
    new = provenance(archive, manifest(archive), "corpus.sqlite")
    check(sha(new) == pub["database_sha256"] and pub["edition"] == EDITION, "publication")
    check(not (AREA / "installed.json").exists() and sha(DB) != sha(new), "already active")
    with run("astra-activate", [Path(__file__), archive / "manifest.json", new, DB], {"edition": EDITION}) as folder:
        old_sha = sha(DB)
        old = CATALOG / "editions" / (old_sha + ".sqlite")
        old.parent.mkdir(exist_ok=True)
        if not old.exists():
            os.link(DB, old)
        check(sha(old) == old_sha, "previous edition archived")
        if not BACKUP.exists():
            check(sha(DB) == pub["catalog_sha256"], "catalog")
            os.link(DB, BACKUP)
        with tempfile.TemporaryDirectory(dir=CATALOG) as tmp:
            candidate = Path(tmp) / "candidate.sqlite"
            shutil.copyfile(new, candidate)
            candidate.chmod(0o400)
            check(sha(candidate) == pub["database_sha256"] and sha(DB) == old_sha, "candidate integrity")
            record = {
                "prior": str(old.relative_to(ROOT)),
                "prior_sha256": old_sha,
                "active": str(DB.relative_to(ROOT)),
                "active_sha256": sha(candidate),
                "publication_run": archive.name,
                "activation_run": folder.name,
            }
            write(folder / "activation.json", record)
            os.replace(candidate, DB)
            check(sha(DB) == pub["database_sha256"] and sha(old) == old_sha, "activation integrity")
    write(AREA / "installed.json", record)


if __name__ == "__main__":
    main()
