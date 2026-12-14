"""Assemble a deterministic, self-contained corpus software archive from an explicit file list."""

from __future__ import annotations

import argparse
import hashlib
import json
import os
import re
import tempfile
import zipfile
from pathlib import Path

from corpus.pipeline import sources
from infra.record import ROOT
from infra.release_guard import directory_files, inspect, regular_file

NAME = "CardioCite-Corpus"
PIPELINE = "corpus/pipeline/"
# These digests bind the scientific interface to the inputs recorded during collection.
# A change to this list is a new methods version, never an automatic lock refresh.
PINS = {
    "figure_ocr.py": "c59d26f0b53038d43c922b1d75e3d887c5f5dfa0a15acd2a20ecd7bbe60b2af3",
    "figure_ocr.txt": "d78d6d37549356cdc142bd91465f0610e3fd8c5d4cd3d0e428d7301a80fdaec7",
    "merge.txt": "d97ce7771e3b02d7c5fc93294386b0d75c57def526cac17970d82342d399a4a9",
    "schema-example.txt": "ccc569d5da61bd056211ce9e7bb087942c675f4706ebcc19be863d0c683d81c4",
    "caption.txt": "13c668dc081ca226ec3b464503f288c5e58626bc237b293b85c118bb598aaf85",
    "captions.py": "fb843f2f6c1b236e8d57bdb1130a67907ab1913a515fdb21903a117715ed6de9",
    "gpu_ocr.py": "bf9761e5d56b234eb3f586344943fc61cd12f33b9e1b5336bf0c3dac9a678134",
    "models.json": "d6a77daebbc28863d45b5828addba5f208db043e615c8f09b2f1fa53b5a7aa4b",
    "blocks.py": "0be4d32babff9c51f808a59fee61c4d0f3fe1859ec074c0f4ede8f2b66b8d455",
    "otsl.py": "ce0c50f9aaabdd4b9364a1b38c85a91e2cfb36fd426c8ec5b4e159e4319afe89",
    "layout.py": "9d3c7ff7b361e740791e5b0b6cafe4e4bbce2db9e9160bb166d0ed220018aa03",
}
MODULES = (
    *PINS,
    "figure_index.py",
    "inputs.py",
    "ocr_local.py",
    "requirements-gpu.txt",
    "client.py",
    "merge.py",
    "portable.py",
    "portable_utils.py",
)
FILES = {
    **{PIPELINE + f: PIPELINE + f for f in MODULES},
    "LICENSE": "LICENSE",
    "LICENSE-DATA": "docs/corpus-data-notice.txt",
    "README.md": "docs/portable.md",
    "figure-index.md": "docs/figure-index.md",
    "tests/test_figure_index.py": "tests/test_figure_index.py",
    "requirements.txt": PIPELINE + "requirements-portable.txt",
    "corpus/schema.sql": "corpus/schema.sql",
    "tests/test_portable.py": "tests/test_portable.py",
    "tests/test_portable_inputs.py": "tests/test_portable_inputs.py",
}
# Only the stable JSON hash function is needed from the internal research utilities.
# Keep the signed layout module in the checkout unchanged and lift that function alone.
SERIALIZER = b"""import hashlib
import json


def digest(x):
    return hashlib.sha256(
        json.dumps(x, ensure_ascii=False, sort_keys=True, separators=(",", ":")).encode()
    ).hexdigest()
"""
EXCLUDED = re.compile(
    rb"(?i)\b(?:codex|terra|claudeAgent|antigravity|local CLI|OPENROUTER_API_KEY)\b|"
    rb"(?:from|import)\s+(?:infra|agent|corpus\.native|corpus\.compare)(?:\b|\.)"
)


def sha(data):
    return hashlib.sha256(data).hexdigest()


def code(name, raw):
    if name.startswith(PIPELINE):
        module = name[len(PIPELINE) :]
        if module in PINS and sha(raw) != PINS[module]:
            raise ValueError(f"Recorded method differs from {module}")
    if name == PIPELINE + "captions.py":
        # Preserve the frozen study file locally. Only the transport note in its
        # module docstring is specific to the collection environment.
        raw = raw.replace(b" via an authenticated local CLI.", b".")
    if name == PIPELINE + "layout.py":
        pattern = b"from infra.vision import digest\n"
        if raw.count(pattern) != 1:
            raise ValueError("Unexpected layout dependency")
        raw = raw.replace(pattern, SERIALIZER)
    if EXCLUDED.search(raw):
        raise ValueError(f"Private transport or study dependency in {name}")
    return raw


def contents():
    files = {dest: code(dest, regular_file(ROOT, source)) for dest, source in FILES.items()}
    files["manifest.sha256"] = "".join(
        f"{sha(raw)}  {name}\n" for name, raw in sorted(files.items())
    ).encode()
    return files


def write_tree(root, files):
    root.mkdir(exist_ok=False)
    for name, data in sorted(files.items()):
        file = root / name
        file.parent.mkdir(parents=True, exist_ok=True)
        with file.open("xb") as out:
            out.write(data)


def archive(root, filename, files):
    with zipfile.ZipFile(filename, "x", compression=zipfile.ZIP_STORED) as target:
        for name, data in sorted(files.items()):
            if regular_file(root, name) != data:
                raise ValueError(f"Source changed while packing {name}")
            info = zipfile.ZipInfo(NAME + "/" + name, (1980, 1, 1, 0, 0, 0))
            info.create_system = 3
            info.external_attr = 0o100644 << 16
            target.writestr(info, data)
    with zipfile.ZipFile(filename) as z:
        if z.testzip() or z.namelist() != [NAME + "/" + name for name in sorted(files)]:
            raise ValueError("Archive index check failed")
        if any(z.read(NAME + "/" + name) != raw for name, raw in files.items()):
            raise ValueError("Unexpected archived content")


def build(dest):
    if dest.exists() or dest.is_symlink():
        raise FileExistsError("Use a new output directory")
    protected = {row.sha for row in sources.registry().values() if row.size}
    files = contents()
    dest.parent.mkdir(parents=True, exist_ok=True)
    with tempfile.TemporaryDirectory(dir=dest.parent) as tmp:
        stage = Path(tmp) / "artifact"
        stage.mkdir()
        root = stage / NAME
        write_tree(root, files)
        result = inspect(root, directory_files(root), "corpus", protected)
        if result["pending"] or result["blocked"]:
            raise ValueError(json.dumps(result, sort_keys=True))
        output = stage / (NAME + ".zip")
        archive(root, output, files)
        record = {
            "archive_sha256": sha(output.read_bytes()),
            "files": len(files),
            "manifest_sha256": sha(files["manifest.sha256"]),
            "checks": result,
        }
        (stage / "checks.json").write_text(json.dumps(record, indent=2, sort_keys=True) + "\n")
        (stage / "archive.sha256").write_text(record["archive_sha256"] + "  " + output.name + "\n")
        stage.rename(dest)
    return record


def main():
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument(
        "--out", type=Path, help="Fresh directory. Default is a content-addressed path under build/release."
    )
    args = parser.parse_args()
    dest = args.out or ROOT / "build/release" / ("corpus-" + sha(contents()["manifest.sha256"])[:16])
    print("Release directory", dest)
    if not args.out and dest.exists():
        # A previous build can be reused only when every byte still agrees.
        with tempfile.TemporaryDirectory(dir=dest.parent) as tmp:
            check = Path(tmp) / "check"
            record = build(check)
            if set(directory_files(check)) != set(directory_files(dest)) or any(
                regular_file(check, name) != regular_file(dest, name) for name, _ in directory_files(check)
            ):
                raise ValueError("Existing output was modified. Select a fresh location with --out")
    else:
        record = build(dest)
    print(json.dumps(record, sort_keys=True))


if __name__ == "__main__":
    os.umask(0o077)
    main()
