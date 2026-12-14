"""Place English method notes beside the code without editing locked files.

The Markdown guide is authoritative. A note names a top-level symbol, so
renaming a function breaks this check instead of moving a comment silently.
No document data or model libraries are required.
"""

from __future__ import annotations

import argparse
import ast
import hashlib
import io
import re
import tempfile
import textwrap
import tokenize
from pathlib import Path

ROOT = Path(__file__).resolve().parents[1]
GUIDE = ROOT / "docs/step1-code.md"
DEFAULT = ROOT / "build/step1/annotated"


def notes(markdown):
    """Use only the linked source sections. Reject duplicate or malformed notes."""
    mapping = {}
    current = None
    for line in markdown.splitlines():
        if line.startswith("## "):
            current = None
        if line.startswith("### "):
            match = re.fullmatch(r"### \[([a-z0-9_/]+\.py)\]\(\.\./\1\)", line)
            if not match or match[1] in mapping:
                raise ValueError(f"Unknown or repeated Python link: {line}")
            path = Path(match[1])
            if path.parts[0] not in {"corpus", "benchmark", "infra"}:
                raise ValueError(f"Unexpected source location: {path}")
            current = mapping[match[1]] = {}
        elif line.startswith("- "):
            item = re.fullmatch(r"- `([A-Za-z_]\w*)` (.+)", line)
            if current is None or not item or item[1] in current:
                raise ValueError(f"Unbound or duplicate method note: {line}")
            current[item[1]] = item[2]
    if not mapping or not all(mapping.values()):
        raise ValueError("Incomplete source guide")
    return mapping


def program(text):
    """Compare every non-comment token, including exact prompt string literals."""
    ignored = {tokenize.COMMENT, tokenize.NL}
    stream = tokenize.generate_tokens(io.StringIO(text).readline)
    return [(t.type, t.string) for t in stream if t.type not in ignored]


def annotate(source, entries):
    tree = ast.parse(source)
    offsets = {}
    for node in tree.body:
        if isinstance(node, (ast.ClassDef, ast.FunctionDef, ast.AsyncFunctionDef)):
            # An explanation should precede the decorator and its function.
            offsets[node.name] = min([node.lineno] + [x.lineno for x in node.decorator_list])
        elif isinstance(node, (ast.Assign, ast.AnnAssign)):
            targets = node.targets if isinstance(node, ast.Assign) else [node.target]
            for t in targets:
                if isinstance(t, ast.Name):
                    offsets[t.id] = node.lineno
    lines = source.splitlines(keepends=True)
    for symbol, comment in entries.items():
        if symbol not in offsets:
            raise ValueError(f"Missing symbol: {symbol}")
        pos = offsets[symbol] - 1
        wrapped = textwrap.wrap(comment, 90, break_long_words=False, break_on_hyphens=False)
        lines[pos] = "".join(f"# {s}\n" for s in wrapped) + lines[pos]
    output = "".join(lines)
    if program(source) != program(output) or ast.dump(tree) != ast.dump(ast.parse(output)):
        raise ValueError("Annotation changed executable code")
    return output


def prompt_files():
    """Extract the exact fixed instructions without importing provider clients or private examples."""
    sources = {
        "benchmark/construct/verbalize.py": {"SYSTEM": "verbalize"},
        "benchmark/construct/filter_3llm.py": {"CB_SYSTEM": "closed-book", "JUDGE_SYSTEM": "grade"},
        "benchmark/verification/read.py": {"LOCATOR": "locate", "READER": "review"},
        "benchmark/verification/gaps.py": {"ALIASES": "aliases", "AUDIT": "gap-audit"},
    }
    output = {}
    for path, names in sources.items():
        tree = ast.parse((ROOT / path).read_text(encoding="utf-8"))
        for node in tree.body:
            if isinstance(node, ast.Assign) and isinstance(node.targets[0], ast.Name):
                name = node.targets[0].id
                if name in names:
                    output[f"prompts/{names[name]}.txt"] = ast.literal_eval(node.value).encode()
    if len(output) != sum(map(len, sources.values())):
        raise ValueError("Missing or repeated question prompt")
    for name in ("merge.txt", "schema-example.txt", "caption.txt", "figure_ocr.txt"):
        output[f"prompts/{name}"] = (ROOT / "corpus/pipeline" / name).read_bytes()
    return output


def render():
    """Only materialize code named in the guide. Never copy a working tree."""
    mapping = notes(GUIDE.read_text(encoding="utf-8"))
    files = {}
    for name, descriptions in mapping.items():
        path = ROOT / name
        if path.resolve() != path:
            raise ValueError(f"Unexpected source symlink: {path}")
        files[name] = annotate(path.read_text(encoding="utf-8"), descriptions).encode()
    return files, sum(map(len, mapping.values()))


def publish(files, target):
    """Build a clearly separate reading copy. Refuse to overwrite local edits."""
    manifest = "".join(f"{hashlib.sha256(data).hexdigest()}  {p}\n" for p, data in sorted(files.items()))
    assets = {**files, "manifest.sha256": manifest.encode()}
    if target.is_symlink():
        raise ValueError("Choose a directory, not a symlink")
    if target.exists():
        for name, data in assets.items():
            if (target / name).read_bytes() != data:
                raise ValueError(f"Different reading copy at {target}. Choose a fresh --out.")
        return
    target.parent.mkdir(parents=True, exist_ok=True)
    with tempfile.TemporaryDirectory(dir=target.parent) as temp:
        stage = Path(temp) / "notes"
        for name, data in assets.items():
            path = stage / name
            path.parent.mkdir(parents=True, exist_ok=True)
            with path.open("xb") as f:
                f.write(data)
        stage.rename(target)


def main():
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--out", type=Path, default=DEFAULT)
    parser.add_argument("--check", action="store_true", help="Validate without writing a reading copy")
    args = parser.parse_args()
    files, count = render()
    prompts = prompt_files()
    if not args.check:
        publish({**files, **prompts}, args.out)
        print(args.out)
    print(f"{len(prompts)} prompt and schema files.")
    print(f"{count} code notes in {len(files)} modules. Python syntax trees and program tokens match.")


if __name__ == "__main__":
    main()
