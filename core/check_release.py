"""Check the tracked release against record inventories and image permissions."""

import csv
import hashlib
import re
import subprocess
from pathlib import Path


def main():
    # Read working files only when their content matches the index.
    subprocess.run(["git", "diff", "--quiet"], check=True)
    names = subprocess.check_output(["git", "ls-files", "-z"]).decode()
    files = {Path(name) for name in names.split("\0") if name}
    approved = {}
    for path in files:
        if path.match("records/INDEX.tsv") or path == Path("docs/OA-rights.tsv"):
            with path.open(encoding="utf-8") as stream:
                for row in csv.DictReader(stream, delimiter="\t"):
                    if "kept_in" in row:
                        if row["kept_in"] != "git":
                            continue
                        target = path.parent / row["file"]
                    else:
                        target = Path(row["path"])
                    approved[target] = row["sha256"]

    brink = Path("02_benchmark_construction/question_set/stage1_sources/source1_brink")
    approved[brink / "upstream/amie3.5.1.jar"] = "b56292aca715de1cfd1c359e6d29930bede08326b1732bdead923d9aee59e1d4"
    approved[Path("demo/audit/abstract.png")] = approved[Path("01_corpus_construction/s5_corpus_structure/example/abstract.png")]
    for folder in ("02_benchmark_construction/complexity_judging", "03_retrieval/test_evaluation"):
        for line in (Path(folder) / "SHA256SUMS").read_text().splitlines():
            digest, name = line.split("  ", 1)
            if ".." not in Path(name).parts and not Path(name).is_absolute():
                approved[Path(folder) / name] = digest
    for path, digest in approved.items():
        if path not in files or hashlib.sha256(path.read_bytes()).hexdigest() != digest:
            raise SystemExit(f"Missing or modified release file: {path}")

    credentials = re.compile(rb"\bas-[A-Za-z0-9]{22,}\b|AIza[\w-]{35}|sk-(?:or-|proj-)?[\w-]{28,}|gh[pousr]_\w{20,}|AKIA[A-Z0-9]{16}|-{5}BEGIN [A-Z ]*PRIVATE KEY")
    table = "val_cleaned_final_with_complexity.tsv"
    if (brink / "data" / table).read_bytes() != (brink / "upstream/data/AgentKG/modal_output/question" / table).read_bytes():
        raise SystemExit("BRINK study input differs from the archived table")
    # Verify the original AMIE binary without executing it or decoding it as text.
    for path in files:
        if (path.is_symlink() or path.parts[0] in {"data", "build", "runs"}
                or path.name.startswith(".env") or path.suffix.lower() in {".pdf", ".webp"}):
            raise SystemExit(f"Restricted path: {path}")
        if "records" in path.parts and path.name not in {"INDEX.tsv", ".gitignore"} and path not in approved:
            raise SystemExit(f"Unlisted record: {path}")
        content = path.read_bytes()
        if path in approved and (path.suffix in {".png", ".gz", ".xlsx", ".npy", ".npz"} or path == brink / "upstream/amie3.5.1.jar"):
            continue
        content.decode("utf-8-sig")
        # The graph entity "HCM_Risk-Kids_score" contains a token-like substring.
        if path.is_relative_to(brink / "upstream/data"):
            content = content.replace(
                b"HCM_Risk-Kids_score__" b"zeppenfeld-2022-esc-guidelines-va-and-scd_n0063", b" "
            )
        if credentials.search(content):
            raise SystemExit(f"Possible credential in {path}")
    print(f"Checked {len(files)} tracked files.")


if __name__ == "__main__":
    main()
