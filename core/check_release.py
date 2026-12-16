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

    for path, digest in approved.items():
        if path not in files or hashlib.sha256(path.read_bytes()).hexdigest() != digest:
            raise SystemExit(f"Missing or modified release file: {path}")

    credentials = re.compile(rb"sk-(?:or-|proj-)?[\w-]{28,}|gh[pousr]_\w{20,}|AKIA[A-Z0-9]{16}|-{5}BEGIN [A-Z ]*PRIVATE KEY")
    for path in files:
        if (path.is_symlink() or path.parts[0] in {"data", "build", "runs"}
                or path.name.startswith(".env") or path.suffix.lower() in {".pdf", ".webp"}):
            raise SystemExit(f"Restricted path: {path}")
        if "records" in path.parts and path.name not in {"INDEX.tsv", ".gitignore"} and path not in approved:
            raise SystemExit(f"Unlisted record: {path}")
        content = path.read_bytes()
        if path.suffix == ".png" and path in approved:
            continue
        content.decode("utf-8-sig")
        if credentials.search(content):
            raise SystemExit(f"Possible credential in {path}")
    print(f"Checked {len(files)} tracked files.")


if __name__ == "__main__":
    main()
