"""Verify the frozen files and compare the offline replay with the release."""

import hashlib
import re
import tempfile
from pathlib import Path
from zipfile import ZipFile

from openpyxl import load_workbook
from judging import ROOT, evaluate, export, inputs, require


def check():
    files = (ROOT / "SHA256SUMS").read_text().splitlines()
    for line in files:
        expected, name = line.split("  ", 1)
        p = ROOT / name
        require(
            not p.is_symlink()
            and hashlib.sha256(p.read_bytes()).hexdigest() == expected,
            name,
        )
        content = p.read_bytes()
        if p.suffix == ".xlsx":
            with ZipFile(p) as z:
                content = b"\n".join(z.read(n) for n in z.namelist())
                require(
                    b'TargetMode="External"' not in content, "External workbook link"
                )
        require(
            not re.search(
                rb"sk-(?:or-|proj-)?[\w-]{28,}|gh[pousr]_\w{20,}|AKIA[A-Z0-9]{16}|/hom[e]/|/User[s]/|BEGIN [A-Z ]*PRIVATE KEY",
                content,
            ),
            name,
        )
    rows, votes = evaluate(inputs(), ROOT / "traces")
    require(
        len(votes) == 150 and sum(r["prediction"] == "Hard" for r in rows) == 41,
        "Wrong selection",
    )
    with tempfile.TemporaryDirectory() as tmp:
        export(rows, votes, Path(tmp))
        for p in (ROOT / "outputs").iterdir():
            if p.suffix != ".xlsx":
                require(p.read_bytes() == (Path(tmp) / p.name).read_bytes(), p.name)
                continue
            a = load_workbook(p)
            b = load_workbook(Path(tmp) / p.name)
            require(a.sheetnames == b.sheetnames, "Sheet mismatch")
            for sheet in a:
                require(list(sheet.values) == list(b[sheet.title].values), sheet.title)
                require(
                    not any(c.data_type == "f" for row in sheet for c in row),
                    "Unexpected formula",
                )
            for name in ["All 112", "Predictions", "Hard"]:
                for row in list(a[name].rows)[1:]:
                    if row[3].value != "Prediction":
                        continue
                    for j, cell in enumerate(row[9:12], 1):
                        pos = int(cell.hyperlink.location.split("!A")[1])
                        require(
                            a["Votes"].cell(pos, 1).value == row[0].value
                            and a["Votes"].cell(pos, 2).value == j,
                            "Invalid vote link",
                        )
    print("Release verified.")


if __name__ == "__main__":
    check()
