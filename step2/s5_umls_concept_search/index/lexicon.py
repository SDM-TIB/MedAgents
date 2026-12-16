"""S2 · Slides 16–19 · UMLS index · One private row per lowercase DE/EN label; expand all tied CUIs on lookup."""

import itertools
import sqlite3
import subprocess

from step2.s5_umls_concept_search.index.common import EDITION, MR, TMP, A, I, digest, require, save, stage


def pairs(raw, dest):
    """Write label, CUI and activity for every ENG or GER atom. Returns the atom count."""
    n = 0
    with dest.open("xb") as w, raw.open("rb") as inp:
        for s in inp:
            cols = s.split(b"|")
            if cols[1] not in {b"GER", b"ENG"}:
                continue
            label = cols[14].decode().lower().encode()
            require(label and b"\t" not in label and b"\r" not in label, "Unexpected UMLS entry")
            w.write(label + b"\t" + cols[0] + b"\t" + (b"1" if cols[16] == b"N" else b"0") + b"\n")
            n += 1
    return n


def order(source, dest, tmp):
    subprocess.run(
        ["sort", "-u", "--parallel=3", "-S", "640M", "-T", str(tmp), "-o", str(dest), str(source)],
        env={"LC_ALL": "C", "PATH": "/usr/bin:/bin"},
        check=True,
    )


def table(ordered, working):
    """One row per name in byte order. The row id is the vector row of the later matrix."""
    db = sqlite3.connect(working)
    db.executescript("""pragma journal_mode=off; pragma synchronous=off; pragma temp_store=file;
         pragma cache_size=-192000; pragma page_size=8192;
         CREATE TABLE alias(id integer primary key, name text not null, cuis text not null, active text not null);""")
    names = pairs = multi = 0
    with ordered.open() as f:
        buf = []
        for name, group in itertools.groupby(
            (line.rstrip("\n").split("\t") for line in f), key=lambda x: x[0]
        ):
            entries = list(group)
            codes = sorted({x[1] for x in entries})
            active = sorted({x[1] for x in entries if x[2] == "1"})
            buf.append((names, name, ",".join(codes), ",".join(active)))
            names += 1
            pairs += len(codes)
            multi += len(codes) > 1
            if len(buf) >= 25000:
                db.executemany("insert into alias values(?,?,?,?)", buf)
                buf = []
        db.executemany("insert into alias values(?,?,?,?)", buf)
    db.commit()
    return db, names, pairs, multi


def seal(db):
    db.execute("create unique index alias_name on alias(name)")
    db.commit()
    require(db.execute("pragma quick_check").fetchone() == ("ok",), "Failed SQLite check")
    db.close()


def main():
    raw = I / "MRCONSO.RRF"
    out = A / "aliases.sqlite"
    tmp = TMP / "de_en.sorted"
    with stage(
        "terminology",
        {
            "release": "2026AA",
            "LAT": ["ENG", "GER"],
            "key": "CUI, STR.lower()",
            "include_suppressed": True,
        },
    ) as log:
        log["inputs"]["MRCONSO.RRF"] = digest(raw)
        require(log["inputs"]["MRCONSO.RRF"] == MR, "UMLS release mismatch")
        if not tmp.exists():
            n = pairs(raw, TMP / "pairs.unsorted")
            require(n == EDITION["atoms"], "Unexpected ENG/GER atom count")
            print("Sorting", n, flush=True)
            order(TMP / "pairs.unsorted", TMP / "sorting", TMP)
            (TMP / "sorting").rename(tmp)
        require(not out.exists(), "Refuse to replace an index")
        db, names, count, multi = table(tmp, TMP / "aliases.working")
        require(count == EDITION["pairs"], "Deduplication changed")
        print("Index", names, count, multi, flush=True)
        seal(db)
        (TMP / "aliases.working").rename(out)
        out.chmod(0o400)
        log["outputs"][out.name] = digest(out)
        stats = {
            "rows": names,
            "pairs": count,
            "ambiguous": multi,
            "sha256": log["outputs"][out.name],
            "mrconso": MR,
        }
        save(A / "aliases.json", stats)
        print(stats)


if __name__ == "__main__":
    main()
