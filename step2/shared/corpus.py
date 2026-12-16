"""S2 · Shared · Read-only conversion of the locked P1 corpus and development questions."""

import csv
import json
import re
import sqlite3
from contextlib import closing
from dataclasses import dataclass
from pathlib import Path

from step2.shared.records import CATALOG, DB, DEV, digest, require, rows

TEXT = ("page", "chunk", "context", "caption")
IMAGE = ("image", "crop")
CHUNK_SIZE = 1200
_TABLE = re.compile(r"<(/?)table\b[^>]*>", re.IGNORECASE)
_PARTS = re.compile(r"\n\s*\n|\n(?=#{1,6}\s)")


def _sections(markdown):
    """Retain nested tables as one unit. An unclosed table includes the remainder."""
    depth = start = 0
    for match in _TABLE.finditer(markdown):
        if not match.group(1):
            if depth == 0:
                yield False, markdown[start : match.start()]
                start = match.start()
            depth += 1
        elif depth:
            depth -= 1
            if depth == 0:
                yield True, markdown[start : match.end()]
                start = match.end()
    yield bool(depth), markdown[start:]


def chunks(markdown: str) -> list[str]:
    """Pack paragraphs locally. Keep a complete HTML table even if over budget."""
    result = []
    pending = ""
    for table, section in _sections(markdown):
        if table:
            if pending:
                result.append(pending)
                pending = ""
            result.append(section)
            continue
        for part in _PARTS.split(section):
            part = part.strip()
            if not part:
                continue
            if pending and (len(pending) + len(part) + 2 > CHUNK_SIZE or part.startswith("#")):
                result.append(pending)
                pending = ""
            while len(part) > CHUNK_SIZE:
                cut = max(part.rfind(" ", 0, CHUNK_SIZE), part.rfind("\n", 0, CHUNK_SIZE))
                if cut < 1:
                    cut = CHUNK_SIZE
                result.append(part[:cut])
                part = part[cut:].lstrip()
            pending = (pending + "\n\n" + part).strip()
    if pending:
        result.append(pending)
    return result


def asset(root: Path, name: str) -> tuple[str, str]:
    """Accept only image files in the local corpus trees. Never follow OCR links."""
    path = Path(name)
    require(path.parts and not path.is_absolute() and ".." not in path.parts, "Unsafe image path")
    if path.parts[0] == "images":
        path = Path("data") / path
    if path.parts[0] == "figures":
        path = Path("build") / path
    absolute = (root / path).resolve()
    allowed = ("data/images", "build/figures", "build/corpus")
    require(any(absolute.is_relative_to((root / p).resolve()) for p in allowed), "Image outside corpus")
    require(absolute.suffix.lower() in (".webp", ".png", ".jpg", ".jpeg"), "Unsupported image extension")
    return str(path), digest(absolute)


def valid_box(box, page: dict):
    require(isinstance(box, list) and len(box) == 4 and all(type(x) is int for x in box), "Invalid box")
    x, y, xx, yy = box
    require(0 <= x < xx <= page["width_px"] and 0 <= y < yy <= page["height_px"], "Box outside image")


def _catalog(db, root):
    # Independent order, same keys and same data lineage as the locked TSVs.
    for table, fields in (
        ("families", ("family_id",)),
        ("documents", ("doc_id", "family_id", "lang", "page_count")),
        ("pages", ("page_id", "doc_id", "page_num", "image_sha256")),
    ):
        path = next(name for name in CATALOG if Path(name).stem == table)
        with (root / path).open(encoding="utf-8-sig", newline="") as stream:
            catalog = sorted(
                tuple(row[f] for f in fields) for row in csv.DictReader(stream, delimiter="\t")
            )
        query = f"SELECT {','.join(fields)} FROM {table}"
        database = sorted(tuple(map(str, row)) for row in db.execute(query))
        require(catalog and catalog == database, f"SQLite and locked {table}.tsv disagree")


def validate_page(root, page, family_for_image):
    require(page["lang"] in {"de", "mixed", "en"}, "Unsupported catalog language")
    require(page["content_md"] is not None, "A P1 OCR row is missing")
    for key in ("section_path", "figures", "layout_json"):
        if isinstance(page[key], str):
            page[key] = json.loads(page[key])
        require(isinstance(page[key], list), f"Invalid {key} value")
    require(all(isinstance(part, str) for part in page["section_path"]), "Invalid section path")
    page["image"], sha = asset(root, page["image_relpath"])
    require(sha == page["image_sha256"], "Page image SHA-256 mismatch")
    require(
        family_for_image.setdefault(sha, page["family_id"]) == page["family_id"],
        "An image appears in different families",
    )
    for layout in page["layout_json"]:
        valid_box(layout["box"], page)
    for fig in page["figures"]:
        valid_box(fig["box"], page)
        fig["file"], sha = asset(root, fig["file"])
        require(fig.get("sha256", sha) == sha, "Crop SHA-256 mismatch")
        fig["sha256"] = sha
    page["chunks"] = chunks(page["content_md"])


def pages_from_db(root: Path) -> dict[str, dict]:
    uri = (root / DB).as_uri() + "?mode=ro&immutable=1"
    with closing(sqlite3.connect(uri, uri=True)) as db:
        db.row_factory = sqlite3.Row
        _catalog(db, root)
        require(not db.execute("PRAGMA foreign_key_check").fetchall(), "Broken P1 references")
        source = db.execute("""
            SELECT p.page_id, p.doc_id, p.page_num, p.image_sha256, p.width_px, p.height_px,
                   p.image_relpath, d.family_id, d.lang, d.page_count, o.section_path, o.content_md, o.figures, o.layout_json
              FROM pages p JOIN documents d USING(doc_id) LEFT JOIN page_ocr o USING(page_id)
             ORDER BY p.doc_id, p.page_num
        """)
        pages = {}
        family_for_image = {}
        for record in source:
            page = dict(record)
            validate_page(root, page, family_for_image)
            pages[page["page_id"]] = page
        require(len(pages) == db.execute("SELECT COUNT(*) FROM pages").fetchone()[0], "Page coverage")
        require(
            len({p["doc_id"] for p in pages.values()})
            == db.execute("SELECT COUNT(*) FROM documents").fetchone()[0],
            "Document coverage",
        )
    return pages


def _coverage(box, candidate):
    x, y, xx, yy = box
    a, b, aa, bb = candidate
    return (max(0, min(xx, aa) - max(x, a)) * max(0, min(yy, bb) - max(y, b))) / ((xx - x) * (yy - y))


@dataclass(frozen=True)
class Gold:
    family: str | None
    all: frozenset[str]
    text: frozenset[str]
    figure: frozenset[str]
    multihop: bool | None


def load_dev(root: Path, pages: dict) -> tuple[dict[str, str], dict[str, Gold], dict[str, str]]:
    """Only free question text enters the query export. Gold stays in memory."""
    queries, gold, languages = {}, {}, {}
    families = {p["family_id"] for p in pages.values()}
    for q in rows(root / DEV):
        qid, family = q["question_id"], q["family_id"]
        require(q.get("split", "dev") == "dev", "Non-development question")
        require(
            isinstance(qid, str) and qid.strip() and qid not in queries, "Invalid or duplicated question"
        )
        require(isinstance(q["question"], str) and q["question"].strip(), "Empty question")
        evidence = q["evidence"]
        require(isinstance(evidence, list) and q["answerable"] is bool(evidence), "Inconsistent evidence")
        if evidence:
            require(family in families, "Unknown development family")
        else:
            require(family is None or (isinstance(family, str) and family.strip()), "Invalid gap family")
        text, figure = set(), set()
        for region in evidence:
            page = pages[region["page_id"]]
            sha = region["image_sha256"]
            require(
                page["image_sha256"] == sha and page["family_id"] == family, "Evidence lineage mismatch"
            )
            if "image" in region:
                require(asset(root, region["image"])[1] == sha, "Evidence image path mismatch")
            valid_box(region["box"], page)
            visual = any(_coverage(region["box"], item["box"]) >= 0.5 for item in page["figures"])
            (figure if visual else text).add(sha)
        hops = q.get("evidence_statements_required", q.get("hops", q.get("hops_declared")))
        if isinstance(hops, dict):
            hops = hops.get("declared")
        multi = hops >= 2 if type(hops) is int else None
        language = q.get("question_language", q.get("language", q.get("lang", "en"))).lower()
        require(language in {"en", "de"}, "Unsupported query language")
        languages[qid] = language
        queries[qid] = q["question"].strip()
        gold[qid] = Gold(family, frozenset(text | figure), frozenset(text), frozenset(figure), multi)
    require(any(g.all for g in gold.values()), "No answerable development questions")
    return queries, gold, languages


def make_units(pages: dict, contexts: dict[str, list[str]]) -> tuple[dict, list, list]:
    """Deterministic unit IDs. Mapping is separate from network-visible model inputs."""
    items, text, image = {}, [], []

    def add(kind, i, value, sha=None):
        value = value.strip()
        if not value:
            return
        key = f"{kind}:{pid}:{i}"
        item = {"page_id": pid, "image_sha256": page["image_sha256"], "unit": kind}
        if kind in IMAGE:
            item["asset_sha256"] = sha
            image.append({"id": key, "image": value})
        else:
            text.append({"id": key, "text": value})
        items[key] = item

    for pid, page in pages.items():
        heading = " > ".join(page["section_path"])
        if page["content_md"].strip():
            add("page", 0, heading + "\n" + page["content_md"])
        add("image", 0, page["image"], page["image_sha256"])
        for i, (part, context) in enumerate(zip(page["chunks"], contexts.get(pid, []), strict=True)):
            add("chunk", i, heading + "\n" + part)
            add("context", i, context + "\n" + part)
        for i, fig in enumerate(page["figures"]):
            add("crop", i, fig["file"], fig["sha256"])
            add("caption", i, fig.get("caption") or "")
    require(
        {item["unit"] for item in items.values()} == set(TEXT + IMAGE), "An entire P2 unit type is empty"
    )
    return items, text, image
