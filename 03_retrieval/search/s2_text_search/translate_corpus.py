"""S2 · Slides 16–17 · Corpus-side German-to-English projection for three lexical arms only."""

import re
from collections import Counter

from step2.shared.records import require, stamp

UNITS = ("page", "chunk", "caption")
MAX_CHARS = 3600
MAX_PASSAGES = 64
# Preserve HTML structure, link targets, figure pointers, line boundaries and Markdown tables.
_FIXED = re.compile(
    r"""(<!--.*?-->|</?[A-Za-z][\w:-]*(?:\s+(?:"[^"]*"|'[^']*'|[^"'<>\n])*)?\s*/?>"""
    r"|!\[[^\]\n]*\]\([^\n)]*\)|\]\([^\n)]*\)|\r?\n|\||#{1,6}[ \t]+)",
    re.DOTALL,
)
_WORD = re.compile(r"[^\W\d_]", re.UNICODE)
_NUMBERS = re.compile(
    r"\d+(?:[.,:/′’'\u00a0\u2009\u202f]\d+)*|[.+−–—-](?=\s*\d)|"
    r"[≤≥±%‰‱≠≈≲≳×÷∓⁻⁺=<>−+]|(?<=\d)[-–—/]"
)
_MARKUP = re.compile(r"</?[A-Za-z][\w:-]*(?:\s[^<>]*)?\s*/?>|\]\(|[\r\n|]|<!|<\?")
_ENTITIES = re.compile(r"&(?:#(?:[xX][\da-fA-F]+|\d+)|[a-zA-Z]\w*);")
_CONTROL = re.compile(r"[\x00-\x08\x0b\x0c\x0e-\x1f\x7f\u202a-\u202e\u2066-\u2069\ud800-\udfff]")


def _protected(text):
    """Match literal numbers and signs, source markup, HTML entities and link targets."""
    return (
        _NUMBERS.findall(text),
        [c for c in text if c.isnumeric() and not c.isdecimal()],
        _FIXED.findall(text),
        _ENTITIES.findall(text),
    )


def passage_issue(original, value):
    if not isinstance(value, str) or not value.strip():
        return "missing"
    if _CONTROL.search(value) or _MARKUP.search(value):
        return "markup"
    if _protected(value) != _protected(original):
        return "protected_content"
    return None


def prefix_issue(value):
    if not isinstance(value, str) or not value.strip():
        return "missing"
    if _CONTROL.search(value) or _MARKUP.search(value) or _ENTITIES.search(value):
        return "markup"
    if any(c.isnumeric() or c in "<>≤≥±%‰" for c in value):
        return "numeric"
    if not _WORD.search(value) or len(value) > 600:
        return "invalid_prefix"
    return None


def _pieces(text):
    """Yield translatable spans and keep separators in the host, including empty cells."""
    for i, fragment in enumerate(_FIXED.split(text)):
        if i % 2 or not _WORD.search(fragment):
            yield False, fragment
            continue
        while len(fragment) > MAX_CHARS:
            cut = fragment.rfind(" ", 0, MAX_CHARS + 1)
            if cut <= 0:
                cut = MAX_CHARS
            yield from _trim(fragment[:cut])
            fragment = fragment[cut:]
        yield from _trim(fragment)


def _trim(text):
    value = text.strip()
    if not _WORD.search(value):
        yield False, text
        return
    start = len(text) - len(text.lstrip())
    yield False, text[:start]
    yield True, value
    yield False, text[start + len(value) :]


def _page_body(page, translations):
    """Align translated spans in fixed chunks to the source with its original separators."""
    source = page["content_md"]
    pos = start = 0
    output = []
    for part in page["chunks"]:
        for translate, fragment in _pieces(part):
            for word in fragment.split():
                while pos < len(source) and source[pos].isspace():
                    pos += 1
                require(source.startswith(word, pos), "Chunk alignment with source page failed")
                pos += len(word)
            if translate:
                low = pos - len(fragment)
                require(low >= start and source[low:pos] == fragment, "Fragment changed during chunking")
                output.extend((source[start:low], translations[fragment]))
                start = pos
    require(not source[pos:].strip(), "Uncovered page text")
    return "".join((*output, source[start:]))


def _texts(page):
    if page["chunks"]:
        yield from page["section_path"]
        yield from page["chunks"]
    for fig in page["figures"]:
        if fig.get("caption"):
            yield fig["caption"]


def groups(page):
    """A stable page-local plan independent of which neighboring pages have arrived."""
    if page.get("lang", "en") not in {"de", "mixed"}:
        return
    fragments = dict.fromkeys(text for raw in _texts(page) for translate, text in _pieces(raw) if translate)
    batch = []
    chars = 0
    for fragment in fragments:
        if batch and (chars + len(fragment) > MAX_CHARS or len(batch) >= MAX_PASSAGES):
            yield {"language": page["lang"], "passages": batch}
            batch = []
            chars = 0
        batch.append(fragment)
        chars += len(fragment)
    if batch:
        yield {"language": page["lang"], "passages": batch}


def validate_passages(payload, outputs):
    """Check all repaired values on cache replay. Source fallbacks are always admissible."""
    for original, value in zip(payload["passages"], outputs, strict=True):
        require(
            original == value or passage_issue(original, value) is None, "Translation structural mismatch"
        )


def _project_page(pid, page, translations):
    values = {}

    def rewrite(text):
        return "".join(translations[s] if translate else s for translate, s in _pieces(text))

    if page["chunks"]:
        heading = " > ".join(rewrite(h) for h in page["section_path"])
        body = _page_body(page, translations)
        values[f"page:{pid}:0"] = (heading + "\n" + body).strip()
        for i, part in enumerate(page["chunks"]):
            values[f"chunk:{pid}:{i}"] = (heading + "\n" + rewrite(part)).strip()
    for i, fig in enumerate(page["figures"]):
        if (caption := fig.get("caption")) and caption.strip():
            values[f"caption:{pid}:{i}"] = rewrite(caption).strip()
    return values


def _safe_join(pid, page, table, flags):
    # This second guard catches damage across an original chunk boundary. Re-evaluate only
    # a failing page, keeping every proposal that can be joined without changing its signature.
    safe = {key: key for key in table}
    expected = {key: _protected(value) for key, value in _project_page(pid, page, safe).items()}

    def clean(proposal):
        return all(
            _protected(text) == expected[key] for key, text in _project_page(pid, page, proposal).items()
        )

    if not clean(table):
        for original, proposal in table.items():
            safe[original] = proposal
            if not clean(safe):
                safe[original] = original
                flags[original] = "joined_structure"
        table.update(safe)


def _fragments(texts):
    return [s for text in texts for translatable, s in _pieces(text) if translatable]


def fallback_report(pages, contexts, corpus, flags):
    """Count placement-level effects, including shared headings and repeated captions."""
    summary = {
        name: Counter(
            {"units": 0, "eligible_units": 0, "fallback_units": 0, "fragments": 0, "fallback_fragments": 0}
        )
        for name in (*UNITS, "context")
    }
    sources = {}

    def count(unit, fragments, failed):
        row = summary[unit]
        row["units"] += 1
        row["eligible_units"] += bool(fragments)
        row["fallback_units"] += bool(failed)
        row["fragments"] += fragments
        row["fallback_fragments"] += failed

    for pid, page in pages.items():
        bad_prefixes = flags["context"].get(pid, {})
        for i, _ in enumerate(contexts.get(pid, ())):
            count("context", 1, int(i in bad_prefixes))
        selected = page["lang"] in ("de", "mixed")
        failed = flags["corpus_en"].setdefault(pid, {})
        if selected:
            _safe_join(pid, page, corpus.get(pid, {}), failed)
        heading = _fragments(page["section_path"]) if selected else []
        fragments = heading.copy()
        for body in page["chunks"]:
            part = _fragments([body]) if selected else []
            fragments.extend(part)
            count("chunk", len(heading) + len(part), sum(s in failed for s in heading + part))
        if page["chunks"]:
            count("page", len(fragments), sum(s in failed for s in fragments))
        for fig in page["figures"]:
            if (caption := fig.get("caption")) and caption.strip():
                part = _fragments([caption]) if selected else []
                count("caption", len(part), sum(s in failed for s in part))
        if failed or bad_prefixes:
            sources[pid] = {
                "context": {str(k): v for k, v in bad_prefixes.items()},
                "corpus_en": {stamp(k): v for k, v in failed.items()},
            }
    for row in summary.values():
        for key, numerator, denominator in (
            ("unit_fraction", "fallback_units", "units"),
            ("eligible_fraction", "fallback_units", "eligible_units"),
            ("fragment_fraction", "fallback_fragments", "fragments"),
        ):
            row[key] = row[numerator] / row[denominator] if row[denominator] else None
    arms = {f"bm25_en_{unit}": dict(summary[unit]) for unit in UNITS}
    for model in ("bm25", "dense", "late"):
        arms[model + "_context"] = dict(summary["context"])
    return arms, sources


def translated_units(pages, items, originals, replies):
    """Project one set of translated spans onto both page and original chunk boundaries."""
    values = {}
    for pid, page in pages.items():
        if page["lang"] in {"de", "mixed"}:
            values.update(_project_page(pid, page, replies.get(pid, {})))
    result = []
    for row in originals:
        key = row["id"]
        item = items[key]
        if item["unit"] not in UNITS:
            continue
        text = values.pop(key) if pages[item["page_id"]]["lang"] in {"de", "mixed"} else row["text"]
        result.append({"id": key, "text": text})
    require(not values, "Unmatched translation units")
    return result


def compare_units(pages, items, originals, projected):
    raw = (row for row in originals if items[row["id"]]["unit"] in UNITS)
    stats = {unit: Counter({"total": 0, "de": 0, "mixed": 0, "en": 0, "changed": 0}) for unit in UNITS}
    for source, english in zip(raw, projected, strict=True):
        key = source["id"]
        require(
            set(english) == {"id", "text"}
            and key == english["id"]
            and isinstance(english["text"], str)
            and english["text"].strip(),
            "Translated unit identity mismatch",
        )
        item = items[key]
        lang = pages[item["page_id"]]["lang"]
        changed = source["text"] != english["text"]
        require(not changed or lang in {"de", "mixed"}, "Unexpected non-German translation")
        require(
            not changed or _protected(english["text"]) == _protected(source["text"]),
            "Changed numbers or markup in final projected text",
        )
        counts = stats[item["unit"]]
        counts["total"] += 1
        counts[lang] += 1
        counts["changed"] += int(changed)
    return stats
