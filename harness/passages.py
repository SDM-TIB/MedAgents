"""Optional per-claim passages for the team UI. Never infer a span from similarity."""

import json
import re

from agent.harness import prompts

GUIDE = """
- Write one self-contained sentence per claim. For each cited page add an entry in
  evidence with its exact page_id, quote and why. Copy one short, distinctive,
  continuous passage verbatim from that page's supplied text, in its original
  language, including qualifiers. No ellipses, translation or paraphrase in quote.
  For a table, copy the exact relevant sentence inside one cell, without HTML
  tags or trailing citation superscripts. Keep all clinical values and units.
  Use a separate evidence entry for each page. Escape quotes and line breaks
  as JSON. Never reconstruct or reformat a table. For a purely visual finding use an empty quote. In why, describe in one short
  sentence in the user's language what this passage contributes to this claim.
  Do not add any new facts, recommendations or private reasoning.
- For an explicit visualization request, write for interactive cards. Use one
  short, self-contained statement per card, with the key distinction first.
  Keep all necessary conditions, exceptions, units and uncertainty in that same
  statement. Prefer two parallel statements for a comparison. The interface
  provides the page links. Do not write an introduction, recap or diagram code.
- Usually omit visual. Only if a patient would benefit from seeing a difficult
  contrast or a multi-part explanation alongside the original pages, you may
  add the optional top-level key "visual" to an answered object. Its only allowed
  values are "Compare" for exactly two directly comparable statements or "Reader"
  for a longer explanation with distinct points. Never include a layout, markup
  or additional prose. Do not select a visual for a simple definition.
"""


def with_passages(prompt):
    # Only update the final schema, never an example embedded in a guideline.
    before, marker, contract = prompt.rpartition("# Output format")
    if not marker or '"pages": ["page_id"]' not in contract:
        raise ValueError("Missing answer contract")
    schema = contract.replace(
        '"pages": ["page_id"]',
        '"pages": ["page_id"], "evidence": [{"page_id": "page_id", "quote": "...", "why": "..."}]',
        1,
    )
    return before + marker + schema + GUIDE


def without_passages(raw, *, presentation=None):
    """Project optional annotations away before the unchanged strict S3 parser."""
    def unique(pairs):
        obj = dict(pairs)
        if len(obj) != len(pairs):
            raise ValueError("Duplicate key")
        return obj

    try:
        obj = json.loads(prompts.strip_fence(raw)[0], object_pairs_hook=unique)
    except (ValueError, RecursionError):
        return raw, []
    if not isinstance(obj, dict) or not isinstance(obj.get("claims"), list):
        return raw, []
    # Only an allowlisted component name may pass into the UI. The harness
    # still validates all medical text and every referenced page.
    visual = obj.pop("visual", None)
    if presentation is not None and obj.get("status") == "answered":
        size = len(obj["claims"])
        if (visual == "Reader" and size >= 3) or (visual == "Compare" and size == 2):
            presentation["visual"] = visual
    notes = []
    for c in obj["claims"]:
        if not isinstance(c, dict):
            return raw, []
        notes.append(c.pop("evidence", None))
    return json.dumps(obj, ensure_ascii=False), notes


def match_passage(text, pid, notes):
    """Return original OCR bytes as text. Allow whitespace and explicitly tagged citation superscripts."""
    if not isinstance(notes, list):
        return None
    matches = [n for n in notes if isinstance(n, dict) and n.get("page_id") == pid]
    if len(matches) != 1:
        return None
    quote = matches[0].get("quote")
    if not isinstance(quote, str) or not 16 <= len(quote.strip()) <= 600:
        return None
    needle = " ".join(quote.split())
    if len(needle) < 16:
        return None
    # Match case, punctuation, signs and digits exactly. Repeated passages are
    # ambiguous. Use the original offsets even across OCR line breaks.
    normalized = " ".join(text.split())
    start = normalized.find(needle)
    if start < 0:
        # Some readers concatenate a superscript reference to the sentence.
        # Require the exact same digits in an actual source tag after punctuation.
        # Never discard a numeric suffix or try a shorter prefix.
        ref = re.fullmatch(r"(.+[.!?])\s*([0-9]+(?:[,–-] *[0-9]+)*)", needle)
        if not ref:
            excerpt = layout_match(text, needle)
            if excerpt:
                return {"quote": excerpt, "why": ""}
            return None
        needle = ref[1] + "<sup>" + ref[2] + "</sup>"
        start = normalized.find(needle)
        if normalized.count(ref[1]) != 1:
            return None
    if start < 0 or normalized.find(needle, start + 1) >= 0:
        return None
    end = start + len(needle)
    if (start and normalized[start-1].isalnum()) or (end < len(normalized) and normalized[end].isalnum()):
        return None
    first = normalized.count(" ", 0, start)
    last = first + needle.count(" ")
    spans = list(re.finditer(r"\S+", text))
    a = spans[first].start() + start - (normalized.rfind(" ", 0, start) + 1)
    b = spans[last].start() + end - (normalized.rfind(" ", 0, end) + 1)
    why = matches[0].get("why")
    return {"quote": text[a:b], "why": why.strip() if isinstance(why, str) and len(why) <= 360 else ""}


def _readable(text):
    """Keep offsets into the original OCR. Never normalize decimal or inequality signs."""
    import html
    chunks, offsets = [], []
    for m in _LAYOUT.finditer(text):
        raw = m[0]
        if m.lastgroup == "join":
            continue
        if m.lastgroup == "cell":
            value = "\x00"
        elif m.lastgroup == "tag":
            continue
        else:
            value = html.unescape(raw).translate(_PUNCT)
        for char in value:
            if char.isspace():
                char = " "
                if chunks and chunks[-1] == " ":
                    continue
            chunks.append(char)
            offsets.append(m.span())
    return "".join(chunks), offsets


_LAYOUT = re.compile(
    r"(?P<join>\u00ad|(?<=[a-zA-Z])[-‐] *\r?\n *(?=[a-z]))"
    r"|(?P<cell></?(?:td|th|tr)\b[^>]*>)"
    r"|(?P<tag></?(?:b|em|i|strong|sup|sub)>)"
    r"|&(?:[a-z]+|#\d+|#x[0-9a-f]+);|.", re.I | re.S)
_PUNCT = str.maketrans("‐‑‘’“”", "--''\"\"")


def layout_match(text, needle):
    """One continuous passage in a single cell, allowing typographic differences."""
    page, offsets = _readable(text)
    fragment = _readable(needle)[0].strip(" \x00")
    if len(fragment) < 16 or "\x00" in fragment:
        return None
    start = page.find(fragment)
    if start < 0 or page.find(fragment, start+1) >= 0:
        return None
    end = start + len(fragment)
    if (start and page[start-1].isalnum()) or (end < len(page) and page[end].isalnum()):
        return None
    return text[offsets[start][0]:offsets[end-1][1]]
