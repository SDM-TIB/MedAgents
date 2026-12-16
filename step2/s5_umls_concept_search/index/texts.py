"""S2 · Slides 16–19 · UMLS index · Lossless offsets for plain, markdown and table content. All offsets are Unicode [a,b)."""

import html
import re

from tokenizers import Tokenizer

# Do not match inequalities such as "<5%" or arbitrary angle brackets in the text.
MARKUP = re.compile(
    r"(?P<tag></?(?:table|caption|thead|tbody|tfoot|tr|th|td|colgroup|col|br|div|span|p|strong|em|i|b|sup|sub|u|li|ol|ul|a)\b[^<>]*>)"
    r"|(?P<entity>&(?:#[0-9]+|#x[\da-f]+|[a-z][a-z0-9]+);)"
    r"|(?P<link>(?<=\])\((?:https?://|mailto:|build/)[^\s)]*\))"
    r"|(?P<md>\*\*|__|^#{1,6}(?= ))",
    re.IGNORECASE | re.MULTILINE,
)
LIMIT = 1300
OVERLAP = 112


def plain(source, markdown=True, trace=False):
    """Use a separate view for the model. trace=True returns the raw interval per character."""
    if not markdown:
        if not trace:
            return source
        return source, [(i, i + 1) for i in range(len(source))]
    pieces = []
    mapping = []
    pos = 0

    def add(a, b):
        pieces.append(source[a:b])
        if trace:
            mapping.extend((i, i + 1) for i in range(a, b))

    for m in MARKUP.finditer(source):
        a, b = m.span()
        add(pos, a)
        pos = b
        tag = m.group()
        if m.lastgroup == "tag":
            name = re.match(r"</?(\w+)", tag).group(1).lower()
            replacement = (
                "\n"
                if name in ("tr", "br", "p", "li", "div")
                else " | "
                if name in ("td", "th") and tag.startswith("</")
                else ""
            )
        elif m.lastgroup == "entity":
            replacement = html.unescape(tag)
        else:
            replacement = ""
        pieces.append(replacement)
        if trace:
            mapping.extend([(a, b)] * len(replacement))
    add(pos, len(source))
    text = "".join(pieces)
    if trace:
        if len(text) != len(mapping):
            raise ValueError("plain mapping")
        return text, mapping
    return text


def splitter(path):
    t = Tokenizer.from_file(str(path))
    t.no_padding()
    t.no_truncation()
    return t


def windows(tok, text):
    """Token-aligned overlaps with uninterrupted exact coverage even for Unicode/byte fallbacks."""
    start = 0
    while start < len(text):
        encoding = tok.encode(text[start:], add_special_tokens=False)
        if len(encoding.ids) <= LIMIT:
            yield start, len(text), len(encoding.ids)
            return
        k = LIMIT
        while k > OVERLAP:
            stop = start + encoding.offsets[k - 1][1]
            ntok = len(tok.encode(text[start:stop], add_special_tokens=False).ids)
            if ntok <= LIMIT:
                break
            k -= 8
        else:
            raise ValueError("window token budget")
        following = start + encoding.offsets[k - OVERLAP][0]
        if not start < following < stop:
            raise ValueError("window coverage")
        yield start, stop, ntok
        start = following
