"""Decode Paddle's six OTSL markers, refusing ambiguous or non-rectangular spans."""

import html
import re

TOKEN = re.compile(r"<(fcel|ecel|lcel|ucel|xcel|nl)>")


def decode(source):
    cells = {}
    owners = {}
    i = j = 0
    tokens = TOKEN.split(source)
    if tokens[0].strip():
        raise ValueError("outside text")
    widths = []
    for kind, body in zip(tokens[1::2], tokens[2::2], strict=True):
        if kind == "nl":
            if body.strip():
                raise ValueError("row break text")
            if j:
                widths.append(j)
                i += 1
                j = 0
            continue
        if kind in ("fcel", "ecel"):
            owner = (i, j)
            cells[owner] = [html.escape(body.strip()), 1, 1]
        else:
            if body.strip():
                raise ValueError("span has text")
            left = owners.get((i, j - 1))
            above = owners.get((i - 1, j))
            if kind == "xcel" and left != above:
                raise ValueError("crossing spans")
            owner = left if kind == "lcel" else above
            if owner is None:
                raise ValueError("orphan span")
            c = cells[owner]
            c[1] = max(c[1], i - owner[0] + 1)
            c[2] = max(c[2], j - owner[1] + 1)
        owners[i, j] = owner
        j += 1
    if j:
        widths.append(j)
    if len(set(widths)) != 1:
        raise ValueError("uneven row widths")
    if len(owners) != sum(h * w for _, h, w in cells.values()):
        raise ValueError("nonrectangular span")
    out = ["<table>"]
    for row, width in enumerate(widths):
        out.append("<tr>")
        for col in range(width):
            if (row, col) not in cells:
                continue
            val, h, w = cells[row, col]
            span = (f' rowspan="{h}"' if h > 1 else "") + (f' colspan="{w}"' if w > 1 else "")
            out.append(f"<td{span}>{val}</td>")
        out.append("</tr>")
    return "".join(out + ["</table>"])
