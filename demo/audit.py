"""Check that an exported site holds the cleared open example and nothing else.

    python -m demo.audit build/demo-site/site

Run it on the folder that will be hosted, right before it leaves this machine. The check reads
only the given folder and needs no network. It is a tripwire for accidents, not a sandbox: the
page's own content security policy is what stops a browser from loading or sending anything.
"""

from __future__ import annotations

import argparse
import base64
import json
import os
import re
import sys
from html.parser import HTMLParser
from pathlib import Path, PurePosixPath

from . import IMAGE, RECORD, RIGHTS, digest, load, require, tokens

# The site contract. demo.export builds exactly what audit() accepts.
PAGE = "index.html"
CHECKSUMS = "SHA256SUMS"
COPIES = (RIGHTS, RECORD, IMAGE)  # kept at their registered paths, so the rights register stays true
SITE_FILES = frozenset({PAGE, CHECKSUMS, *COPIES})
POLICY = (
    "default-src 'none'; script-src 'unsafe-inline'; style-src 'unsafe-inline'; img-src data:; "
    "connect-src 'none'; form-action 'none'; base-uri 'none'"
)
IMAGE_URI = "data:image/png;base64,"
PAYLOAD_KEYS = {"record", "examples", "query"}

LOADING_TAGS = {
    "audio",
    "base",
    "embed",
    "form",
    "frame",
    "iframe",
    "link",
    "object",
    "source",
    "svg",
    "video",
}
# Attributes that load or submit. An inline style counts because it may name an address.
LOADING_ATTRIBUTES = {"action", "background", "formaction", "poster", "srcset", "style"}
ADDRESS = re.compile(r"(?i)\b[a-z][a-z0-9+.-]*://[^\s\"'<>\\)]+")  # any scheme, not only the web
# Interfaces that reach a network, keep state in the browser, run text as code or leave the page.
REACHES_OUT = re.compile(
    r"\b(?:fetch|XMLHttpRequest|WebSocket|EventSource|sendBeacon|importScripts|Worker|"
    r"localStorage|sessionStorage|indexedDB|cookie|eval|location)\b|\bimport\s*\(|\bFunction\s*\(|\.open\s*\("
)


def doi_address(record):
    return "https://doi.org/" + record["doi"]


def outside_links(record):
    """The only addresses the page may name: the article, its PDF, its license and its DOI."""
    return {record["source"], record["pdf_url"], record["license_url"], doi_address(record)}


def checksums(files):
    """Lines in the format of `sha256sum`, for every file except the list itself."""
    return "".join(
        f"{digest(data)}  {name}\n" for name, data in sorted(files.items()) if name != CHECKSUMS
    ).encode("ascii")


class Scan(HTMLParser):
    """Collect what a page can load, open, run and show. Nothing is executed."""

    def __init__(self):
        super().__init__(convert_charrefs=True)
        self.elements = []  # (tag, {attribute: value}) in document order
        self.blocks = []  # [tag, attributes, text] of each script and style element
        self.words = []  # the text a reader sees without JavaScript
        self._block = None

    def handle_starttag(self, tag, attrs):
        attributes = dict(attrs)
        self.elements.append((tag, attributes))
        if tag in {"script", "style"}:
            self._block = [tag, attributes, ""]
            self.blocks.append(self._block)

    def handle_endtag(self, tag):
        if self._block and tag == self._block[0]:
            self._block = None

    def handle_data(self, data):
        if self._block:
            self._block[2] += data
        else:
            self.words.append(data)

    def values(self, attribute):
        return [attributes[attribute] for _, attributes in self.elements if attribute in attributes]

    def text(self):
        return " ".join(" ".join(self.words).split())


def scan(page):
    result = Scan()
    result.feed(page)
    result.close()
    return result


def read_site(site):
    """Return the bytes of the expected files. Refuse links and anything else in the folder."""
    require(site.is_dir() and not site.is_symlink(), "Not an export folder")
    found = set()
    for folder, folders, names in os.walk(site):
        for name in [*folders, *names]:
            path = Path(folder, name)
            require(not path.is_symlink(), f"{name} is a link")
            found.add(path.relative_to(site).as_posix())
    folders = {parent.as_posix() for name in SITE_FILES for parent in PurePosixPath(name).parents} - {"."}
    surplus, missing = sorted(found - SITE_FILES - folders), sorted(SITE_FILES - found)
    require(not surplus, f"Not part of the example: {', '.join(surplus)}")
    require(not missing, f"Missing: {', '.join(missing)}")
    require(all((site / name).is_file() for name in SITE_FILES), "Expected regular files")
    return {name: (site / name).read_bytes() for name in SITE_FILES}


def check_page(page, record, image):
    """The page shows the registered record and crop, links only to their source and loads nothing."""
    found = scan(page)
    tags = {tag for tag, _ in found.elements}
    attributes = {name for _, element in found.elements for name in element}
    blocks = {tag: [text for kind, _, text in found.blocks if kind == tag] for tag in ("script", "style")}

    # Nothing is loaded, embedded or submitted.
    policies = [
        element.get("content")
        for tag, element in found.elements
        if tag == "meta" and (element.get("http-equiv") or "").lower() == "content-security-policy"
    ]
    require(policies == [POLICY], "The content security policy differs")
    require(not tags & LOADING_TAGS, "The page embeds or loads another resource")
    require(
        not any(name.startswith("on") or name in LOADING_ATTRIBUTES for name in attributes),
        "The page carries an inline handler or loading attribute",
    )
    require(not any("url(" in style or "@import" in style for style in blocks["style"]), "A style loads")

    # One image, the registered crop, and no other embedded file.
    crop = IMAGE_URI + base64.b64encode(image).decode("ascii")
    require(found.values("src") == [crop], "The only image must be the registered crop")
    require(page.count(";base64,") == 1, "The page embeds another file")

    # Two script blocks: the registered record, then the program.
    kinds = [element.get("type") for tag, element in found.elements if tag == "script"]
    require(kinds == ["application/json", None], "Unexpected script blocks")
    data, program = blocks["script"]
    payload = json.loads(data)
    require(isinstance(payload, dict) and payload.keys() == PAYLOAD_KEYS, "Unexpected embedded data")
    require(payload["record"] == record, "The embedded data differs from the registered record")
    excerpt = set().union(*(tokens(passage["text"]) for passage in record["passages"]))
    suggestions = [payload["query"], *payload["examples"]]
    require(
        all(isinstance(text, str) and tokens(text) and tokens(text) <= excerpt for text in suggestions),
        "A suggested search uses words outside the excerpt",
    )
    require(
        not REACHES_OUT.search(program), "The script refers to a network, storage or navigation interface"
    )

    # Links lead to the registered source or to the files next to the page.
    allowed = outside_links(record)
    require(
        all(link in allowed or link in SITE_FILES for link in found.values("href")),
        "A link leads outside the registered source",
    )
    require(
        set(ADDRESS.findall(page)) <= allowed, "The page names an address outside the registered source"
    )


def audit(site):
    """Raise ValueError unless `site` is exactly one export of the registered example.

    Returns the checked file names.
    """
    site = Path(site)
    files = read_site(site)
    require(files[CHECKSUMS] == checksums(files), "The checksum list does not match the files")
    # The pinned rights register and both assets are verified inside the site, not in the checkout.
    record, image = load(site)
    check_page(files[PAGE].decode("utf-8"), record, image)
    return sorted(files)


def main():
    parser = argparse.ArgumentParser(description=__doc__, formatter_class=argparse.RawTextHelpFormatter)
    parser.add_argument("site", type=Path, help="the exported site/ folder")
    args = parser.parse_args()
    try:
        names = audit(args.site)
    except (OSError, ValueError) as exc:
        print(f"Audit stopped. {exc}", file=sys.stderr)
        return 2
    print(f"Clean. {len(names)} files, one registered image, no other embedded or outside content.")
    return 0


if __name__ == "__main__":
    raise SystemExit(main())
