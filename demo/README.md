# Open example · runnable demo

A small, model-free demonstration of the link between searchable text and the printed page. It searches two adjacent passages of one open-access abstract and highlights the matching words in a text crop of the publisher's PDF. It uses only the [registered open example](../docs/OA-demo.md) and works without the research corpus, the benchmark, a model, a server or a network.

There are two ways to run it. This guide covers the static page. The terminal search and the byte-level reconstruction from the publisher's PDF are described in the [open example guide](../docs/OA-demo.md).

## Quick start

From the repository root, with Python 3.12 or later and nothing else installed:

```sh
python -m demo.export
```

The command prints where the export went. Open the printed `index.html` in a browser, for example by double-clicking it in the file manager. No server is needed.

```text
build/demo-site-<UTC time>-<random>/
├── manifest.json                    local run record, stays on this machine
└── site/                            the complete site, host this folder unchanged
    ├── index.html                   the page, with style, script, record and crop inside
    ├── SHA256SUMS                   digests of the four other files
    ├── corpus/sample_oa/abstract.png    the registered crop, byte-identical
    ├── corpus/sample_oa/abstract.json   the registered record, byte-identical
    └── docs/OA-rights.tsv           the pinned rights register, byte-identical
```

`python -m demo.export --out build/demo-site` chooses the folder name. The target must be a new directory below `build/`. An existing export is never replaced. The same inputs always produce the same `site/` bytes, so two exports can be compared with `diff -r`.

## What the page shows

| Part | Content |
|---|---|
| Introduction | What the example is and what it is not: local word matching, no model, no generated answer, no clinical guidance. |
| Search | A search field with three suggested queries. Each match shows the passage with the shared words marked. |
| Printed source | The crop of the publisher's PDF. Selecting a match draws its recorded boxes over the print. On a phone the crop scrolls sideways to the start of the passage. |
| From the PDF to the highlight | Six steps with their recorded values: source, location, rendering, passages, search, highlight. Steps 5 and 6 follow the current search. |
| Source and credit | Title, authors, journal, DOI, copyright line, license, the recorded changes and links to the shipped files. |

The introduction, the four fixed steps and the credit are plain HTML and remain readable without JavaScript. The page ranks with the same rule as `demo.search`: it counts the distinct lowercase ASCII letter or digit runs a query shares with each passage and keeps the printed order for ties. A match establishes only that the words appear in the excerpt.

## Limitations

- The page is a demonstration of evidence display. It is not the CardioCite agent, runs no retrieval model and answers no question.
- It contains two passages of one article. Other corpus documents are not cleared for display, and the open license of this article does not extend to them.
- It has not been opened in a browser as part of the automated checks. The checks below drive the page's script without a browser and inspect the markup. Check the layout once on a desktop and on a phone before a public release.
- The search is exact word matching in English lowercase ASCII. It has no stemming, synonyms or typo tolerance.
- The research resource awaits independent clinical review. Nothing here is clinical guidance.

## Check

```sh
python -m unittest discover -s demo/tests -v
python -m demo.audit build/demo-site/site
```

The tests export from a minimal copy of the checkout with site packages disabled, compare two exports byte for byte, check attribution and escaping, and confirm that the audit refuses foreign files, links, addresses, embedded data and script interfaces. Where Node is installed, [check_site.cjs](tests/check_site.cjs) runs the page's own script against a minimal stand-in for the document. Every network, storage and navigation interface in that run is a trap. The tests compare the ranking, the marked words and the box positions with `demo.search` and the record. No browser and no network connection are involved. Scratch files go to a temporary folder below `build/` and are removed. The tests in `test_demo.py` belong to the terminal search and write their scratch files below `runs/`.

`demo.audit` is the content filter. It accepts a folder only if all of the following hold.

- The folder contains exactly the five files above, as regular files. A stray file such as `.DS_Store` is named and refused.
- The rights register matches its pinned digest, and both assets match the register.
- `SHA256SUMS` matches the files. `sha256sum -c SHA256SUMS` inside `site/` repeats this check without Python.
- The page carries the fixed content security policy, embeds one image that equals the registered crop, and embeds data that equals the registered record.
- Every link and every address in the page is the article, its PDF, its license, its DOI or a shipped file. Suggested searches use only words of the excerpt.
- The script names no network, storage or navigation interface.

The audit is a tripwire for accidents. In a browser, the page's content security policy is what blocks loading and sending.

## Operate it later

Nothing in this package publishes anything. Hosting is a separate, deliberate step.

1. Obtain the release decision for the example and for the hosting location. The working checkout contains restricted material. Only the exported `site/` folder is meant to leave it.
2. Export from the commit that is being released: `python -m demo.export --out build/demo-site`. Keep `manifest.json` with the release notes. It records the commit, the input and output digests, the runtime and the parameters. Seed and model revision are null because the page is deterministic and model-free.
3. Run `python -m demo.audit build/demo-site/site` immediately before the upload, after any file manager has touched the folder.
4. Upload the content of `site/` unchanged to any static host and keep the folder structure. The page uses relative links only, so it works at a domain root and in a subfolder. It needs no build step, no rewrite rule and no server code.
5. Optional on the host: send the page's content security policy as a response header as well, add `X-Content-Type-Options: nosniff` and `Referrer-Policy: no-referrer`, and serve over HTTPS.
6. After the upload, download the files once and compare them with `SHA256SUMS`.
7. Decide separately what the host itself requires, for example an imprint, a privacy notice for server logs, and a visible reference to the software license.

The page sets no cookie, stores nothing in the browser and contacts no service. The article, PDF, DOI and license links open external sites only when a visitor selects them.

## Code map

| File | Role |
|---|---|
| [export.py](export.py) | Composes the page from the verified record and crop, writes the site and the run record. |
| [audit.py](audit.py) | The site contract and the content filter. `export.py` builds exactly what `audit()` accepts. |
| [page/page.html](page/page.html) | Page structure and all fixed wording. Placeholders use the `string.Template` syntax. |
| [page/page.css](page/page.css) | Layout and type. Phone first, light and dark. Names no address. |
| [page/page.js](page/page.js) | Search, match cards, highlight and the two live steps. |
| [tests/test_export.py](tests/test_export.py) | Offline acceptance tests with all expectations. |
| [tests/check_site.cjs](tests/check_site.cjs) | Browserless driver for the page's script. It only observes. |

The page sources contain no image data, no inline vector graphic and no address. The crop enters only the generated export. Record values are HTML-escaped in one place, `compose()` in `export.py`, and the embedded JSON cannot close its script block.

To change wording or layout, edit the three files in `page/` and run the tests. To show a different cleared excerpt, replace the two assets and the rights register through the existing rights process and update the pinned digest in `demo/__init__.py`. The page reads titles, passages, boxes and sizes from the record, so no page source needs to change for a record of the same shape.

## Release list

The [study exporter](../infra/study_release.py) names the three static sources and the JavaScript test explicitly. The generated site is a separate artifact and has its own file and content checks.
