# P6 · Include verified figure text in search and agent context

14 December 2026. The PDF-only extraction in `P6-figures` left 405 of 631
figure boxes empty because many guideline diagrams are embedded raster images.
Three of the eight graphical reference pages in the development set had zero
selectable PDF labels, and figure lettering was absent from ranked text search,
`corpus.jsonl`, `search-XX.jsonl`, full-page prompts, excerpt previews and
`read_page`.

## 1. Unified figure-text index (no new model calls)

Combine two sealed, already-verified corpus artifacts per placement
`(page_id, figure)` without mutating `build/corpus/corpus.sqlite` or
`retrieval/FROZEN.yaml`:

1. The verified visual figure-OCR supplement (`build/figure-ocr-v1/edition`:
   625 distinct crops across 631 placements, 7,574 confirmed regions, 646
   uncertain regions excluded, `retrieval_only = true`).
2. The verified PDF selectable figure labels
   (`runs/20261214T084355Z-refine-figure-labels-37a70117c7`: 226 non-empty
   placements).

For each placement, keep the verified visual reading when present (preserving
clean reading order and covering raster diagrams), and fall back to the
selectable PDF text when the visual reading is empty. Preserve `page_id`,
`image_sha256`, `figure`, `box`, `crop_status`, `source` (`visual_figure_ocr`
or `pdf_text`), `crop_sha256` and `text` in a separate versioned run directory.
Confirm integrity against the immutable corpus database and source manifests
before every use.

## 2. Equal searchability alongside normal page text

Append each page's verified figure text to its searchable text representation
behind an explicit navigation-aid notice:

    [Figure text — navigation aid only; verify arrows, branches, legends and associations on the page image]

Use this unified page text in:

1. Local Okapi BM25 search over all 2,415 catalogue pages (`retrieval/channels/bm25.py`,
   collapsed by `image_sha256`), exposed inside `search_corpus` via
   `mode="text"` (immediate exact-term and diagram-label search) and
   `mode="hybrid"` (RRF `k = 60` with the frozen visual `late_image` ranking),
   while keeping `mode="visual"` (the lossless `late_image` top-100 ranking) as
   the default initial search.
2. Every ranked search output (`search-XX.jsonl`), excerpt previews
   (`preview()`), `# Top 30 pages in full`, `# Further matches`, `read_page`
   (including neighbouring pages), `# Embedded figure labels`,
   `figure-labels.jsonl` and `corpus.jsonl` (both integrated into `content_md`
   behind the navigation-aid header and separately as `figure_text`).

Figure text is strictly a search and navigation aid. Every claim, branch,
arrow direction, threshold, unit and grade must still be verified on the
original page image before citing that page.

## 3. Development-only evaluation (open model only)

1. Measure lexical and hybrid retrieval with and without unified figure text on
   `benchmark/dev.jsonl` (overall, graphical, multi-hop and working cohort),
   with paired family-cluster bootstrap intervals, before running the agent.
2. Evaluate the `figure_search` variant on the open agent (`qwen4`, `open_s3`)
   first on the 8-case working regression check (technical and format check),
   then on the full 66-question working cohort (`scope = "work"`).
3. Compare paired working diagnostics against the prior `open_s3` working
   baseline (`20261214T081727Z-refine-wide-agent-a06cb2c949`). Do not touch
   `benchmark/test.jsonl`, do not run frontier benchmarks, and preserve all
   errors and original parser rules unchanged.

## 4. Focused-answer iteration (`figure_search_focused`)

After the first working run (`20261214T094854Z-refine-wide-agent-d788cf7fc8`,
diagnostics `20261214T101849Z-refine-diagnostics-279938c4e4`), unified figure
texts in search and context raised `cited` from 31/52 to 38/52 (+13.5 pp),
`phrase` from 18/24 to 20/24, `diagram_phrase` from 8/12 to 9/12, and achieved
zero format or tool errors across 8 regression + 66 working questions. However,
the permissive supplemental-claims wording inflated median answer length from
58 to 207.5 words, causing repeated/unrelated recommendation grades in extra
claims (`labels` 6/28, `direct_grade` 19/28) and four unseen citations.

Keep the exact same unified figure-text index, search modes (`visual`, `text`,
`hybrid`), enriched `corpus.jsonl`/`search-XX.jsonl`/`read_page` and strict
JSON output boundary, while restoring concise single-dimension answer guidance
(`variant = "figure_search_focused"`). Measure on the same 66-question working
cohort (`open_s3` only) and compare paired against both `a06cb2c949` and
`d788cf7fc8`.

