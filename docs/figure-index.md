# Figure lettering for retrieval only

An optional supplement to the portable page pipeline. It reads the printed lettering inside
every distinct figure crop of a finalized workspace and writes the result to a separate folder.
The text helps a search component find the original image. It is not evidence, it is not added
to the page transcript, and the figure and its page remain the source to consult.

Research software. The readings are machine transcriptions of small print and have not been
validated for clinical use.

## Method

| Step | Unit | Evidence given to the model | Result |
|---|---|---|---|
| `read` | distinct crop (PNG SHA-256) | the exact crop, an enlarged rendering of the same region of the one-page PDF, the whole page image for orientation, on request up to five further PDF enlargements inside the crop | `read`, `partial` or `no_text`, with one `[left, top, right, bottom, "text", uncertain]` entry per printed label |
| `export` | all accepted readings | none; no model is called | `figure-index/` with readings, placement links and search strings |

Study setting: model `gpt-6.3-astra` at reasoning effort `low`, one isolated session per crop,
at most 100 sessions at a time.

### What is held fixed

The files below are in `corpus/pipeline/`.

| Files | Function |
|---|---|
| `figure_ocr.txt` | The complete English instruction. Its SHA-256 is recorded as `prompt_sha256` in every reading. |
| `figure_ocr.py` | Source checks, PDF rendering, the turn protocol (`inspect_crop`), validation of a reading and the search string. Used unchanged. |
| `figure_index.py` | Inventory of distinct crops, run records, replay and export. |
| `client.py`, `merge.py`, `portable_utils.py` | Chat Completions transport, recorded exchanges and sealed run folders, shared with the page pipeline. |

Each request is one user message: the instruction, a line `[SOURCE GEOMETRY]` and a JSON object
with exactly five fields (`image_sha256`, `crop_sha256`, `box_px`, `page_size_px`,
`page_pdf_sha256`), followed by the images in order. Captions, earlier OCR text, page
transcripts, section headings, page identifiers, questions and answers are not sent.

Before the first request, the application checks the digests of crop, page image and one-page
PDF and compares the crop pixels with the same rectangle of the page image. A model may answer
with `{"tool":"zoom","box":[...]}` in crop coordinates from 0 to 1000. The application renders
that region from the PDF and adds it as a further image, at most five times. A reply that does
not pass validation is returned with the reason, at most twice. The first structurally valid
reading is kept. Validation requires, among other things, integer boxes with positive area,
non-empty text, `partial` exactly when a region is marked uncertain and `no_text` exactly when
there are no regions.

A crop that appears at several places is read once. This holds only if page image, box, page
size and one-page PDF are identical for all of its placements. Otherwise the stage stops with
an error and selects nothing. If identical page images are stored under different paths,
both files must match the recorded SHA-256 digest. Every placement keeps its own identifier.

### Limits of a reading

- `no_text` is a model judgment, not a proof that the figure has no lettering.
- Region boxes are approximate. Regions are separate labels. Their order carries no meaning,
  and joining them does not reconstruct a flowchart, a legend mapping or a recommendation.
- Uncertain regions are kept in `readings.jsonl` for inspection and are left out of
  `search.jsonl`.
- Check samples against the figure before relying on the index for any purpose.

## Study coverage

The study ran this option after the caption edition was finalized. The 631 placements
corresponded to 625 distinct crop images. Six readings were reused at a second placement.
The model returned 327 `read`, 77 `partial` and 221 `no_text` records. Of 8,220 regions,
646 were marked uncertain and were excluded from search. The remaining 7,574 regions
provided 385 nonempty search entries. Nineteen partial readings contained no indexable text.

These counts describe the returned records. They cannot establish that a graphic has no
lettering, that a label is correct or that all relations in a chart have been captured.
The study kept this supplement separate from the primary search and answer experiments.

## Run

Start from a workspace in which `finalize` of the page pipeline has completed (see
`README.md` in the archive, or `docs/portable.md` in a project checkout). Installation is the same. Supply
the key privately through the environment.

```sh
set -eu
W=/path/to/finalized-workspace
export OPENAI_BASE_URL=https://models.example/v1
export OPENAI_MODEL=your-vision-model
python -m corpus.pipeline.figure_index read   --work "$W"
python -m corpus.pipeline.figure_index export --work "$W"
```

`read` accepts the endpoint options of the page pipeline: `--endpoint`, `--model`, `--effort`
(sent as `reasoning_effort`, omitted when unset; the study used `low`), `--key-env NAME`
(default `OPENAI_API_KEY`), `--no-key`, `--plain-http`, `--timeout`, `--workers N` (default 4,
at most 100) and `--limit N`. `PORTABLE_ENDPOINT` and `PORTABLE_MODEL` take precedence over
`OPENAI_BASE_URL` and `OPENAI_MODEL`. `read` exits with status 2 while crops are outstanding.
`export` needs no endpoint, key or network.

Figure crops, PDF regions and page images are sent to the endpoint you configure. Check that
you may send your documents there.

### Inputs

```
corpus.sqlite, caption-export/     finalized database and its export record
packets/inventory.json             page size and one-page PDF digest per page image
packets/<image>/page.pdf           one-page PDF
images/<image>.webp                page image
figures/<image>-NNN.png            figure crops named in corpus.sqlite
```

All of these are read only. `corpus.sqlite` is checked against
`caption-export/publication.json` before each stage.

## Output

```
figure-ocr/<run>/                  sealed sessions of read, one folder per crop digest
figure-index/readings.jsonl        one line per distinct crop
figure-index/placements.jsonl      one line per figure placement
figure-index/search.jsonl          one line per crop with at least one certain region
figure-index/lineage.jsonl  summary.json  publication.json
```

Each line of the three main files is one compact UTF-8 JSON object with sorted keys, ending in a
line feed. `readings.jsonl` and `search.jsonl` are ordered by crop digest, `placements.jsonl` by
placement identifier.

| File | Fields |
|---|---|
| `readings.jsonl` | `crop_sha256`, `image_sha256`, `box_px`, `page_size_px`, `page_pdf_sha256`, `model`, `effort`, `prompt_sha256`, `status`, `regions`, `retrieval_only` (always `true`) |
| `placements.jsonl` | `id` (`<page_id>_fNNN`), `page_id`, `figure_on_page` (counted from 1), `image_sha256`, `box_px`, `crop_sha256` |
| `search.jsonl` | `id` (the crop digest), `text` (the certain regions, one per line, in the order of the reading) |

`box_px` is `[left, top, right, bottom]` in pixels of the page image. Region boxes are relative
to the crop, from 0 to 1000 on each axis. `regions` holds the entries exactly as the model
returned them. To return pages for a search hit, join `search.jsonl` to `placements.jsonl` on
the crop digest and count each page once.

`lineage.jsonl` lists, per crop, the source run, the packet, its placements and the digests of
every request, answer and image of each turn. `summary.json` holds counts (crops, placements,
status, regions, uncertain regions, zoom requests, format repairs). `publication.json` holds the
digest of every file of the folder, the database digest, the prompt digest, the model setting
and the seals of all runs.

### Isolation

The stage adds the two folders above and changes nothing else. It does not write to the four
tables, `content_md`, `layout_json`, captions, `caption-export/` or any other existing record.
Keep the text out of answer prompts, references and evaluation targets. If you use it for
search, add it as a separate ranking and report results with and without it.

## Records, resumption and integrity

Each `read` with outstanding crops creates a new run folder with `start.json`, `inventory.json`, `outcomes.jsonl`,
`summary.json` and `manifest.json` (digest of every output, duration, abort reason). An item
folder holds `turn-N-request.json` (model, effort, full prompt, `prompt_sha256`, ordered image
digests), `turn-N-response.json` (answer text, duration, token counts when reported), the
rendered PDF views and `result.json`. Keys, request headers, raw response bodies and prices are
not recorded.

`read` can be interrupted and started again. Accepted crops are not sent again. A failed or
invalid attempt stays in its run folder and the crop is retried in the next run. A run made
with another model, effort, endpoint, prompt, program, database or packet inventory stops the
stage. Use a new workspace for a new setting.

`export` repeats the protocol for every crop against the recorded answers. Each turn must
present the recorded prompt and the recorded image digests in the same order, every PDF view
must render to the stored bytes, no recorded turn may remain unused, and the outcome must equal
the stored result. Any difference stops the export and leaves no partial folder. A second
`export` verifies the existing folder against `publication.json` and writes nothing.

## Repeatable processing and exact regeneration

These are different claims.

- Exact regeneration. With the sealed `figure-ocr/` runs, the same workspace and the same
  program files, `export` rebuilds `readings.jsonl`, `placements.jsonl` and `search.jsonl` byte
  for byte without a model. PDF views are rendered again and compared with the stored ones,
  which requires a PyMuPDF version that renders identically. Install the pinned requirements.
  `lineage.jsonl` and `publication.json` also contain run names and a creation time.
- Repeatable processing. Running `read` again in a new workspace follows the same instruction,
  sources and limits, but a model may answer differently, also at the same setting. Results
  from a new run, another model, another effort or another endpoint are a new edition and not
  a reproduction of the study readings. Endpoints usually do not report a weight revision; the
  run record says so.

## Offline tests

```sh
python -m pytest -q tests/test_figure_index.py
```

The tests build a synthetic three-page workspace in which two pages share one crop. A scripted
endpoint exercises a zoom request, a format repair, uncertain and `no_text` readings,
interruption, resumption, replay and tampering with records, sources and the exported folder.
They require no key, network, GPU or study data and do not measure reading quality.
