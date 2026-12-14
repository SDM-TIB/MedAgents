# Portable page transcription pipeline

A standalone packaging of the procedure that produced the CardioCite page corpus: three
independent OCR readings per page, one multimodal model session that reconciles them with the
original PDF, and a second session per figure that verifies or completes its caption. An optional
[figure index](figure-index.md) makes labels inside crops searchable. The original page and
crop remain the evidence. Run the pipeline on your own PDFs with a multimodal
OpenAI-compatible Chat Completions endpoint.

Research software. The output is a machine transcription and has not been validated for
clinical use.

## Method

| Step | Unit | Evidence given to the model | Result |
|---|---|---|---|
| OCR | unique page image | page image | three records: Chandra OCR 2, MinerU2.5-Pro, PaddleOCR-VL-1.6 with PP-DocLayoutV3 (revisions pinned in `models.json`) |
| Phase 1, merge | unique page image | page image, native PDF words with coordinates, all three readings as indexed blocks, on request a high-resolution region of the one-page PDF and the complete raw records | an eight-field edit program that the application executes |
| Phase 2, captions | every figure of every page | whole page, exact figure crop, the caption stored by phase 1, on request any page or region of the complete PDF | `keep`, `transcribe` or `describe`, with source page and crop status |
| Optional figure index | unique figure crop | original crop, magnified PDF crop and page for orientation | label regions and a separate file for search |

The study used `gpt-6.3-astra` at reasoning effort `low` for the merge, captions and figure
index. All three OCR models ran on CUDA GPUs.

### What is held fixed

The files below are in `corpus/pipeline/`. The instruction files, schema excerpt, OCR worker,
model registry and block conversion modules are byte-identical to their study versions.

| Files | Function |
|---|---|
| `models.json`, `gpu_ocr.py`, `ocr_local.py` | Select pinned weights, run the three CUDA models and store their readings. |
| `merge.txt`, `schema-example.txt`, `merge.py` | The page instruction, format example and the code that appends the original words and the three readings to the prompt. |
| `blocks.py`, `otsl.py`, `layout.py` | Convert and reconcile OCR blocks, place figures and produce the page transcript. |
| `caption.txt`, `captions.py` | The figure instruction, PDF page tool, validation and caption provenance. |
| `figure_ocr.txt`, `figure_ocr.py`, `figure_index.py` | Read labels, request detailed PDF views, verify each recording and export the separate search index. |
| `portable.py`, `client.py`, `portable_utils.py` | Orchestrate the stages, call the endpoint and bind results to their inputs. |

The distribution embeds the same SHA-256 helper in `layout.py` and shortens the introductory
comment in `captions.py`. Each request consists of one user message with the prompt followed
by the images in order. The endpoint must support multiple images, long text and JSON responses.

Phase 1 never applies a majority rule and no source has precedence; the model decides per block.
The application rejects a program that repeats a block, edits a block outside the final order,
leaves a page empty without declaring it blank, or places a box outside the page. A rejected
program is returned to the model with the reason, at most twice. Text that an OCR model generated
for an image region is kept out of the transcript. Text that the merge model itself wrote for a
figure region is exported as a separate `figure_text` block with `origin: editor`.

Phase 2 keeps three things apart for every figure: the wording (`caption`), the earlier wording
(`caption_before`), and where it came from (`caption_origin`: `printed` for a kept caption,
`recovered` for a caption transcribed from the document, `generated` for a new description).
`caption_source_page` is the physical page on which the caption is printed or, for a description,
the figure's own page. A description is never presented as a quotation.

A continuation notice alone does not stand in for the legend. For example, when a crop on page
9 is marked “Figure 3 Continued.” and the full caption appears on page 8, the model can request
page 8, confirm the figure number and panel, and transcribe the caption. The notice stays in
`caption_before`, the crop stays on page 9, and `caption_source_page` is 8. The crop may cover
only part of the complete figure. A caption does not guarantee that every diagram label or
connection is available as searchable text. Consult the page and crop when evaluating evidence.

## Install

Use the unpacked distribution root. Python 3.12 on Linux x86-64 is the reference environment.
The first command verifies the supplied files. The light environment suffices for the offline
tests and both multimodal phases. From a project checkout, use
`corpus/pipeline/requirements-portable.txt` in place of `requirements.txt`.

```sh
sha256sum --check manifest.sha256
python3.12 -m venv .venv
. .venv/bin/activate
python -m pip install -r requirements.txt
python -m pytest -q tests/test_portable.py tests/test_portable_inputs.py tests/test_figure_index.py
```

For the three OCR models, install the combined dependency lock on an NVIDIA CUDA host and
ensure the pinned model repositories are accessible. These workers require a GPU. The two
multimodal phases can run on a different host if the complete workspace is preserved.

```sh
python -m pip install -r corpus/pipeline/requirements-gpu.txt
```

## Run on your own PDFs

Start with a new workspace outside the input directory. Supply `OPENAI_API_KEY` privately
through the environment. Replace the example base URL and model identifier with those of a
multimodal endpoint that accepts WebP and PNG data URLs via Chat Completions.

```sh
set -eu
W=/path/to/new-workspace
python -m corpus.pipeline.portable prepare --work "$W" --pdfs /path/to/pdfs
for c in chandra miner paddle
do
  python -m corpus.pipeline.portable ocr --work "$W" --channel "$c"
done
python -m corpus.pipeline.portable packets --work "$W"

export OPENAI_BASE_URL=https://models.example/v1
export OPENAI_MODEL=your-vision-model
python -m corpus.pipeline.portable merge    --work "$W"
python -m corpus.pipeline.portable export   --work "$W"
python -m corpus.pipeline.portable captions --work "$W"
python -m corpus.pipeline.portable finalize --work "$W"
python -m corpus.pipeline.portable status   --work "$W"
```

For the optional search supplement, keep the same workspace and endpoint after `finalize`.

```sh
python -m corpus.pipeline.figure_index read   --work "$W"
python -m corpus.pipeline.figure_index export --work "$W"
```

Add `--effort low` to `merge`, `captions` and `read` when the endpoint supports reasoning
effort. The default omits this field for compatibility. Only `read` makes new requests in
the supplement. Its export replays all responses offline and leaves the database unchanged.
Uncertain text stays in the readings and is excluded from the search file.

`import --catalog DB --assets ROOT --work "$W"` replaces `prepare` for a four-table catalog.
To group editions, pass `--families map.json` to `prepare`. The JSON object maps relative
PDF paths (forward slashes) or PDF SHA-256 digests to family identifiers. Otherwise each
distinct PDF begins its own family.

Endpoint options for `merge` and `captions`: `--key-env NAME` names the environment variable that
holds the key (default `OPENAI_API_KEY`), `--no-key` sends no Authorization header, `--effort` is
sent as `reasoning_effort` and omitted when unset, `--workers N` sets parallel sessions (default 4),
`--limit N` serves only N items. `PORTABLE_ENDPOINT` and `PORTABLE_MODEL` can replace the two
flags, taking precedence over `OPENAI_BASE_URL` and `OPENAI_MODEL`. Plain `http://` is accepted for localhost only, unless `--plain-http` is given. Redirects are
refused. `merge` and `captions` exit with status 2 while items are outstanding.

Page images, PDF regions and OCR text are sent to the endpoint you configure. Check that you may
send your documents there.

## Workspace

```
catalog.sqlite  pdfs/  images/        prepare or import; four tables, page_ocr empty
ocr/<channel>/<image>.json            one record per unique page image and OCR model
packets/<image>/page.pdf, words.json  one-page PDF and native words; inventory.json
merge/<run>/                          phase 1 runs
merge-export/  merged.sqlite  figures/
captions/<run>/                       phase 2 runs
caption-export/  corpus.sqlite        final page corpus
figure-index/                         optional readings, placements and search files
```

`corpus.sqlite` follows `schema.sql`. `page_ocr` holds `section_path`, `content_md`, `layout_json`
and `figures` per page. The same rows are in `caption-export/page_ocr.jsonl`. Boxes are pixels
of the page image, `[left, top, right, bottom]`. Each figure entry has `file`, `sha256`, `box`,
`caption`, `caption_before`, `caption_origin`, `caption_source_page`, `caption_model`, `kind`,
`crop_status` and `caption_note`. `section_path` is exactly the list of headings the model read
on that page; nothing is inherited from other pages.

Ledgers: `merge-export/lineage.jsonl` (per image: input digests, tool calls, repairs, declared
uncertainties, flags), `placements.jsonl` (per page: figure positions and export digests),
`retained.jsonl` (figure text written by the merge model), `caption-export/lineage.jsonl` (per
figure: packet, decision, answer digests).

## Records, resumption and integrity

Every invocation of `merge` or `captions` creates a new run folder with `start.json` (model
identity, endpoint, parameters, input and program digests, package versions, platform) and
`manifest.json` (digest of every output, duration, abort reason). Each item folder holds
`turn-N-request.json` (model, effort, full prompt, `prompt_sha256`, image digests),
`turn-N-response.json`, tool receipts, detail images and the accepted decision. Keys are never
recorded.

A stage can be interrupted and started again. Accepted items are indexed from `outcomes.jsonl` of
earlier runs and are not sent again. Failed items stay in their run folder and are retried in the
next run. Nothing is overwritten.

Earlier results are reused only if they still match:

- A run made with another model, effort, endpoint, prompt file, program file or inventory stops
  the stage. Use a new workspace for a new setting.
- Each page session checks the digest of its PDF, words, image and OCR records, and the OCR
  revision against `models.json`.
- `export` and `finalize` call no model. They re-derive every page and every caption from the
  recorded answers and current inputs and compare prompts, image digests, crops and results. Any
  difference stops the export and leaves no partial database. Repeated publication checks
  the existing database, its parent and all published ledgers against recorded digests.
- Pages with identical WebP bytes share one image and one merge session. Each page still gets its own
  row and its own caption decisions. Conflicting catalog rows for one image are an error. Pages
  with identical image bytes but a different text layer are listed as `other_text_layer` in the
  inventory.

## Reference run and limits

The study contained 230 documents, 2,415 page placements and 2,392 distinct page images.
The three readers supplied 7,176 records. Of 631 figure placements, 368 retained a printed
caption, 81 recovered a printed caption and 182 received an explicitly generated description.
These counts measure coverage. They do not measure clinical accuracy.

### Differences from the study wrapper

- Transport. This package reaches the model through the Chat Completions API only. Prompts and
  turn protocol are those of the study.
- Tools in phase 1. The instruction offers `crop` and `bash`. This package executes nothing that
  a model writes. `crop` renders the PDF region in process with the same PyMuPDF calls and limits.
  `bash` is answered by a fixed reader: `cat`, `head -c N`, `tail -c N`, `tail -c +N` and `wc -c`
  on `words.json`, `blocks.json`, `chandra.json`, `miner.json` and `paddle.json`. Any other command
  receives a refusal that lists these forms. In the study, `bash` ran in an isolated sandbox
  without network. Library users can pass their own isolated executor as `shell=` to `merge.merge`.
- Export. The study exported phase 1 in two steps (page export, then retained figure text). Here
  `export` does both. The page record is the same.
- Families. An image that occurs in two document families is reported in
  `merge-export/summary.json` and does not stop the export.
- Run records carry program digests instead of a repository commit.

Results obtained with another model or endpoint are a new edition, not a reproduction of the
study corpus. `flags` in the lineage (`short vs median transcription`, `unlinked illustration`)
are heuristics for review, not error measurements.

## Offline tests

The installation test above builds a synthetic three-page PDF and synthetic OCR records.
A scripted endpoint exercises the merge, captions, optional index, additional PDF views,
failed responses, interruption, resumption, integrity failures and offline export. Tests require no key,
GPU or access to the study corpus. They do not measure prediction quality.
