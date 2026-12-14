# Reading the step 1 implementation

Each linked heading opens the exact source file. Each note names a Python symbol. Run `make step1-code` to put the notes beside their definitions in `build/step1/annotated/`. The renderer compares syntax trees and all program tokens, including prompt literals, before it writes a file. Use the original paths for execution and the generated copies for reading. This preserves the hashes recorded when the questions were locked.

## From source files to page identities

### [corpus/pipeline/split_dedup.py](../corpus/pipeline/split_dedup.py)

- `load_segment_plan` Read the inclusive page ranges from segments.csv. An original file may bundle several publications, and two publications can share a physical end page.
- `sequence_hash` The ordered WebP digests define a sequence. Reordering the same pages changes its identity. Re-encoding a single page can also change the digest.
- `pixel_hash` Include width and height in this separate check on rendered pixels. Two different encodings can display identical pixels at the chosen resolution.
- `deterministic_split_pdf_bytes` Convert the one-based inclusive bounds only at the PDF library boundary. An off-by-one error here changes every later evidence link.
- `extract_printed_pages` Keep a printed label separate from the physical PDF index. Supplements, front matter and missing labels make arithmetic substitution unsafe.
- `UnionFind` Family membership is transitive. Group related editions before allocating questions so translations and copies stay together.
- `reconstruct_sequences` Preserve each source occurrence even when the sequence has a representative. A graph node may still refer to the occurrence in a collected volume.

### [corpus/pipeline/inputs.py](../corpus/pipeline/inputs.py)

- `prepare` Start from one's own PDF directory when there is no study catalog. A family assignment is a research input and cannot be inferred from a filename alone.
- `from_catalog` Use the existing page and family identities when importing the study catalog. Recreating IDs from just the displayed page numbers would break the evidence join.
- `words` Preserve the positions of native PDF words. A scan can have an empty word list, and a PDF with a text layer can still contain an incorrect character mapping.
- `_render` Keep the displayed orientation and image dimensions consistent with those used for coordinates. Page size in PDF points and image size in pixels differ.

## Three OCR readings and one editorial decision

### [corpus/pipeline/ocr_local.py](../corpus/pipeline/ocr_local.py)

- `_images` Use one job per distinct image digest. Export later restores each physical page placement, including shared pages.
- `_check` Verify the image identity, size and model-specific output structure before reusing a cached reading. An empty list can represent a genuinely blank page.
- `run` Keep each reader in its own resumable channel. Reusing the output of one reader to fill another reader's missing file would destroy the independence of the inputs.

### [corpus/pipeline/gpu_ocr.py](../corpus/pipeline/gpu_ocr.py)

- `snapshot` Model names can point to new weights over time. Fetch the exact revision in models.json, including the layout model used by the Paddle pipeline.
- `engine` Each backend produces its native representation. Preserve this material for later inspection before converting boxes and table tokens to common blocks.
- `main` One worker serves a channel across pages. Loading the weights once per page would make the results depend unnecessarily on repeated initialization.

### [corpus/pipeline/otsl.py](../corpus/pipeline/otsl.py)

- `decode` Reconstruct the occupied table cells before emitting HTML. A continued cell extends a previous cell across rows or columns and must not shift later entries.

### [corpus/pipeline/blocks.py](../corpus/pipeline/blocks.py)

- `pixels` Map x and y using the width and height of this image separately. Reject a collapsed box before extracting pixels.
- `blocks` Prefix each identifier with the reader code. Block 12 in one reading can describe an entirely different region from block 12 in another.
- `compact` The compact alternatives are the inline view shown to the editor. The original, unabridged records remain available for inspection.
- `reconcile` The editor chooses the base reading, block order and edits. The host checks identifiers, rectangles and consistency without voting on the wording.

### [corpus/pipeline/merge.py](../corpus/pipeline/merge.py)

- `packets` Collect the page image, one-page PDF, positioned native words and all three OCR readings under a common identity. Page images are reused across placements.
- `page_prompt` Join the fixed instruction and schema with the page-specific inputs in acquisition order. A hash of the template alone cannot verify the actual request.
- `render_detail` Render the requested region from the PDF so small characters can be inspected at higher resolution than the overview.
- `edit` A single session resolves a page. Requests for additional views belong to the same decision. They do not count as additional independent readings.
- `project` Retain only the figure text supplied by the editor. A missing internal label stays missing here. Generated descriptions belong to a separate field.
- `replay` Regenerate requests and check image and reply identities before deriving the export. A cached final JSON object alone cannot establish that the same inputs were used.
- `export` Re-expand the unique accepted readings to physical placements. One image can therefore contribute to several records without a second inference.

### [corpus/pipeline/layout.py](../corpus/pipeline/layout.py)

- `placement` Place the graphic in the editor's reading order by overlap. Keep prose that shares its area so a drawing cannot hide an adjacent sentence.
- `export_page` Emit the text, layout and graphic references in the selected order. A figure link preserves a route to visual evidence even when its labels have no textual counterpart.

### [corpus/pipeline/client.py](../corpus/pipeline/client.py)

- `ChatClient` This is the portable Chat Completions boundary. The caller supplies the endpoint, model and credential environment variable. The study model name alone cannot guarantee an identical response.

### [corpus/pipeline/portable_utils.py](../corpus/pipeline/portable_utils.py)

- `receipt` Verify each file against the sealed run record before reading it. A correct filename is insufficient if the contents have changed.
- `prior` Reuse an accepted item only under matching parameters and identity. Changing the editor, prompt or program identifies a different run specification.

## Captions, continuation pages and optional figure search

### [corpus/pipeline/captions.py](../corpus/pipeline/captions.py)

- `caption` Present the existing caption, original page and exact crop together. Permit a request for another physical page of the same PDF to resolve a continuation.
- `validate` A retained caption must already exist. For recovered print, check that the cited page was actually available to the session. A generated description has different provenance.
- `enriched` Preserve caption_before and distinguish retained, recovered and generated text. A legend printed on another page does not move the figure or its coordinates.

### [corpus/pipeline/portable.py](../corpus/pipeline/portable.py)

- `figures` Inspect every placement, including those with existing text. A nonempty string can be a continuation notice or a caption copied from a neighboring figure.
- `replay` Reconstruct the same inspection sequence before accepting a caption. In particular, verify any extra PDF page used to establish a printed source.
- `finalize` Publish the enriched figures with the page records. Generated annotations remain distinct from the original Markdown used for evidence.

### [corpus/pipeline/figure_ocr.py](../corpus/pipeline/figure_ocr.py)

- `validate` Each region holds visible text, an uncertainty flag and crop-relative coordinates. A no_text reading has no regions. A partial reading can still contain useful words.
- `page_box` Project crop-relative coordinates back to their location on the page. Otherwise a highlighted search result would appear in the wrong place.
- `search_string` Remove uncertain regions from the auxiliary search string while retaining them in the reading ledger. The original graphic supplies the evidence for interpreting a diagram.

### [corpus/pipeline/figure_index.py](../corpus/pipeline/figure_index.py)

- `group` Read each distinct crop once and link all placements by digest. Equal file contents can have different names in a collection and a standalone document.
- `replay` Match each recorded request, view and answer to the finalized source assets. Refuse an apparently valid reading that belongs to a different crop.
- `export` Keep separate ledgers for readings, placement links and searchable text. Empty search strings are omitted while their source graphics remain available.

### [corpus/native/graphic_coverage.py](../corpus/native/graphic_coverage.py)

- `probe` Compare candidate words against the page and its effective caption. Agreement between two readers and a PDF word is a diagnostic for missing terms. It cannot establish medical correctness.
- `summarize` Report placement and unique-crop denominators separately. A common repeated image should not multiply the apparent number of independent observations.

## From BRINK rows to candidate questions

### [benchmark/resolve_brink.py](../benchmark/resolve_brink.py)

- `GuideLineKGIndex` Map each numbered unit back to a graph member. Page-based units retain their full digest. For a shortened publication key require a unique match to the numbered unit.
- `resolve` A graph edge may refer to a grade, an assertion, an entity or a property of the schema. Preserve the source ID and a reason for every rejected row so the initial denominator stays recoverable.
- `build` Study mode checks both inputs and the three deterministic output files. This is the boundary between the original BRINK export and the later graph audit.

### [benchmark/construct/kg.py](../benchmark/construct/kg.py)

- `KG` Keep the structured source text and the graph triples available side by side. They answer different questions about the original statement and the edges used to generate a task.
- `rule_kind` A rule connecting two graph edges may describe a statistical association within one statement. Graph depth alone cannot establish that two independent facts are necessary.
- `OCR` Use textual overlap to propose locations and flag conflicts. A candidate grade seen in running text can belong to a different table row, so acceptance still requires image review.
- `audit` Reconstruct the question, check the answer and grounding triples, then look for page support and conflicting statements. Carry each warning into the eligibility decision.

### [benchmark/construct/tasks.py](../benchmark/construct/tasks.py)

- `statement_id` Hash normalized text together with the document ID. A repeated statement can still support distinct tasks such as a class question and an evidence-level question.
- `build` All usable direction tasks pointed the same way. When an intervention is explicitly linked, ask for that target and preserve the derivation. Deduplicate again because a direct target task may now be identical.

### [benchmark/construct/multihop.py](../benchmark/construct/multihop.py)

- `collect` Search the full graph for statement pairs, keeping the source of each statement. These additional seeds are counted separately from BRINK.
- `build` A comparison needs two distinct settings. A bridge needs a shared intervention. Both designs require image review because lexical overlap can create an artificial link.

### [benchmark/construct/gaps.py](../benchmark/construct/gaps.py)

- `corpus` Construct the screening vocabulary from the OCR corpus and the graph labels. A spelling absent from both can still occur under a different name.
- `build` Generate provisional questions with a missing target or a missing pairing. A later bilingual probe and image controls decide whether the question can remain an abstention case.

### [benchmark/construct/common.py](../benchmark/construct/common.py)

- `LLMClient` Attach a stable request ID to all attempts at a job. Record each attempt separately so an interrupted call can be distinguished from an incorrect answer.
- `extract_json` Parse the model reply before checking its fields. A parseable object alone does not establish that the answer is valid for this task.

### [benchmark/construct/verbalize.py](../benchmark/construct/verbalize.py)

- `SYSTEM` Ask for two English questions about one fact. Keep the clinical conditions, strength and polarity aligned when changing the vocabulary for a patient.
- `load_style_examples` Read the clinician's improved examples from the private document. A change to this input changes actual model requests even if the system instruction stays the same.
- `user_payload` Keep evidence attached during drafting so the model can check what is answerable. The closed-book stage later builds a separate message from the question alone.
- `finalize` Recover formal grade answers from the graph and check entity phrases against the supplied evidence. This limits the model's authority to redefine the reference.

### [benchmark/construct/source_filter.py](../benchmark/construct/source_filter.py)

- `check_question` Reject source identifiers and direct answer clues that would allow a shortcut. Record softer indications separately so a reviewer can trace why a phrase was flagged.
- `apply` Evaluate both audiences for the same seed. A leak in either wording can invalidate the paired comparison.

### [benchmark/construct/filter_3llm.py](../benchmark/construct/filter_3llm.py)

- `closed_book_inputs` Reduce each candidate to its ID, audience and question before constructing any message. IDs and audience tags stay in the local join.
- `assert_isolated` Check the actual message list. This prevents a future serializer from giving the closed-book models a source page, reference or answer key.
- `grade_deterministic` Compare canonical grades directly where the task admits an exact check. Free-text equivalence requires the separate grader.
- `summarize` Three correct expert answers remove a question. Patient answers are measured separately. Incomplete grades must remain identifiable for the later eligibility check.

### [benchmark/construct/pipeline.py](../benchmark/construct/pipeline.py)

- `CONFIG` This fixed configuration identifies the verbalizer, the three closed-book models and the free-text grader. Each job also carries its seed and generation parameters.
- `assemble` Preserve a disposition for each task. A surviving answerable candidate still needs a fully graded panel and image support. A provisional gap follows the negative-control procedure.
- `main` Combine the three seed streams, draft both wordings and allow one source-filter repair. Use fresh requests for the closed-book checks and retain the original graph provenance.

### [benchmark/construct/figure_seeds.py](../benchmark/construct/figure_seeds.py)

- `main_statement_ids` Exclude statements already used by the main task stream, including its extra multi-statement candidates, before seeking figure-specific tasks.
- `screen` A figure heading suggests a visual source. The assertion might instead come from nearby prose, so the final review must locate an actual graphical region.
- `select` Rank eligible statements before inspecting any model answers. Send up to three alternatives per page through the same language and difficulty filters.
- `assemble` Keep the first surviving option for a page. Report its original rank so a fallback remains visible even when only one question is retained.

## From candidate review to the locked split

### [benchmark/verification/read.py](../benchmark/verification/read.py)

- `resolve` Convert graph page references to canonical placements before obtaining the images. Keep the identity of the physical page separate from its printed label.
- `locations` Map proposed normalized rectangles to page pixels and require enough context to inspect the requested evidence. Store the source image hash with each region.
- `positive` Require three graded answers per audience and one family. A first model proposes evidence and grading criteria. A second checks the full selected pages and exact crops before accepting both wordings.
- `publish` Preserve the result associated with this candidate. Downstream joins verify that candidate and review belong together.

### [benchmark/verification/gaps.py](../benchmark/verification/gaps.py)

- `alias_lists` A bilingual expansion helps catch synonyms. The aliases are additional search terms and cannot establish that an intervention is absent.
- `build` Combine available readings by page image, including the captions in the selected edition. Check the expected page and image counts before relying on zero hits.
- `probe` Include both the highest-ranked pages for the clinical setting and every page matching the target. An intervention hit can veto a putative gap.
- `check` Ask the two readers whether the question is coherent and unanswered on the controls. Abstention applies only to this corpus and its verification procedure.

### [benchmark/verification/rescan.py](../benchmark/verification/rescan.py)

- `check_edition` Reuse the registered terms on the page edition used at allocation. A newly detected hit can veto a provisional gap. This scan cannot introduce a replacement question.

### [benchmark/construct/split.py](../benchmark/construct/split.py)

- `decision` Bind each disposition to its candidate and technical review. Retain invalid review formats as explicit failures so the denominator still includes them.
- `duplicate_filter` Compare both normalized wordings in seeded order. If either matches a retained question, discard the entire pair to preserve its unit of analysis.
- `allocate` Place a whole family at once. Minimize imbalance in positives, gaps, multiple statements, visual evidence and family counts using exact fractions and seeded ties. Never consult system scores.
- `expand` Assign distinct opaque IDs to expert and patient wording while preserving one seed, verification record and family. The pair is the counting unit.
- `validate` Guard against shared families, statements, document IDs, image digests, seeds and normalized questions across splits. Also require matching evidence within each pair.
- `lock_stage` Refuse a second publication over existing files. Hash both partitions, the evidence and decision ledgers, the catalog and the registered method before releasing the split.

### [infra/replay_questions.py](../infra/replay_questions.py)

- `verify_attempts` Reconstruct each request including its retry allowance before consuming the archived reply. A matching request ID alone could conceal a changed prompt.
- `partition` Use the database snapshot from the original allocation to reconstruct the split in a temporary directory. The active database and locked files remain untouched.
