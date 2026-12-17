# Figure lettering for retrieval only

Version 1.0, 13 December 2026 UTC. Supplement to the caption edition, defined before the first development ranking. A review of a two-panel figure prompted this addition. A source-only inspection confirmed that the same label can occur in two figures in the same document but enter the editor transcript for only one. Neither the benchmark nor any ranking was an input to this decision.

## Reading

Read each distinct lossless crop digest once, in sorted order. Use the complete list, including photos and small symbols. Source bindings are the existing PNG, the enlarged corresponding region of the original single-page PDF and the existing full WebP for orientation. Reuse readings across placements only when the page image, crop geometry and PDF packet also agree. Captions, prior OCR, question text, reference answers and system outputs are withheld. The English instruction in corpus/pipeline/figure_ocr.txt is fixed. The study model is gpt-6.3-astra with low reasoning effort and at most 100 simultaneous isolated sessions. An independent implementation may use the same prompts via a multimodal Chat Completions endpoint.

Keep verbatim labels and approximate region boxes normalized to the crop. Maximum five optional in-crop zoom requests and two structural corrections. Keep the first structurally acceptable reading. Preserve failed attempts separately and resume pending items only. An unlabelled graphic has an explicit no_text record. Uncertain blocks are retained but excluded from indexing. A report of no text is a model judgment, not a proof of absence. Do not infer edges, legend mappings, clinical recommendations or missing panels. Never concatenate boxes into source evidence. Each accepted entry must replay against the image digests, crop pixels, prompts and recorded model decisions. Keep model version, settings, prompt hash and per-placement page coordinates. Check samples against the source before use.

## Isolation

The output is a private sidecar, keyed by crop SHA-256 and linked to every original placement. It may return page and figure identifiers to a search component. The text is excluded from page_ocr, content_md, captions, snippets, answer prompts, image judgments, references, gap controls, the primary P2 search and its selection. The original figure and page remain the evidence. No lines of an algorithm or scores inferred from a diagram are reproduced as medical advice.

If compared, use a separate descriptive analysis on development data only. Compare the frozen search alone to that search with one extra lexical graphic ranking (Okapi BM25 and equal reciprocal rank fusion with constant 60), and to the same addition using only existing editor figure_text. Include the individual lexical channels for diagnosis. Use identical top ten unique page-image budgets. Count a page once across repeated crop placements. Report paired recall changes, distinct question counts and limitations, including whether the 80% overlap rule finds an explicit editor block on the target graphic. No tuning or promotion based on these secondary results. The primary study remains fixed.

