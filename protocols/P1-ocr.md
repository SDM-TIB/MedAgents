# Page recognition protocol, first execution

Unit of work: one exact input WebP SHA-256, with every original page occurrence retained separately. The input inventory is immutable. No content re-rendered from a PDF replaces a source WebP. The reference corpus includes 2,392 unique hashes. Use deterministic hash ordering, random seed 20261213, one CUDA worker per engine and a pinned snapshot for each model. Installations, model revisions, worker code, execution exceptions and raw per-image outputs are retained under private run directories. Failed transfers and setup attempts do not count as OCR.

* Chandra OCR 2 uses the official English OCR layout instruction from chandra-ocr 0.3.0. Coordinates are normalized to 0–1000, output HTML. Model card https://huggingface.co/datalab-to/chandra-ocr-2
* MinerU2.5-Pro-2605-1.2B uses two-step extraction with image analysis. Coordinates are fractional, not pixels. Model card https://huggingface.co/opendatalab/MinerU2.5-Pro-2605-1.2B
* PaddleOCR-VL-1.6 segments with PP-DocLayoutV3, then recognizes text, tables, equations and chart regions with task-specific prompts. Detector threshold 0.45. Report whole-page fallback and skipped illustrations. This is a custom CUDA pipeline, not the reference PaddleX pipeline. Model cards https://huggingface.co/PaddlePaddle/PaddleOCR-VL-1.6 and https://huggingface.co/PaddlePaddle/PP-DocLayoutV3_safetensors

A controller verifies each image hash before recognition and checks the requested digest again at ingestion. A retry may resume uncompleted hashes only. Different engines are never pooled as additional pages. No CPU fallback. A channel producing a row does not establish accuracy. Truncations, empty outputs and alignment warnings are review flags. Vision reconciliation can start only for hashes with all three outputs and the original image available. The final reconciliation protocol and output validation must be frozen before merging.

Device memory, batches, dependency repairs and failed runs belong to the execution record. Changes in method require an explicit deviation entry. A code repair cannot be used to replace an inconvenient result.
