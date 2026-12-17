# S3 · Three Independent OCR Readers

> Run the study commands below from the prepared study directory. See the [reproduction guide](../../docs/reproduce.md).

Runs three pinned open-weight OCR models on each unique page image (configured in `step1/models.json`):

- **Chandra OCR 2** (`datalab-to/chandra-ocr-2`)
- **MinerU2.5-Pro** (`opendatalab/MinerU2.5-Pro-2605-1.2B`)
- **PaddleOCR-VL-1.6** (`PaddlePaddle/PaddleOCR-VL-1.6`) with **PP-DocLayoutV3**

## Structure

- **`run_ocr.py`** — High-level entry point that runs all three readers locally and normalizes their outputs into a shared block schema.
- **`lib/`** — Low-level helpers (`engines.py` for vLLM inference, `blocks.py` for normalization and reconciliation, `otsl_tables.py` for OTSL-to-HTML table decoding).
- **`requirements-gpu.txt`**, **`setup_ocr.sh`** — Local GPU environment setup.

## Usage

```bash
python -m step1.s3_ocr_three_readers.run_ocr --work build/corpus --reader all
```

## Study records

`records/` holds the raw output of all three readers for the 2,392 pages and the normalized blocks. See [../RECORDS.md](../RECORDS.md).
