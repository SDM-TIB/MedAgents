# S4 · Merging each page with the VLM

> Run the study commands below from the prepared study directory. See the [reproduction guide](../../docs/reproduce.md).

Slide 6. For each of the 2,392 distinct page images, one model session reads the page image, the original PDF page, the embedded PDF words with their positions, and the three OCR readings from S3. The session returns an edit program over the OCR blocks. The model is set in `step1/models.json` → `vlm_merge` (GPT-6.3 Astra, reasoning effort low).

| Step | Command | Result |
|---|---|---|
| 1 | `python -m step1.s4_vlm_merge.prepare_packets` | One packet per page: one-page PDF (verified against the catalogued pixels and words) and `words.json` |
| 2 | `python -m step1.s4_vlm_merge.merge_pages` | One session per page, with all requests, responses, tool calls and the final program stored as receipts |

## The session

- The prompt is `prompt.txt` plus the format example `schema_example.txt`, followed by the PDF words with rounded positions and the OCR blocks: C Chandra, M MinerU, P PaddleOCR-VL. Image 1 is the page.
- The model may answer with a tool request instead of the final program:
  - `{"tool":"crop","box":[…]}` renders that region of the PDF page sharply.
  - `{"tool":"bash","command":"…"}` runs a command on a copy of the page files. The command runs in a sandbox without network (`lib/sandbox.py`, bubblewrap).

  The result image is attached, and the whole prompt is sent again.
- A session allows at most 7 tool requests and 2 format repairs. After the 7th tool request, or after the first repair, only the final program is accepted.
- The final program has eight fields: `base, order, changes, section_path, printed_page, figures, blank, uncertainties`. It is applied deterministically to the OCR blocks (`s3 lib/blocks.reconcile`), and figures are cut from the original pixels.

`protocols/P1-native-repo.sha256` pins the method files. `merge_pages.py` refuses to start if one of them has changed.

In the study, the model ran through a local CLI client. Here it is called through any OpenAI-compatible endpoint (`core/llm.py`). The prompt, images, tools, limits and validation are the same. The hidden system prompt of the original client cannot be reproduced.

## Study records

`records/` holds the page packets and all 2,392 stored sessions with requests, responses, tool calls and edit programs. See [../RECORDS.md](../RECORDS.md).
