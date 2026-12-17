# S5 · Corpus database, captions and figure transcription

> Run the study commands below from the prepared study directory. See the [reproduction guide](../../docs/reproduce.md).

Slides 7–8. S5 turns the S4 page sessions into the four-table SQLite corpus: `families`, `documents`, `pages` and `page_ocr`. It calls no model until the caption step, and replays every stored decision before it publishes anything.

## Order

| Step | Command | Result |
|---|---|---|
| 1 | `python -m step1.s5_corpus_structure.step1_build_database` | Replays all 2,392 S4 sessions from their receipts. Writes one `page_ocr` row per placement (2,415). Edition `CC-astra-native-v1`. |
| 2 | `python -m step1.s5_corpus_structure.step2_add_figure_text` | Inserts the text the model wrote into figure blocks as separate `figure_text` blocks. All other blocks stay unchanged. Edition `CC-astra-native-v1.1`. |
| 3 | `python -m step1.s5_corpus_structure.step3_activate` | Installs v1.1 as `build/corpus/corpus.sqlite`. The previous file is archived by its digest. |
| 4 | `python -m step1.s5_corpus_structure.step4_run_captions` | One model session per figure placement (631). Keeps, recovers or writes the caption. Stores every request, response and decision. |
| 5 | `python -m step1.s5_corpus_structure.step5_publish_captions` | Replays every caption decision without a model and writes the caption edition. Only `page_ocr.figures` changes (`caption`, `caption_origin`, `kind`). Edition `CC-astra-native-v1.1/captions-1`. |
| 6 | `python -m step1.s5_corpus_structure.step6_check_and_install_captions` | Checks the caption edition offline against its parent and the visual spot-check samples. With `--install <run>` it becomes `build/corpus/corpus.sqlite`. |
| 7 | `python -m step1.s5_corpus_structure.step7_run_figure_transcription` | One model session per distinct figure crop (625). Transcribes the printed text with positions. |
| 8 | `python -m step1.s5_corpus_structure.step8_publish_figure_transcription` | Replays every transcription without a model and writes the search-only figure-text edition. `corpus.sqlite` is not changed. |

`section_path` is the list of printed headings that the model read on the page itself. It is passed through unchanged, and no heading is inherited from another page.

## Files

| File | Role |
|---|---|
| `step1_build_database.py` | Replay and edition v1 |
| `step2_add_figure_text.py` | Edition v1.1 |
| `step3_activate.py` | Activation |
| `export_markdown.py` | Places figure links into the page Markdown, one row per placement |
| `lib/records.py` | Locations, sealed run artifacts, database and page checks |
| `schema.sql` | Schema of the four tables |
| `generate_captions.py`, `caption_prompt.txt` | Caption logic and prompt for one figure (`step1/models.json` → `captions`) |
| `step4_run_captions.py`, `step5_publish_captions.py`, `step6_check_and_install_captions.py` | Caption batch, replay and edition, offline check and activation |
| `transcribe_figures.py`, `figure_transcription_prompt.txt` | Transcription logic and prompt for one figure (`step1/models.json` → `figure_transcription`) |
| `step7_run_figure_transcription.py`, `step8_publish_figure_transcription.py` | Transcription batch, replay and search-only edition |
| `lib/session.py` | One model turn with stored request and response; binds the prompts to the study protocol locks |
| `example/` | One open-access page (CC BY 4.0) as it leaves step 1 |

Steps 1–3, 5, 6 (check) and 8 call no model. Replayed against the stored study sessions they reproduce the study files byte for byte: `corpus.sqlite`, `page_ocr.jsonl`, `lineage.jsonl` and `summary.json` of the caption edition, `checks.json` and `cases.json` of the caption check, and `readings.jsonl`, `search.jsonl`, `placements.jsonl`, `lineage.jsonl` and `summary.json` of the figure-text edition. Steps 4 and 7 call the model and were not rerun. In the study they ran through a local CLI client with up to 100 parallel sessions; here they call any OpenAI-compatible endpoint one figure at a time (`core/llm.py`). The prompts are bound to the study locks `protocols/captions.sha256` and `protocols/figure-ocr.sha256` by digest.

## Study records

`records/` holds the stored runs of all editions, all 631 caption sessions and all 625 transcription sessions. See [../RECORDS.md](../RECORDS.md).
