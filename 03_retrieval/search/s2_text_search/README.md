# S2 · Slides 16–19 · Experiment 2A · Text and table search

Search units come from the corpus database (`shared/corpus.py`): the whole page (`section_path` joined with ` > `, then `content_md`) and chunks of at most 1,200 characters that never cross a page, start fresh at each heading and keep HTML tables intact.

| Method | Unit | Code |
|---|---|---|
| BM25 raw | page, chunk | `s1_search_models/bm25.py` |
| BM25 DE → EN | page, chunk (English projection of German passages) | `translate_corpus.py`, `contextual_prefix.py` |
| BM25 + context | chunk with generated prefix | `contextual_prefix.py` |
| Text embedding (dense, late) | page, chunk, chunk with prefix | `text_embedding_channel.py` |
| Image embedding | whole page image | `s3_figure_search/` |
| UMLS concept search | page (concepts in text, tables, captions, lettering) | `../s5_umls_concept_search/` |

**Contextual prefix.** Qwen4-35B-A3B writes one or two sentences per chunk from the section path, all chunks of the page and up to 4,000 characters of the neighbouring pages. The prefix replaces the section path in front of the chunk. It is a search aid only and never answer evidence. Adapted from Anthropic's Contextual Retrieval.

**Corpus translation.** Only documents labelled `de` or `mixed` are translated; English units are copied unchanged. Numbers, comparison signs, HTML and Markdown structure are checked after translation; a damaged passage falls back to the original. The translation is used only by the three `bm25_en_*` channels; queries stay unchanged.

Fixed settings (P2): temperature 0, seed 20261213, at most 8,192 output tokens, release `qwen/qwen4-35b-a3b-20261203`, reasoning disabled, at most four transport attempts per call, one formal repair for context. Replies are cached by content; a cap of zero calls replays the cache only.

## Study records

The stored study runs of this experiment are in `records/`. See [`../RECORDS.md`](../RECORDS.md) for what each file holds.
