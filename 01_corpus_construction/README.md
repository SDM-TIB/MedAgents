# Step 1 · Corpus

Folders follow the slide order. Each folder holds the code, prompts and tables of one slide. All model names and pinned revisions for Step 1 live in `models.json`.

| Folder | Slide | Content |
|---|---:|---|
| `s1_split_dedup/` | 2 | Splitting and deduplication |
| `s2_document_families/` | 3 | Document families against data leakage |
| `s3_ocr_three_readers/` | 4 | Reading pages with three OCR models |
| `s4_vlm_merge/` | 6 | How the VLM merges each page |
| `s5_corpus_structure/` | 7–8 | Corpus data structure, with an example page |
| [Question set](../02_benchmark_construction/) | 9–14 | Building the question set: four sources, six stages |

## Study records

Every folder has a `records/` subfolder with the stored study runs of its experiment: input trace and result trace. [RECORDS.md](RECORDS.md) lists them per slide and says which files hold protected text.
