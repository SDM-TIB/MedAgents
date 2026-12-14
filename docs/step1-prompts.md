# Step 1 prompts and model assignments

Run `make step1-code` from the repository root to extract the eleven instruction and schema files into `build/step1/annotated/prompts/`. The [extractor](../infra/step1_notes.py) reads fixed strings directly from their definitions. The generated manifest records the SHA-256 of every file. The study inputs, examples and provider replies stay outside the reading copy.

## Document preparation

| Task | Study model | Fixed instruction or template | Input specific to the request |
|---|---|---|---|
| Page reading | Chandra OCR 2 | `OCR_LAYOUT_PROMPT` from the [pinned environment](../corpus/pipeline/requirements-gpu.txt) | Scaled page image |
| Page reading | MinerU2.5-Pro | `MinerUClient.batch_two_step_extract` in the pinned package | Page image and model-selected regions |
| Page reading | PaddleOCR-VL-1.6 with PP-DocLayoutV3 | [Region prompts](../corpus/pipeline/gpu_ocr.py#L59) for OCR, tables, formulas, charts and seals | Detected regions and their types |
| Page reconciliation | `gpt-6.3-astra`, low | [merge.txt](../corpus/pipeline/merge.txt) and [schema-example.txt](../corpus/pipeline/schema-example.txt) | Page image, PDF words with positions, three OCR readings and optional detail views |
| Caption review | `gpt-6.3-astra`, low | [caption.txt](../corpus/pipeline/caption.txt) | Page, crop, prior caption and requested views of the same PDF |
| Optional graphic text | `gpt-6.3-astra`, low | [figure_ocr.txt](../corpus/pipeline/figure_ocr.txt) | Crop, magnified PDF view and full page for orientation |

[models.json](../corpus/pipeline/models.json) pins weights. [gpu_ocr.py](../corpus/pipeline/gpu_ocr.py) selects the OCR processor and generation settings. The portable [page prompt builder](../corpus/pipeline/merge.py), [caption session](../corpus/pipeline/captions.py) and [figure reader](../corpus/pipeline/figure_ocr.py) preserve how views are added. To use an OpenAI-compatible multimodal service, follow [the endpoint instructions](portable.md#run-on-your-own-pdfs). A changed endpoint or model is a new acquisition. Record its identity.

## Question formation and technical review

| Stage | Requested model | Fixed prompt in the source | Extracted file |
|---|---|---|---|
| Expert and patient wordings, including repair | `deepseek/deepseek-v4.1-flash-1017` | [SYSTEM](../benchmark/construct/verbalize.py#L21) | `verbalize.txt` |
| Closed-book difficulty check | `z-ai/glm-5.3-flash`, `nvidia/nemotron-3.5-lightning`, `minimax/minimax-m3.1-flash` | [CB_SYSTEM](../benchmark/construct/filter_3llm.py#L23) | `closed-book.txt` |
| Free-text grading | `tencent/hy4-flash` | [JUDGE_SYSTEM](../benchmark/construct/filter_3llm.py#L26) | `grade.txt` |
| Page evidence and proposed criteria | `bytedance-seed/seed-2-1-turbo` | [LOCATOR](../benchmark/verification/read.py#L29) | `locate.txt` |
| Second page and crop review | `z-ai/glm-5.3-flash` | [READER](../benchmark/verification/read.py#L33) | `review.txt` |
| Bilingual target and setting aliases | `bytedance-seed/seed-2-1-turbo` | [ALIASES](../benchmark/verification/gaps.py#L21) | `aliases.txt` |
| Control-page review for provisional gaps | Both image readers | [AUDIT](../benchmark/verification/gaps.py#L22) | `gap-audit.txt` |

The [question configuration](../benchmark/construct/pipeline.py#L28) and [figure configuration](../benchmark/construct/figure_seeds.py) identify parameters and request limits. The [verification code](../benchmark/verification/read.py) fixes the two reader roles. The same GLM model participates in the difficulty check and the second technical reading. Its two roles do not provide independent human validation.

### What changes from one request to the next

1. [Drafting](../benchmark/construct/verbalize.py#L84) uses the task, source statements and structured targets. The clinician supplied five examples with original wording, improved wording and an answer. These are private style inputs. The example loader returns an empty list if the document is missing. Such a run cannot reproduce the study prompts.
2. [Source filtering](../benchmark/construct/source_filter.py) is deterministic. A repair request includes the previous wording and specific violations. A second failure excludes the task.
3. [Closed-book checks](../benchmark/construct/filter_3llm.py#L41) expose only the fixed instruction and the question. Formal grades use a deterministic comparison. The free-text grader sees the reference and the proposed answer.
4. [Image review](../benchmark/verification/read.py#L203) uses the proposed questions, answers, original pages and criteria. The second reader also sees exact crops. The [gap path](../benchmark/verification/gaps.py#L178) supplies selected control images.
5. [Offline replay](../infra/replay_questions.py) compares reconstructed question-generation requests to archived requests before accepting the stored replies. It verifies the recorded image decisions by hash. It cannot certify the medical correctness of those decisions.
