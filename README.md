# MedAgents · CardioCite

CardioCite pairs English questions about cardiology documents with evidence on the original pages. Each underlying question has two wordings, one for a clinician and one for a patient. A separate set asks about information the collection does not supply. The intended response to those questions is abstention.

**Research software.** The [frozen development search](retrieval/FROZEN.yaml) reached 92.68% mean recall at ten across 82 answerable formulations. It retrieved every required image for 74 of them. The [aggregate tables](paper/tables/) distinguish development from the locked test. Each of the 14 test conditions retains all 114 formulations, including missing judgments and technical failures.

**Measurement limitation.** The automated factual check failed synthetic controls before the locked evaluation. Read the [diagnostic counts](paper/diagnostics.json) alongside every content and strict score. The counts describe how the software behaved. They cannot establish a ranking by factual accuracy. Page overlap measures which recorded pages a response cited. Other pages can be valid, and a matching page need not support a claim. Independent clinical review is pending.

**Split access.** During offline verification a [local integrity check](protocols/DEVIATIONS.md) parsed both locked splits before the test plan was pinned. It reported no questions or model outcomes. Only development results informed selection. The custodian check is now separate from the public tests.

## Try the open example

Run `python3 -m demo.export` with Python 3.12 or later and open the printed `index.html`. Search two passages and inspect their locations on the original page. This independent example requires no private data, model or network. Its [quick start](demo/README.md) explains the lexical search, provenance and limits. It demonstrates the evidence link only.

## Start here

| To understand | Open |
|---|---|
| How 204 source PDFs became 230 document records | [Catalog and identities](docs/FAIR.md) · [Segment boundaries](corpus/segments.csv) · [Database schema](corpus/schema.sql) |
| How the three OCR readings, PDF words and page image are combined | [Portable pipeline](docs/portable.md) · [Validation and limitations](docs/corpus-validation.md) |
| How captions and diagram labels are handled | [Caption procedure](docs/portable.md#method) · [Optional figure index](docs/figure-index.md) |
| Which questions came from BRINK and why others were added | [Question construction and counts](benchmark/construct/README.md) |
| Which models and instructions each stage uses | [Prompt register](docs/step1-prompts.md) · [English code notes](docs/step1-code.md) |
| How to check each of the five steps | [Reproduction guide](docs/reproduction.md) · [Registered run sequence](docs/study.md) · [Paper tables](paper/README.md) |
| Which material can be shared | [Rights and access](docs/RIGHTS.md) · [Open example](docs/OA-demo.md) · [Release checks](docs/release-check.md) |

## What was prepared

The 230 documents belong to 40 families. They contain 2,415 page placements backed by 2,392 different WebP files. Each image was read by three OCR engines. The page editor reconciled these readings with the original image, the PDF and any positioned PDF words. A separate pass checked all 631 figure placements. The database preserves the origin of each caption, including 182 generated descriptions. Search-only figure text never substitutes for the image as evidence.

The benchmark covers 18 families, nine per split. No family crosses the boundary. All 40 families remain in the corpus. Counts are in question pairs, so a change of wording never doubles the sample size.

| Origin | Development | Test | Total |
|---|---:|---:|---:|
| BRINK | 26 | 31 | 57 |
| Additional two-statement questions | 7 | 8 | 15 |
| Additional figure questions | 8 | 8 | 16 |
| Targeted gaps | 10 | 10 | 20 |
| **Question pairs** | **51** | **57** | **108** |

The 88 answerable pairs point to 90 distinct page images. The 20 gap pairs have no positive evidence region. [The lock](benchmark/LOCK.sha256) binds both partitions, the evidence and decision tables, the catalog and the study protocols. Do not select or tune a system on the held-out questions.

## Verify the checkout offline

Use Linux, Python 3.12, Git, Make, uv and Bubblewrap (`bwrap`) with user namespaces enabled. Run `make setup-tests` in the project root. It installs the [locked environment](uv.lock) and a separate [sandbox environment](agent/harness/requirements-sandbox.txt) for the scripted harness. With a populated uv cache, `UV_OFFLINE=1 make setup-tests` works offline. A first installation can require a package registry. The corpus image-tool checks also use Pillow in the system interpreter at `/usr/bin/python3`. Node.js enables the demonstration script tests. The PDF checks require a local TeX installation. The public checks below work in a freshly extracted ZIP without repository history.

```sh
make check-study
make check-paper
.venv/bin/python -m paper check --out paper
make check-offline
# Authorized benchmark custodians only
make check-step1
make step1-code
```

The first four commands verify software locks, exercise fictional study and reporting examples, check the aggregate files and run the offline suite. The [GPU worker tests](retrieval/gpu/README.md#offline-tests) use synthetic images by default. Only the private step 1 check verifies the withheld files and inspects the actual questions to check pairing and split integrity. The final command writes a reading copy with inline English comments and the exact fixed prompts under `build/step1/annotated/`. It checks that comments preserve the original Python program.

Authorized custodians can also [verify the private evidence chain](docs/reproduction.md#verify-the-private-evidence-chain) from each aggregate table to its recorded runs, answer claims, page images and original PDF positions.

## Reproduce the preparation

**With your own PDFs**, follow the [portable instructions](docs/portable.md#run-on-your-own-pdfs). The three OCR readers require CUDA. The page and caption passes take a configurable multimodal Chat Completions endpoint. `make corpus-release` builds the code-only distribution separately from the study workspace.

**With authorized study materials**, follow the [BRINK workflow](benchmark/construct/README.md#reproduce-the-question-set). The offline replay uses recorded replies to check the exact inputs, question decisions and final digests. A fresh call to a hosted model may produce a different answer even with the same seed.

The private experiment log records the preparation. The [software export](docs/study-release.md) omits this working log. The [software license](LICENSE) and [data notice](docs/corpus-data-notice.txt) cover separate materials. The working checkout contains restricted benchmark information. Publish only separately reviewed exports.
