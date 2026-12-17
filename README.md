# CardioCite

**[Live demo](https://cardiocite-492516556185.europe-west3.run.app/)** · [Reproduce the results](docs/reproduce.md) · [Choose your own model](demo/desktop/README.md) · [Inspect the benchmark](02_benchmark_construction/)

CardioCite studies how a question's wording affects retrieval and citation of cardiology guideline pages. The benchmark links clinician and patient formulations through a shared seed. The software compares text and image retrieval, exposes the pages to a tool-using assistant and measures which reference pages survive into its answer.

For research use only. Check statements against the original pages. Keep identifying and patient information out of the demo and issue tracker. See [demo services and privacy](demo/README.md) before use. The archived experiments use the configurations recorded in their protocols.

## Start here

Open [audit.html](demo/audit/audit.html) from a local checkout. Select a pair, change the retrieval budget and compare the two rankings. No server, API key or GPU is required.

To replay the public analyses with Python 3.12 from the repository root, run

```sh
python3 reproduce.py --out build/review
```

The command checks protocol fingerprints, recomputes 1,344 question–method rankings from stored components, compares paired counts and citation data, and recounts archived correctness decisions. It makes no model calls. See [the full workflow](docs/reproduce.md) for heatmaps, uncertainty estimates, tests and what requires access to the corpus.

To run the assistant with your own vision and tool-calling model, use [Docker Desktop](demo/desktop/README.md). Local Ollama, OpenRouter and compatible Chat Completions services are supported. The desktop example includes a small open excerpt. The [cloud deployment](demo/cloud/) is optional.

## Research materials

| Stage | Contents |
|---|---|
| [01 Corpus construction](01_corpus_construction/) | Deduplication, document families, three OCR readers, multimodal reconciliation and page schema |
| [02 Benchmark construction](02_benchmark_construction/) | BRINK sources, question generation, filtering, evidence, splits and exploratory difficulty labels |
| [03 Retrieval](03_retrieval/) | Search models, ranking fusion, development selection, test rankings and heatmaps |
| [04 CardioCite](04_cardiocite/) | Model selection, harness, tools, audience skills and context experiments |
| [05 Evaluation](05_evaluation/) | Answer records, scoring, paired analyses, errors and figure data |

See the [study guide](docs/study.md), [record inventory](RECORDS.md) and [figure data](05_evaluation/figures/).

## Reuse and citation

Project code is covered by [Apache 2.0](LICENSE). See [data permissions](LICENSE-DATA) and [open excerpt attribution](docs/OA-rights.tsv) before reuse. Full guideline PDFs, protected page images, private traces, service credentials and the operational index are excluded. The BRINK archive retains its upstream terms.

Use [CITATION.cff](CITATION.cff) and include the commit identifier. To report a reproducibility issue, include the command, commit and relevant question ID in [Issues](https://github.com/SDM-TIB/MedAgents/issues). Omit credentials and restricted content.
