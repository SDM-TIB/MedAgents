# Inspect an open cardiology source offline

This small example searches two adjacent passages in a published abstract and opens the corresponding regions in a genuine PDF text crop. It works independently of the 230-document research corpus. The demonstration does not enter the benchmark, model selection, retrieval index or reported scores. It performs no inference and provides no clinical guidance.

## Run

From a writable checkout, use Python 3.12 or later. The ordinary demonstration uses only the standard library. The source inspection below is optional.

```sh
python -m demo
python -m demo document --open 2
python -m demo "post processing"
python -m demo "unrelated" --json
```

The first command opens passage A2 in the terminal. The second matches both passages and selects the second hit. A1 is explicitly marked as a fragment. A query without matching words opens no passage. Ranking counts distinct common lowercase ASCII letter or digit tokens and resolves ties in printed order. A match establishes only that the words appear in the excerpt.

Each successful command writes a fresh private `runs/demo-search-*/` directory with `results.json`, `evidence.html` and `manifest.json`. Open the printed local file link to search and switch the highlight. The page embeds the crop, works offline and makes no service calls. Its article and license links lead to external sites only when selected. The CLI records its query locally. Use non-sensitive search terms.

A minimal copy needs only [the demo package](../demo/), [the two open assets](../corpus/sample_oa/) and [the rights register](OA-rights.tsv) at their existing relative paths. Git, credentials, the protected sources, the study questions and the remaining project packages are unnecessary. The manifest includes input and output hashes, the Git commit when available, local runtime, platform and parameters. The seed and model revision are null because the search is deterministic and model-free.

## Attribution and permitted scope

The [publisher’s article and rights statement](https://link.springer.com/article/10.1186/s12968-020-00607-1) identify Christopher M. Kramer, Jörg Barkhausen, Chiara Bucciarelli-Ducci, Scott D. Flamm, Raymond J. Kim and Eike Nagel as the authors. Their 2020 protocol update appeared in *Journal of Cardiovascular Magnetic Resonance*, volume 22, article 17, on 24 February 2020. The persistent link is [DOI 10.1186/s12968-020-00607-1](https://doi.org/10.1186/s12968-020-00607-1).

© The Author(s). 2020. The included text and its rendering are shared under [Creative Commons Attribution 4.0 International](https://creativecommons.org/licenses/by/4.0/) ([legal code](https://creativecommons.org/licenses/by/4.0/legalcode.en)). Keep the credit, source, copyright and license links with redistributions and identify further changes. No endorsement is implied. The repository [code license](../LICENSE) applies separately.

The excerpt contains the last two printed lines of the first abstract paragraph. We selected 19 whitespace-separated words, rendered that text-only rectangle, joined one line break for search and added local labels and optional overlays. The wording and order are unchanged. The crop excludes logos, third-party illustrations, references, tables and any patient information. The article's open license does not establish permission for any other corpus document. The checked scope and transformations are recorded individually in [OA-rights.tsv](OA-rights.tsv).

## Reproduce the evidence

Read the exact [publisher PDF](https://link.springer.com/content/pdf/10.1186/s12968-020-00607-1.pdf) from an existing file or explicitly request one public download with the second command. Use the repository's [locked environment](../uv.lock), which pins PyMuPDF 2.2. The fetch option holds the original PDF in memory. Both commands keep the shipped example intact.

```sh
python -m demo.rebuild --pdf /path/to/publisher-copy.pdf
python -m demo.rebuild --fetch
```

Reconstruction requires the exact source digest, title, six author names, license URL and a region without embedded figures. The source location is PDF index 0, the first PDF sheet. The printed page label is unrecorded. The rectangle in PyMuPDF points is `[60, 337, 532, 361]`, top left origin. Rendering at four pixels per point produces a 1,888 × 96 RGB image without annotations. Each excerpt's word rectangles are grouped by printed line. After subtracting the clip origin and scaling, lower bounds round down and upper bounds round up. The resulting zero-based half-open pixel boxes are in [abstract.json](../corpus/sample_oa/abstract.json). A2 crosses a line break and therefore has two boxes.

The rebuild compares the extracted text, boxes, RGB samples and serialized PNG byte for byte, then stores a fresh copy under `runs/demo-rebuild-*/`. A changed upstream file or renderer mismatch stops the comparison. The following SHA-256 values were checked on 13 December 2026.

| Object | SHA-256 |
| --- | --- |
| Publisher PDF | `94d361a802cef626a792c6064aa6e35e84cb7987b0eae520f40d374186d82c62` |
| Contiguous RGB samples | `e178608144048d03c2d943c9809771aa148420ea1cd20330084d933167a3a511` |
| [abstract.png](../corpus/sample_oa/abstract.png) | `b5ae9beb8577ce2108adb8aebb9c64f2161b615b8173ae81e74320d56818ff01` |
| [abstract.json](../corpus/sample_oa/abstract.json) | `3edf83fa1c2be5f440cef45099c3c41c8cde5539943da4e91fb1512b30a2d35d` |
| [OA-rights.tsv](OA-rights.tsv) | `d5115d324cb6e8002f6ad637b48885465087a811520e6fea945dae6fa5174421` |
| Default `python -m demo --json` stdout, UTF-8 with final LF | `c8c38fc8fa7c04637a239369bb6a6262de853a7659891d7c50c078e9ce2021d3` |

## Offline regression checks

```sh
python -m unittest discover -s demo/tests -v
```

The tests run a minimal isolated copy with Python site packages disabled, compare repeated outputs, verify attribution, exercise ties and empty results, reject altered assets and check input escaping. Where Node is installed, an additional local JavaScript test exercises selection, the two-part highlight and the empty state. A browser and a network connection are unnecessary for these tests.
