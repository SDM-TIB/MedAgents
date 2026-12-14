# Corpus edition and validation

The catalog has 230 document sequences in 40 families. A placement is a page in a particular document, at a particular physical page index. Identical images can occur more than once. We processed 2,392 distinct page images and exported 2,415 placements. Each of the three OCR engines produced a record for each image, giving 7,176 records. PDF extraction supplied positioned words on 2,113 images and an empty array on 279. The coordinates of 76 rotated pages were mapped to the displayed page. A missing PDF text layer does not establish a transcription error.

## What the two passes preserve

The page editor received one page image, the native words with positions and indexed alternatives from the three OCRs. It had access to the page PDF, full coordinates, complete engine records and high-resolution views. A page edit program specifies a base, a reading order and changes. The model chose how to resolve disagreements. A recorded request is evidence that data were available. It cannot establish that the model examined each field.

The second pass saw the full page, exact crop and prior caption. It could request any physical page in the same document. We checked 631 figure placements on 482 pages, covering 625 different crop files. All original caption fields remain accessible as `caption_before`. Source-page numbers are one-based PDF indices. Generated descriptions are search annotations. They are kept outside the page transcription.

| Prior field | Retained | Transcribed from print | Generated | Total |
|---|---:|---:|---:|---:|
| Empty | 0 | 70 | 176 | 246 |
| Nonempty | 368 | 11 | 6 | 385 |
| All placements | 368 | 81 | 182 | 631 |

All 631 final fields contain text. Nine captions refer to another page. The nine continuation labels and their six source labels were also inspected together. The crop decisions classify 624 as complete and seven as partial, including continuation panels and graphics that are already cut off at the source edge. These are model assessments of the extracted crops. The count cannot measure recall for graphics missed at extraction.

## Image checks

An early stratified sample covered 20 distinct pages among the first 800 accepted readings. One visual model session recorded 95 checks. Nine pages had no identified issue, ten had minor issues, and one had a material loss. The editor had included a table within an infographic. The first export dropped the table. The corrected writer preserves explicitly supplied figure text in reading order. Its inverse reproduces the original text view on every page. This change retained 134 blocks across 117 distinct images. We made it before benchmark allocation.

After captioning, four separate sessions of the same model family (Fable 5.2) inspected 96 other page renders from 96 documents. The sampling procedure used a fixed hash order, balanced document reuse and excluded all 20 early renders. It drew 12 pages with generated descriptions, 12 with other figures, 24 table pages, 24 dense pages and 24 shorter pages. The reports contain 359 checks, including 27 inspected crops. The reviews classified 44 pages as clean, 50 as minor, one as material and one as unclear. We retained the original labels.

* The unclear case was a continuation on physical page 23. The reviewer lacked page 20, which contains the full caption. A separate inspection of both pages confirmed the figure number and the source of the caption.
* The material issue on physical page 9 of a different document concerns panel B of a flowchart. Its caption on page 8 covers panels A and B. The stored page decision explicitly left the figure block empty. The exported crop contains panel B, including its branches and text, but a text-only reader cannot recover them from that page's Markdown. The same risk applies to other graphical labels. A caption cannot substitute for the figure.
* Common minor issues include paragraph breaks at column transitions, heading levels, superscripts and linearized structures. A list of printed page headings may omit context from an earlier page.

These purposive, stratified checks concern transcription. The two samples come from different stages of the pipeline and cannot be pooled into a population accuracy estimate. No clinician assessed these readings. The corpus requires independent specialist review before clinical use.

## Offline verification

The private check in [verify_deliver.py](../corpus/native/verify_deliver.py) compares every JSONL row with the corresponding SQLite record, its parent page, figure provenance and the catalog. It verifies source links, digests, placement counts and sample identities. [verify_transfer.py](../infra/verify_transfer.py) binds the three sets of raw inputs, embedded words, prompt bytes and ordered image digests to the recorded requests. Neither check needs a model call. The portable distribution includes synthetic tests and excludes the private audit data.

| Artifact | SHA-256 |
|---|---|
| SQLite | 4e38be6401849d5f4a429aa0b6f8ba9219c44ead5692a19199d25094c41c9f37 |
| Page JSONL | 1165680370bba3b95b55a9ae6bdf5d11736bfa716a8a0987ba011849fb165406 |

## Document identity and repeated placements

The catalog counts ordered WebP sequences. Rendering the 230 PDFs at a width of 1,100 pixels
gives 229 distinct sequences of page pixels. One five-page publication occurs standalone
and as a slice from a collected PDF. The underlying PDFs render identically on all five
pages. The distributed WebP encodings of the fourth page differ. The other four page images
have identical bytes and contain five shared figure crops. The two records belong to one
document family, and neither supplies a benchmark evidence region. Another shared crop comes
from a sidebar that shares its physical page with the main article. The mapping remains
available for all 631 placements. See the [reconstruction procedure](../protocols/P1-corpus.md).

## Optional figure index

The [supplement](figure-index.md) records lettering inside the crop separately. The study
archive contains 625 readings, 631 links and 385 nonempty search strings. The remaining
240 readings consist of 221 reports of no text and 19 in which every region was uncertain.
The protocol keeps the original printed or recovered caption separate, including when a
panel continues onto a new page. A reading never supplies a clinical conclusion or connects
two diagram nodes. Refer to the image to interpret arrows, conditions and footnote scope.

The [offline transfer check](../infra/verify_figure_transfer.py) reconstructed the distribution's
Chat Completions requests from the private source files. A transport stub verified the 630
messages and ordered image bytes before returning recorded replies. The extracted software
reproduced the following three scientific outputs byte for byte. A new endpoint can give
different readings. The source documents and recorded replies are outside the distribution.

| Figure stream | SHA-256 |
|---|---|
| Readings | 5bbffff1c16473bb08cdd5726ae8b62690c7ae60d3a8ab820a35b4745bac6d28 |
| Placements | d21b35ac92a16d5f2b1bde339c7db780b1c83d739a7909d89be5f69eb201bff6 |
| Search text | 77705e82c8d79d2ab66e9e545084f7df8b30382c06ed2e3f80d824e72468bf90 |
