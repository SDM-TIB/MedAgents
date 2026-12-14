# Physician review: private print companion

This research instrument is not for clinical use. Before any distribution, the responsible institution must determine ethics, consent, data protection, reviewer eligibility and independence, accessibility, retention and withdrawal arrangements, and rights to the images. The software does not establish these approvals. Keep the packet and any printout or PDF in approved private storage; do not upload them.

After the existing clearance gate has produced a private packet, create its print companion locally:

```sh
python3 -m eval.clinician_form.print_packet runs/PACKET_RUN/review.html
```

The command writes a new owner-only `print.html` alongside the input and refuses to overwrite an existing file. Open it on an approved device and use the browser's print function to print or save a PDF. The companion shows all cases in the same order as the interactive form, including the original pages, and has no script, external resources or rating storage. The existing `review.html` remains the instrument for entering ratings, marking image coordinates and exporting the completed machine-readable JSON; import the export using the existing `python -m eval import-review` workflow documented in `eval/clinician_form/README.md`. Paper notes are not an import format.

The renderer accepts only the current generated template and its expected fields, checks embedded image digests, and rejects some recognizable identifiers and paths. These checks are conservative and incomplete: a custodian must inspect the rendered text and images for indirect identity disclosure, unexpected personal information and permission to use the material before distribution. The renderer does not verify institutional authorization. A rejected packet requires investigation; do not remove relevant clinical content merely to pass the screen. The reference boxes are not drawn on this print companion; use the interactive form's optional overlay if needed. Images may be scaled in print: record original pixel coordinates using the interactive form.
