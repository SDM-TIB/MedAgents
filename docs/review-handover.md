# Review handover: custodian checklist

**Status on 14 December 2026.** No institutional clearance has been recorded. No packet has been prepared or handed over, and no human rating exists. Nothing below is authorized until the responsible institution has decided it. This is a research instrument, not for clinical use.

This note is for the responsible supervisor who acts as study custodian. Details are in [the form's README](../eval/clinician_form/README.md), [the print companion](physician-review.md), [the rights register](RIGHTS.md) and the section on independent human review in [P5](../protocols/P5.md).

## 1. Institutional records first

The local gate reads one owner-only attestation under `build/` with mode 0600. It holds record identifiers only. The records themselves and the mapping from persons to reviewer codes stay with the institution, outside the repository.

| Field | Institutional record |
|---|---|
| `responsibility` | Named responsibility for the study and its custody |
| `ethics` | Ethics determination |
| `data_protection` | Data protection basis, storage, retention, withdrawal and deletion |
| `consent` | Participant information and informed consent |
| `image_rights` | Right to show the original page images to reviewers |

Also required are `approved`, `protocol_sha256` for the exact `protocols/P5.md`, `valid_until` and, under `authorizations`, one entry per pseudonymous reviewer code with `role`, `run_id`, `size`, `eligible`, `consent_confirmed` and `independent`. The role is `cardiologist` for mode `clinical`, `clinician` for mode `expert` and `patient` for mode `patient`. Fix the sample size before any output is inspected.

The gate checks permissions, protocol digest, expiry, identifiers and declarations. It cannot authenticate the records or grant approval.

## 2. Rights

- The page images are private originals without a redistribution basis. `review.html` and `print.html` embed them. Showing them to a reviewer needs the `image_rights` record.
- Forms, exports and judgments are private pending approvals. Keep reviewer identities apart from judgments.
- Nothing leaves approved private storage. No public repository, upload, synchronization or online sharing.

## 3. Procedure

1. Prepare one packet per cleared reviewer. Use a score run for `clinical` and a completed skill comparison for `expert` or `patient`.

```sh
python -m eval packet --source runs/SCORE_RUN --mode clinical \
  --reviewer REVIEWER_CODE --size APPROVED_SIZE --approval build/eval-clearance.json
python -m eval packet --source runs/SKILL_COMPARISON --mode expert \
  --reviewer REVIEWER_CODE --size APPROVED_SIZE --approval build/eval-clearance.json
```

2. Optionally create the static print companion.

```sh
python3 -m eval.clinician_form.print_packet runs/PACKET_RUN/review.html
```

3. Inspect the rendered text and images for indirect identity disclosure, unexpected personal information and permission to use the material.
4. Hand over on an approved device and by the approved route only: the institution's participant information and consent documents, the blank reviewer guide, `review.html` and, if wanted, `print.html`. Keep `restricted_key.json`, `restricted_cases.json`, run names, logs and earlier assessments away from reviewers.
5. Receive the unchanged export in approved private storage and import it.

```sh
python -m eval import-review --packet runs/PACKET_RUN \
  --export build/eval-private/EXPORTED_FILE.json --approval build/eval-clearance.json
```

6. For two independent reviewers of the same sample, compare the imports and pass `disagreements.jsonl` to independent adjudication. Both original ratings are preserved.

```sh
python -m eval agreement --first runs/REVIEW_A --second runs/REVIEW_B \
  --approval build/eval-clearance.json
```

7. Record participant flow, withdrawals and incomplete packets. Missing review is never replaced by generated ratings, and no human calibration is claimed before actual independent review.

## Reviewer guide

`paper.review_guide.render(as_of)` returns the LaTeX source of the blank guide for physician reviewers. It contains no case, rating, result or identifier and is checked against the current form when it is rendered. Typeset it locally in one pass with `pdflatex -no-shell-escape`. The guide explains the form. It grants no approval.
