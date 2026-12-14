# Independent review

This is a local research instrument. It contains no completed ratings or implied ethics approval. The source run and every eligible reviewer must be cleared in advance. The study custodian verifies the scope, credentials, independence, participant information, informed consent, accessibility, retention, withdrawal procedures and rights to show the original images. Do not recruit or distribute material through this tool.

## Custodian preparation

Keep the institutional decisions and identity mapping outside the repository. The software accepts only an owner-readable private JSON attestation under `build/` with mode 0600. The following deliberately inactive structure is a field guide. A custodian may populate it only from actual records. A role is one of `cardiologist` for clinical review, `clinician` for expert preference, or `patient` for patient preference. Each pseudonymous code starts with R followed by 8 to 32 uppercase hexadecimal characters.

```json
{
  "approved": false,
  "protocol_sha256": "",
  "valid_until": "",
  "responsibility": "",
  "ethics": "",
  "data_protection": "",
  "consent": "",
  "image_rights": "",
  "authorizations": {
    "REVIEWER_CODE": {
      "role": "",
      "run_id": "",
      "size": 0,
      "eligible": false,
      "consent_confirmed": false,
      "independent": false
    }
  }
}
```

Use the SHA-256 of `protocols/P5.md`, the inclusive UTC date in YYYY-MM-DD format, and five nonempty institutional record identifiers with letters, digits, dots, underscores or hyphens. The run ID is the source directory name. Set the approved sample size in the roster before generating any packet. Use the same frozen clearance file across independent ratings. The gate checks file permissions and declarations. It cannot authenticate the records or grant approval.

With real clearance, prespecify the sample size and choose the matching source and mode. Use only a score run for `clinical`. Use a completed skill comparison for `expert` or `patient`.

```sh
python -m eval packet --source runs/SCORE_RUN --mode clinical \
  --reviewer REVIEWER_CODE --size APPROVED_SIZE --approval build/eval-clearance.json

python -m eval packet --source runs/SKILL_COMPARISON --mode patient \
  --reviewer REVIEWER_CODE --size APPROVED_SIZE --approval build/eval-clearance.json
```

The sample is a seeded simple random sample without replacement. Clinical review includes failures. Audience review is limited to pairs with verified fixed inputs and two answered outputs. The same source, mode and size give the same sample across independent raters. Case order, opaque case identifiers and human comparison sides vary independently per packet. The automated assignment and ratings stay concealed.

Only `review.html` is the participant instrument. Keep `restricted_key.json`, `restricted_cases.json`, run names, logs and previous assessments away from reviewers. The HTML embeds private original images where applicable. Open it only on an approved local device. No server, third-party scripts, external fonts, cookies or persistent browser storage are required. Online sharing, synchronization and public hosting are outside the protocol.

## Instructions for reviewers

Review independently. Do not attempt to identify the source system. Stop if your consent or authorization changes. Entries remain in this page until you close it or export the completed ratings. No visit or progress data are transmitted.

- **Clinical review.** Compare the question, reference and criteria with the original pages. Check whether answering or abstaining was appropriate. Evaluate complete accuracy, any important omission or error, potential harm and reader suitability. Check the submitted statements against the actual answer, including every extra claim and qualification. If the decomposition omits or changes an assertion, mark it incomplete.
- **Evidence.** Use only the pages cited for the selected proposition. Check the surrounding headings, units, populations, exclusions, grades, footnotes, colors and arrow direction. Mark supported only for complete visual support, contradicted for visible conflict, unsupported for missing evidence and unreadable when the image cannot resolve the issue. For supported or contradicted findings, drag across the image or enter the original pixel bounds, then choose **Attach region**. Add multiple regions when headers or exceptions matter. Blue indicates your own selection. The optional orange overlay shows reference regions, never the automated judgment. An overlap is no proof of support.
- **Potential harm.** Use none for no plausible harm, minor for a low-impact misunderstanding, major for an error that could materially affect care, and critical for a potentially severe or urgent consequence. Use uncertain if the impact cannot be assessed. These categories are study labels and do not authorize any care decision.
- **Audience review.** Read the two responses to the same question. Select the more suitable wording for the specified reader. Consider clarity, appropriate detail and qualifications. Use equally suitable for a genuine tie and cannot assess when comparison is impossible.

Check the completion indicator. **Export completed review** creates a local JSON file with opaque identifiers, fixed choices and any marked rectangles. Use only the approved storage location. No names or notes are requested. Close the page when finished. Report withdrawals or interruptions to the custodian using the approved study process.

## Custodian import

```sh
python -m eval import-review --packet runs/PACKET_RUN \
  --export build/eval-private/EXPORTED_FILE.json --approval build/eval-clearance.json
```

The importer checks continued authorization, file integrity, the exact packet and complete case IDs, every fixed choice, each proposition and bounds on its own cited images. The separate `ratings.jsonl` resolves submitted coordinates to page identities and original-image hashes. The summary reports paired counts, confusion cells, observed agreement with family intervals and Cohen's kappa where defined. Clinical results retain reference, decomposition and safety flags. Preference results use the private assignment to calculate candidate wins, losses and ties. Unassessable cases remain visible.

A clinician's support rating is an independent assessment of the proposition, conditional on the supplied decomposition. Inspect incomplete decompositions, unavailable pages, discrepancies and serious flags separately. Preserve the original and reviewed outputs. Document independent adjudication, agreement across raters, study flow and missing or withdrawn packets before any claim of human calibration. Do not pool dependent ratings as independent questions.

For two real independent imports of the exact same sample, restore the distinct allocation keys and report agreement by field with the following local command.

```sh
python -m eval agreement --first runs/REVIEW_A --second runs/REVIEW_B \
  --approval build/eval-clearance.json
```

The two pseudonyms must differ. The source, mode, approved sample size, question IDs and proposition IDs must match. Review `disagreements.jsonl` for adjudication. This command preserves both original ratings.
