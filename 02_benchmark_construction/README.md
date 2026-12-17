# Benchmark construction

Start with the [question set](question_set/README.md) and its [definitions](question_set/DEFINITIONS.md). One seed can yield a clinician and a patient question. Join runs by question ID and paired wordings by seed ID. Keep the two wordings together in statistical analyses.

| Stage | Code and inputs |
|---|---|
| BRINK | [Original inputs and generation tools](question_set/stage1_sources/source1_brink/README.md), [299-row table](question_set/stage1_sources/source1_brink/data/val_cleaned_final_with_complexity.tsv), [anchoring](question_set/stage1_sources/source1_brink/step1_anchor.py) |
| Other question types | [Two statements](question_set/stage1_sources/source2_two_statement), [evidence gaps](question_set/stage1_sources/source3_unanswerable), [figures](question_set/stage1_sources/source4_figures) |
| Generation | [Paired wording](question_set/stage2_wording), [source filter](question_set/stage3_source_filter), [closed-book screening](question_set/stage4_closed_book) |
| Verification | [Image review](question_set/stage5_image_check), [family split](question_set/stage6_split), [evidence](question_set/evidence.tsv), [verification table](question_set/verification.tsv) |
| Locked data | [102 development questions](question_set/dev.jsonl), [114 original test questions](question_set/test.jsonl), [hashes](question_set/LOCK.sha256) |
| Repeated evaluation | [Exclusion of both MH-0021 wordings](../05_evaluation/correctness/s1_inputs/audit.json), [112-question roster](complexity_judging/inputs/testset.jsonl) |
| Review selection | [Method and cautions](complexity_judging/README.md), [31 examples](complexity_judging/inputs/examples.json), [50 predictions and source labels](complexity_judging/outputs/all_112.csv), [workbook](complexity_judging/outputs/testset_judging.xlsx) |

The clinician reviewed medical content. Selection is an exploratory proxy for difficulty. Only the retrieval sensitivity study propagates clinician selections to patient counterparts. The predictions and the related expert examples are separate from the benchmark gold answers. The [release inventory](question_set/records/INDEX.tsv) distinguishes available artifacts from restricted intermediate records. See [data terms](../LICENSE-DATA).
