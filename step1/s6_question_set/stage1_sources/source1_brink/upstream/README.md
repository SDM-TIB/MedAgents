# AgentKG Rule Mining and Question Generation with BRINK

This directory adapts the BRINK pipeline from **Bosch Research's [boschresearch/brink](https://github.com/boschresearch/brink)** repository for the medical AgentKG in MedAgents. The original pipeline, benchmark documentation, and citation are available in the upstream repository. The results below describe our local AgentKG run, not Bosch's original benchmark datasets.

## What this pipeline does

BRINK constructs questions for reasoning over an incomplete knowledge graph. A rule connects supporting facts (the body) to a conclusion (the head). A grounding replaces the rule's variables with concrete graph entities. Removing the directly supporting head triple while retaining the body creates a question that requires an alternative reasoning path.

The AgentKG workflow follows these stages:

1. Mine rules from the medical graph using AMIE3.
2. Convert the mined rules into JSON and assign rule indices.
3. Generate valid groundings whose body and head triples exist in the graph, excluding cases where the head is already a body triple.
4. Sample and split groundings, then remove direct evidence to construct incomplete graphs.
5. Generate natural-language questions from selected grounded heads, clean the questions, and complete answer sets for evaluation.

The saved results reported here cover rule mining, full grounding generation, and a validation question sample. They do not establish that every later benchmark-construction stage has been completed.

## Why we mine medical rules

AgentKG contains medical concepts and guideline assertions alongside document metadata, text locations, normalization records, and identifiers. Unrestricted mining can favor patterns about page numbers, character offsets, or repeated identifiers. Such patterns may fit the graph well while contributing little to the medical reasoning task.

The medical configuration focuses rule conclusions on concept mappings, entity types, evidence levels, recommendation classes, recommendation status and direction, treatment and symptom relations, and the roles of entities in assertions. This gives us interpretable patterns for checking the graph and constructing questions about its medical content.

These are **patterns learned from this graph**, not independently validated clinical recommendations. In particular, a correlation between an evidence level and a recommendation class is not a universal rule for assigning treatment recommendations.

The detailed mining rationale and full command are in [RULES_README.md](data/AgentKG/modal_output/RULES_README.md). The main choices were:

- **Allow constants (`-const`)** so rules can refer to values such as `LevelOfEvidence_A`, `ClassOfRecommendation_I`, and `FOR`.
- **Restrict constant instantiation (`-itr`) to 10 selected relations** to avoid searching across thousands of individual concept and mention identifiers.
- **Restrict rule heads (`-htr`) to 18 selected relations** covering medical concepts, recommendation attributes, and assertion roles.
- **Exclude bookkeeping relations from rule bodies (`-bexr`)**, including RDF `type`, provenance fields, text offsets, and identifier-echo predicates. This reduces rules that merely reproduce the extraction or naming scheme.
- **Use the recorded mining settings** `-maxad 3 -minhc 0.1 -minc 0.3 -minpca 0.5`, with the optimization flags documented in the detailed README. The run used AMIE3 with eight threads on Modal and produced 132 rules.

## What the extracted rules describe

The categories below summarize the rule set; they are descriptive groups, not a counted partition of the 132 rules.

| Rule group | Relations and patterns | Why it is useful for AgentKG |
|---|---|---|
| Evidence and recommendation grading | Links among `hasLevelOfEvidence`, `hasClassOfRecommendation`, and `hasGradeValue` | Checks consistency between grading fields and supplies alternative evidence for missing attributes. |
| Recommendation status, direction, and operation | Associations among `direction`, `recommendationStatus`, `operation`, and entity roles | Checks whether extracted recommendation attributes agree and supports questions about guideline assertions. |
| Entity-type inference | Inferring an entity's type from its role in an assertion | Provides a consistency signal for medication, condition, and procedure typing. |
| Assertion structure and inverse relations | Connections between `occursInAssertion` and roles such as `hasTargetEntity` and `hasConditionEntity` | Supplies alternative paths when a direct assertion-to-entity triple is removed. |
| Chemical and drug taxonomy | `subclass_of`, `instance_of`, and treatment-related links | Supports questions about named medical entities rather than only internal assertion identifiers. |

For example, rule 0 is:

```text
?a hasLevelOfEvidence LevelOfEvidence_A
    => ?a hasClassOfRecommendation ClassOfRecommendation_I
```

It has 694 positive examples, standard confidence **0.486**, and PCA confidence **0.738** in the saved rule file. These are different confidence measures; the approximately 0.74 value in the detailed rule discussion is PCA confidence.

Rule 4 is:

```text
?a direction FOR => ?a recommendationStatus PRESENT
```

It has 25,392 positive examples and standard/PCA confidence of approximately **0.9993**. This is primarily a consistency pattern in the graph's recommendation representation.

## AgentKG run statistics

Counts were checked against the local graph files, the mining log, all 130 grounding TSV files, and the saved question TSV files. Question counts refer only to the available validation sample.

| Metric | Count / value | Definition or source |
|---|---:|---|
| Triples in the main knowledge graph | **5,096,857** | Triple rows in `data/AgentKG/agentKG.nt`; the local `facts.tsv` also contains 5,096,857 three-column rows. |
| Facts loaded by AMIE in the recorded mining run | **5,096,645** | Reported by `modal_output/amie_output_agentKG_medical.txt` for `facts_v2.tsv`. |
| Rules mined | **132** | Entries in `modal_output/rules_with_global_index.json`. |
| Rules with valid groundings | **130** | 98.48% of the 132 processed rules. |
| Total grounding instances | **965,688** | Sum of `num_groundings`, independently checked against all per-rule grounding TSVs. |
| Average grounding instances per mined rule | **7,315.82** | 965,688 / 132, including the two rules with zero valid groundings. |
| Average grounding instances per rule with groundings | **7,428.37** | 965,688 / 130, excluding the two empty rules. |
| Rules skipped during grounding | **2** | Rule indices **92** and **109** produced no valid groundings; no grounding files were created for them. |
| Validation question-generation records | **337** | Data rows in `modal_output/question/val.tsv`; 337 unique IDs. |
| Non-empty questions generated and retained | **299** | 299 non-empty questions in `val.tsv`, matching the 299 IDs in `val_cleaned_final.tsv`. |
| Question records excluded from the final sample | **38** | The remaining 38 input records have empty question fields; 337 - 299 = 38. |

The 212-row difference between the local graph count and AMIE's loaded-fact count is recorded without assuming its cause: the mining log names `facts_v2.tsv`, which is not present in this checkout. The two counts should not be treated as interchangeable.

A grounding count is a count of rule instances, not a count of unique graph triples or unique questions. The same fact can participate in multiple groundings. The averages above explicitly identify their denominators.

The grounding summary records **rules skipped**, not the total number of candidate bindings rejected. The generator rejects a candidate if its head appears in its body or if required triples are absent, but it does not save rejection counts. Therefore, a total count of skipped candidate groundings is not available from these artifacts.

## Question quality and current limitations

Some groundings bind the question subject to an internal text-unit, assertion, entity-mention, or grade-record ID rather than a recognizable medical concept. They can produce questions such as asking for the recommendation class of a `/tu_` identifier. A valid grounding therefore does not guarantee a useful medical question.

The current question-cleaning code checks that the question contains its subject entity string and does not reveal the answer entity. It does not establish that the subject denotes a meaningful real-world medical concept. The 299 retained questions should consequently not be described as 299 clinically validated questions.

Filtering subjects with internal-ID patterns such as `/na_`, `/tu_`, `/e_`, and `/gr_` before question generation is a proposed improvement described in the detailed rule README. Questions about named drugs and other medical concepts are more directly interpretable, but still require review.

## Question complexity (hop count)

Each retained question is backed by one or more supporting facts, listed in the `grounding` column of `val_cleaned_final.tsv` and separated by `|` before the `=>`. The number of supporting facts is the question's **hop count**: a 1-hop question is answered directly from a single stated fact, while a 2-hop question requires chaining two facts through a shared variable. This count can be derived two independent ways — counting `|`-separated facts in `grounding`, or counting antecedent triples in the `rule` column — and both agree on every row; the hop count is also constant within each `rule_index`.

In the 299 retained validation questions, no mined rule chains more than two facts, so this sample has only two complexity tiers:

| Hops | Rule indices | Questions | Share |
|---:|---:|---:|---:|
| 1 (easy) | 17 | 44 | 14.7% |
| 2 (complex) | 98 | 255 | 85.3% |

### Example questions by hop count

Long internal IDs (`su_<hash>...`) are abbreviated with `…` for table readability; the full strings are in `val_cleaned_final.tsv`.

| Hops | Rule index | Question | Answer | Supporting fact(s) |
|---:|---|---|---|---|
| 1 | Rule_0 | What class of recommendation does `mcdonagh-2023-esc-guidelines_n0096/tu_0008` have? | `ClassOfRecommendation_I` | `...tu_0008 hasLevelOfEvidence LevelOfEvidence_A` |
| 1 | Rule_2 | What is the level of evidence for `zeppenfeld-2022-esc-guidelines-va-and-scd_n0085/na_0007`? | `LevelOfEvidence_C` | `...na_0007 hasClassOfRecommendation ClassOfRecommendation_IIa` |
| 1 | Rule_17 | Which entity is the target of `su_66f14f76…_p0092/na_0018`? | `su_66f14f76…_p0092/e_0069` | `...e_0069 occursInAssertion ...na_0018` |
| 2 | Rule_100 | What is the direction of `su_768e18f1…_p0034/na_0011`? | `FOR` | `...tu_0011 hasLevelOfEvidence LevelOfEvidence_B` \| `...tu_0011 hasNormativeAssertion ...na_0011` |
| 2 | Rule_101 | apomorphine is an instance of what type of chemical entity? | `type_of_chemical_entity` | `aporphine_alkaloids instance_of structural_class_of_chemical_entities` \| `apomorphine subclass_of aporphine_alkaloids` |
| 2 | Rule_104 | What is orlistat an instance of? | `type_of_chemical_entity` | `obesity drug_or_therapy_used_for_treatment orlistat` \| `obesity instance_of symptom_type` |

The 1-hop examples mostly bind to internal text-unit/assertion IDs (see the limitations above), while the chemical- and drug-taxonomy rules (e.g. Rule_101, Rule_104) tend to produce 2-hop questions about named, interpretable medical concepts.

## Result files

- [Mining rationale and full command](data/AgentKG/modal_output/RULES_README.md)
- [Raw AMIE output](data/AgentKG/modal_output/amie_output_agentKG_medical.txt)
- [Indexed rules and confidence measures](data/AgentKG/modal_output/rules_with_global_index.json)
- [Grounding summary and per-rule counts](data/AgentKG/modal_output/grounding_output/grounding_summary.json)
- [Validation question-generation records](data/AgentKG/modal_output/question/val.tsv)
- [Final retained validation questions](data/AgentKG/modal_output/question/val_cleaned_final.tsv)

These statistics use the saved results under `data/AgentKG/modal_output/`. Some shell scripts still refer to `data/AgentKG/grounding_output`, `data/AgentKG/question`, or the absent `facts_v2.tsv`; their paths must be aligned with the intended input and output files before reproducing this run.

The two large local input files, `data/AgentKG/agentKG.nt` and `data/AgentKG/facts.tsv`, are excluded from Git. Obtain them separately to run the pipeline against the full graph.
