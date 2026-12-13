# AgentKG Mined Rules — What and Why

This documents the rule set in `rules_with_global_index.json` (132 rules), mined from
`data/AgentKG/facts_v2.tsv` (5,096,857 facts) with AMIE3 on Modal. Raw AMIE output is in
`amie_output_agentKG_medical.txt`.

## The mining command

```bash
java -Xmx14g -XX:+ExitOnOutOfMemoryError -Dfile.encoding=UTF-8 \
  -jar amie3.5.1.jar \
  -const \
  -itr entityType,hasGradeValue,hasClassOfRecommendation,hasLevelOfEvidence,recommendationStatus,operation,direction,symptoms,instance_of,drug_or_therapy_used_for_treatment \
  -htr hasAcceptedConcept,hasAcceptedUmlsConcept,entityType,hasGradeValue,hasClassOfRecommendation,hasLevelOfEvidence,recommendationStatus,operation,direction,drug_or_therapy_used_for_treatment,symptoms,subclass_of,instance_of,hasTargetEntity,hasConditionEntity,hasParameterEntity,hasPopulationEntity,occursInAssertion \
  -bexr type,hasPageMention,charStart,charEnd,inTextUnit,hasSourceMention,hasExtractedEntity,hasNormalization,hasTextUnit,hasLocator,verbatimText,headerPath,notes,alignedEntity,pageId,pageNumber,hasPage,pageText,physicalBlockId,documentKey,documentSha256,semanticUnitId,titleOrContext,sourceSemanticClass,date,doi,title,sourceDocument,abbreviationMethod,hasExpansion,documentLanguage,documentType,issuingBody,firstAuthor,topic,surfaceForm,matchedSurfaceForm,alias,pluralFormOf,hasPluralForm,wikidataId,label,spanConfidence,normalizationMappingStatus,normalizationMappingMethod,name,hasdescription,onGuideline,updatesText,relationConfidence,conceptCode,umlsCui,umls_cui,umlsCanonicalName,semanticTypeId,hasSemanticType \
  -maxad 3 -minhc 0.1 -minc 0.3 -minpca 0.5 \
  -optimcb -optimfh -optimai \
  -nc 8 \
  facts_v2.tsv
```

Result: loaded 5,096,645 facts in 21s, mined in 6m59s → **132 rules**. Grounding generation then
found non-trivial groundings for **130 of 132** (98.5%) — see `grounding_output/grounding_summary.json`.

## Why these flags, specifically

**`-const` (allow constant atoms).** Without it, AMIE only learns relation-level patterns
(`?a R1 ?b ⇒ ?a R2 ?b`). Medical knowledge mostly lives in *specific values* — "Level of Evidence
A implies Class I", not just "LevelOfEvidence correlates with ClassOfRecommendation" — so constants
are required to get clinically readable rules at all.

**`-itr` scoped to 10 low-cardinality relations, not all of them.** `-const` tries to instantiate
a constant for every value of every relation in its scope. Early runs enabled `-const` with no `-itr`
restriction and stalled for 15–30+ minutes without producing a single new rule. The cause, found by
directly counting distinct values per relation:

| Relation | Distinct values | In `-itr`? |
|---|---:|:---:|
| `direction` | 4 | yes |
| `recommendationStatus` | 5 | yes |
| `operation` | 17 | yes |
| `entityType` | 20 | yes |
| `hasLevelOfEvidence` | 28 | yes |
| `hasClassOfRecommendation` | 69 | yes |
| `hasGradeValue` | 97 | yes |
| `instance_of` | 803 | yes |
| `drug_or_therapy_used_for_treatment` | 916 | yes |
| `symptoms` | 161 | yes |
| `subclass_of` | 2,995 | **no** |
| `hasPopulationEntity` | 9,680 | **no** |
| `hasAcceptedUmlsConcept` | 15,700 | **no** |
| `hasAcceptedConcept` | 17,854 | **no** |
| `hasConditionEntity` | 20,019 | **no** |
| `hasParameterEntity` | 19,782 | **no** |
| `occursInAssertion` | 34,728 | **no** |
| `hasTargetEntity` | 41,669 | **no** |

Instantiating constants across tens of thousands of distinct concept codes or entity-mention IDs
multiplies the search space without adding clinical meaning (a specific entity-mention ID is not a
reusable "constant" the way `LevelOfEvidence_B` is) — so these stay as **variable-only** atoms
(cheap joins) and are simply excluded from `-itr`.

**`-htr` scoped to 18 relations ("the medical-concept core").** This is a positive allow-list for
rule *heads* — concept grounding (`hasAcceptedConcept`, `hasAcceptedUmlsConcept`), entity typing
(`entityType`, `subclass_of`, `instance_of`), grading/recommendation (`hasGradeValue`,
`hasClassOfRecommendation`, `hasLevelOfEvidence`, `recommendationStatus`, `operation`, `direction`),
drug/symptom links (`drug_or_therapy_used_for_treatment`, `symptoms`), and assertion-argument roles
(`hasTargetEntity`, `hasConditionEntity`, `hasParameterEntity`, `hasPopulationEntity`,
`occursInAssertion`). `-htr` and `-hexr` are mutually exclusive in AMIE, so this allow-list was used
instead of an exclude-list for the head position.

**`type` excluded entirely (not even in `-htr`).** Per explicit instruction — the goal was rules
about medical-concept relations, not RDF class-membership bookkeeping (`?a rdf:type X`), which
would otherwise dominate (`rdf:type` has 1,009,711 facts, ~20% of the whole graph).

**`-bexr`: ~55 relations excluded from rule bodies**, two different reasons:
1. *Provenance/pipeline bookkeeping* — character offsets (`charStart`/`charEnd`), page/text-unit
   navigation (`hasPageMention`, `inTextUnit`, `hasLocator`), document metadata
   (`sourceDocument`, `documentType`, `firstAuthor`, `title`), lexical normalization
   (`surfaceForm`, `alias`, `normalizationMapping*`). These never generalize (e.g. a character
   offset is effectively unique per mention) and only cost search time.
2. *Identifier-echo predicates* — `conceptCode`, `umlsCui`, `umls_cui`, `wikidataId`,
   `semanticTypeId`, `label`, `name`, `pageId`, `semanticUnitId`. In this graph, the literal value
   of these predicates frequently equals the entity's own bare identifier (e.g. the triple
   `231877006 conceptCode 231877006`). AMIE finds these as "symmetric relations" with near-perfect
   confidence, but they're a naming-scheme artifact, not a real pattern — and grounding generation
   correctly rejects them anyway (see "Known limitations" below), so excluding them saves wasted
   mining time.

**`-maxad 3 -minhc 0.1 -minc 0.3 -minpca 0.5`.** Rule length capped at 3 atoms (longer rules combined
with `-const` reintroduce the combinatorial cost `-itr` scoping was meant to avoid); head coverage
≥0.1 is the actual search-pruning threshold (the only one of these four that affects runtime, not
just output filtering); confidence thresholds trim low-quality rules from the printed output.

**`-optimcb -optimfh -optimai`.** AMIE's own pruning heuristics (confidence upper bounds,
functionality heuristic, adaptive-instantiation pruning) — free speedups, no effect on correctness.

## The 132 rules, by category

### Grade / evidence-level consistency (~30 rules)
Cross-checks between `hasLevelOfEvidence`, `hasClassOfRecommendation`, and `hasGradeValue`, often
joined through `hasSourceGradeRecord` or `hasNormativeAssertion`. E.g.:
- `hasLevelOfEvidence LevelOfEvidence_A ⇒ hasClassOfRecommendation ClassOfRecommendation_I` (conf 0.74)
- generic: `?f hasGradeValue ?b, ?a hasSourceGradeRecord ?f ⇒ ?a hasClassOfRecommendation ?b` (conf 0.58, support 10,026)

**Why useful:** these encode the real clinical-guideline convention that level-of-evidence and
class-of-recommendation are correlated (not independent) grading dimensions on the same
recommendation.

### Recommendation status / direction / operation correlations (~55 rules)
How `direction` (FOR/NOT_STATED), `recommendationStatus` (PRESENT/NOT_A_RECOMMENDATION), and
`operation` (PERFORM/ASSESS/...) relate to each other and to grading and entity type. E.g.:
- `direction FOR ⇒ recommendationStatus PRESENT` (conf 1.00, support 25,392)
- `entityType PROCEDURE_OR_INTERVENTION (via hasTargetEntity) ⇒ recommendationStatus PRESENT` (conf 0.92)

**Why useful:** several of these are near-tautological by guideline convention (a "FOR" direction
essentially *defines* a present recommendation) — AMIE recovering them with confidence ≈1.0 is a
sanity check that the extraction pipeline encoded these fields consistently.

### Entity-type inference (~8 rules)
Predicting `entityType` (MEDICATION, CONDITION_OR_FINDING, PROCEDURE_OR_INTERVENTION) from an
entity's role in a normative assertion. E.g.:
- `hasConditionEntity + operation PERFORM ⇒ entityType CONDITION_OR_FINDING` (conf 0.90)

**Why useful:** shows the entity-typing is largely recoverable from assertion structure alone,
useful as a redundancy/QA signal.

### Structural inverse-relationships (~25 rules)
Near-perfect-confidence inverse pairs, mostly around `occursInAssertion` and the argument-role
predicates. E.g.:
- `occursInAssertion ⇔ hasTargetEntity` (conf 0.98, support 44,848)
- `entityType CONDITION_OR_FINDING + occursInAssertion ⇒ hasConditionEntity` (conf 1.00, support 21,068)

**Why useful:** these are the rules grounding-generation uses most productively — they connect an
assertion node to its argument entities through two independently-asserted facts, which is exactly
the kind of alternative reasoning path BRINK's "triple removal" step needs (remove the direct
argument-role triple, keep this inverse rule's premises as the alternative evidence).

### Chemical / drug taxonomy (~6 rules)
`subclass_of` / `instance_of` chains for chemical entity classification, and
`drug_or_therapy_used_for_treatment` combined with symptom/disease typing. E.g.:
- `apomorphine subclass_of aporphine_alkaloids, aporphine_alkaloids instance_of structural_class_of_chemical_entities ⇒ apomorphine instance_of type_of_chemical_entity`

**Why useful:** these are the only rules whose subject is a genuinely named, real-world entity
(a drug name) rather than an internal document/assertion ID — see limitations below.

## Known limitation: question quality varies by rule category

When generating natural-language questions from groundings (`question_generation.py`), rules in the
**grade/evidence-level**, **recommendation/direction**, and **structural inverse** categories
frequently bind their head's subject variable to an *internal* entity — a text-unit, normative-assertion,
or page-mention ID (e.g. `mcdonagh-2023-esc-guidelines_n0096/tu_0008`) — rather than a real medical
concept. This produces grammatically valid but practically unanswerable questions like *"What class
of recommendation does `mcdonagh-2023-esc-guidelines_n0096/tu_0008` have?"*

Only the **chemical/drug taxonomy** rules (and a minority of others) reliably bind to a real named
entity (e.g. "apomorphine", "cholesterol"). On a 337-row test sample, 38/337 (11%) were filtered out
automatically by `question_generation.py`'s entity-presence check, but a further large fraction of
the *surviving* questions are still about internal IDs rather than medical concepts, because that
check only verifies the entity's *string* appears in the question — it doesn't verify the entity is
a real-world concept.

**Not yet implemented**: filtering `grounding_sample`'s output to exclude groundings whose question
subject matches internal-ID patterns (`/na_`, `/tu_`, `/e_`, `/gr_` suffixes) before question
generation.
