# P6 · One agent, direct evidence, no second model

14 December 2026. This amendment governs further P6 work. It replaces the
measurement procedure in P6-development, P6-measurement and P6-direct.
The archived P1–P5 study and the locked test remain unchanged. Preserve the
66 working questions and the separate 36-question family check.

Each model is a separate experimental arm. Each question is handled in
one native session. The same agent searches, inspects images, decides when
evidence is sufficient and writes the answer. There is no model reviewer,
second pass, vote or grading call. Search computes ranks using the saved
visual index. Neither the search service nor any other system reads or
rewrites the agent's answer.

## Wider access

Use the full, unmodified public question for the initial search. Recover up
to 100 unique pages from the sealed batch scores. Compare the first ten to
the prior online results and retain discrepancies. Use exactly the same
cached entries across arms. Keep late-image scoring unchanged for new queries.
Make full text and images available on demand. Place the public criteria
for a sufficient answer next to the question. Never expose a hidden criterion,
reference answer, expected source or case type. Use one wall clock of 900
seconds. The agent decides how many searches to perform. No query count cap applies.
The controller records usage. Only the finite wall clock bounds the session.
The 24-query proposal was withdrawn before the first wide agent run. Keep
the previous 12-query, ten-result comparison separate.

## Measurements from fixed records only

For all questions count answer versus abstention against the locked
answerability field, technical failures and latency. For answerable questions
count complete retrieval, image delivery and citation of reference pages,
as well as exact page sets. Separately count answers with a citation for
every claim and a delivered source image for every citation. Report reader
and family breakdowns, search and page usage, and failures. Missing outputs
do not count as successes. Report 90 percent as a target for rates, not a
guarantee. Use paired changes and the family resampling rule in P6-development.

These checks cannot establish factual accuracy, semantic support or reader
comprehension. The benchmark lists sufficient pages. Other pages can supply
valid evidence. A matching page ID does not imply a correct answer. Do not
substitute overlap for strict success. Do not use prior judge outputs for
further tuning or treat a stored grade as an observation of a new answer.
Keep previous exploratory evaluator code and receipts in the original
history through commit 445354b. No such code runs in this method.
