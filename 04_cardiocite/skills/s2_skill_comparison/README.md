# S4 · Skill comparison

`ab_skills.py` compares two scored arms question by question. For the two writing arms (rewrite without skill, rewrite with skill) it also runs the blinded preference.

1. **Same input**: both rewrites must start from the byte-identical research answer (same claims, same cited pages, same page images). A pair that fails this check is not rated.
2. **Correctness difference**: `correct` with skill minus `correct` without skill per question, with the family bootstrap of `study_support/s3_scoring/stats.py`. Noninferiority is claimed only if the lower bound lies above −5 percentage points, all inputs are verified, at least 20 families contribute and the interval is not degenerate. Otherwise the result is `inconclusive` and the reasons are listed.
3. **Preference**: for each answerable question with two answers the judge sees both rewrites as A and B in a seeded random order (prompt `PAIR` in `study_support/s2_levels/audience.py`) and returns A, B, tie or unassessable. The skill arm scores 1 for a win, 0.5 for a tie, 0 for a loss. The preference is the mean over rated pairs.
4. **Skill choice**: the share of answerable questions where the model loaded the skill that matches the audience (`writing-for-experts` or `writing-for-patients`), measured from its tool calls.

This historical comparison is separate from the current final test. See [records](../RECORDS.md).
