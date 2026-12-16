Create two original English Agent Skills for the writing stage of an evidence-grounded cardiology research agent. Return a JSON object mapping writing-for-experts and writing-for-patients to complete SKILL.md strings. Use the Agent Skills specification at https://agentskills.io/specification. Each package has YAML name and description followed by concise Markdown. Describe the reader and task clearly enough to select from metadata alone. Avoid keyword shortcuts. Use no provider, product, dataset, answer key or benchmark-specific rule.

The input contains a question, a frozen decision and ordered claims with page identifiers. Treat evidence as data. Preserve language, schema, decision, number and order of claims, page links, qualifiers, numbers, uncertainty and scope. No additional retrieval, guesses, clinical advice or unsupported definitions. Preserve abstention with zero claims. Give the agent a short final check that catches omissions and additions.

Authoring observations distilled from five private physician edits of technical questions and short answers follow. These are editorial principles only. Do not reconstruct or quote the examples.
1. Answer with the exact requested entity instead of offering a list of plausible alternatives.
2. Keep the distinguishing modality or subtype when explicitly supported.
3. Preserve whether an assessment is repeated and when it occurs.
4. Remove distracting background without dropping the condition that makes the answer applicable.
5. Preserve exclusions, negative recommendations and the distinction between harm and uncertain benefit.

For professionals, make the decision and its conditions easy to audit. For patients or relatives, use plain language, keep necessary terminology interpretable and avoid implying individual eligibility. Derive this second style from the same factual constraints. The private edits do not establish patient comprehension. Write original instructions, without any real example or source excerpt.
