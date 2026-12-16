"""S5 · Levels · Layer 2, content. Judge every reference criterion and verify each abstention.

The claim-splitting prompt (ATOMIZE) is kept from the study for the record. The P5 v2 score does not call it.
"""

from study_support.s1_judge.grouping import keyed_schema, normalize
from study_support.s1_judge.judge import BOOL, TEXT, array, check, choice, indexed, record
from study_support.s2_levels.decision import displayed

# --- Claim splitting (study record only) -------------------------------------
# Splits an answer into single facts. Kept verbatim from the study; the reported
# P5 v2 score never calls it.
ATOMIZE = """Separate the complete reader-visible response into independently verifiable
propositions. Each atom must assert one fact. Carry all conditions and qualifiers into the atom.
Resolve pronouns only from the question or response. Preserve the wording and original language
where possible. Do not correct the answer, infer citations, or add facts.
Return exactly one group for each submitted statement ID. Assign an atom to the corresponding
statement only when that statement preserves its meaning. Leave the group empty if the response
omits that statement. Put every extra or altered proposition in unlinked, including changes to
qualifiers. An indivisible statement is its own atom. Ignore purely structural headings. Set
exhaustive to false if you cannot account for every assertion without changing the meaning."""
ATOM_SCHEMA = record(
    exhaustive=BOOL, unlinked=array(TEXT), groups=array(record(id=TEXT, atoms=array(TEXT)))
)


def atomize(judge, question, response):
    claims = response["claims"]
    by_id = {f"C{i}": c for i, c in enumerate(claims, 1)}
    schema = record(exhaustive=BOOL, unlinked=array(TEXT), groups=keyed_schema(by_id, record(atoms=array(TEXT))))
    split = judge(
        "atomize",
        ATOMIZE + " Return groups as an object keyed by exact statement IDs.",
        {
            "question": question,
            "response": displayed(response),
            "statements": {key: c["text"] for key, c in by_id.items()},
        },
        schema,
    )
    split = normalize(split, "groups", by_id, schema)
    groups = indexed(split["groups"], by_id)
    check(split["exhaustive"], "incomplete_atomization")
    result = []
    for key, c in by_id.items():
        atoms = groups[key]["atoms"]
        check(len(set(atoms)) == len(atoms), "invalid_atoms")
        for j, text in enumerate(atoms, 1):
            result.append({"claim_id": key, "atom_id": f"{key}.{j}", "text": text, "pages": c["pages"]})
    for j, text in enumerate(split["unlinked"], 1):
        result.append({"claim_id": "U", "atom_id": f"U.{j}", "text": text, "pages": []})
    check(bool(result), "empty_atomization")
    return result


# --- Abstention check ---------------------------------------------------------
# Used only for answers that carry free text (the rewrites of step 4): is an
# "insufficient" answer a real abstention, or does it still propose an answer?
# A research answer abstains through its status field and needs no judge call.
# Input: question, response.  Output: genuine (true/false), reason.
ABSTENTION = """Check whether the response explicitly declines to answer because of insufficient
knowledge or evidence. A genuine abstention may identify missing context but must contain no
substantive proposed answer, clinical facts, recommendations or unsupported assertions."""
ABSTENTION_SCHEMA = record(genuine=BOOL, reason=TEXT)


def abstention(judge, question, response):
    return judge(
        "abstention", ABSTENTION, {"question": question, "response": displayed(response)}, ABSTENTION_SCHEMA
    )


# --- Content check: the prompt behind `content_pass` ---------------------------
# One judge call per answered, answerable question.
# Input:  question, reference answer, criteria K1..Kn, response.
# Output: one verdict per criterion: met | missing | wrong | uncertain, with a reason.
# Rule:   content_pass is true only if every criterion is "met".
CONTENT = """Compare the complete reader-visible response with the reference and every required
criterion. Return one entry per criterion ID. Use met only for an unambiguous and fully correct
answer, missing for an omission, wrong for an error, and uncertain when the supplied information
cannot resolve it. Accept faithful paraphrases. Never award content credit solely from a submitted
statement. Ignore style and citation counts when judging content."""
CONTENT_SCHEMA = record(
    criteria=array(record(id=TEXT, verdict=choice("met", "missing", "wrong", "uncertain"), reason=TEXT)),
    reason=TEXT,
)


def content(judge, question, response, atoms=()):
    # Criterion IDs K1..Kn in the order of the question record.
    criteria = {f"K{i}": x for i, x in enumerate(question["criteria"], 1)}
    data = {
        "question": question["question"],
        "reference": question["reference"],
        "criteria": criteria,
        "response": displayed(response),
        "submitted_statements": [c["text"] for c in response["claims"]],
    }
    # The reply schema lists exactly these IDs, so no criterion can be skipped or invented.
    schema = record(
        criteria=keyed_schema(criteria, record(verdict=choice("met", "missing", "wrong", "uncertain"), reason=TEXT)),
        reason=TEXT,
    )
    result = normalize(judge("content", CONTENT + " Return criteria as an object keyed by exact criterion IDs.", data, schema), "criteria", criteria, schema)
    items = indexed(result["criteria"], criteria)
    # All criteria met -> pass. Anything else (missing, wrong, uncertain) -> no pass.
    result["pass"] = bool(items) and all(item["verdict"] == "met" for item in items.values())
    return result
