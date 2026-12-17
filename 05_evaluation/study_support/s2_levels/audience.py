"""S5 · Levels · Layer 3, audience. Separate style, invocation of the requested skill, and factual accuracy."""

from study_support.s1_judge.judge import BOOL, TEXT, choice, record
from study_support.s2_levels.decision import displayed

RUBRICS = {
    "expert": """For clinicians, require precise professional language and usable clinical structure.
Preserve qualifications, cutoffs, doses, classes, evidence levels and footnotes when present.
Do not reward verbosity or manufactured precision.""",
    "patient": """For patients, require a calm, intelligible explanation in everyday language.
Explain necessary jargon without changing its meaning. Keep warnings and uncertainty clear when
present. Do not require or reward new advice, definitions, warnings or reassurance.""",
}
STYLE = """Judge only suitability for the indicated audience and question, independently of
source support. Assess language for register and use of the question's language, clarity for
readability, and framing for appropriate emphasis and uncertainty. Do not assume missing facts. """
PAIR = """Independently compare two anonymous responses to the same question on suitability
for the target audience. Ignore ordering. Prefer clear, useful, appropriately qualified language.
Do not reward length, extra claims or citation counts. Return tie for equal suitability or
unassessable only if comparison is impossible. """
STYLE_SCHEMA = record(language=BOOL, clarity=BOOL, framing=BOOL, reason=TEXT)
PAIR_SCHEMA = record(preference=choice("A", "B", "tie", "unassessable"), reason=TEXT)


def suitability(judge, q, response):
    result = judge(
        "audience",
        STYLE + RUBRICS[q["audience"]],
        {"question": q["question"], "response": displayed(response)},
        STYLE_SCHEMA,
    )
    result["pass"] = all(result[k] for k in ("language", "clarity", "framing"))
    return result


def preference(judge, q, a, b):
    return judge(
        "preference",
        PAIR + RUBRICS[q["audience"]],
        {"question": q["question"], "A": displayed(a), "B": displayed(b)},
        PAIR_SCHEMA,
    )


def routing(audience, response):
    if response.get("skill_arm") != "with" or response.get("skill_selection") != "model":
        return "unobservable"
    if (
        response.get("status") == "error"
        or response.get("carried_abstention")
        or (response.get("stage") == "render" and response.get("status") == "insufficient")
    ):
        return "unobservable"
    loaded = response.get("skills_loaded")
    name = response.get("skill")
    if loaded is not None:
        if not isinstance(loaded, list) or not all(isinstance(item, str) for item in loaded):
            return "unobservable"
        if len(set(loaded)) > 1:
            return "ambiguous"
        if name != (loaded[0] if loaded else None):
            return "unobservable"
    if "skill" not in response:
        return "unobservable"
    if name is None:
        return "absent"
    expected = "writing-for-experts" if audience == "expert" else "writing-for-patients"
    return "correct" if name == expected else "wrong"


def skill_correct(audience, response):
    if response.get("skill_arm") != "with":
        return None
    return routing(audience, response) == "correct"
