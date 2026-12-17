"""Optional handoff to the established image-aware renderer, outside experiment 4A."""

from dataclasses import replace

from step3.s3_agent_loop.loop import QuestionRun
from step4.s1_skill_generation.generate import SKILLS


def render_from_research(spec, question, source):
    """Use a fresh render spec and a completed S3 answer with skills off.

    This path supplies the declared audience for a controlled writing task.
    Never use this path to infer or score the reader from question wording.
    The existing renderer validates source identity and rebuilds the evidence
    packet. It stages both packages for the native agent to choose between.
    """
    if spec.stage != "render":
        raise ValueError("Use a separate render run directory and stage")
    configured = replace(spec, skills_dir=SKILLS, skills_mode="auto")
    return QuestionRun(configured, question, source=source)
