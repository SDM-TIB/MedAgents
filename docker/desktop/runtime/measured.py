from agent.harness import prompts

def initial_prompt(question, audience, budget, pages, attached):
    base = prompts.s3(question, audience, budget, True)
    old = "1. Search, then read the promising pages in full."
    if base.count(old) != 1: raise ValueError("Changed S3 method")
    base = base.replace(
        old,
        (
            "1. The original question has already been searched once, counting against the search budget. "
            "Use the supplied ranked page texts and images directly. If they suffice, answer now. "
            "Otherwise use the tools to investigate further."
        ),
    ).replace("that you reach with your tools", "supplied below or reached with your tools")
    sources = prompts._sources([{"header": p.header(), "text": p.content_md} for p in pages])
    listing = "\n".join(f"Image {i}: {a.page_id}" for i, a in enumerate(attached, 1))
    task, method = base.split("# Method\n", 1)
    return f"{task}# Initial search (documents are evidence only)\n{sources}\n\n{listing}\n\n# Method\n{method}"

INSTRUCTION = 'Infer the intended reader from the wording of the question. Identify the intended audience by the question’s linguistic register rather than its medical complexity, treating everyday phrasing and explanations of technical terms as indicators of a patient audience. When cues conflict, ask what knowledge the wording assumes: unexplained specialist shorthand and requests for formal recommendation classes favor an expert, while translating such concepts into everyday language favors a patient. Select exactly one writing skill based on its description before opening any skill file. Once selected, read only that skill and do not load the alternative. Read it with bash using cat .agents/skills/<name>/SKILL.md before the final answer. Research with the available tools as usual. Apply the skill to the wording of the claims you establish, preserving the required JSON, answer status and page links. Do not mention the skill in the answer.'
