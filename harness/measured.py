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
