"""State the lookup task before any sources, using each harness's native role."""

import json

from infra.refine.context import WideRun

ROLE = """You perform evidence lookup. The reader sees the original question next to
your result. Investigate as thoroughly as necessary, then return ONLY the missing
information. For a single fact the result is usually a name, a value or a short clause.
Keep a comparison in the order asked. Each requested fact needs one direct citation
to a page image you have actually inspected. Use another only if indispensable.
Never supply a general discussion, justification, a summary of your research,
or unrelated grades. The entire final message must be one JSON object."""


class Lookup(WideRun):
    def __init__(self, spec, question, ranking, criteria, role):
        super().__init__(spec, question, ranking, criteria)
        self.role = role

    def _compose(self, budget):
        prompt, images = super()._compose(budget)
        if self.spec.model["harness"] == "codex_cli":
            return f"{self.role}\n\n{prompt}", images
        return prompt, images

    def _run_process(self, adapter, launch):
        if adapter.name == "qwen_agent":
            request = json.loads(launch.stdin)
            if request["system_suffix"]:
                raise ValueError("Lookup requires the plain agent without added skills")
            request["system_suffix"] = self.role
            launch.stdin = json.dumps(request)
        return super()._run_process(adapter, launch)
