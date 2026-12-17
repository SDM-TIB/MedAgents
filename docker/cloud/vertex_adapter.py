"""Use the existing JSONL transport and validated CardioCite tools with Gemini."""
import json
import os
import sys
from agent.harness import config, skills
from agent.harness.adapters.base import Launch
from agent.harness.adapters.qwen import QwenAgentAdapter


class VertexAdapter(QwenAgentAdapter):
    name = "vertex"

    def launch(self, job):
        env = config.base_env()
        env.update(PYTHONPATH=str(config.REPO_ROOT), PYTHONUNBUFFERED="1",
                   GOOGLE_CLOUD_PROJECT=os.environ["GOOGLE_CLOUD_PROJECT"],
                   CC_MODEL=os.environ["CC_MODEL"])
        payload = dict(socket=job.socket_path, tools=list(job.tools), prompt=job.prompt,
                       images=[image.path for image in job.images],
                       system_suffix=skills.catalogue_xml(job.skills))
        return Launch(argv=[sys.executable, "-m", "vertex"], env=env,
                      cwd=str(job.workspace), stdin=json.dumps(payload))

    def versions(self):
        return {"vertex":"v1"}
