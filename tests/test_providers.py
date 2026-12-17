"""Both demos must pass the selected endpoint through to the tool runner."""
import subprocess
import sys
from pathlib import Path

import pytest


@pytest.mark.parametrize("demo", ["app", "desktop"])
def test_custom_endpoint(demo):
    subprocess.run([sys.executable, "-c", """
from agent.harness import config
from agent.harness.adapters.qwen import QwenAgentAdapter
from types import SimpleNamespace
import json, os
from pathlib import Path
os.environ.update(CC_MODEL='other/vision', CC_ENDPOINT='https://example.org/v1', CC_API_KEY='test-only')
model = config.load_model('compatible')
job = SimpleNamespace(model=model, state_dir=Path('.'), socket_path='local', tools=[],
                      prompt='test', images=[], skills=[], seed=42, workspace=Path('.'))
launch = QwenAgentAdapter().launch(job)
payload = json.loads(launch.stdin)
assert model['model_id'] == payload['model'] == 'other/vision'
assert payload['base_url'] == 'https://example.org/v1'
assert launch.env[payload['api_key_env']] == 'test-only'
assert 'test-only' not in launch.stdin
assert payload['use_raw_api'] and 'extra_body' not in payload['generate_cfg']
"""], cwd=Path("demo", demo, "runtime"), check=True)
