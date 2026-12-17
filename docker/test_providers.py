"""Both demos must pass the selected endpoint through to the tool runner."""
import subprocess
import sys
from pathlib import Path

import pytest


ROOT = Path(__file__).resolve().parent


@pytest.mark.parametrize("runtime", [ROOT.parent / "harness", ROOT / "desktop" / "runtime"])
def test_custom_endpoint(runtime):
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
"""], cwd=runtime, check=True)


def test_prompt_sections(tmp_path, monkeypatch):
    monkeypatch.syspath_prepend(str(ROOT.parent / "harness"))
    from agent_prompt import load_prompts

    path = tmp_path / "AGENTS.md"
    path.write_text("# Test\n\n## Persona\nLuna\n## Guideline research\nCite pages\n"
                    "## Writing skill selection\nChoose one\n## Chat routing\nRoute only\n")
    assert load_prompts(path) == ("Luna\nCite pages", "Luna\n\nRoute only", "Choose one")
    with pytest.raises(ValueError):
        path.write_text(path.read_text().replace("## Persona", "## Unknown"))
        load_prompts(path)
