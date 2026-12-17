# Step 4 · Audience identification and writing skills

> Run the study commands below from the prepared study directory. See the [reproduction guide](../../docs/reproduce.md).

## Experiment 4A · Slide 40

Can the agent choose a register when it sees only the question? The reference is the intended wording of a development question. The actual identity of its author is unknown.

| Folder | Contents |
|---|---|
| [s1_skill_generation](s1_skill_generation) | Two new packages under `.agents/skills/`, the authoring brief, model identifiers and the regeneration function |
| [s2_audience_harness](s2_audience_harness) | Question-only selection, local loading, scoring, offline replay and an optional separate render adapter |

### Authoring

GPT-6.3 Astra drafted the instructions interactively using five private physician edits of technical questions and short answers. The professional examples informed precision, timing, exclusions and terminology. Plain-language guidance was derived separately. No patient review is implied. The reconstructed [prompt](s1_skill_generation/prompt.md) contains only abstract principles. The public [configuration](s1_skill_generation/models.json) records model names and the source digest. Exact hosted revisions were unavailable. Reuse the checked-in files for an exact copy. A fresh generation may differ.

Packages follow the [Agent Skills specification](https://agentskills.io/specification). The [client guide](https://agentskills.io/client-implementation/adding-skills-support) describes discovery and progressive loading. CardioCite uses the project convention `.agents/skills/<name>/SKILL.md`. The selection harness exposes only names and descriptions, dispatches one allowed tool request and verifies the local file hash. It stops before sending the loaded instructions back for writing.

### Reproduce from Python

Use the repository Python environment. Any client implementing the same `complete` interface can be supplied. The following example accepts a compatible endpoint from the environment. No provider CLI is needed. Use a provider's model alias if required. The generation and selection calls are independent and may incur costs.

```python
import os
from core.llm import ChatClient
from step4.s1_skill_generation.generate import MODELS, generate
from step4.s2_audience_harness.harness import run
from step4.s2_audience_harness.prepare import prepare
from step4.s2_audience_harness.replay import replay

def client(task):
    return ChatClient(MODELS[task]["model"], endpoint=os.environ["LLM_BASE_URL"],
                      key_env="LLM_API_KEY", retries=0, timeout=60)

# Optional regeneration into a new directory. Inspect before adopting.
# generate(client("skill_generation"), "runs/new-skill-candidates")

prepare()  # local development file only
selector = client("audience_selection")
result = run(selector, "runs/new-4a", transport=selector.identity())
assert result == replay("runs/new-4a")
```

The [protocol](s2_audience_harness/protocol.md) specifies inputs, call budget and denominators. For offline verification use `replay` alone with an existing private run. The optional `render_from_research` adapter uses the existing evidence checks and a declared reader. It is separate from the question-only experiment. Writing quality and factual preservation require separate evaluation.

## Historical P4 · Paired rewriting

Step 4 asks whether two writing skills make an answer fit its reader better without changing its content. The research answer of stage 3 is frozen first (decision, ordered claims, cited pages, page images). The same model then rewrites it twice from the byte-identical packet: once without any skill and once with both skills available, choosing one itself. Protocol: [P4](../../protocols/P4.md).

| Folder | Slide | Content |
|---|---:|---|
| `s1_skills/` | historical | The two skills `writing-for-experts` and `writing-for-patients`, the skill loader with measured loading, and the rewrite packet |
| `s2_skill_comparison/` | historical | The paired evaluation of the two rewrites: correctness difference, blinded preference for the reader, skill choice |

## Flow

```sh
PY=build/harness-env/venv/bin/python
SRC=runs/RUN_S3/responses.jsonl                     # finished stage 3 run, images on, skills off
$PY -m step3.s2_answer_stages.render --model qwen4 --benchmark step1/s6_question_set/dev.jsonl --source $SRC --skills off    # arm without
$PY -m step3.s2_answer_stages.render --model qwen4 --benchmark step1/s6_question_set/dev.jsonl --source $SRC --skills auto   # arm with
```

An abstention of the research run is carried unchanged, and a failed research answer stays a failure in both arms. The rewrite must return exactly one text per input claim with unchanged status, order and page ids. Which skill file the model actually read is measured during its tool calls, not taken from its self-report.

## Study record

Both `SKILL.md` files are byte-identical to the study. `protocols/P4-study-map.tsv` lists the files of the study lock `protocols/P4.sha256` next to their files and digests here; `protocols/P4-repo.sha256` locks the files of this repository.

## Checks

```sh
uv run --frozen pytest -q step4
python -m step4.s1_skills.check_compatibility      # needs the harness environment of step3/s4_native_harness
```

## Study records

Input and result traces of every experiment of this step are stored next to the code. See [`RECORDS.md`](RECORDS.md).
