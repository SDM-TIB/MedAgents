# S4 · Native harness (slide 30)

Each model runs in the agent framework it is intended for. An adapter only launches that harness and translates its event stream into the unified trace; it adds no prompt text and no tool logic.

| Adapter | Harness | Model |
|---|---|---|
| `adapters/qwen.py`, `qwen_runner.py` | Qwen-Agent (`FnCallAgent`) | Qwen4-35B-A3B |
| `adapters/codex.py` (`CodexSdkAdapter`), `codex_sdk_runner.mjs` | Codex SDK | Inkling 2 Mini |
| `adapters/pi.py` | Pi coding agent | LFM3-VL-2B |
| `adapters/codex.py` (`CodexCliAdapter`) | installed `codex` CLI, existing login | GPT-6.3 Astra |

Every harness gets the same prompt, the same three tools, the same budget and the same wall clock. Context handling and sampling stay the harness's and the model card's own (see protocol [P3](../../../protocols/P3.md)). A model is therefore compared together with its harness.

## Environment

```sh
step3/s4_native_harness/setup.sh [--locked]   # creates build/harness-env; nothing is installed outside it
```

Needs `uv`, Node 22 with `npm` and `bwrap`; `codex` at `/usr/bin/codex` for Astra. `requirements.lock.txt` and `package-lock.json` are the versions of the study; `requirements-sandbox.txt` is the Python environment available to `bash` inside the sandbox.
