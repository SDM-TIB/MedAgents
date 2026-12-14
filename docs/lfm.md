# Serving LFM3-VL-2B for Pi

Pi runs on the controller. A temporary GPU worker runs one OpenAI-compatible chat endpoint. Both ends of the SSH tunnel bind to IPv4 loopback. The worker receives only the runtime, followed by the requests sent to that endpoint. The harness keeps the tools and the corpus on the controller.

## Frozen model and runtime

| Component | Setting |
|---|---|
| Model identifier | `LiquidAI/LFM3-VL-2B` |
| Hugging Face commit | `2c4698d322e04fd09df81e41d9a21dbe88b438ea` |
| Original safetensors SHA-256 | `a9bb8b1c159c9d6c3007bc1c7ad8018b599f759d97da2701714e37426283e131` |
| Model execution | Native vLLM 0.34.0, eager mode, CUDA, BF16, CPU offload disabled |
| Worker environment | CPython 3.12.16, PyTorch 2.14.0, CUDA toolkit 13.0.3, Transformers 5.22.0 |
| Context | 128,000 tokens shared by text, images, tool history and generated output |
| Tool interface | `POST /v1/chat/completions`, streaming, `tool_choice=auto`, `qwen3_coder` |
| Template | `qwen3` reasoning parser, `enable_thinking=false` by default to match the Pi configuration |
| Scheduling | Up to four sequences in the engine, 8,192 scheduled tokens per batch, prefix caching disabled |

[Liquid's deployment instructions](https://docs.liquid.ai/lfm/models/lfm3-vl-2b) identify the native vLLM release and parsers. The 4,096-token example is a quick start. The [checkpoint configuration](https://huggingface.co/LiquidAI/LFM3-VL-2B/blob/2c4698d322e04fd09df81e41d9a21dbe88b438ea/config.json) sets the limit to 128,000. The scheduler can process a long prompt in chunks. The maximum batch size does not truncate a request to one chunk. Pi reserves up to 16,384 tokens for output.

The [native model implementation](https://github.com/vllm-project/vllm/blob/v0.34.0/vllm/model_executor/models/lfm3_vl.py) loads the vision encoder, projector and language model together. The original checkpoint supplies all three. No GGUF conversion or additional `mmproj` file is needed. The worker checks CUDA and hardware BF16 support, forces the vLLM implementation and disables weight offload. Image decoding, preparing inputs and running the agent still involve the host CPU. The model's [generation defaults](https://huggingface.co/LiquidAI/LFM3-VL-2B/blob/2c4698d322e04fd09df81e41d9a21dbe88b438ea/generation_config.json) are recorded at startup. The harness records the per-request sampling configuration.

The [vLLM package requirements](https://pypi.org/pypi/vllm/0.34.0/json) require Transformers below 5.23. The direct Transformers example on Liquid's site uses a separate environment. [PyTorch 2.14](https://pypi.org/pypi/torch/2.14.0/json) selects CUDA 13.0. The vLLM environment uses the matching CUDA compiler and libraries from the locked wheels. Its Python environment is separate from the PyTorch image used by [the lease manager](../infra/vast.py).

## Prerequisites and resource limits

- Use the repository root on x86-64 Linux, a synced project environment, OpenSSH and the Linux `uv` executable on `PATH`. The lock was generated with `uv 0.13.13`. The controller records the executable version and digest. Pi and the harness dependencies must already be installed.
- The worker must provide one SM 80+ GPU with hardware BF16, an [NVIDIA driver supporting CUDA 13](https://docs.nvidia.com/deploy/cuda-compatibility/latest/minor-version-compatibility.html) from branch 580 or newer, Linux x86-64, Python 3 for bootstrapping, tar, and network access to the locked packages and the public checkpoint. When needed, the bootstrap installs `g++` inside the disposable container.
- Standalone mode asks the lease manager for at least 22,500 MB of VRAM and 60 GB of disk. The worker checks for at least 14 GiB of **free** VRAM and 22 GiB of free disk before installation. It rechecks VRAM after downloading the checkpoint. These are engineering estimates. They do not prove that a particular GPU can serve any given batch.
- The vLLM target is at most 18 GiB standalone or 12 GiB on a shared worker. The target leaves at least 2 GiB free at startup. Another process can still grow, so start a shared endpoint only after the retrieval models have settled and leave space for their peak allocations. GPU allocation failures abort the run. There is no automatic reduction in model precision or context length.

## Use from the controller

The following example starts a finite **real** lease, executes one synthetic image/tool probe and then runs the Pi harness. Use it only with an authorized development input and the frozen retrieval command. Adjust the input and retrieval arguments to the registered run. The controller passes only the two endpoint variables to the harness in addition to its minimal process environment.

```python
import subprocess
import sys
from pathlib import Path

from agent.harness.config import base_env
from infra.lfm import serve
from infra.record import run

def run_pi(dev_file: Path, retrieval_cmd: str, *, ssh=None):
    seed = 20261213
    inputs = [dev_file, Path("agent/models/lfm3.yaml"), Path("agent/harness/budget.yaml")]
    with run("lfm-pi-dev", inputs, {"stage": "s3"}, seed=seed) as folder:
        with serve(folder, ssh=ssh, seconds=10800, seed=seed) as endpoint:
            endpoint.probe()
            subprocess.run(
                [sys.executable, "-m", "agent.stages.s3_agent",
                 "--model", "lfm3", "--benchmark", str(dev_file),
                 "--runs-dir", str(folder / "pi"), "--seed", str(seed),
                 "--retrieval-cmd", retrieval_cmd],
                env={**base_env(), **endpoint.env},
                check=True,
            )
```

With `ssh=None`, [serve](../infra/lfm/server.py) owns the lease, including verified release. Start it on the main Python thread because the lease manager uses signals. To reuse an existing retrieval worker, pass the SSH argument list already yielded by `infra.vast.lease`. Keep that outer lease open for the entire call and ensure that its remaining time covers setup, the experiment and shutdown. The inner context stops only the LFM process group. The outer caller remains responsible for the shared lease.

The return value exposes `url`, `model_id`, `env` and `run_dir`. The two entries in `env` are `CARDIOCITE_LFM3_BASE_URL` (ending in `/v1`) and `CARDIOCITE_LFM3_MODEL_ID`. No provider API key is required. Do not expose the unauthenticated service outside the private worker and trusted controller. Supply images as inline data URLs. Network media is restricted to a reserved invalid domain.

The default startup limit is 1,200 seconds and the overall session limit is 10,800 seconds. Setup and the probe count against the session. The remote supervisor watches SSH stdin and also enforces a finite deadline. It terminates the dedicated process group, removes its private directory and acknowledges shutdown. The controller treats missing confirmation as an error. Verify lease release on any transport failure, particularly when borrowing a worker.

## Interpreting the run record

Each call creates a fresh `<folder>/lfm/`. Existing records are never overwritten.

- `start.json` records the repository commit, input hashes, model lock, seed, deadlines and lease ownership. The SSH payload contains only the executable, worker code, dependency lock and checkpoint lock. The worker hashes the model, tokenizer, template and Python files against [checkpoint.json](../infra/lfm/checkpoint.json) before enabling repository code. The serving process starts with offline Hub access.
- `ready.json` records the GPU, driver, runtime versions, launch command, model configuration and the verified response from `GET /v1/models`. Readiness alone certifies neither generation nor answer quality.
- The optional `probe()` sends a synthetic square, checks the streamed function name and arguments, returns a synthetic tool receipt and verifies that the model reports it. The two requests, streamed content and tool-call deltas are in `probe/`. Only a passing round-trip writes `verified.json`. This is a technical check outside the benchmark. The harness records actual question traces and tool calls separately.
- `worker.log`, `stopped.json` and `manifest.json` cover diagnostics, shutdown, elapsed time, exception type and output hashes. An owned lease also records `released.json`. Keep these records private under `runs/`.

## Offline checks

These tests use simulated responses and a local subprocess. They do not rent a GPU, download weights or run a model.

```sh
.venv/bin/python -m pytest -q infra/lfm/test_server.py
uv pip sync --dry-run --python .venv/bin/python --python-platform x86_64-manylinux_2_35 \
  --only-binary=:all: --require-hashes infra/lfm/requirements.lock
```

The dependency check resolves wheel metadata and may contact the package index. Hardware compatibility remains unverified until the real worker produces a readiness record and the image/tool probe succeeds. Neither check measures behavior near the maximum context length.

To reproduce the lock for review, compile into a separate file and compare the results before changing the versioned specification.

```sh
uv pip compile --python-version 3.12 --python-platform x86_64-manylinux_2_39 \
  --only-binary=:all: --no-annotate --no-header --generate-hashes \
  -o build/lfm-recompile.lock infra/lfm/requirements.in
diff -u infra/lfm/requirements.lock build/lfm-recompile.lock
```
