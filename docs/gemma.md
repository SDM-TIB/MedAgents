# P5 judge on a private GPU

This route serves one Google Gemma 4 checkpoint to the P5 evaluation process through a temporary SSH tunnel. The controller runs the evaluation. The GPU worker receives the requests sent to that endpoint. A technical probe checks the transport and a simple image task. It does not validate scientific judgments or authorize clinical use.

## Source and deployment contract

The [Google checkpoint at the pinned revision](https://huggingface.co/google/gemma-4-26B-A4B-it/tree/4d7ae4984b7db7de8f8457170b3f1a419ee76d52) was accessible without authentication on 2026-12-13. The [repository metadata](https://huggingface.co/api/models/google/gemma-4-26B-A4B-it/revision/4d7ae4984b7db7de8f8457170b3f1a419ee76d52?blobs=true) identified the repository as public and ungated and listed Apache-2.0. Anonymous GET requests for bytes 0–15 returned HTTP 206 for both weight shards and the tokenizer. This check involved no agreement click, credential or inference. A range request establishes access at that time. Complete verification requires the download and hash checks on the worker.

| Property | Frozen value |
|---|---|
| Repository | `google/gemma-4-26B-A4B-it` |
| Model and tokenizer revision | `4d7ae4984b7db7de8f8457170b3f1a419ee76d52` |
| Served model name | `gemma-4-26b-a4b-it-4d7ae4984b7db7de8f8457170b3f1a419ee76d52` |
| Checkpoint | Nine [locked files](../infra/gemma/checkpoint.json), including 51,612,009,916 bytes of safetensors weights |
| Engine | vLLM 0.34.0, native CUDA implementation, BF16, eager mode, one GPU, Triton MoE kernels, lazy safetensors loading, no CPU weight offload |
| Context | 128,000 tokens across input and output, below the checkpoint's [262,144-token maximum](https://huggingface.co/google/gemma-4-26B-A4B-it/blob/4d7ae4984b7db7de8f8457170b3f1a419ee76d52/config.json) |
| Images | Up to 64 per request, 1,120 soft tokens per image at most, inline data URLs |
| Scheduling | Up to eight active sequences, 4,096 scheduled tokens per batch, chunked prefill and hybrid KV caching enabled, prefix caching and FlashInfer autotuning disabled |
| Transport | Authenticated `POST /v1/chat/completions`, strict JSON Schema, thinking disabled, no streaming |

The [official vLLM Gemma 4 recipe](https://docs.vllm.ai/projects/recipes/en/stable/Google/Gemma4.html) describes multi-image prompts, visual token budgets and guided decoding. The image budget uses the largest documented setting to preserve more page detail. That is a design choice pending empirical evaluation. Request byte limits, the model context and the evaluation protocol may bind before the server's image limit. The [structured output interface](https://docs.vllm.ai/en/v0.34.0/features/structured_outputs/) constrains the response format. The English judge prompt must still explain the intended meaning of the labels. The evaluator checks the resulting judgments separately.

## Runtime and credentials

Use an x86-64 Linux controller with the project environment, OpenSSH and the Linux `uv` executable on `PATH`. The [worker](../infra/gemma/worker.py) shares the [locked GPU runtime](../infra/lfm/requirements.lock), bootstrap, CUDA checks, snapshot verification and process-group shutdown helpers with the LFM service. Its own checkpoint and serving arguments are separate. The runtime uses Python 3.12.16, PyTorch 2.14.0, Transformers 5.22.0 and CUDA 13.0.3. See [the runtime prerequisites](lfm.md) for wheel and driver details.

The [lease controller](../infra/vast.py) requests one dedicated GPU with an advertised capacity of at least 81,000 MiB and 125 GB of disk. The worker checks for at least 78 GiB of usable VRAM, of which at least 94% must be free, 80 GiB free disk, compute capability 8.0 or above and a CUDA 13-compatible driver. It checks memory again after provisioning. The engine targets 90% of total VRAM. A failed memory check or CUDA failure stops the run. The controller does not switch models or reduce precision. Image decoding, hashing and other preparation use ordinary host operations.

### Memory estimate for the integration test

The offer threshold admits the available H100 and RTX 6000D configurations and larger devices. For devices reporting 81,559 or 85,200 MiB usable, the 90% target leaves approximately 23.62 or 26.82 GiB respectively after subtracting the 48.07 GiB checkpoint size. These are planning estimates. They do not measure vLLM allocations, activations, vision workspace, routing buffers or CUDA overhead.

The [text configuration](https://huggingface.co/google/gemma-4-26B-A4B-it/blob/4d7ae4984b7db7de8f8457170b3f1a419ee76d52/config.json) specifies five global and 25 sliding-window layers. The [vLLM decoder](https://github.com/vllm-project/vllm/blob/v0.34.0/vllm/model_executor/models/gemma4.py) applies different head dimensions per layer. For one 128,000-token sequence, the unpadded global key and value payload is approximately 2.44 GiB (5 layers × 2 heads × 512 elements × 4 bytes for a BF16 pair × 128,000 tokens). [Sliding-window admission](https://github.com/vllm-project/vllm/blob/v0.34.0/vllm/v1/kv_cache_interface.py) also accounts for in-flight tokens. Allowing [two concurrent batches](https://github.com/vllm-project/vllm/blob/v0.34.0/vllm/config/vllm.py) gives approximately 1.76 GiB of local payload (25 layers × 8 heads × 256 elements × 4 bytes × (1,023 + 2 × 4,096) tokens). The resulting 4.20 GiB excludes block rounding, layout alignment and other allocator overhead. Retaining full context across all layers would instead require about 26.86 GiB before overhead, so the launch explicitly requires the hybrid cache manager.

Eight is the scheduler's upper limit for active sequences. Requests share the cache. A long request may reduce concurrency. The target of 128,000 tokens applies to a single request. Verify the advertised context and the real workload on the selected GPU before making any claim about capacity or throughput.

### Private transport

The worker downloads the allowlisted files at the specified revision anonymously with implicit Hub tokens disabled. It checks their sizes and SHA-256 values before starting the engine, which uses the local snapshot for both model and tokenizer with both revision flags supplied and Hub network access disabled. A missing file, digest mismatch or access restriction stops this route. Never accept access terms on behalf of another operator.

Only IPv4 loopback is bound at each end of the SSH tunnel. The controller creates a fresh random 256-bit bearer token in memory. It sends the token in an SSH stdin frame over a verified host connection. The remote supervisor transfers it through an anonymous pipe. Only the serving process receives it through the [vLLM authentication environment](https://github.com/vllm-project/vllm/blob/v0.34.0/vllm/entrypoints/serve/middleware/register.py). The token is absent from the archive and command arguments. The controller discards raw engine output and records the worker's provisioning events and controlled diagnostic labels. Remote core dumps are disabled.

The returned `endpoint.env` contains only `CARDIOCITE_JUDGE_PORT` and `CARDIOCITE_JUDGE_API_KEY`. Pass them directly to the trusted evaluation process and never print, serialize or persist the mapping. Do not copy it to the answer agents, tool sandbox, source maps or launch arguments. Use a trusted controller and worker because privileged processes can inspect process memory and environments.

## Operating the service

[serve](../infra/gemma/server.py) requires a fresh outer run directory. It creates a private `gemma/` subdirectory. Call it from the main Python thread because the lease manager uses signal handlers. The example below **rents a real GPU and issues real model requests**. Use it only for an authorized run. It performs the infrastructure check and the independent synthetic P5 suite. Place any separately approved P5 evaluation inside the same context and pass `--provider gemma-vllm` explicitly.

```python
import os
import subprocess
import sys
from pathlib import Path

from infra.gemma import serve
from infra.record import run

with run("p5-gemma", [Path("eval/gemma.json")], {"scope": "synthetic"}) as folder:
    with serve(folder, seconds=10800, startup_seconds=1800) as endpoint:
        endpoint.probe()
        subprocess.run(
            [sys.executable, "-m", "eval.probe", "--live", "--suite",
             "--provider", "gemma-vllm"],
            env={"PATH": os.defpath, "LANG": "C.UTF-8", **endpoint.env},
            check=True,
        )
```

1. Before yielding, the controller verifies that anonymous access to `/v1/models` returns 401, an authenticated call returns 200, and the sole model ID and configured context match. It also checks the worker's launch arguments and snapshot record.
2. `endpoint.probe()` submits a synthetic red square in PNG and a blue square in WebP. It requires the exact two colors in order, the expected model name, a normal stop and the strict output shape. The probe consumes one request outside the benchmark. The four P5 suite requests in the example are separate.
3. On exit, the controller closes SSH stdin. The remote supervisor ends the dedicated process group, removes the temporary worker directory and reports shutdown. It has its own finite deadline in case of controller loss. The outer lease manager attempts release even on failure. Confirm `released.json` before treating the lease as closed. A transport interruption may prevent separate worker acknowledgement.
4. Keep `start.json`, `worker.events`, `diagnostics.json`, `ready.json`, `probe/`, `stopped.json`, `released.json` and `manifest.json` private. The manifest includes input and output hashes, checkpoint, seed, runtime and abort status. The readiness record includes hardware, software versions and launch parameters. Associate the infrastructure run ID with the separate P5 result manifest. The model name alone cannot attest to the underlying weights.

The default total limit is three hours, including provisioning. Startup has an additional 30-minute ceiling. Check the planned evaluation workload and choose a finite limit before launch. The service never schedules continuation or changes providers automatically.

## Interpreting startup diagnostics

Version `cc-gemma4-2` exited with code 1 before readiness in the synthetic integration attempt on 2026-12-13. The full run, including provisioning and release, took 562 seconds. The configured startup ceiling alone was 2,300 seconds. The checkpoint checks passed on an RTX 6000D with compute capability 12.0 and 82.63 GiB free before launch. The worker reached the engine launch step. The log retained ten generic error markers and no specific exception. These markers may describe one traceback. The available evidence establishes neither a GPU memory failure nor a kernel failure. The lease release was verified. No judge result was obtained.

Version `cc-gemma4-3` retains the pinned model, precision, context, image budget and concurrency. The runtime changes target two possible sources of variability.

* Pinning the unquantized experts to Triton removes automatic selection of FlashInfer/CUTLASS for those layers. The [vLLM backend selector](https://github.com/vllm-project/vllm/blob/v0.34.0/vllm/model_executor/layers/fused_moe/oracle/unquantized.py) and [CUTLASS capability checks](https://github.com/vllm-project/vllm/blob/v0.34.0/vllm/model_executor/layers/fused_moe/experts/flashinfer_cutlass_moe.py) show why this is relevant on SM120. Decoder attention stays automatic. [Gemma 4 configuration](https://github.com/vllm-project/vllm/blob/v0.34.0/vllm/model_executor/models/config.py) uses a Triton path when [FA4 is unavailable](https://github.com/vllm-project/vllm/blob/v0.34.0/vllm/vllm_flash_attn/flash_attn_interface.py), including SM120. Disabling FlashInfer autotuning alone does not choose the MoE backend.
* [Lazy safetensors loading](https://github.com/vllm-project/vllm/blob/v0.34.0/vllm/config/load.py) prevents automatic prefetch on network filesystems. It still loads the model on the GPU. The checkpoint verification pass reads every byte independently.

The controller filters worker output before writing it. Raw messages, tracebacks, paths, command echoes and request bodies are discarded. The launch metadata includes the controller-verified argument list and checkpoint identity. Diagnostic lines in `worker.events` begin with `CC_GEMMA_DIAGNOSTIC` and contain only recognized categories, numeric counters and allowlisted identifiers. Elapsed times begin when the controller starts reading the tunnel. A failure may include up to six traceback locations in the order `[package, file stem, line]`. Unknown names become `other`. Consult the recorded package versions when looking up source lines.

Read `diagnostics.json` after shutdown. The first specific error is a classification heuristic. Check its neighboring events before assigning a cause.

| Observation | Interpretation and next check |
|---|---|
| Last phase precedes `engine_start` | Check installation, CUDA, disk, access and file verification before investigating model kernels. |
| `host_memory` or growing `oom_kill` count | Inspect container memory counters. A shared cgroup cannot attribute a kill to one process. |
| `gpu_memory` or `kv_cache` | Compare model and available KV memory with the 128,000-token estimate and measured preflight VRAM. A full-context concurrency estimate describes server capacity under that particular load. |
| `shared_memory`, `compiler` or `backend` | Inspect the accelerator generation, selected backend, component and source line. A shared-memory limit belongs to a kernel block and differs from device VRAM. |
| `wrapper` or `unclassified` | Review earlier frames and phases. A generic engine exit cannot identify the original exception. |
| `deadline` or a controller timeout | Compare progress timing with the finite startup and total limits. A worker exit with status 1 before those limits is a separate outcome. |

During startup the supervisor samples GPU counters, cgroup v2 memory counters and available disk approximately every 20 seconds where available. A sampled peak may miss short spikes. Sampling and diagnostic ingestion end when the controller observes readiness, before any probe or evaluation request. Only the shutdown acknowledgement remains enabled. The diagnostic event cap is 256. The summary records if it was reached. On transport loss a missing summary may need to be reconstructed from the sanitized events. Verify release separately.

## Offline verification

```sh
.venv/bin/python -m pytest -q infra/gemma
```

The tests use local stubs, simulated HTTP responses and an anonymous pipe across an actual process replacement. They check model and tokenizer pinning, hardware rejection, access control, image order, schema settings, secret exclusion, teardown and abort handling. They do not download model weights, perform inference or open a lease. A live readiness record and successful probes are still necessary before relying on the service.
