# S3 · Agent loop (slide 31)

One question, one harness process, one trace. `loop.py` builds the prompt, starts the tool service, launches the model in its native harness, enforces the wall-clock limit and writes the response record. Stages 0–2 use the same loop without tools.

| File | Content |
|---|---|
| `loop.py`, `cli.py` | run specification, per-question execution, manifest and `responses.jsonl`; the shared command line |
| `tools/search_corpus.py` | the frozen search of Step 2 behind the call budget (12 per question, top 10 page ids); a call counts once issued |
| `tools/read_page.py` | page text, optional page image or crop (pixel box), up to 2 neighbouring pages |
| `tools/bash.py` | sandboxed shell and Python in the question's workspace; may attach up to 4 images |
| `tools/service.py`, `client.py`, `mcp_server.py` | one tool implementation for every harness, reached over a local socket; MCP front end for Codex and Pi |
| `sandbox.py` | bubblewrap sandbox: no network, no home, no repository, cleared environment |
| `retrieval.py` | client of the external search program; the loop never imports search code |
| `corpus.py`, `images.py` | read-only corpus access and image delivery (PNG, longest side 2000 px, never upscaled) |
| `tracer.py` | unified trace `runs/<id>/traces/<question_id>.jsonl`: prompt, model messages, tool calls and results, budget, skill loading, errors, final answer; credentials are scrubbed |
| `config.py` | paths, budget and model loading, minimal process environment |

The model decides when the evidence is sufficient: it answers with claims that each cite page ids, or it reports `insufficient`. Reference fields of the benchmark never reach a prompt, a trace or the workspace.

## Study records

The stored study runs of this experiment are in `records/`. See [`../RECORDS.md`](../RECORDS.md) for what each file holds.
