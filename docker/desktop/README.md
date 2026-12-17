# CardioCite Desktop

Use Docker Desktop with Compose 2.17 or newer and Linux containers and Python 3.10 or later. For local inference, install [Ollama](https://ollama.com/download) on the host. Run from the repository root.

| Platform | Choose on launch | Download and run locally | OpenRouter |
|---|---|---|---|
| Windows PowerShell | `py docker/desktop/start.py` | `py docker/desktop/start.py local` | `py docker/desktop/start.py api` |
| macOS Terminal | `python3 docker/desktop/start.py` | `python3 docker/desktop/start.py local` | `python3 docker/desktop/start.py api` |

The launcher opens the browser at http://127.0.0.1:3842 and signs in with a random local access code. If your browser stays closed, open that address and copy the code from `docker/desktop/.local/access`. Use `py docker/desktop/start.py stop` or `python3 docker/desktop/start.py stop` to remove the container and credentials. Ollama retains its model cache.

## Local model selection

The launcher uses total RAM as a heuristic. Concurrent apps, available GPU memory and context length affect fit. At 48 GiB or more, Apple Silicon defaults to the MLX build `qwen4:35b-a3b-dflash2-nvfp4`. Windows and other machines default to `qwen4:35b-a3b-q4_K_M`. Allow at least 40 GB of free disk for these [Qwen4 builds](https://ollama.com/library/qwen4/tags). At lower capacities the launcher suggests [Qwen3.5](https://ollama.com/library/qwen3.5/tags), 9B from 16 GiB or 4B below that. Override with `--model qwen3.5:4b`. Smaller models have no study scores here.

Ollama must be reachable from Docker Desktop at `host.docker.internal:11434`. Use current Ollama with vision and tool calling. Inference runs on the host. The app builds its own temporary SQLite FTS5 index and uses the Qwen-Agent tool loop and two writing skills. This desktop search differs from the measured GPU image search.

## Corpus and privacy

A fresh checkout searches only two lines from [Kramer et al. (2020)](https://doi.org/10.1186/s12968-020-00607-1), reproduced as an excerpt under [CC BY 4.0](https://creativecommons.org/licenses/by/4.0/). See [attribution and changes](../example/OA-rights.tsv). The demo supplies this excerpt for every query to exercise citation handling. Try asking whether congenital heart disease protocols are covered in the same document.

To use your authorized Step 1 corpus, provide `build/corpus/corpus.sqlite` and matching `data/images/` before starting. Both are mounted read-only. The model download does not supply clinical documents. This software has no clinical validation.

API mode asks for an OpenRouter key or reads `OPENROUTER_API_KEY`. It sends the question, selected page text and images to the provider and can incur charges. Use only material authorized for that provider. Never submit patient data. Credentials stay in the ignored local directory until stop. Keep the port local.

## Chat interface

The sidebar lists conversations in the current browser tab. Closing the tab clears its session storage. The server keeps results and source links in memory for up to one hour after each answer. A follow-up can use the last three exchanges from the same session, limited to 650 characters per question and 900 per answer. The agent retrieves evidence again for each turn. In API mode this context also goes to the model provider. Do not enter patient data.

The React interface uses adapted [Vercel AI Elements](https://github.com/vercel/ai-elements/tree/6a8870c5b99e77bcf812ffe0bba6c3fba8fbdb12/packages/elements/src) for conversations, messages and tool calls. The Docker image serves the included bundle. To rebuild and test it with Node.js 22, run these commands from this directory.

```sh
cd chat
npm ci
npm run build
npm test
```

The interface test simulates agent responses and requires no API key or GPU.

## Choose a model and provider

Use the model identifier listed by your provider. The examples below use placeholders in angle brackets. On Windows replace python3 with py.

```sh
python3 docker/desktop/start.py local --model "<ollama-tag>"
python3 docker/desktop/start.py api --model "<openrouter-model-id>"
python3 docker/desktop/start.py api --base-url "https://provider.example/v1" --model "<model-id>"
```

The API must support Chat Completions with images, streaming and tool calling. The Qwen-Agent library handles the tool loop independently of the model name. The API launcher accepts CC_ENDPOINT and CC_MODEL as defaults. Only the exact OpenRouter URL uses OPENROUTER_API_KEY. Other endpoints use CC_API_KEY or a hidden prompt. For a local unauthenticated server, use an HTTP localhost URL and leave the prompt blank. Docker must be able to reach the host service. Never put keys in URLs or commands. Test tool handling and citation quality on your own deployment before relying on its outputs.
