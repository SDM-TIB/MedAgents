# CardioCite demonstrations

Run these commands from the repository root with Docker Desktop and Python 3.10 or later.

```sh
python3 docker/desktop/start.py
python3 docker/desktop/start.py stop
```

On Windows use `py` in place of `python3`. The [desktop guide](desktop/README.md) covers Ollama, compatible API endpoints and authorized local corpora. By default, the desktop app searches a [two-line excerpt](example/OA-rights.tsv). The excerpt lets you inspect the citation interface without a research corpus.

The [cloud build](cloud/README.md) combines the shared [harness](../harness/) with the web service in [app](app/). Running it requires separately provisioned infrastructure and data access.

These demonstrations have no clinical validation. Keep patient data out of prompts. External model calls may incur charges.
