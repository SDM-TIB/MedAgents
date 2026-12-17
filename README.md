[![CardioCite](docker/banner.png)](https://cardiocite-492516556185.europe-west3.run.app/)

**[Open the live demo ↗](https://cardiocite-492516556185.europe-west3.run.app/)** · [Download the benchmark](benchmark/CardioCite.xlsx?raw=true) · [Run locally](docker/desktop/)

# CardioCite

CardioCite is a research toolkit for answering questions about cardiology guidelines and checking the evidence behind each answer. It combines a guideline search assistant with a benchmark that pairs clinician and patient versions of the same question.

## Try it with Luna

Ask Luna **“What does a Class I recommendation mean?”** Then select a numbered citation to open the original guideline page. You can compare the answer with the wording in the source, including tables and footnotes.

Try a follow-up such as **“How would you explain that to a patient?”** Compare how the wording changes and which pages Luna cites.

## Explore the repository

| Resource | What you can do |
|---|---|
| [Docker](docker/) | Run the desktop app with Ollama, OpenRouter or a compatible model endpoint. A small open excerpt is included for trying out the citation interface. |
| [CardioCite Harness](harness/) | Run a question from the command line. Inspect the [agent prompt](harness/AGENTS.md), [search tools](harness/agent/tools/) and [writing skills](harness/.agents/skills/). |
| [Benchmark](benchmark/) | Explore 112 test questions in 56 clinician–patient pairs, with gold answers, reference pages, exploratory complexity labels and physician assessments for the BRINK subset. |
| [Model answers](traces/) | Compare the final [Qwen4](traces/qwen4.jsonl) and [Astra](traces/astra.jsonl) responses with the [test questions](benchmark/test.csv) using `question_id`. |

For research use only. Check the original guidelines before drawing conclusions. Please keep patient information out of the demo.

[Software license](LICENSE) · [Data and attribution](LICENSE-DATA) · [Citation](CITATION.cff)
