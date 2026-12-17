# CardioCite Harness

[AGENTS.md](AGENTS.md) defines Luna’s persona, evidence rules, writing skill selection and chat routing. The [loader](agent_prompt.py) reads these sections at startup. The research prompt combines the persona and evidence rules with the available skill descriptions. The reader instructions go into the task alongside the question and retrieved pages. The web planner receives only the persona and routing instructions.

## Command line

Run one question against a separately supplied, authorized SQLite corpus. Use a
trusted corpus and an endpoint approved to receive the question, page text and
images. This research tool does not validate clinical recommendations.

## Setup

From the repository root on Linux with Python 3.12 and SQLite FTS5, run

```sh
python3.12 -m venv .venv-harness
. .venv-harness/bin/activate
python -m pip install -r harness/requirements.lock.txt
```

Keep the hidden `.agents/skills` directory with the harness. The corpus needs
`families`, `documents`, `pages` and `page_ocr` as described in
[corpus.py](agent/harness/corpus.py). Search includes documents with
`type='guideline'`. Supply the corresponding page images at absolute paths
or relative to the harness directory or database directory.

## Check retrieval offline

```sh
python harness/run.py --corpus /path/to/corpus.sqlite --search-only 'congenital heart'
```

This returns ranked page IDs and scores without requesting an answer. Each
invocation opens the source read-only and builds a temporary FTS5 index of OCR
text. Search combines up to 64 distinct terms of at least three characters
with OR and ranks matches by BM25. This lexical baseline can produce different
results from the study retriever.

To use a running search service for the same corpus, add
`--socket /path/to/search.sock` to either command. The Unix socket must send
`READY` followed by a newline and accept one JSON request per line with
`query` and `k`. See [retrieval.py](agent/harness/retrieval.py) for ranking
formats. A socket failure will not switch to local search.

## Ask a question

Set `CC_ENDPOINT` to the Chat Completions base URL including its API prefix,
`CC_MODEL` to a model identifier with image and tool support, and
`CC_API_KEY` through your environment or secret manager. For a local service
without authentication set `CC_API_KEY=EMPTY`. All three settings are required
to avoid sending data to an implicit destination.

```sh
python harness/run.py --corpus /path/to/corpus.sqlite \
  'Which document covers congenital heart disease protocols?'
```

Standard output contains one JSON result. An `answered` result includes
claims linked to page IDs and source metadata. An `insufficient` result
indicates abstention. Both exit successfully. Errors produce a nonzero exit
code. Diagnostics go to standard error. Check cited pages independently
before using an answer.
