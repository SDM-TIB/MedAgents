"""Stage 1, text RAG: one model call with the OCR text of the top pages.

One search with the question as the query (the frozen retrieval of step 2);
the text of the ten best pages is placed in the prompt. No tools, no images."""
from step3.s3_agent_loop.cli import main

STAGE = "s1"

if __name__ == "__main__":
    raise SystemExit(main(STAGE, __doc__))
