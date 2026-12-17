"""Stage 2, multimodal RAG: stage 1 plus the page images of the top three pages.

Identical search and text as stage 1; the three highest ranked pages are also
attached as native images. With --images off this stage equals stage 1."""
from step3.s3_agent_loop.cli import main

STAGE = "s2"

if __name__ == "__main__":
    raise SystemExit(main(STAGE, __doc__))
