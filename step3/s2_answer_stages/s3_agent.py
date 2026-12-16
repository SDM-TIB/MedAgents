"""Stage 3, research agent: the model searches, reads and inspects pages on its own.

The model runs in its native harness with the three shared tools
(search_corpus, read_page, bash). It may search up to the shared budget, read
pages, load page images and zoom crops, and stops when it judges the evidence
sufficient or reports that it is not. --images off is the counter-check
without any image."""
from step3.s3_agent_loop.cli import main

STAGE = "s3"

if __name__ == "__main__":
    raise SystemExit(main(STAGE, __doc__))
