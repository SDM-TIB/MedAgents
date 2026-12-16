"""Stage 0, closed book: the question alone, answered from the model's memory.

No corpus, no search, no tools. Measures prior knowledge and the rate of
unsupported answers as the baseline for stages 1 to 3."""
from step3.s3_agent_loop.cli import main

STAGE = "s0"

if __name__ == "__main__":
    raise SystemExit(main(STAGE, __doc__))
