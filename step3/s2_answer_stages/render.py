"""Paired audience rendering on identical evidence (protocol P4 support).

Takes the claims of a finished run, freezes them with the cited pages into one
packet per question and lets the model rewrite the claim texts for the reader.
Run it once per arm on the same --source:

    --skills off      control arm, no skill present            (without / none)
    --skills auto     both audience skills present, model picks (with / model)
    --skills oracle   only the matching skill, use requested    (with / oracle)

Every arm receives the byte-identical packet; evidence_sha256, claims_sha256
and packet_sha256 in the responses prove it."""
from step3.s3_agent_loop.cli import main

STAGE = "render"

if __name__ == "__main__":
    raise SystemExit(main(STAGE, __doc__))
