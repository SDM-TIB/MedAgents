"""Command line entry point for the P5 research audit."""

from __future__ import annotations

import argparse
import sys
from pathlib import Path

from . import ab_skills, clinician_form, score
from .core import CONFIG, ROOT, read, require
from .transport import PROVIDERS, TransportInterrupted


def positive(value):
    n = int(value)
    if n < 1:
        raise argparse.ArgumentTypeError("must be positive")
    return n


def workers(value):
    count = positive(value)
    if count > CONFIG["max_workers"]:
        raise argparse.ArgumentTypeError("too many workers")
    return count


def live(parser, *, required):
    parser.add_argument(
        "--live",
        action="store_true",
        required=required,
        help="enable the approved judge for this run only",
    )
    parser.add_argument("--provider", choices=PROVIDERS, default=CONFIG["provider"] if required else None)
    parser.add_argument("--workers", type=workers, default=1, help="concurrent questions, default 1")
    parser.add_argument(
        "--max-calls", type=positive, required=required, help="hard limit on judge requests"
    )
    parser.add_argument("--plan", type=Path, help="test only, pinned administrative plan")
    parser.add_argument("--arm", help="test only, registered arm or comparison ID")


def continue_run(args):
    previous = getattr(args, "replay", None) or args.resume
    kind = read(previous / "manifest.json")["kind"]
    require(kind in ("score", "compare"), "Replay requires a score or comparison run")
    return (score.score if kind == "score" else ab_skills.compare)(args)


def parser():
    cli = argparse.ArgumentParser(description="CardioCite P5 evaluation and independent review")
    sub = cli.add_subparsers(required=True)
    s = sub.add_parser("score", help="evaluate one locked arm with the approved judge")
    s.add_argument("--questions", type=Path, required=True)
    s.add_argument("--responses", type=Path, required=True)
    s.add_argument("--pages", type=Path, default=ROOT / "corpus/pages.tsv")
    s.add_argument("--split", choices=["dev", "test"], required=True)
    live(s, required=True)
    s.add_argument("--fallback-provider", choices=PROVIDERS, help="register one development contingency")
    s.set_defaults(func=score.score)
    c = sub.add_parser("compare", help="compute paired differences or a blinded writing comparison")
    c.add_argument("--baseline", type=Path, required=True)
    c.add_argument("--candidate", type=Path, required=True)
    c.add_argument("--skills", action="store_true", help="enable the fixed-input writing protocol")
    live(c, required=False)
    c.set_defaults(func=ab_skills.compare)
    r = sub.add_parser("replay", help="verify score or comparison outputs offline")
    r.add_argument("--run", type=Path, dest="replay", required=True)
    r.set_defaults(func=continue_run)
    u = sub.add_parser(
        "resume", help="continue a controlled pause or explicit rejection under the original limit"
    )
    u.add_argument("--run", type=Path, dest="resume", required=True)
    u.add_argument("--live", action="store_true", required=True)
    u.add_argument("--workers", type=workers, help="override the previous worker count")
    u.add_argument("--provider", choices=PROVIDERS, help="explicitly select a compatible transport")
    u.set_defaults(func=continue_run)
    p = sub.add_parser("packet", help="prepare a local, blinded review after clearance")
    p.add_argument(
        "--source", type=Path, required=True, help="score run for clinical, comparison run for audience"
    )
    p.add_argument("--mode", choices=tuple(clinician_form.ROLES), required=True)
    p.add_argument("--reviewer", required=True, help="pseudonymous code only")
    p.add_argument("--size", type=positive, required=True)
    p.add_argument("--approval", type=Path, required=True)
    p.set_defaults(func=clinician_form.packet)
    i = sub.add_parser("import-review", help="validate a complete human export and quantify agreement")
    i.add_argument("--packet", type=Path, required=True)
    i.add_argument("--export", type=Path, required=True)
    i.add_argument("--approval", type=Path, required=True)
    i.set_defaults(func=clinician_form.ingest)
    a = sub.add_parser("agreement", help="compare two independent reviews of the same sample")
    a.add_argument("--first", type=Path, required=True)
    a.add_argument("--second", type=Path, required=True)
    a.add_argument("--approval", type=Path, required=True)
    a.set_defaults(func=clinician_form.compare_reviews)
    return cli


def main():
    args = parser().parse_args()
    try:
        args.func(args)
    except TransportInterrupted as exc:
        print(
            f"Transport interrupted ({exc}). Preserve this run and use resume within the original limit.",
            file=sys.stderr,
        )
        return 3
    except (ValueError, KeyError, TypeError, OSError) as exc:
        # Never echo untrusted input bodies, response text or credentials.
        message = str(exc) if type(exc) is ValueError else type(exc).__name__
        print("Evaluation stopped. " + message, file=sys.stderr)
        return 2
    return 0


if __name__ == "__main__":
    raise SystemExit(main())
