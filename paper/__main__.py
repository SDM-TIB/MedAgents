"""Command line entry point: `python -m paper build|check|trace`."""

from __future__ import annotations

import argparse
import sys
from pathlib import Path

from eval import core

from . import build as steps
from .guards import GuardError


def parser() -> argparse.ArgumentParser:
    cli = argparse.ArgumentParser(
        prog="python -m paper", description="CardioCite paper tables and provenance"
    )
    sub = cli.add_subparsers(dest="command", required=True)
    b = sub.add_parser("build", help="verify the named runs and write tables with provenance.json")
    b.add_argument("--spec", type=Path, required=True, help="JSON file naming the runs behind each table")
    b.add_argument("--out", type=Path, required=True, help="new output folder, never an existing one")
    b.add_argument("--draft", action="store_true", help="relax soft guards and watermark every table")
    c = sub.add_parser("check", help="verify written tables against provenance.json")
    c.add_argument("--out", type=Path, required=True)
    c.add_argument("--spec", type=Path, help="also rebuild from the runs and compare every byte")
    t = sub.add_parser("trace", help="follow one cell to its runs, questions and page regions")
    t.add_argument("--out", type=Path, required=True)
    t.add_argument("--table", required=True)
    t.add_argument("--row", required=True)
    t.add_argument("--column", required=True, help="column header or its number, counted from 1")
    t.add_argument("--question", help="show the evidence chain of this question")
    return cli


def main(argv=None) -> int:
    args = parser().parse_args(argv)
    try:
        if args.command == "build":
            record = steps.build(args.spec, args.out, draft=args.draft)
            relaxed = sorted({item["code"] for item in record["relaxed_guards"]})
            print(f"{record['status']}: {len(record['tables'])} tables in {args.out}")
            if args.draft:
                print("DRAFT, not for submission. Relaxed guards: " + (", ".join(relaxed) or "none"))
        elif args.command == "check":
            report = steps.check(args.out, args.spec)
            print(core.canonical(report))
        else:
            print("\n".join(steps.trace(args.out, args.table, args.row, args.column, args.question)))
    except GuardError as exc:
        print(f"Paper tables stopped. {exc}", file=sys.stderr)
        return 2
    except (ValueError, KeyError, TypeError, OSError) as exc:
        # Never echo file contents. An unexpected shape is reported by its type only.
        print(f"Paper tables stopped. Unexpected artifact shape ({type(exc).__name__}).", file=sys.stderr)
        return 2
    return 0


if __name__ == "__main__":
    raise SystemExit(main())
