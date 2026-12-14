"""P2 CLI. Commands run from the project root."""

import argparse
import json
import sys
from contextlib import redirect_stdout
from pathlib import Path

from .live import FrozenSearch
from .pipeline import context, evaluate, freeze, prepare
from .records import ROOT, encode, require


def serve(search, source, output):
    for line in source:
        try:
            request = json.loads(line)
            require(
                isinstance(request, dict) and request.keys() <= {"query", "k", "language", "translation"},
                "Bad search request",
            )
            results = search(**request)
        except (ValueError, KeyError, TypeError, RuntimeError, OSError) as exc:
            results = {"error": type(exc).__name__}
        print(encode(results), file=output, flush=True)


def main(argv=None):
    parser = argparse.ArgumentParser(
        prog="python -m retrieval", description="CardioCite development-only retrieval comparison"
    )
    subs = parser.add_subparsers(dest="action", required=True)
    precompute = subs.add_parser(
        "context", help="Cache prefixes and corpus translations without benchmark inputs"
    )
    precompute.add_argument(
        "--available", action="store_true", help="Use validated P1 OCR pages before SQLite publication"
    )
    for prep in (
        precompute,
        subs.add_parser("prepare", help="Export locked development queries and corpus units"),
    ):
        prep.add_argument(
            "--max-calls", type=int, default=0, help="Preprocessing cap, zero requires cached replies"
        )
        prep.add_argument("--workers", type=int, default=4)
        prep.add_argument("--local-port", type=int, help="Loopback-only text model, no credentials")
        prep.add_argument(
            "--local-revision", help="Model revision actually served at the loopback endpoint"
        )
    subs.add_parser("evaluate").add_argument("--index", type=Path, required=True)
    subs.add_parser("freeze").add_argument("--run", type=Path, required=True)
    one = subs.add_parser("search")
    one.add_argument("--query", required=True)
    one.add_argument("--k", type=int, default=10)
    one.add_argument("--language", choices=["en", "de"])
    server = subs.add_parser(
        "serve", help="Read one query object per line, write one results array per line"
    )
    server.add_argument(
        "--worker", action="store_true", help="Isolated GPU worker without credentials or DB"
    )
    for mode in (one, server):
        mode.add_argument("--local-port", type=int)
    args = parser.parse_args(argv)
    if args.action in ("prepare", "context"):
        action = prepare if args.action == "prepare" else context
        index = action(
            max_calls=args.max_calls,
            workers=args.workers,
            local_port=args.local_port,
            local_revision=args.local_revision,
            **({"available": args.available} if args.action == "context" else {}),
        )
        print(index.relative_to(ROOT))
    elif args.action == "evaluate":
        print(evaluate(args.index).relative_to(ROOT))
    elif args.action == "freeze":
        print(encode(freeze(args.run)))
    else:
        # Keep all model-library output off the line-oriented response channel.
        output = sys.stdout
        with (
            redirect_stdout(sys.stderr),
            FrozenSearch(worker=getattr(args, "worker", False), local_port=args.local_port) as search,
        ):
            if args.action == "serve":
                serve(search, sys.stdin, output)
            else:
                print(encode(search(args.query, args.k, language=args.language)), file=output)


if __name__ == "__main__":
    main()
