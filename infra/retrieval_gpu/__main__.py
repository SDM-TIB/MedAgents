"""Bounded batch and live workers, plus a private one-shot client."""

import argparse
import json
from pathlib import Path


def main(argv=None):
    parser = argparse.ArgumentParser(prog="python -m infra.retrieval_gpu")
    modes = parser.add_subparsers(dest="action", required=True)
    run = modes.add_parser("run", help="Run pending P2 modalities on one finite lease")
    run.add_argument("--search", type=Path, required=True)
    run.add_argument("--model", choices=("dense", "late"), required=True)
    run.add_argument("--modalities", choices=("image", "text"), nargs="+", default=["image", "text"])
    serve = modes.add_parser("live", help="Host frozen retrieval during one command")
    serve.add_argument("--local-port", type=int)
    serve.add_argument("command", nargs=argparse.REMAINDER)
    for mode in (run, serve):
        mode.add_argument("--seconds", type=int, default=10800)
        mode.add_argument("--disk", type=int, default=140)
        mode.add_argument("--mem", type=int, default=45000 if mode is run else None)
        mode.add_argument("--skip", type=int, nargs="*", default=[])
    client = modes.add_parser("search", help="Submit a query to the private loopback service")
    client.add_argument("--query", required=True)
    client.add_argument("--k", type=int, default=10)
    client.add_argument("--language", choices=("en", "de"))
    client.add_argument("--connection", type=Path)
    args = vars(parser.parse_args(argv))
    action = args.pop("action")
    if action == "run":
        from .run import execute

        execute(**args)
    elif action == "live":
        from .live import live

        if args["command"][:1] == ["--"]:
            args["command"] = args["command"][1:]
        if not args["command"]:
            parser.error("live requires -- followed by a finite command")
        live(**args)
    else:
        from .client import search

        print(json.dumps(search(**args), allow_nan=False))


if __name__ == "__main__":
    main()
