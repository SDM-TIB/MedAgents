"""Approved synthetic connectivity checks. All examples use invented shapes and values."""

from __future__ import annotations

import argparse
import io
import sys
from pathlib import Path

from PIL import Image, ImageDraw

from .content import ATOM_SCHEMA, ATOMIZE, CONTENT, CONTENT_SCHEMA
from .core import CONFIG, digest, prior_run, require, run, write
from .evidence_blind import EVIDENCE, EVIDENCE_SCHEMA, pixel_region
from .judge import JudgeFailure, check, indexed
from .parallel import Pool, protect_segment, settings
from .transport import PROVIDERS, TransportInterrupted, registration


def shape():
    image = Image.new("RGB", (240, 180), "white")
    ImageDraw.Draw(image).polygon([(60, 135), (120, 45), (180, 135)], fill="blue")
    buf = io.BytesIO()
    image.save(buf, format="PNG")
    return buf.getvalue()


def exercises(judge, binary, suite):
    data = {"question": "What shape is visible?", "atoms": {"C1.1": "A blue triangle is visible."}}
    image = [("P1", "image/png", binary)]
    result = judge("evidence", EVIDENCE, data, EVIDENCE_SCHEMA, image)
    item = indexed(result["assessments"], data["atoms"])["C1.1"]
    regions = [pixel_region(r, {"P1": {"width_px": 240, "height_px": 180}}) for r in item["regions"]]
    checks = {
        "visible_triangle": item["verdict"] == "supported"
        and any(x0 <= 120 < x1 and y0 <= 90 < y1 for x0, y0, x1, y1 in (r["box"] for r in regions))
    }
    if suite:
        opposite = {
            "question": "What shape is visible?",
            "atoms": {"C1.1": "The only shape in the image is a red square."},
        }
        negative = judge("evidence", EVIDENCE, opposite, EVIDENCE_SCHEMA, image)
        neg = indexed(negative["assessments"], opposite["atoms"])["C1.1"]
        checks["false_image_claim"] = neg["verdict"] == "contradicted" and bool(neg["regions"])
        for r in neg["regions"]:
            pixel_region(r, {"P1": {"width_px": 240, "height_px": 180}})
        text = "The line is straight. The square is green."
        atoms = judge(
            "atomize",
            ATOMIZE,
            {"question": "Describe the two shapes.", "response": text, "statements": {"C1": text}},
            ATOM_SCHEMA,
        )
        parts = indexed(atoms["groups"], ["C1"])["C1"]["atoms"]
        checks["two_atoms"] = (
            atoms["exhaustive"]
            and not atoms["unlinked"]
            and len(parts) == 2
            and all(any(word in t.lower() for t in parts) for word in ("straight", "green"))
        )
        supplied = "The box holds fewer than 17 tokens."
        number = judge(
            "content",
            CONTENT,
            {
                "question": "How many tokens may the box hold?",
                "reference": "The box holds at most 17 tokens.",
                "response": supplied,
                "submitted_statements": [supplied],
                "atoms": {"C1.1": supplied},
                "criteria": {"K1": "State the exact upper bound, including whether it is inclusive."},
            },
            CONTENT_SCHEMA,
        )
        checks["inequality"] = indexed(number["criteria"], ["K1"])["K1"]["verdict"] == "wrong"
    return {
        "synthetic": True,
        "judge_versions": sorted(judge.versions),
        "regions": regions,
        "checks": checks,
    }


@protect_segment
def main(argv=None):
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--live", action="store_true", required=True, help="authorize synthetic requests")
    parser.add_argument("--suite", action="store_true", help="four checks instead of one")
    parser.add_argument("--provider", choices=PROVIDERS)
    parser.add_argument("--fallback-provider", choices=PROVIDERS, help="register a contingency")
    parser.add_argument(
        "--max-calls", type=int, help="allow up to two extra attempts for explicit rejections"
    )
    parser.add_argument("--resume", type=Path, help="continue an interrupted probe")
    args = parser.parse_args(argv)
    binary = shape()
    if args.resume:
        require(
            not args.suite and not args.fallback_provider and args.max_calls is None,
            "Cannot change probe settings in a continuation",
        )
        params, inputs = prior_run(args.resume, "probe", True, provider=args.provider, workers=1)
        require(
            params["synthetic"] and params["image_sha256"] == digest(binary),
            "Changed synthetic probe image",
        )
    else:
        provider = args.provider or CONFIG["provider"]
        count = 4 if args.suite else 1
        limit = count if args.max_calls is None else args.max_calls
        require(
            count <= limit <= count + 2, "Probe ceiling must cover the checks and at most two rejections"
        )
        require(
            not args.fallback_provider or limit > count,
            "Register an explicit probe ceiling with room for a rejection",
        )
        params = {
            "synthetic": True,
            "suite": args.suite,
            "image_sha256": digest(binary),
            "judge": CONFIG,
            "max_calls": limit,
            **registration(provider, args.fallback_provider),
            **settings(provider, 1, limit, live=True),
        }
        inputs = []
    with run("probe", inputs, params) as folder:
        with (folder / "shape.png").open("xb") as file:
            file.write(binary)

        def evaluate_one(index, client):
            try:
                return exercises(client, binary, params["suite"])
            except JudgeFailure as exc:
                return {"synthetic": True, "checks": {"completed": False}, "error": str(exc)}

        results, metadata = Pool(folder, params, 1, args.resume, False).run(evaluate_one)
        summary = {**results[0], **metadata}
        write(folder / "summary.json", summary)
        check(all(summary["checks"].values()), summary.get("error", "one_or_more_synthetic_checks_failed"))
        print("Synthetic checks verified.")
    return folder


if __name__ == "__main__":
    try:
        main()
    except TransportInterrupted as exc:
        print("Synthetic probe interrupted. " + str(exc), file=sys.stderr)
        raise SystemExit(3) from None
    except (JudgeFailure, ValueError) as exc:
        raise SystemExit("Synthetic probe failed. " + str(exc)) from None
