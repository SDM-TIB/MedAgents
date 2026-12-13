import argparse
import csv


def parse_single_triple(triple_str):
    parts = triple_str.split()
    if len(parts) == 3:
        return tuple(parts)
    return None


def parse_grounding(grounding_str):
    """Parse a grounding string of the form 'body1 | body2 => head1 | head2'
    (same format produced by grounding_generation.py / grounding_sample.py)
    into (head_triples, body_triples)."""
    head_triples = []
    body_triples = []
    if not grounding_str.strip():
        return head_triples, body_triples

    for seg in grounding_str.split(","):
        seg = seg.strip()
        if not seg:
            continue
        if "=>" in seg:
            body_part, head_part = seg.split("=>", 1)
            for item in body_part.strip().split("|"):
                t = parse_single_triple(item.strip())
                if t:
                    body_triples.append(t)
            for item in head_part.strip().split("|"):
                t = parse_single_triple(item.strip())
                if t:
                    head_triples.append(t)
        else:
            for item in seg.split("|"):
                t = parse_single_triple(item.strip())
                if t:
                    body_triples.append(t)
    return head_triples, body_triples


def load_facts(kg_file):
    facts = []
    with open(kg_file, "r", encoding="utf-8") as f:
        for line in f:
            line = line.rstrip("\n")
            if not line:
                continue
            parts = line.split("\t")
            if len(parts) != 3:
                continue
            facts.append(tuple(parts))
    return facts


def main():
    parser = argparse.ArgumentParser(
        description="Generate an incomplete KG by removing the direct (grounding-predicted head) "
                    "triples while keeping the alternative reasoning path (body triples) intact."
    )
    parser.add_argument("--kg_file", required=True, help="Complete KG facts file (TSV: head\\trelation\\ttail)")
    parser.add_argument("--grounding_file", required=True, help="Filtered grounding TSV with a 'grounding' column")
    parser.add_argument("--output_file", required=True, help="Output path for the incomplete KG")
    args = parser.parse_args()

    facts = load_facts(args.kg_file)
    print(f"Loaded {len(facts)} facts from {args.kg_file}")

    to_remove = set()
    with open(args.grounding_file, "r", encoding="utf-8") as f:
        reader = csv.DictReader(f, delimiter="\t")
        for row in reader:
            grounding_str = row.get("grounding", "")
            head_triples, _ = parse_grounding(grounding_str)
            to_remove.update(head_triples)

    print(f"Identified {len(to_remove)} distinct direct-evidence triples to remove")

    kept = [t for t in facts if t not in to_remove]
    removed_count = len(facts) - len(kept)
    print(f"Removed {removed_count} triples; {len(kept)} remain in the incomplete KG")

    with open(args.output_file, "w", encoding="utf-8", newline="\n") as f:
        for t in kept:
            f.write("\t".join(t) + "\n")

    print(f"Incomplete KG saved to {args.output_file}")


if __name__ == "__main__":
    main()
