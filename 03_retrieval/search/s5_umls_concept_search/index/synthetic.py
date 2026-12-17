"""S2 · Slides 16–19 · UMLS index · Invented vocabulary, pages and stand-in models for the software tests. No UMLS or guideline content."""

import hashlib
import json
import re
import sqlite3
from pathlib import Path
from types import SimpleNamespace

from step2.s5_umls_concept_search.index.recognize import FIELDS

# Invented concept identifiers. S0000003 and S0000004 share one lowercase name.
HYPER, FAILURE, ASPIRIN, ECG, FRENCH = "S0000001", "S0000002", "S0000005", "S0000007", "S0000006"
ATOMS = [
    (HYPER, "ENG", "Hypertension", "N"),
    (HYPER, "GER", "Hypertonie", "N"),
    (HYPER, "ENG", "High blood pressure", "N"),
    (FAILURE, "ENG", "Heart failure", "N"),
    (FAILURE, "GER", "Herzinsuffizienz", "N"),
    ("S0000003", "ENG", "Cold", "N"),
    ("S0000004", "ENG", "cold", "N"),
    (ASPIRIN, "ENG", "Aspirin", "O"),
    (FRENCH, "FRE", "Hypertension artérielle", "N"),
    (ECG, "ENG", "ECG", "N"),
    (ECG, "ENG", "ECG", "O"),
    (ECG, "ENG", "ecg", "N"),
] + [(f"S00001{n:02d}", "ENG", f"Filler term n{n:02d}", "N") for n in range(40)]
# What the stand-in recogniser reports, longest names first.
DICTIONARY = {
    "diagnose | hypertension": "disease",
    "arterial hypertension": "disease",
    "high blood pressure": "disease",
    "filler term n07": "test",
    "herzinsuffizienz": "disease",
    "heart failure": "disease",
    "hypertension": "disease",
    "hypertonie": "disease",
    "aspirin": "drug",
    "cold": "symptom",
    "ecg": "test",
}
IMAGES = {n: hashlib.sha256(b"synthetic page %d" % n).hexdigest() for n in (1, 2, 3)}
CROP = hashlib.sha256(b"synthetic crop").hexdigest()
FIGURE_BOX = [100, 200, 400, 600]
LONG = "x " * 1250 + "hypertension " + "x " * 300 + "end"


def write_mrconso(path):
    """Eighteen pipe-separated columns as in MRCONSO.RRF. Only CUI, LAT, STR and SUPPRESS are read."""
    with path.open("x", encoding="utf-8") as f:
        for n, (cui, lang, name, suppress) in enumerate(ATOMS):
            cols = [cui, lang, "P", f"L{n}", "PF", f"S{n}", "Y", f"A{n}", "", "", "", "TEST", "PT", str(n)]
            f.write("|".join(cols + [name, "0", suppress, ""]) + "|\n")


def words(texts):
    return sorted({w for t in texts for w in re.findall(r"\w+|[^\w\s]+", t.lower())})


def write_tokenizers(folder):
    """Word-level stand-ins. The retriever one keeps the XLM-R ids 0, 1 and 2 for start, padding and end."""
    from tokenizers import Tokenizer, models, pre_tokenizers, processors

    names = [a[2] for a in ATOMS if a[1] in ("ENG", "GER")] + ["high blood pressure"]
    vocab = {"<s>": 0, "<pad>": 1, "</s>": 2, "<unk>": 3}
    vocab.update({w: i for i, w in enumerate(words(names), 4)})
    bio = Tokenizer(models.WordLevel(vocab, unk_token="<unk>"))
    bio.pre_tokenizer = pre_tokenizers.Whitespace()
    bio.post_processor = processors.TemplateProcessing(
        single="<s> $A </s>", special_tokens=[("<s>", 0), ("</s>", 2)]
    )
    (folder / "bioelx").mkdir()
    bio.save(str(folder / "bioelx/tokenizer.json"))
    plain = Tokenizer(models.WordLevel({"[UNK]": 0, "x": 1}, unk_token="[UNK]"))
    plain.pre_tokenizer = pre_tokenizers.Whitespace()
    (folder / "liquid").mkdir()
    plain.save(str(folder / "liquid/tokenizer.json"))
    for name in ("bioelx/config.json", "liquid/config.json"):
        (folder / name).write_text("{}\n")
    return len(vocab)


class Recogniser:
    """Reports dictionary names with exact offsets. Stands in for MedExtractor Liquid."""

    def extract(self, texts, fields, list_threshold, batch_size, with_spans):
        assert with_spans and fields == FIELDS and list_threshold == 0.3 and batch_size > 0
        out = []
        for text in texts:
            record = {name: [] for name, _, _ in FIELDS}
            for name, label in DICTIONARY.items():
                for m in re.finditer(r"(?<!\w)" + re.escape(name) + r"(?!\w)", text, re.IGNORECASE):
                    record[label].append(
                        {"start": m.start(), "end": m.end(), "text": m.group(), "score": 0.9}
                    )
            out.append(record)
        return out


class Encoder:
    """Deterministic vectors: the sum of one fixed random vector per word. Unknown words weigh little."""

    def __init__(self, size):
        import torch

        self.device = torch.device("cpu")
        self.table = torch.randn(size, 1024, generator=torch.Generator().manual_seed(7))
        self.table[:3] = 0
        self.table[3] *= 0.2

    def __call__(self, input_ids, attention_mask):
        state = self.table[input_ids] * attention_mask.unsqueeze(-1)
        return SimpleNamespace(
            last_hidden_state=state.sum(1, keepdim=True).expand(-1, input_ids.shape[1], -1)
        )


def corpus():
    """Three pages: German text with a table and a figure, one blank page, English text with a long block."""
    table = "<table><tr><th>Diagnose</th><td>Hypertension</td></tr><tr><td>Cold</td><td>Aspirin</td></tr></table>"
    blocks = {
        "doc-a_p001": [
            ("text", "## Therapie\n**Hypertonie** und Herzinsuffizienz &amp; ECG", [10, 10, 900, 90]),
            ("table", table, [10, 100, 900, 190]),
            ("figure", "![](figure-1)", FIGURE_BOX),
            ("figure_text", "Arterial Hypertension", [120, 220, 380, 300]),
        ],
        "doc-a_p002": [],
        "doc-b_p001": [
            ("text", "Hypertension, heart failure and cold.", [10, 10, 900, 90]),
            ("text", LONG, [10, 100, 900, 1300]),
        ],
    }
    pages = {}
    extra = {}
    for n, (pid, items) in enumerate(blocks.items(), 1):
        layout = []
        for j, (kind, text, box) in enumerate(items):
            b = {"id": f"b{j}", "type": kind, "text": text, "box": box}
            if kind == "figure":
                b.update(figure_index=0, file="crops/figure-1")
            layout.append(b)
        figures = []
        if n == 1:
            figures.append(
                {
                    "file": "crops/figure-1",
                    "sha256": CROP,
                    "box": FIGURE_BOX,
                    "caption": "Figure 1. Heart failure",
                    "caption_origin": "printed",
                    "caption_source_page": 1,
                    "caption_model": None,
                    "kind": "chart",
                    "crop_status": "ok",
                }
            )
        doc = pid.split("_")[0]
        pages[pid] = {
            "page_id": pid,
            "doc_id": doc,
            "family_id": "family-" + doc[-1],
            "lang": "de" if doc == "doc-a" else "en",
            "page_num": int(pid[-3:]),
            "page_count": 2 if doc == "doc-a" else 1,
            "image_sha256": IMAGES[n],
            "image_relpath": f"pages/{pid}",
            "width_px": 1000,
            "height_px": 1400,
            "section_path": ["Synthetic"],
            "content_md": "\n\n".join(b["text"] for b in layout),
            "layout_json": layout,
            "figures": figures,
        }
        extra[pid] = {
            "printed_page": str(n),
            "source_sha256": IMAGES[n],
            "source_page_num": str(n),
            "source_page_id": pid,
        }
    key = "doc-a_p001_f001"
    placements = {
        key: {
            "id": key,
            "page_id": "doc-a_p001",
            "image_sha256": IMAGES[1],
            "figure_on_page": 1,
            "box_px": FIGURE_BOX,
            "crop_sha256": CROP,
        }
    }
    readings = {
        CROP: {
            "crop_sha256": CROP,
            "retrieval_only": True,
            "box_px": FIGURE_BOX,
            "image_sha256": IMAGES[1],
            "status": "partial",
            "regions": [[0, 0, 500, 500, "Hypertonie", False], [500, 500, 1000, 1000, "Aspirin?", True]],
        }
    }
    exported = {CROP: {"id": CROP, "text": "Hypertonie"}}
    return pages, extra, placements, readings, exported


def write_edition(root, pages, readings):
    """The two private sources that the independent rejoin reads, in a temporary root."""
    (root / "build/corpus").mkdir(parents=True)
    db = sqlite3.connect(root / "build/corpus/corpus.sqlite")
    db.execute(
        "create table page_ocr(page_id text primary key, content_md text, layout_json text, figures text)"
    )
    db.executemany(
        "insert into page_ocr values(?,?,?,?)",
        (
            (pid, p["content_md"], json.dumps(p["layout_json"]), json.dumps(p["figures"]))
            for pid, p in pages.items()
        ),
    )
    db.commit()
    db.close()
    folder = root / "build/figure-ocr-v1/edition"
    folder.mkdir(parents=True)
    with (folder / "readings.jsonl").open("x") as f:
        for r in readings.values():
            print(json.dumps(r), file=f)
    digest = hashlib.sha256((folder / "readings.jsonl").read_bytes()).hexdigest()
    (folder / "manifest.json").write_text(json.dumps({"outputs_sha256": {"readings.jsonl": digest}}))
    return Path(root / "build/corpus/corpus.sqlite"), folder / "manifest.json"
