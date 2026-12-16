"""S2 · Slides 16–19 · UMLS index · Corpus and query schema. Character offsets always address the unmodified model input."""

import hashlib
import sys
from pathlib import Path

FIELDS = [
    (k, "list[text]", v)
    for k, v in (
        ("disease", "diseases, diagnoses, clinical conditions and disorders"),
        ("symptom", "clinical signs, symptoms and findings"),
        ("drug", "medications, active ingredients and drug classes"),
        ("procedure", "medical interventions, procedures and operations"),
        ("test", "diagnostic tests, imaging, laboratory tests and biomarkers"),
        ("anatomy", "organs, vessels, tissues and anatomical structures"),
        ("device", "medical devices, implants and prostheses"),
        ("measurement", "physiological parameters and clinical scores"),
        ("therapy", "therapies and treatments"),
        ("risk_factor", "risk factors for disease"),
    )
]
THRESHOLD = 0.3
EXAMPLES = [
    ("en", "The ECG showed atrial fibrillation. Heart failure and hypertension were documented."),
    ("de", "Das EKG zeigt Vorhofflimmern. Herzinsuffizienz und Bluthochdruck sind dokumentiert."),
    ("en", "Figure 2. Echocardiography in patients with aortic stenosis."),
    ("de", "Abbildung 2. Echokardiographie bei Patienten mit Aortenstenose."),
    ("en", "Heart failure"),
    ("de", "Herzinsuffizienz"),
    ("de", "Blutdruck | Herzfrequenz | Betablocker"),
    ("en", "Blood pressure | Heart rate | Beta blockers"),
    ("en", "Aspirin and metoprolol"),
    ("de", "Acetylsalicylsäure und Metoprolol"),
    ("en", "Figure 1"),
    ("de", "Abbildung 1"),
]


def extractor(src, device):
    import importlib

    import torch
    from transformers import AutoTokenizer

    src = Path(src).resolve()
    for name, h in {
        "configuration_medextractor.py": "da64610b3756bee1407720234f653d1d40d2b286335923bc0012594f27c3611f",
        "modeling_lfm2_bidirectional.py": "f171f518be2a07da48b17fdea5655cad0a2452ab548e90e8ae903143686647e2",
        "modeling_medextractor.py": "e25d26f13c0ee5f6c06dae310f7042d617b06ff7bab0c785c6e557511928132f",
    }.items():
        if hashlib.sha256((src / name).read_bytes()).hexdigest() != h:
            raise ValueError("unverified custom code")
    if src.name != "liquid" or (src / "__init__.py").exists():
        raise ValueError("Unexpected model folder")
    sys.path.insert(0, str(src.parent))
    mod = importlib.import_module("liquid.modeling_medextractor")
    if Path(mod.__file__).resolve().parent != src:
        raise ValueError("incorrect medextractor module")
    dtype = torch.bfloat16 if str(device).startswith("cuda") else torch.float32
    model = mod.MedExtractorModel.from_pretrained(src, local_files_only=True, dtype=dtype).to(device).eval()
    model._tokenizer = AutoTokenizer.from_pretrained(src, local_files_only=True, trust_remote_code=False)
    return model


def predict(model, texts, batch=32):
    spans = model.extract(texts, FIELDS, list_threshold=THRESHOLD, batch_size=batch, with_spans=True)
    if len(spans) != len(texts):
        raise ValueError("coverage")
    out = []
    for text, record in zip(texts, spans, strict=True):
        if record.get("_truncated"):
            raise ValueError("Silent truncation prohibited")
        if set(record) != {f[0] for f in FIELDS}:
            raise ValueError("Incomplete fields")
        row = []
        for label, vals in record.items():
            for v in vals:
                a, b = v["start"], v["end"]
                if not (0 <= a <= b <= len(text)) or v["text"] != text[a:b] or not (0 <= v["score"] <= 1):
                    raise ValueError("invalid offset/score")
                if a < b and text[a:b].strip():
                    row.append((a, b, label, v["score"]))
        out.append(sorted(row))
    return out
