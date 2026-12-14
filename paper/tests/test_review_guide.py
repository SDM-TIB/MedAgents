"""The reviewer guide is blank, agrees with the unchanged form and typesets locally.

These tests read the form template, the command line parser and the handover note. They need
no question, run, packet, model or network. The typesetting test is skipped without pdflatex.
"""

import datetime
import importlib.util
import re
import shlex
import shutil
import subprocess
from pathlib import Path

import pytest

from eval import clinician_form
from eval.__main__ import parser
from eval.clinician_form.print_packet import IDENTITY
from paper import review_guide
from paper.figures import MODELS
from paper.guards import GuardError

AS_OF = datetime.date(2026, 12, 14)
FORM = clinician_form.TEMPLATE.read_text(encoding="utf-8")
HANDOVER = Path(__file__).resolve().parents[2] / "docs" / "review-handover.md"
PACKAGES = {
    "fontenc", "inputenc", "libertine", "microtype", "geometry", "xcolor", "array", "booktabs",
    "tabularx", "enumitem", "titlesec", "hyperref",
}  # fmt: skip


@pytest.fixture(scope="module")
def guide():
    return review_guide.render(AS_OF)


def body(source):
    return source.split(r"\begin{document}", 1)[1]


def displayed():
    """Read the rule for the visible name of a choice from the form itself."""
    assert "names[x]||x[0].toUpperCase()+x.slice(1)" in FORM
    names = dict(re.findall(r'(\w+):"([^"]*)"', re.search(r"names=\{([^}]*)\}", FORM)[1]))
    return lambda option: names.get(option) or option[0].upper() + option[1:]


def test_render_depends_only_on_the_date(guide):
    assert guide == review_guide.render(AS_OF)
    assert guide.count("14 December 2026") == 1
    assert review_guide.render(datetime.date(2027, 1, 2)) == guide.replace(
        "14 December 2026", "2 January 2027"
    )
    for value in (datetime.datetime(2026, 12, 14), "2026-12-14", None):
        with pytest.raises(GuardError, match="review_guide_date"):
            review_guide.render(value)


def test_every_field_lists_exactly_the_choices_of_the_form(guide):
    name = displayed()
    tables = re.findall(r"\\begin\{tabularx\}.*?\\end\{tabularx\}", guide, re.DOTALL)
    listed = [t for t in tables if re.search(r"\\opt\{[^{}]*\} &", t)]
    assert len(listed) == len(clinician_form.FIELDS)
    for field, options in clinician_form.FIELDS.items():
        prompt = review_guide.PROMPTS[field]
        assert f'"{prompt}"' in FORM
        (table,) = [t for t in listed if rf"\ui{{{prompt}}}" in t]
        assert re.findall(r"\\opt\{([^{}]*)\} &", table) == [name(k) for k in options]
    known = {name(k) for options in clinician_form.FIELDS.values() for k in options}
    assert set(review_guide.CHOICE.findall(guide)) == known


def test_quoted_passages_are_the_wording_of_the_form(guide):
    quoted = set(review_guide.QUOTED.findall(guide))
    assert len(quoted) >= 30
    assert all(f'"{text}"' in FORM or f">{text}<" in FORM for text in quoted)
    for control in ("Attach region", "Reference regions", "Export completed review", "Declared abstention"):
        assert control in quoted


def test_guide_is_refused_when_the_form_differs(tmp_path, monkeypatch):
    changed = tmp_path / "review.html"
    changed.write_text(FORM.replace('"Attach region"', '"Add region"'), encoding="utf-8")
    with monkeypatch.context() as patch:
        patch.setattr(review_guide, "TEMPLATE", changed)
        with pytest.raises(GuardError, match="Attach region"):
            review_guide.render(AS_OF)
    for field, options in (
        ("risk", ["none", "minor", "major", "critical", "fatal", "uncertain"]),
        ("content", []),
    ):
        with monkeypatch.context() as patch:
            patch.setitem(review_guide.FIELDS, field, options)
            with pytest.raises(GuardError, match="different fields or choices"):
                review_guide.render(AS_OF)
    guide = review_guide.render(AS_OF)
    review_guide.check(guide)
    with pytest.raises(GuardError, match="Not a choice of the form"):
        review_guide.check(guide.replace(r"\opt{Unreadable}", r"\opt{Illegible}", 1))
    with pytest.raises(GuardError, match="Not the form's wording"):
        review_guide.check(guide.replace(r"\ui{Zoom}", r"\ui{Magnify}", 1))


def test_guide_holds_no_case_result_or_identifier(guide):
    assert not IDENTITY.search(guide)
    lowered = guide.lower()
    assert not any(word.lower() in lowered for pair in MODELS.items() for word in pair)
    text = body(guide)
    assert "%" not in text and "http" not in lowered and "@" not in text.replace("@{}", "")
    assert not re.search(r"[0-9a-fA-F]{8,}|\bR[0-9A-F]{8,32}\b|runs/|build/|\.jsonl|kappa", text)
    # The only digits are the date, the form's own numbering and lengths of the layout.
    for allowed in (
        r"14 December 2026",
        r"\bC[12](\.[12])?\b",
        r"\bP1\b",
        r"\\ui\{[xy][01]\}",
        r"\\multicolumn\{2\}",
        r"\\textls\[90\]",
        r"\d+(\.\d+)?(pt|mm)\b",
    ):
        text = re.sub(allowed, "", text)
    assert not re.search(r"\d", text)


def test_guide_covers_what_a_reviewer_needs(guide):
    sections = " | ".join(re.findall(r"\\section\{([^{}]*)\}", guide)).lower()
    for topic in (
        "before you start",
        "the response as a whole",
        "atomic propositions",
        "evidence regions",
        "answer a and answer b",
        "cannot decide",
        "second independent reader",
        "privacy",
        "export and local return",
        "unclear points",
    ):
        assert topic in sections
    text = body(guide)
    for phrase in ("Gaps.", "abstention", "gives no medical advice", "It adds no rule", "Research only"):
        assert phrase in text


def test_source_is_plain_single_pass_pdflatex(guide):
    assert set(re.findall(r"\\usepackage(?:\[[^\]]*\])?\{([^}]*)\}", guide)) == PACKAGES
    assert guide.startswith(r"\documentclass") and guide.rstrip().endswith(r"\end{document}")
    assert not re.search(
        r"\\(input|include|write|openin|openout|url|href|includegraphics|ref|cite)\b", guide
    )
    assert set(re.sub(r"[\x20-\x7e\n]", "", guide)) == {"…"}
    stripped = re.sub(r"\\[{}\\]", "", guide)
    assert stripped.count("{") == stripped.count("}")
    opened = re.findall(r"\\begin\{(\w+)\}", guide)
    assert sorted(opened) == sorted(re.findall(r"\\end\{(\w+)\}", guide))
    assert "17365D" in guide and "author" not in guide.lower().replace("authoriz", "")


@pytest.mark.skipif(shutil.which("pdflatex") is None, reason="pdflatex is not on PATH")
def test_guide_typesets_reproducibly(tmp_path, guide):
    outputs = []
    for name in ("first", "second"):
        folder = tmp_path / name
        folder.mkdir()
        (folder / "guide.tex").write_text(guide, encoding="utf-8")
        done = subprocess.run(
            ["pdflatex", "-no-shell-escape", "-interaction=nonstopmode", "-halt-on-error", "guide.tex"],
            check=False,
            cwd=folder,
            capture_output=True,
            text=True,
            errors="replace",
            timeout=180,
        )
        assert done.returncode == 0, done.stdout[-3000:]
        outputs.append((folder / "guide.pdf").read_bytes())
    log = (tmp_path / "first" / "guide.log").read_text(encoding="utf-8", errors="replace")
    assert not re.search(r"Overfull|Underfull|Missing character|Warning|Rerun to|undefined", log)
    flat = log.replace("\n", "")
    assert "LinLibertineT.pfb" in flat and "LinBiolinumT.pfb" in flat and "pk>" not in flat
    assert int(re.search(r"Output written on guide\.pdf \((\d+) pages?", flat)[1]) <= 5
    assert outputs[0] == outputs[1] and b"/CreationDate" not in outputs[0]


def commands():
    text = HANDOVER.read_text(encoding="utf-8")
    for block in re.findall(r"```sh\n(.*?)```", text, re.DOTALL):
        yield from (shlex.split(line) for line in block.replace("\\\n", " ").splitlines() if line.strip())


def test_handover_commands_match_the_implemented_cli():
    called = []
    for words in commands():
        assert words[0] in ("python", "python3") and words[1] == "-m"
        if words[2] == "eval":
            args = parser().parse_args([w.replace("APPROVED_SIZE", "1") for w in words[3:]])
            called.append(args.func.__name__)
        else:
            assert words[2] == "eval.clinician_form.print_packet" and importlib.util.find_spec(words[2])
            assert len(words) == 4 and words[3].endswith("/review.html")
            called.append("print_packet")
    assert sorted(called) == ["compare_reviews", "ingest", "packet", "packet", "print_packet"]


def test_handover_names_what_the_gate_reads_and_states_the_status():
    text = HANDOVER.read_text(encoding="utf-8")
    names = [
        *clinician_form.CLEARANCES,
        *clinician_form.ROLES,
        *clinician_form.ROLES.values(),
        *("approved", "protocol_sha256", "valid_until", "authorizations", "run_id", "size"),
        *("eligible", "consent_confirmed", "independent"),
        *("review.html", "print.html", "restricted_key.json", "restricted_cases.json"),
        *("disagreements.jsonl", "paper.review_guide.render(as_of)"),
    ]
    assert [name for name in names if f"`{name}`" not in text] == []
    for phrase in (
        "No institutional clearance",
        "no human rating",
        "cannot authenticate",
        "not for clinical use",
    ):
        assert phrase in text
    lowered = text.lower()
    assert not any(word.lower() in lowered for pair in MODELS.items() for word in pair)
    assert not IDENTITY.search(re.sub(r"restricted_(key|cases)\.json", "", text))
    assert len(text.split()) <= 600
