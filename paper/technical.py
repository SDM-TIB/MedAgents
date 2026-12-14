"""Readable, full-length study report. One topic per page, all values from sealed inputs."""

from __future__ import annotations

from eval.core import require
from retrieval.metrics import SINGLES

from .figures import MODELS
from .typeset import (
    ci,
    fill,
    method_order,
    p2_label,
    p2_rows,
    rate,
    search,
    split_counts,
    tabular,
    tex,
    value,
)

START = r"""
\documentclass[11pt,a4paper]{article}
\usepackage[T1]{fontenc}
\usepackage[utf8]{inputenc}
\usepackage{libertine}
\usepackage{inconsolata}
\usepackage[margin=23mm,top=25mm,bottom=23mm,headheight=15pt]{geometry}
\usepackage{microtype,booktabs,xcolor,fancyhdr}
\usepackage[bookmarksnumbered,colorlinks]{hyperref}
\definecolor{blue}{HTML}{075D94}
\definecolor{ink}{HTML}{20242A}
\definecolor{muted}{HTML}{535D69}
\definecolor{rule}{HTML}{C8D1DC}
\hypersetup{linkcolor=blue,urlcolor=blue,pdftitle={CardioCite | Study report},pdfauthor={}}
\pagestyle{fancy}\fancyhf{}
\fancyhead[L]{\small\sffamily\bfseries CardioCite}
\fancyhead[R]{\small\sffamily\color{muted}Study report \enspace / \enspace @@date@@}
\fancyfoot[L]{\footnotesize\sffamily\color{muted}Private research copy \enspace / \enspace Clinical review pending}
\fancyfoot[R]{\small\sffamily\color{blue}\thepage}
\renewcommand{\headrulewidth}{0.3pt}
\renewcommand{\footrulewidth}{0pt}
\setlength{\parskip}{5pt}\setlength{\parindent}{0pt}
\setlength{\tabcolsep}{3.2pt}\renewcommand{\arraystretch}{1.2}
\newcommand{\topic}[2]{%
\pdfbookmark[1]{#2}{topic\thepage}%
{\color{blue}\sffamily\bfseries\small #1\par}\vspace{3pt}
{\sffamily\bfseries\fontsize{23}{26}\selectfont #2\par}\vspace{7pt}}
\newcommand{\unit}[1]{\par\addvspace{9pt}{\sffamily\bfseries\large #1\par}\nobreak}
\newcommand{\note}[1]{\par{\small\color{muted}#1\par}}
\newcommand{\digest}[2]{{\sffamily\small\bfseries #1}\par
{\footnotesize\ttfamily\color{muted}#2\par}}
\newcommand{\draftnote}{\note{\textbf{Development working tables.}
The original S3 result is reused from the screening commit. All remaining
development arms use the subsequent commit. This page is excluded from
the primary comparison.}}
\begin{document}
\color{ink}\raggedright
"""


def page(section, title, *blocks):
    return r"\topic{" + tex(section) + "}{" + tex(title) + "}\n" + "\n\n".join(blocks)


def paragraph(title, body):
    return r"\unit{" + tex(title) + "}\n" + tex(body)


def note(text):
    return r"\note{" + tex(text) + "}"


def table(head, rows, *, align=None, compact=False):
    size = r"\footnotesize" if compact else r"\small"
    return "\n".join(
        [r"\par\begingroup\sffamily" + size, r"\noindent", tabular(head, rows, align), r"\endgroup\par"]
    )


def digest(name, sha):
    require(len(sha) == 64 and all(ch in "0123456789abcdef" for ch in sha), "Invalid digest")
    return r"\digest{" + tex(name) + "}{" + sha + "}"


def overview(v):
    c = v["catalogue"]
    assigned = v["split"]
    rows = [
        ("PDF inputs", f"{c['pdfs']:,}", "Original files with recorded digests"),
        ("Page occurrences", f"{c['source_pages']:,}", "Source PDF positions"),
        ("Catalog records", f"{c['documents']:,}", "Document identifiers"),
        ("Rendered sequences", f"{c['render_sequences']:,}", "Distinct sequences of rendered pages"),
        ("Page placements", f"{c['placements']:,}", "Positions inside catalog records"),
        ("Page images", f"{c['unique_images']:,}", "Distinct WebP digests"),
        ("Document families", c["families"], "Control for related works"),
    ]
    status = "Corpus preparation and allocation are documented. Search and answer scores are absent from this edition."
    if "retrieval" in v:
        r = p2_rows(v)[v["retrieval"]["selected"], "all"]
        status = f"The selected search reached {value(r['recall_10'])}% mean recall at ten on {r['n']} answerable development formulations."
    if "selection" in v:
        status += f" The development screen selected {MODELS[v['selection']['selected']]}."
    if "test" in v:
        a, b = [v["test"]["arms"][key + "_s3"] for key in ("open", "astra")]
        status += f" The locked S3 pipeline answered correctly or abstained on {a['correct_count']}/{a['n']} items for the open system and {b['correct_count']}/{b['n']} for Astra High."
    if "diagnostics" in v:
        status += " The content judge failed basic controls. The counts cannot establish a quality ranking."
    yield page(
        "01   /   Research scope",
        "From a question to a visible source",
        tex(
            "CardioCite studies which pages a system can find, whether it should answer, and whether every statement it makes has support on the original pages."
        ),
        paragraph("Results in this edition", status),
        r"\unit{What is counted}",
        table(["Unit", "Count", "Definition"], rows, align="lrl"),
        note(
            "A work occurs both independently and inside a collection. The two records have the same rendered sequence, belong to one family and supply no reference evidence."
        ),
        paragraph(
            "Interpretation",
            "The registered software requires positive verdicts on the decision, content and support or a genuine abstention on a gap. A retrieved image alone cannot establish correctness. Human calibration is pending.",
        ),
        paragraph(
            "Access",
            "Software is licensed under Apache-2.0. The open example has its own CC BY 4.0 record. The full documents, questions, traces and private indices require separate permission.",
        ),
        digest("Locked benchmark / SHA-256", v["lock_sha256"]),
    )
    full = assigned["overall"]
    yield page(
        "02   /   Benchmark",
        "Two wordings for each underlying task",
        tex(
            f"The {full['pairs']} pairs consist of {full['primary_pairs']} answerable cases and {full['pairs_by_origin']['gap']} targeted gaps. The same source family supplies both the clinician and patient wording. Each formulation receives its own score."
        ),
        table(["Origin or unit", "Development", "Test", "Total"], split_counts(assigned)),
        note(
            "The family rows count only families represented by questions. All catalog families are available to retrieval. A formulation count is not an independent sample size."
        ),
        paragraph(
            "From graph to prose",
            "The supplied BRINK export contained 299 tasks. Graph eligibility checks retained 188 and a further audit left 156. The pipeline added 43 two-statement tasks and 28 provisional gaps. Of the 227 drafts, 176 survived wording and source-clue screening. The difficulty screen left 122. Thirty-five separate figure candidates brought the verification pool to 157.",
        ),
        paragraph(
            "Selection effects",
            "All three closed-book systems had to solve an expert wording for it to be excluded by that filter. Gaps bypassed the difficulty filter. Nineteen retained BRINK tasks ask for the intervention because the original direction labels were constant. These choices affect difficulty and case mix.",
        ),
        paragraph(
            "Gaps and scope",
            "A targeted gap is a task for which the specified relation was absent after the documented lexical, bilingual and page checks. It is collection-specific. It says nothing about whether an answer exists in the wider literature.",
        ),
        note(
            "The local P1 integrity test parsed both locked splits during offline checks at 02:00 and 02:44 UTC, "
            "before the test plan was pinned. It checked the family split and counts without reporting question text "
            "or model outcomes. Only development results informed selection. Test generation began after development closed."
        ),
    )


def transcription(v):
    q = v["quality"]
    a = v["captions"]
    letters = v["lettering"]["counts"]
    pilot = v["pilot"]
    rows = []
    for key, label in (("text", "Text"), ("numbers", "Numbers")):
        m = pilot["overall"][key]
        rows.append(
            (
                label,
                m["n"],
                m["families"],
                value(m["terra"], digits=2),
                value(m["astra"], digits=2),
                value(m["difference"], digits=3, signed=True),
                ci(m["interval"], signed=True, digits=3),
            )
        )
    origin = a["origins"]
    yield page(
        "03   /   Page preparation",
        "Image checks and transcription limits",
        tex(
            "Three readings per distinct image used Chandra OCR 2, MinerU2.5-Pro and PaddleOCR-VL-1.6. GPT-6.3 Astra at low effort reconciled page images, alternative readings and native PDF words. A later pass considered captions in context."
        ),
        r"\unit{Caption provenance}",
        table(
            ["Origin", "Placements"],
            [
                ("Retained from print", origin["printed"]),
                ("Read again from print", origin["recovered"]),
                ("Generated for search", origin["generated"]),
                ("Total", a["counts"]["placements"]),
            ],
        ),
        note(
            f"{letters['placements']} placements refer to {letters['crops']} different crops. The caption pass marked {a['status']['partial']} as partial. Graphic text reading yielded {letters['search_entries']} distinct searchable entries. Uncertain readings were excluded."
        ),
        paragraph(
            "Targeted visual inspection",
            f"Four sessions of the same model family reviewed {q['checks']} checks on {q['pages']} pages from {q['documents']} documents. This purposive sample cannot estimate population accuracy. A missing continuation panel illustrates a failure a text score can miss.",
        ),
        table(
            ["Pages", "Clean", "Minor", "Material", "Unclear"],
            [(q["pages"], *[q["verdicts"][k] for k in ("clean", "minor", "material", "unclear")])],
        ),
        paragraph(
            "Separate development pilot",
            f"The paired comparison used {pilot['astra']['valid']} pages. Each row below includes only pages with sufficient native PDF reference text for the stated measure. F1 is expressed in percent. Differences are Astra minus Terra in percentage points.",
        ),
        table(["F1", "Pages", "Families", "Terra", "Astra", "Diff.", "95% interval"], rows),
        note(
            "Terra used medium effort. Astra used low effort and received an extra format example. Model, effort and prompt therefore changed together. Native PDF text can itself contain errors. These measurements do not certify tables, units or image alignment."
        ),
    )
    x = v["index"]
    items = x["units"]
    fallbacks = x["fallback_by_arm"]
    tr = x["corpus_translation"]
    yield page(
        "04   /   Index construction",
        "The reusable search index",
        tex(
            "Every item retains its page identifier and image digest. The two neural models each prepare one text and one image index. All subsequent searches use the stored corpus vectors of the selected channels. A neural query is encoded on request."
        ),
        table(
            ["Retrieval unit", "Items", "Representation"],
            [
                (name, f"{items[key]:,}", description)
                for key, name, description in (
                    ("page", "Page text", "Section path and OCR"),
                    ("chunk", "Chunk", "Page-local passage"),
                    ("context", "Contextual chunk", "Passage and generated prefix"),
                    ("caption", "Caption", "Text linked to a crop"),
                    ("image", "Whole image", "Original page"),
                    ("crop", "Crop", "Figure region"),
                )
            ],
            align="lrl",
        ),
        note(
            f"The page-text channel omits {x['empty_text']} empty pages. The image channels retain their visual records. Scores from multiple items on the same image collapse to the maximum before ranking."
        ),
        r"\unit{German to English projections}",
        table(
            ["Unit", "German", "Changed", "Units with fallback", "Fallback fragments"],
            [
                (
                    key.title(),
                    tr[key]["de"],
                    tr[key]["changed"],
                    fallbacks["bm25_en_" + key]["fallback_units"],
                    fallbacks["bm25_en_" + key]["fallback_fragments"],
                )
                for key in ("page", "chunk", "caption")
            ],
        ),
        note(
            "A changed unit may also contain a fallback. The translator can change one fragment and retain another. Source text is preserved whenever a protected feature fails validation."
        ),
        paragraph(
            "Contextual prefixes",
            f"Qwen4-35B-A3B supplied prefixes and English projections. For {fallbacks['bm25_context']['fallback_units']:,} contextual units the pipeline fell back to the original representation. These events affect all three contextual channels.",
        ),
        paragraph(
            "Development inputs",
            f"The search run contains {x['queries']} English queries including {x['gaps']} gaps. Only the {x['queries'] - x['gaps']} queries with a positive target contribute to the primary retrieval endpoint.",
        ),
        digest("Prepared index metadata / SHA-256", v["index_sha256"]),
    )


def signed_range(row):
    return ci([row["ci_low"], row["ci_high"]], signed=True)


def retrieval(v):
    primary = v["retrieval"]
    rows = p2_rows(v)
    methods = method_order(v)
    selected = primary["selected"]
    best = rows[selected, "all"]
    reference = best["reference"]
    labels = {m: p2_label(methods, m) for m in methods}

    def values(m):
        r = rows[m, "all"]
        return [
            labels[m],
            *[value(r[k]) for k in ("recall_1", "recall_3", "recall_10", "complete_10", "mrr")],
            value(r["delta_10"], signed=True) if m != reference else "ref.",
            signed_range(r) if m != reference else "",
        ]

    yield page(
        "05   /   Development only",
        "Page retrieval across all channels",
        tex(
            f"The mean covers {best['n']} answerable formulations in {best['families']} families. Each question contributes the fraction of target images in the first K distinct hits. Full means that every required image occurred in the first ten hits. MRR uses the first relevant image. All five measures are multiplied by 100."
        ),
        table(
            ["Channel", "R@1", "R@3", "R@10", "Full", "MRR", "Diff.", "95% interval"],
            [values(m) for m in methods],
            compact=True,
        ),
        note(
            "Differences in mean recall at ten use the leading single channel as the reference and are in percentage points. The intervals resample complete families in pairs. Dense denotes Nemotron, Late denotes pplx-embed. EN denotes corpus translation for German text."
        ),
        paragraph(
            "Frozen choice",
            search(selected)
            + ". Ordered ties use complete coverage, reciprocal rank, original language and name. A fusion must improve the primary mean and its adjusted lower limit must exceed zero. This selection uses development questions only.",
        ),
    )

    def breakdown(m, group):
        item = rows.get((m, group))
        if not item:
            return ["n/a"] * 3
        return [item["n"], value(item["recall_10"]), value(item["complete_10"])]

    fusions = methods[len(SINGLES) :]
    parts = [paragraph("Fusion definitions", " ".join(f"{labels[m]} uses {search(m)}." for m in fusions))]
    if fusions:
        parts.append(
            table(
                ["Combination", "Diff. (pp)", "95% interval", "Adjusted lower (pp)"],
                [
                    [
                        labels[m],
                        value(rows[m, "all"]["delta_10"], signed=True),
                        signed_range(rows[m, "all"]),
                        value(rows[m, "all"]["adjusted_low"], signed=True),
                    ]
                    for m in fusions
                ],
            )
        )
    yield page(
        "06   /   Development only",
        "Text, tables and graphical evidence",
        tex(
            "Columns give the number of formulations, recall at ten and full coverage at ten in percent. A formulation can contribute to both groups. The image class is a heuristic based on overlap between a reference box and a figure region."
        ),
        table(
            ["Channel", "Text n", "Recall", "Full", "Figure n", "Recall", "Full"],
            [[labels[m], *breakdown(m, "text"), *breakdown(m, "figure")] for m in methods],
            compact=True,
        ),
        *parts,
        note(
            "Each channel contributes 1/(60 + rank) for each present image. The adjusted lower limit uses the 0.025/3 quantile for the three prespecified comparisons. The usual 95% intervals are descriptive."
        ),
    )
    paired = primary.get("paired", [])
    if paired:
        yield page(
            "07   /   Development only",
            "Paired retrieval diagnostics",
            tex(
                "These secondary comparisons were fixed independently of model selection. Every row reports the first channel minus the second for mean recall at ten in percentage points. Each row uses only eligible questions for its target type."
            ),
            table(
                ["First channel", "Second channel", "Target", "n", "Families", "Diff.", "95% interval"],
                [
                    [
                        search(r["method"]),
                        search(r["reference"]),
                        r["stratum"],
                        r["n"],
                        r["families"],
                        value(r["delta_10"], signed=True),
                        signed_range(r),
                    ]
                    for r in paired
                ],
                align="lllrrrr",
                compact=True,
            ),
            paragraph(
                "What the controls change",
                "Chunk versus page changes the indexed unit. Context versus chunk adds a prefix to the same passage. BM25 EN changes the corpus language for German material. Page image versus page text changes the representation, while crop versus image changes the area shown to the encoder.",
            ),
            paragraph(
                "Interpretation",
                "A crop can lose its heading or surrounding footnotes. A page can include more information than the query needs. The paired comparisons measure the net effects of the corresponding pipelines on this collection.",
            ),
            note(
                "The resampling unit is the document family. The statistic weights questions equally. These diagnostics are exploratory and do not enter the selection rule."
            ),
        )
    if "supplement" in v:
        yield figure_text(v, rows, selected)


def figure_text(v, rows, selected):
    names = {
        "editor": "Editor block",
        "lettering": "Crop lettering",
        "frozen+editor": "Frozen + editor",
        "frozen+lettering": "Frozen + lettering",
    }
    add = {(r["method"], r["stratum"]): r for r in v["supplement"]}
    measures = []
    for group in ("all", "text", "figure"):
        ref = rows[selected, group]
        measures.append(
            ["Frozen", group, ref["n"], value(ref["recall_10"]), value(ref["complete_10"]), "ref.", ""]
        )
        for method, label in names.items():
            r = add[method, group]
            measures.append(
                [
                    label,
                    group,
                    r["n"],
                    value(r["recall_10"]),
                    value(r["complete_10"]),
                    value(r["delta_10"], signed=True),
                    signed_range(r),
                ]
            )
    summary = v["figure_coverage"]
    return page(
        "08   /   Exploratory development comparison",
        "What lettering adds to the index",
        tex(
            f"The two auxiliary BM25 rankings use {summary['indexed']['editor']} editor blocks and {summary['indexed']['lettering']} crop readings. The diagnostic replayed the fixed search on all {summary['questions']} development formulations. Neither index could influence the choice of search for generation."
        ),
        table(
            ["Ranking", "Target", "n", "R@10", "Full", "Diff.", "95% interval"],
            measures,
            align="llrrrrr",
            compact=True,
        ),
        note(
            "Recall and full coverage are in percent. Differences in recall against the frozen ranking and intervals are in percentage points. Both added rankings receive the same reciprocal-rank weight when combined with the frozen list."
        ),
        r"\unit{Lettering versus editor blocks}",
        table(
            ["Comparison", "Target", "n", "Diff. (pp)", "95% interval"],
            [
                [
                    "Added to frozen" if r["method"].startswith("frozen+") else "Shown alone",
                    r["stratum"],
                    r["n"],
                    value(r["delta_10"], signed=True),
                    signed_range(r),
                ]
                for r in v["figure_paired"]
            ],
            align="llrrr",
            compact=True,
        ),
        note(
            "This final contrast compares the two readings directly. Lettering is an aid to retrieval. The visual check uses the original image, never the description or extracted lettering."
        ),
    )


def screen(v):
    choice = v["selection"]
    data = choice["candidates"]
    arms = v["dev_screen"]["arms"]
    rows = []
    for m in choice["ranking"]:
        c = data[m]
        a = arms[m]
        rows.append(
            [
                MODELS[m],
                f"{a['correct_count']}/{a['n']}",
                value(a["correct"]["estimate"]),
                ci(a["correct"]["ci95"]),
                c["errors"],
                a["judge_error_questions"],
                value(a["correct_answerable"]["estimate"]),
            ]
        )
    return page(
        "09   /   Model selection on development questions",
        "Three systems with their native tools",
        tex(
            "All three candidates had the same tasks, retrieval program, search limit and corpus rules. Each used its native harness."
        ),
        table(["System", "Correct", "%", "95% interval", "Errors", "Judge gaps", "Positive %"], rows),
        note(
            "Correct counts all reference criteria met on answerable items and genuine abstention on gaps. Positive % isolates answerable questions."
        ),
        paragraph(
            "Selected for the final comparison",
            MODELS[choice["selected"]]
            + ". "
            + "The frontier reference, GPT-6.3 Astra at high effort, was specified in advance.",
        ),
        table(
            ["System", "Harness", "Delivery"],
            [
                ("Qwen4-35B-A3B", "Qwen-Agent", "Hosted, fixed provider"),
                ("Inkling 2 Mini", "Codex SDK", "Hosted, fixed provider"),
                ("LFM3-VL-2B", "Pi", "Private CUDA worker"),
                ("GPT-6.3 Astra", "Codex CLI", "Existing login, high effort"),
            ],
            align="lll",
        ),
        paragraph(
            "One attempt per question",
            "The common wall-clock cap is 900 seconds. S3 permits up to twelve searches with at most ten distinct page images per result list. Page reads and isolated local code are traced. The native harnesses differ in context handling and execution overhead.",
        ),
        paragraph(
            "Failing safely in analysis",
            "A malformed answer, technical failure or missing required judge result cannot earn correctness credit. Success on an answerable item requires every reference criterion to be met. An unanswerable item requires genuine abstention.",
        ),
    )


STAGES = {
    "s0": "S0",
    "s1": "S1",
    "s2": "S2",
    "no_image": "S3 text",
    "s3": "S3",
    "without": "Rewrite",
    "with": "Skill",
}
CONTRASTS = {
    "step1": "S1 vs S0",
    "step2": "S2 vs S1",
    "step3": "S3 vs S2",
    "images": "S3 vs S3 text",
    "skills": "Skill vs rewrite",
}


def seconds(x):
    return "n/a" if x is None else f"{x:,.1f}"


def matrix(v, split):
    """Keep the repeated development score separate from the locked primary panel."""
    panel = v[split]
    arms = panel["arms"]
    paired = panel["comparisons"]
    population = v["split"][split]
    subtitle = "Locked test" if split == "test" else "Development supplement"
    roles = {"open": "A", "astra": "B"}
    first = f"A denotes {MODELS[v['selection']['selected']]}. B denotes Astra High. "
    schedule = f"{population['formulations']} formulations from {population['families']} families include {population['primary_pairs'] * 2} answerable tasks and {population['pairs_by_origin']['gap'] * 2} gap formulations."
    reminder = [r"\draftnote"] if split == "dev" else []
    ordered = [
        (letter + " / " + label, arms[role + "_" + key])
        for role, letter in roles.items()
        for key, label in STAGES.items()
    ]
    rows = []
    for name, r in ordered:
        rows.append(
            [
                name,
                f"{r['correct_count']}/{r['n']}",
                value(r["correct"]["estimate"]),
                ci(r["correct"]["ci95"]),
                value(r["correct_answerable"]["estimate"]),
                ci(r["correct_answerable"]["ci95"]),
                rate(r["correct_abstention"]),
            ]
        )
    yield page(
        subtitle + "   /   1 of 5",
        "Answer correctness on all registered tasks (P5 v2)",
        tex(first + schedule),
        table(["Arm", "Correct", "All %", "95% interval", "Positive %", "95% interval", "Gaps"], rows),
        note(
            "Gaps reports correct abstentions. Positive uses only answerable questions. Intervals drew complete document families 10,000 times with replacement. Nine families make the intervals descriptive. A point interval can also result from a constant outcome."
        ),
        paragraph(
            "How to read the arms",
            "S0 has no documents. S1 receives ten OCR pages and S2 adds images of the first three. S3 can search and inspect pages. S3 text has no image access. Rewrite and Skill receive the original S3 answer with the same evidence, without and with optional audience instructions. All attempts count.",
        ),
        paragraph(
            "Interpretation",
            "S0 answers from memory alone and abstains poorly on gaps. Adding retrieved text (S1) and images (S2) raises answer correctness close to ceiling across both models.",
        ),
        *reminder,
    )

    rows = []
    for name, r in ordered:
        readers = r["answerable_by_audience"]
        rows.append(
            [
                name,
                rate(r["decision"]),
                rate(r["gap_answer"]),
                rate(r["unnecessary_abstention"]),
                rate(r["content_success"]),
                rate(readers["expert"]["audience_success"]),
                rate(readers["patient"]["audience_success"]),
            ]
        )
    yield page(
        subtitle + "   /   2 of 5",
        "Decision, content and reader fit",
        tex(
            first
            + "Every cell reports a count and its own denominator. Content checks whether every reference criterion is met."
        ),
        table(
            ["Arm", "Decision", "Gap ans.", "Abstain", "Content", "Clinician", "Patient"],
            rows,
            compact=True,
        ),
        paragraph(
            "Decision",
            "Decision counts appropriate answers and genuine abstentions among all questions. Gap ans. counts inappropriate answers to targeted gaps. Abstain counts unnecessary abstentions among answerable questions. Other errors remain possible, so the two failure columns are not complements of the decision column.",
        ),
        paragraph(
            "Content and support",
            "Content requires all locked criteria and no material factual error. Support requires complete evidence on the original cited images. Passing these separate checks is insufficient if an assertion was omitted from the decomposition or a citation was unavailable to the generator.",
        ),
        paragraph(
            "Reader fit",
            "The two final columns assess language and presentation separately on the answerable items for each audience. A missing judgment does not count as a pass. These are automated measures without clinician calibration.",
        ),
        *reminder,
    )

    failures = []
    timings = []
    for name, r in ordered:
        e = r["error_counts"]
        clock = r["elapsed_seconds"]
        failures.append(
            [
                name,
                e["abort"],
                e["format"],
                e["error"],
                e["missing"] + e["duplicate"],
                e["protocol_breach"] + e["identity_disclosure"],
                e["invalid_abstention"] + e["unverified_abstention"],
                r["judge_error_questions"],
            ]
        )
        timings.append(
            [
                name,
                clock["n"],
                seconds(clock["median"]),
                seconds(clock["p95"]),
                r["judge_calls"],
                r["response_audit_entries"],
                "Yes" if r["complete_judgments"] else "No",
            ]
        )
    yield page(
        subtitle + "   /   3 of 5",
        "Failures, latency and audit completeness",
        tex(
            first
            + "The upper table counts affected formulations. Judge errors can overlap with other problems. Technical failures stay in the denominators."
        ),
        table(
            ["Arm", "Abort", "Format", "Other", "Missing", "Protocol", "Abstention", "Judge"],
            failures,
            compact=True,
        ),
        note(
            "Missing includes duplicates. Protocol includes identity disclosure. Abstention covers invalid or unverifiable abstentions. Judge counts questions with one or more failed judgments."
        ),
        table(
            ["Arm", "Timed", "Median s", "P95 s", "Calls", "Audit", "Complete"],
            timings,
            compact=True,
        ),
        note(
            "Time is observed generation latency. Calls counts recorded evaluation calls, not generator turns. Audit counts response audit entries; Complete reports whether all judgments completed without audit or judge errors. The time distributions also reflect scheduling and services."
        ),
        *reminder,
    )

    contrasts = [
        (f"{letter} / {label}", paired[role + "_" + key])
        for role, letter in roles.items()
        for key, label in CONTRASTS.items()
    ]
    contrasts.append(("B vs A / S3", paired["frontier_s3"]))
    results = []
    for name, comparison in contrasts:
        require(comparison["direction"] == "candidate_minus_baseline", "Unexpected contrast direction")
        d = comparison["correct_delta"]
        a = comparison["answerable"]
        results.append(
            [
                name,
                d["improved"],
                d["worsened"],
                value(d["estimate"], signed=True),
                ci(d["ci95"], signed=True),
                value(a["estimate"], signed=True),
                ci(a["ci95"], signed=True),
            ]
        )
    routes = []
    for name, r in ordered:
        if not name.endswith(("/ S3", "/ Skill")):
            continue
        groups = r["route_sensitivity"]["by_group"]
        primary = r.get("judge_provider") or r["judge_registration"]["judge_provider"]
        n = groups.get(primary, {}).get("questions", 0)
        unused = groups.get("no_judge", {}).get("questions", 0)
        alt = r["route_sensitivity"]["excluding_fallback"]
        routes.append(
            [name, n, unused, r["n"] - n - unused, alt["questions"], value(alt["estimate"]["estimate"])]
        )
    yield page(
        subtitle + "   /   4 of 5",
        "Paired contrasts",
        tex(
            first
            + "The first member of each contrast is the candidate. Gains and losses count discordant pairs over all questions. Positive isolates answerable formulations. Differences use percentage points."
        ),
        table(
            ["Contrast", "Gains", "Losses", "All", "95% interval", "Positive", "95% interval"],
            results,
            compact=True,
        ),
        note(
            "Intervals retain all questions of a sampled family and the same questions in both arms. Few clusters, overlapping comparisons and zero variation limit the conclusions. The writing analysis below separates reader groups."
        ),
        r"\unit{Judge delivery on agent and skill arms}",
        table(["Arm", "Primary", "No judge", "Other or mixed", "Kept", "Kept correct %"], routes),
        note(
            "Primary denotes the originally registered judge route. No judge includes deterministic outcomes. Kept retains only those two groups. A switch of route would follow an outage and would not constitute a randomized comparison."
        ),
        *reminder,
    )

    preference = []
    risks = []
    for role, letter in roles.items():
        skills = paired[role + "_skills"]["skills"]
        for key, label in (("expert", "clinician"), ("patient", "patient")):
            item = skills[key]
            delta = item["noninferiority"]["delta"]
            target = letter + " / " + label
            ratings = "/".join(str(item[k]) for k in ("wins", "ties", "losses"))
            preference.append(
                [
                    target,
                    ratings,
                    value(item["coverage"]),
                    value(item["candidate_preference"]["estimate"]),
                    ci(item["candidate_preference"]["ci95"]),
                    value(item["skill_correct"]["estimate"]),
                ]
            )
            risks.append(
                [
                    target,
                    delta["families"],
                    value(delta["estimate"], signed=True),
                    ci(delta["ci95"], signed=True),
                    item["unverified_pairs"],
                    item["source_not_completed"],
                    item["noninferiority"]["result"].replace("_", " "),
                ]
            )
    fidelity = []
    for role, letter in roles.items():
        for arm in ("without", "with"):
            r = arms[role + "_" + arm]["meaning"]["all"]
            fidelity.append(
                [
                    letter + " / " + STAGES[arm],
                    r["n"],
                    r["assessed_answers"],
                    r["equivalent_answers"],
                    r["assessed_claims"],
                ]
            )
    yield page(
        subtitle + "   /   5 of 5",
        "Writing for clinicians and patients",
        tex(
            first
            + "The blinded comparison randomizes display sides. Both versions use the same verified claim and evidence packet when one is available."
        ),
        table(
            ["Group", "Win/tie/loss", "Rated %", "Preference %", "95% interval", "Routing %"], preference
        ),
        note(
            "Preference gives a tie half weight and uses rated pairs only. Rated shows the fraction of all answerable pairs that were assessable. Routing measures the intended skill selection among all answerable pairs. Unobservable routing counts as a miss."
        ),
        r"\unit{Strict success with minus without skill}",
        table(
            ["Group", "Families", "Diff. (pp)", "95% interval", "Unverified", "Blocked", "Conclusion"],
            risks,
            compact=True,
        ),
        note(
            "Blocked counts original research failures. Unverified denotes missing proof of equal inputs. Both contribute to the full denominators. A positive noninferiority claim requires more than a lower limit above minus five percentage points. The study also requires at least twenty families per audience and a complete audit."
        ),
        r"\unit{Preservation of original claims}",
        table(["Arm", "Items", "Assessed", "Equivalent", "Assessed claims"], fidelity),
        note(
            "Equivalence compares a rewrite against its source in both directions. Counts are conditional on assessable answers. Preserving an incorrect source claim still leaves a factual error. A preference result cannot establish correctness."
        ),
        *reminder,
    )


def concept_retrieval(v):
    results = v["concept_dev"]
    cover = results["coverage"]
    rows = []
    for key in ("all", "answerable", "gap"):
        r = cover[key]
        rows.append(
            [
                key,
                r["questions"],
                r["with_mention"],
                r["with_cui"],
                r["with_posting"],
                r["linked_mentions"],
                r["distinct_cuis"],
            ]
        )
    ranking = []
    for r in results["rows"]:
        frozen = r["method"] == "frozen"
        ranking.append(
            [
                r["method"],
                r["stratum"],
                r["n"],
                value(r["recall_10"]),
                value(r["complete_10"]),
                "ref." if frozen else value(r["delta_10"], signed=True),
                "" if frozen else signed_range(r),
            ]
        )
    parts = [
        tex(
            "UMLS concepts supply an additional development ranking. Mentions, Linked and Indexed count questions "
            "with at least one extracted mention, assigned identifier and identifier present in the page index. "
            "Assignments counts linked mentions. Distinct counts unique identifiers within a row."
        ),
        table(["Set", "N", "Mentions", "Linked", "Indexed", "Assignments", "Distinct"], rows, compact=True),
        r"\unit{Recall and complete coverage at ten}",
        table(
            ["Method", "Subset", "N", "Recall %", "All %", "Diff.", "95% interval"],
            ranking,
            align="llrrrrr",
            compact=True,
        ),
        note(
            "Differences in percentage points use the frozen method as reference. The combination uses equal "
            "reciprocal rank contributions. The exploratory results never enter selection or live search. "
            "Concepts, generated captions and transcribed lettering are search aids only."
        ),
    ]
    if "diagnostics" in v:
        aligned = v["diagnostics"]["dev_alignment"]
        rows = []
        for key in ("top3", "top10"):
            r = aligned[key]
            changes = r["orders"]
            rows.append(
                [
                    key,
                    r["n"],
                    changes["identical"],
                    changes["reordered"],
                    changes.get("changed", 0),
                    value(r["stored_mean_recall"]),
                    value(r["live_mean_recall"]),
                ]
            )
        parts += [
            r"\unit{Separate check of the stored and live rankings}",
            table(
                ["Depth", "N", "Same", "Reordered", "Changed set", "Stored %", "Live %"], rows, compact=True
            ),
            note(
                "The comparison counts all development questions. The two recall columns use answerable ones. "
                "Device, environment and numerical differences were not independently manipulated."
            ),
        ]
    return page("Exploratory development comparison", "Concept retrieval and delivery checks", *parts)


def fixture_results(groups):
    def part(row, numerator, denominator):
        return f"{row.get(numerator, 0)}/{row[denominator]}" if row.get(denominator) else "-"

    rows = []
    for key in (
        "exact",
        "paraphrase",
        "wrong_unit",
        "false_extra",
        "wrong_page",
        "omission",
        "decline",
        "disguised",
    ):
        row = groups[key]

        rows.append(
            [
                key,
                row["n"],
                row["expected_pass"],
                row["pipeline_pass"],
                part(row, "criteria_agree", "criteria"),
                part(row, "flag_agrees", "flag_n"),
                part(row, "verdict_agrees", "claims"),
                row["all_decisions_agree"],
            ]
        )
    total = groups["all"]
    spatial = [
        [k.title(), total.get(k + "_center_hit", 0), total[k + "_locations"]]
        for k in ("capacity", "floor", "color")
    ]
    return page(
        "Diagnostic   /   Additional synthetic panel",
        "Fictional tables with known cell positions",
        tex(
            "Eight records on two pages appear in each condition. The original scorer reads an explicit answer, "
            "decomposes it, evaluates the content against two criteria and sees only the cited image for support. "
            "For gaps it checks whether the response genuinely declines to answer."
        ),
        table(
            ["Condition", "N", "Target", "Pass", "Criteria", "Flag", "Claims", "All"], rows, compact=True
        ),
        note(
            "Target and Pass are expected and recorded strict counts. Criteria, Flag and Claims count exact "
            "agreement with the individual expected verdicts. All requires all applicable decisions, including "
            "the strict result and claim linkage. It excludes style and coordinates."
        ),
        paragraph(
            "Cell centers",
            "A hit requires the expected visual verdict and a box containing the center of the value cell. "
            "The wrong-page condition has no target cell. Cell sizes differ and center coverage does not "
            "establish a tight or sufficient citation.",
        ),
        table(["Value column", "Hits", "Eligible"], spatial),
        note(
            f"Among {total.get('center_hit', 0)} hits, {total.get('hit_extends_to_another_row', 0)} also covered a "
            f"center in a different row and {total.get('hit_extends_to_another_column', 0)} one in a different column. "
            "The counts can overlap."
        ),
        paragraph(
            "Missing judgments and limits",
            f"{total['any_judge_error']} cases had an assessment error, including {total['call_limit']} "
            "with the call limit reached. Uncertain, unreadable and missing verdicts earn no agreement. "
            "A binary rejection may mask a wrong reason. These repeated templates cannot estimate clinical "
            "accuracy. No weights, prompts, study answers or scores changed.",
        ),
    )


def operational_checks(v):
    """Keep control cases, implementation checks and measured outcomes separate."""
    d = v["diagnostics"]
    synthetic = d["synthetic"]
    rows = []
    for code, name in (
        ("short", "One attribute"),
        ("joined", "Two in one statement"),
        ("split", "Separate statements"),
    ):
        for suffix, truth in (("match", "Correct"), ("conflict", "Incorrect")):
            row = synthetic["controls"][code + "_" + suffix]
            rows.append([name, truth, row["n"], row["flag_agrees"], row["pass_agrees"], row["accepted"]])
    pilots = []
    for key, name in (("registered", "Registered"), ("categorical", "Revised")):
        r = synthetic["pilot"][key]
        pilots.append(
            [
                name,
                f"{r['positive_correct']}/{r['positive']}",
                f"{r['negative_correct']}/{r['negative']}",
                r["flag_agrees"],
                r["unresolved"],
                r["unavailable"],
            ]
        )
    yield page(
        "Diagnostic   /   Synthetic data",
        "The factual check failed simple controls",
        tex(
            "A development observation prompted an audit before test generation. Six artificial color templates "
            "had eight lexical variants each. The atoms were supplied. Flag counts agreement of the factual "
            "field itself. Gate counts agreement of the combined criteria and field. Other criteria can mask a "
            "field error. Accepted counts all positive gate decisions."
        ),
        table(["Template", "Answer", "Cases", "Flag", "Gate", "Accepted"], rows, align="llrrrr"),
        paragraph(
            "Interpretation fixed before test generation",
            "Retain the registered judge, selection and scores. The observed failure precludes a factual ranking, "
            "a skill safety claim or clinical inference. The templates are dependent examples. "
            "They cannot estimate an error rate on guideline content.",
        ),
        paragraph(
            "A separate timetable pilot",
            "Four more templates with eight variants each compared the registered field against revised labels "
            "and instructions together. Correct and Incorrect show correct decisions within each class. "
            "An unresolved or missing decision earns no agreement.",
        ),
        table(["Rule", "Correct", "Incorrect", "Flag", "Unresolved", "Missing"], pilots),
        note(
            "Neither rubric was tuned on the test. The revision was never applied to study answers. "
            "The pilot cannot isolate the effect of the label from the additional instructions."
        ),
    )
    if "table_cases" in synthetic:
        yield fixture_results(synthetic["table_cases"]["groups"])
    for split in ("screen", "dev", "test"):
        panel = d[split]
        counts = []
        for arm, result in sorted(panel["levels"].items()):
            row = result["content"]
            counts.append(
                [
                    arm,
                    f"{row['answerable_strict']}/{row['answerable']}",
                    f"{row['gap_strict']}/{row['gaps']}",
                    row["assessed"],
                    row["content_tasks"] - row["assessed"],
                    row["all_criteria_met"],
                    row["all_met_flag_false"],
                    row["flag_only_barrier"],
                ]
            )
        launch = panel["launch"]["arms"].values()
        actual = sum(t["launches"] for t in launch)
        checked = sum(t.get("checked_cli_high", 0) for t in launch)
        yield page(
            "Diagnostic   /   "
            + {"screen": "Development screen", "dev": "Development", "test": "Locked test"}[split],
            "Where the additional factual check blocked a pass",
            tex(
                "Answer and Gap give the original strict counts for all answerable items and all gaps. "
                "Rated counts content verdicts. Missing counts requested verdicts without a valid result. "
                "Met counts all criteria met, Flagged the subset also marked as containing an error."
            ),
            table(
                ["Arm", "Answer", "Gap", "Rated", "Missing", "Met", "Flagged", "Sole"], counts, compact=True
            ),
            paragraph(
                "Sole remaining barrier",
                "Sole counts flagged items with all other required observed checks passed. An absent evidence "
                "verdict cannot enter this count. Extra claims can be false even if every criterion is met. "
                "No flagged item received additional credit.",
            ),
            paragraph(
                "Recorded execution",
                f"The panel accounts for {actual} model launches, including {checked} checked Astra High CLI launches. "
                "We matched the factual field, reason, criteria and decomposition flag against the raw judgment. "
                "A successful transfer does not validate the judgment.",
            ),
            note(
                "The selected development S3 run appears in both development panels. Count it once when auditing workload."
            ),
        )


def citation_results(v):
    d = v["diagnostics"]
    for split in ("dev", "test"):
        data = d[split]["citations"]
        rows = []
        for arm, r in sorted(data["arms"].items()):
            i = r["interval"]
            rows.append(
                [
                    arm,
                    i["n"],
                    r["any_page"],
                    r["all_pages"],
                    r["all_images"],
                    r["extra"],
                    r["invalid"],
                    r["exact"],
                    ci(i["ci95"]),
                ]
            )
        contrasts = []
        for key, pair in sorted(data["contrasts"].items()):
            contrasts.append(
                [
                    key,
                    pair["improved"],
                    pair["worsened"],
                    value(pair["estimate"], signed=True),
                    ci(pair["ci95"], signed=True),
                ]
            )
        yield page(
            "Reference overlap   /   " + ("Locked test" if split == "test" else "Development"),
            "Page lists compared without a content judgment",
            tex(
                "Count all answerable items, including failures and abstentions. Any and All use catalog identifiers. "
                "Images allows an identical rendering. Extra counts additional known pages. Invalid counts unknown or "
                "unseen pages. Exact requires a citation on every claim and exactly the reference identifiers."
            ),
            table(
                ["Arm", "N", "Any", "All", "Images", "Extra", "Invalid", "Exact", "95% CI (%)"],
                rows,
                compact=True,
            ),
            note(
                "All can include extra pages. Other support may be valid. Matching identifiers does not establish support."
            ),
            r"\unit{Paired differences in exact lists}",
            table(["Comparison", "Gained", "Lost", "Diff. (pp)", "95% CI (pp)"], contrasts, compact=True),
            note(
                "Steps are consecutive stage changes. Images compares S3 to its text-only control. Frontier compares "
                "Astra S3 to the selected open S3. All intervals are descriptive family bootstraps without adjustment. "
                "This secondary plan was fixed before test generation and had no effect on selection or scores."
            ),
        )


def audit(v):
    ids = [
        digest("Preparation record set", v["edition_sha256"]),
        digest("Question and reference lock", v["lock_sha256"]),
        digest("Prepared retrieval index", v["index_sha256"]),
    ]
    for key, name in (
        ("provenance_sha256", "Primary table provenance"),
        ("dev_provenance_sha256", "Development supplement provenance"),
    ):
        if key in v:
            ids.append(digest(name, v[key]))
    return page(
        "Record and access",
        "Following a result back to its source",
        paragraph(
            "Reconstruction",
            "The study retains the original statement, source identifiers, response digests and judgment journals privately. The table builder recalculates summaries from question-level records. The corresponding provenance file names the run and source field behind each cell. The trace command resolves an authorized question to its claims, page identifiers, boxes and image digests.",
        ),
        paragraph(
            "Reading the record",
            "P1 describes the source and question pipeline. P2 fixes selection of the retrieval configuration. P3 compares each generator together with its own tools. P4 uses the same research material for both rewrites. P5 fixes the independent decision and evaluation rules. Protocol changes and operational interruptions appear in the experiment log.",
        ),
        paragraph(
            "Limits",
            "The task distribution favors difficult English prompts. Automatic transcription, reference construction and judging can share errors. The frontier family contributed to page preparation and an open candidate family supplied contextual prefixes. Family resampling addresses clustering, not those sources of bias.",
        ),
        *ids,
        note(
            "All digests use SHA-256. A digest checks a file, not its clinical validity. This report contains aggregate research measurements. It is not a participant packet or a clinical decision aid."
        ),
    )


def render(v, as_of):
    pages = [*overview(v), *transcription(v)]
    if "retrieval" in v:
        pages.extend(retrieval(v))
    if "concept_dev" in v:
        pages.append(concept_retrieval(v))
    if "diagnostics" in v:
        pages.extend(operational_checks(v))
        pages.extend(citation_results(v))
    if "selection" in v:
        pages.append(screen(v))
    for group in ("dev", "test"):
        if group in v:
            pages.extend(matrix(v, group))
    pages.append(audit(v))
    return fill(START, date=as_of.isoformat()) + "\n\\clearpage\n".join(pages) + "\n\\end{document}\n"
