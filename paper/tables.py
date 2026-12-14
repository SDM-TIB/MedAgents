"""Table definitions. Every printed cell keeps its exact value and a pointer to its source.

A cell never holds a number typed by hand. It is read from a verified run summary or from the
published P2 table, and formatted here. Captions and footnotes are generated from the same
artifacts, so a table cannot lose the note that qualifies it.
"""

from __future__ import annotations

from dataclasses import dataclass, field

from eval.core import CONFIG

from .runs import DEV_RESULTS, FIGURE_TEXT_TABLE, FigureText, Panel, Retrieval, ScoreRun

MISSING = "n/a"
INCOMPLETE = (
    "Judge results are missing for at least one question behind this value. "
    "The affected questions count as failures, so this is an incomplete measurement."
)
DESCRIPTIVE = (
    f"Descriptive interval only: fewer than {CONFIG['minimum_families']} document families "
    "or a degenerate bootstrap."
)
# flag -> (marker, footnote). Every renderer appends the marker to the cell text.
FLAGS = {"incomplete": ("†", INCOMPLETE), "descriptive": ("§", DESCRIPTIVE)}
SPLIT_NOTE = {
    "test": "Locked test set, one registered run per arm. No system was selected or tuned on these questions.",
    "dev": "Development set. These questions were used for selection, so the results are exploratory.",
}
STANDING_NOTE = "Automated judgments. Independent human calibration is pending. Not for clinical use."


@dataclass(frozen=True)
class Source:
    """Where a value was read: an artifact of one run, or a published repository file."""

    file: str
    pointer: str
    run_id: str | None = None


@dataclass(frozen=True)
class Cell:
    text: str
    value: object = None  # exact value behind the text, as recorded in the artifact
    sources: tuple[Source, ...] = ()
    questions: dict | None = None  # which per-question rows form the denominator
    flags: frozenset[str] = frozenset()


@dataclass
class Table:
    id: str
    title: str
    caption: str
    columns: list[str]
    rows: list[tuple[str, list[Cell]]] = field(default_factory=list)  # (row key, cells)
    notes: list[str] = field(default_factory=list)

    def add(self, key: str, cells: list[Cell]) -> None:
        assert len(cells) == len(self.columns), f"{self.id}: row {key} does not match the header"
        self.rows.append((key, cells))

    def footnotes(self) -> list[str]:
        """Standing notes first, then one footnote per marker that the table really uses."""
        used = {flag for _, cells in self.rows for cell in cells for flag in cell.flags}
        return self.notes + [f"{FLAGS[flag][0]} {FLAGS[flag][1]}" for flag in FLAGS if flag in used]


# ---------------------------------------------------------------------------------------------
# Formatting. One place decides how numbers are printed.
# ---------------------------------------------------------------------------------------------


def percent(value, *, signed=False) -> str:
    """A proportion in percent, or a difference in percentage points when signed."""
    if value is None:
        return MISSING
    text = f"{100 * value:.1f}"
    if float(text) == 0:
        return "0.0"  # never "-0.0" or "+0.0"
    return "+" + text if signed and value > 0 else text


def interval(bounds, *, signed=False) -> str:
    if not bounds:
        return MISSING
    return f"[{percent(bounds[0], signed=signed)}, {percent(bounds[1], signed=signed)}]"


def seconds(value) -> str:
    return MISSING if value is None else f"{value:.1f}"


def label(text) -> Cell:
    return Cell(MISSING if text is None or text == "" else str(text))


# ---------------------------------------------------------------------------------------------
# Cells from P5 summaries
# ---------------------------------------------------------------------------------------------


def _at(summary: dict, path: tuple):
    value = summary
    for key in path:
        value = value[key]
    return value


def _source(run, path: tuple) -> tuple[Source, ...]:
    return (Source("summary.json", "/" + "/".join(path), run.name),)


def _questions(run, subset: str, field_name: str) -> dict:
    """The per-question rows behind a cell: which file, which questions and which field."""
    if isinstance(run, ScoreRun):
        file = "scores.jsonl"
    elif field_name in ("preference", "skill_correct"):
        file = "preferences.jsonl"
    else:
        file, field_name = "deltas.jsonl", "delta"
    return {"run_id": run.name, "file": file, "subset": subset, "field": field_name}


def _judged(run) -> frozenset[str]:
    return frozenset() if run.summary["complete_judgments"] else frozenset({"incomplete"})


def count(run, *path, subset="all", field_name="correct", judged=True) -> Cell:
    """A `{count, denominator, rate}` record, printed as `count/denominator (rate%)`."""
    value = _at(run.summary, path)
    text = f"{value['count']}/{value['denominator']}"
    if value["rate"] is not None:
        text += f" ({percent(value['rate'])}%)"
    flags = _judged(run) if judged else frozenset()
    return Cell(text, value, _source(run, path), _questions(run, subset, field_name), flags)


def estimate(run, *path, subset="all", field_name="correct", signed=False) -> list[Cell]:
    """A bootstrap record as two cells: the point estimate and its 95% family interval."""
    value = _at(run.summary, path)
    questions = _questions(run, subset, field_name)
    descriptive = frozenset({"descriptive"}) if value["ci95"] and value["descriptive_only"] else frozenset()
    bounds = _source(run, (*path, "ci95"))
    return [
        Cell(percent(value["estimate"], signed=signed), value, _source(run, path), questions, _judged(run)),
        Cell(interval(value["ci95"], signed=signed), value["ci95"], bounds, questions, descriptive),
    ]


def number(run, *path, text=str, judged=False) -> Cell:
    value = _at(run.summary, path)
    return Cell(text(value), value, _source(run, path), flags=_judged(run) if judged else frozenset())


def total(run, base: tuple, keys: tuple) -> Cell:
    """The sum of several recorded counts, for example all kinds of technical failure."""
    counts = _at(run.summary, base)
    value = {key: counts[key] for key in keys}
    sources = tuple(Source("summary.json", "/" + "/".join((*base, key)), run.name) for key in keys)
    return Cell(str(sum(value.values())), value, sources, _questions(run, "all", "decision_reason"))


# ---------------------------------------------------------------------------------------------
# P5 tables, one set per panel
# ---------------------------------------------------------------------------------------------


def _panel_notes(panel: Panel) -> list[str]:
    notes = [SPLIT_NOTE[panel.spec.split], STANDING_NOTE]
    if any(run.params["judge_provider"] == "gemma-openrouter" for run in panel.arms):
        notes.append(
            "P5 v2 scoring: correctness checks reference criteria on answerable questions and "
            "genuine abstention on gaps (without evidence_pass, strict or the faulty factual-error flag)."
        )
    for run in (*panel.arms, *panel.comparisons):
        switch = run.manifest["parameters"].get("judge_switch")
        if switch:
            notes.append(
                f"{run.label}: the judge route changed from {switch['from']} to {switch['to']} "
                "after a recorded outage."
            )
        others = panel.other_attempts.get(run.id, ())
        if others:
            reasons = sorted({panel.spec.disclosed_attempts.get(name, "not disclosed") for name in others})
            notes.append(
                f"{run.label}: {len(others)} further recorded test run(s) are not reported "
                f"({'; '.join(reasons)})."
            )
    return notes


def _bootstrap_note(run) -> str:
    metric = run.summary["correct"] if isinstance(run, ScoreRun) else run.summary["correct_delta"]
    return (
        f"Intervals are 95% percentile intervals from {metric['replicates']:,} resamples of whole "
        f"document families (seed {metric['seed']})."
    )


def _generation_fact(run: ScoreRun, key: str) -> Cell:
    """A fact recorded by the answering run itself, so a printed label cannot contradict it."""
    value = (run.generation or {}).get(key)
    if value is None:
        return Cell(MISSING)
    answering_run = run.params["responses"].split("/")[-2]
    return Cell(str(value).lower(), value, (Source("manifest.json", f"/{key}", answering_run),))


def systems(panel: Panel) -> Table:
    table = Table(
        f"{panel.spec.id}_systems",
        f"{panel.spec.title}: systems and runs",
        "Each arm with the generator, harness and stage recorded by its answering run, "
        "and the run folders that hold its raw results.",
        [
            "System",
            "Generator",
            "Harness",
            "Stage",
            "Images",
            "Skills",
            "Judge",
            "Answering run",
            "Score run",
        ],
        notes=_panel_notes(panel),
    )
    for run in panel.arms:
        judges = run.manifest.get("models", {}).get("reported") or [run.params["judge_provider"]]
        table.add(
            run.id,
            [
                label(run.label),
                number(run, "generator", text=lambda v: v or MISSING),
                number(run, "generator_metadata", "harness", text=lambda v: ", ".join(v) or MISSING),
                _generation_fact(run, "stage"),
                _generation_fact(run, "images"),
                _generation_fact(run, "skills_mode"),
                Cell(", ".join(judges), judges, (Source("manifest.json", "/models/reported", run.name),)),
                _generation_fact(run, "run_id"),
                Cell(run.name, run.name, (Source("manifest.json", "/run_id", run.name),)),
            ],
        )
    return table


def primary(panel: Panel) -> Table:
    table = Table(
        f"{panel.spec.id}_primary",
        f"{panel.spec.title}: answer correctness",
        "Correctness per question: all required reference criteria met on an answerable question, "
        "or a genuine abstention on a gap question. "
        "Aborts, format failures and missing answers stay in the denominator.",
        [
            "System",
            "Questions",
            "Families",
            "Correct (%)",
            "95% CI",
            "Correct (count)",
            "Answerable only (%)",
            "95% CI (answerable)",
            "Correct abstentions",
        ],
        notes=[*_panel_notes(panel), _bootstrap_note(panel.arms[0])],
    )
    for run in panel.arms:
        table.add(
            run.id,
            [
                label(run.label),
                number(run, "n"),
                number(run, "families"),
                *estimate(run, "correct"),
                number(run, "correct_count", judged=True),
                *estimate(run, "correct_answerable", subset="answerable"),
                count(run, "correct_abstention", subset="gaps"),
            ],
        )
    return table


def checks(panel: Panel) -> Table:
    table = Table(
        f"{panel.spec.id}_checks",
        f"{panel.spec.title}: evaluation checks",
        "Decision uses all questions. Gap answers use all gaps. Content (reference criteria met) "
        "and audience checks use answerable questions, split by reader for audience success. "
        "A check that was not passed, not applicable to the response or not assessed counts as not passed.",
        [
            "System",
            "Correct decision",
            "Gap answers",
            "Unnecessary abstentions",
            "Content",
            "Audience (expert)",
            "Audience (patient)",
        ],
        notes=_panel_notes(panel),
    )
    for run in panel.arms:
        audience = [
            count(
                run,
                "answerable_by_audience",
                group,
                "audience_success",
                subset=f"answerable:{group}",
                field_name="audience_pass",
            )
            for group in ("expert", "patient")
        ]
        table.add(
            run.id,
            [
                label(run.label),
                count(run, "decision", field_name="decision"),
                count(run, "gap_answer", subset="gaps", field_name="decision_reason"),
                count(run, "unnecessary_abstention", subset="answerable", field_name="decision_reason"),
                count(run, "content_success", subset="answerable", field_name="content_pass"),
                *audience,
            ],
        )
    return table


def failures(panel: Panel) -> Table:
    table = Table(
        f"{panel.spec.id}_failures",
        f"{panel.spec.title}: failures and latency",
        "Questions that ended without a usable answer, by cause. All of them remain in every "
        "denominator. Latency is the observed time per question of the answering system.",
        [
            "System",
            "Aborts",
            "Format",
            "Other errors",
            "Missing or duplicate",
            "Protocol or identity",
            "Invalid abstention",
            "Questions with judge errors",
            "Unattributable rows",
            "Median latency (s)",
            "95th percentile (s)",
            "Timed questions",
        ],
        notes=_panel_notes(panel),
    )
    errors = ("error_counts",)
    for run in panel.arms:
        table.add(
            run.id,
            [
                label(run.label),
                number(run, "error_counts", "abort"),
                number(run, "error_counts", "format"),
                number(run, "error_counts", "error"),
                total(run, errors, ("missing", "duplicate")),
                total(run, errors, ("protocol_breach", "identity_disclosure")),
                total(run, errors, ("invalid_abstention", "unverified_abstention")),
                number(run, "judge_error_questions"),
                number(run, "response_audit_entries"),
                number(run, "elapsed_seconds", "median", text=seconds),
                number(run, "elapsed_seconds", "p95", text=seconds),
                number(run, "elapsed_seconds", "n"),
            ],
        )
    return table


def paired(panel: Panel) -> Table:
    table = Table(
        f"{panel.spec.id}_paired",
        f"{panel.spec.title}: paired differences",
        "Candidate minus baseline in answer correctness, in percentage points, matched per question. "
        "Improved and worsened count the questions whose outcome changed.",
        [
            "Comparison",
            "Baseline",
            "Candidate",
            "Questions",
            "Families",
            "Δ correct (pp)",
            "95% CI",
            "Improved",
            "Worsened",
            "Δ answerable (pp)",
            "95% CI (answerable)",
            "Δ gaps (pp)",
            "95% CI (gaps)",
        ],
        notes=[*_panel_notes(panel), _bootstrap_note(panel.comparisons[0])],
    )
    for run in panel.comparisons:
        table.add(
            run.id,
            [
                label(run.label),
                label(run.baseline.label),
                label(run.candidate.label),
                number(run, "correct_delta", "n"),
                number(run, "correct_delta", "families"),
                *estimate(run, "correct_delta", signed=True),
                number(run, "correct_delta", "improved", judged=True),
                number(run, "correct_delta", "worsened", judged=True),
                *estimate(run, "answerable", subset="answerable", signed=True),
                *estimate(run, "gaps", subset="gaps", signed=True),
            ],
        )
    return table


def skills(panel: Panel) -> Table:
    runs = [run for run in panel.comparisons if run.skills]
    margin = runs[0].summary["skills"]["all"]["noninferiority"]["margin"]
    table = Table(
        f"{panel.spec.id}_skills",
        f"{panel.spec.title}: writing skills on identical evidence",
        "With minus without the audience skill, per reader group, over answerable questions. "
        f"The research margin for answer correctness is {percent(margin)} percentage points and has no "
        "clinical meaning. Preference is the blinded pairwise rating, with a tie counted as one half.",
        [
            "Comparison",
            "Audience",
            "Answerable pairs",
            "Families",
            "Δ correct (pp)",
            "95% CI",
            "Noninferiority",
            "Limits of the conclusion",
            "Preference for skill (%)",
            "95% CI (preference)",
            "Wins/ties/losses",
            "Rated pairs (%)",
            "Correct skill choice (%)",
        ],
        notes=[*_panel_notes(panel), _bootstrap_note(runs[0])],
    )
    for run in runs:
        for group in ("expert", "patient"):
            base = ("skills", group)
            subset = f"answerable:{group}"
            outcomes = {key: _at(run.summary, base)[key] for key in ("wins", "ties", "losses")}
            table.add(
                f"{run.id}:{group}",
                [
                    label(run.label),
                    label(group),
                    number(run, *base, "noninferiority", "delta", "n"),
                    number(run, *base, "noninferiority", "delta", "families"),
                    *estimate(run, *base, "noninferiority", "delta", subset=subset, signed=True),
                    number(run, *base, "noninferiority", "result", text=lambda v: v.replace("_", " ")),
                    number(
                        run,
                        *base,
                        "noninferiority",
                        "limitations",
                        text=lambda v: ", ".join(x.replace("_", " ") for x in v) or "none",
                    ),
                    *estimate(run, *base, "candidate_preference", subset=subset, field_name="preference"),
                    Cell(
                        "/".join(map(str, outcomes.values())),
                        outcomes,
                        tuple(
                            Source("summary.json", f"/skills/{group}/{key}", run.name) for key in outcomes
                        ),
                        _questions(run, subset, "preference"),
                    ),
                    number(run, *base, "coverage", text=percent),
                    estimate(run, *base, "skill_correct", subset=subset, field_name="skill_correct")[0],
                ],
            )
    return table


def panel_tables(panel: Panel) -> list[Table]:
    tables = [systems(panel), primary(panel), checks(panel), failures(panel)]
    if panel.comparisons:
        tables.append(paired(panel))
    if any(run.skills for run in panel.comparisons):
        tables.append(skills(panel))
    return tables


# ---------------------------------------------------------------------------------------------
# P2 tables. Values are printed from the published strings, which stay exact in provenance.json.
# ---------------------------------------------------------------------------------------------

P2_NOTE = (
    "Development questions only. Recall counts distinct required page images among the first "
    "ten distinct images. Intervals are 95% percentile intervals over document families and "
    "are conditional on development selection."
)


def _p2(row: dict | None, column: str, file: str, run_id=None) -> Cell:
    """One published value. An empty field means that the measure is undefined for this row."""
    if row is None or row[column] == "":
        return Cell(MISSING)
    published = row[column]
    if column in ("n", "families"):
        text = published
    elif column == "mrr":
        text = f"{float(published):.3f}"
    else:
        text = percent(float(published), signed=column == "delta_10")
    return Cell(text, published, (Source(file, f"{row['method']}/{row['stratum']}/{column}", run_id),))


def _p2_interval(row: dict, file: str, run_id=None) -> Cell:
    if row["ci_low"] == "" or row["ci_high"] == "":
        return Cell(MISSING)
    sources = tuple(
        Source(file, f"{row['method']}/{row['stratum']}/{c}", run_id) for c in ("ci_low", "ci_high")
    )
    bounds = [row["ci_low"], row["ci_high"]]
    return Cell(interval([float(b) for b in bounds], signed=True), bounds, sources)


def retrieval(search: Retrieval) -> Table:
    frozen = search.frozen
    reference = next(iter(search.rows.values()))["reference"]
    roles = {reference: "best single channel", **{c: "fused component" for c in frozen["channels"]}}
    roles[frozen["selected"]] = "frozen search"
    if frozen["selected"] == reference:
        roles[reference] = "frozen search, best single channel"
    table = Table(
        "p2_dev_retrieval",
        "Retrieval on development questions",
        "All isolated channels and the prespecified fusions, measured without an answer model. "
        "The difference compares Recall@10 on all targets with the best single channel.",
        [
            "Method",
            "Role",
            "Questions",
            "Families",
            "Recall@1 (%)",
            "Recall@3 (%)",
            "Recall@10 (%)",
            "MRR",
            "All pages in top 10 (%)",
            "Recall@10 text/table (%)",
            "Recall@10 figure (%)",
            "Δ Recall@10 (pp)",
            "95% CI",
        ],
        notes=[P2_NOTE, SPLIT_NOTE["dev"], "The frozen search is the only one used by all answer stages."],
    )
    run_id = frozen["run_id"]
    for method in sorted({method for method, _ in search.rows}):
        row = search.rows.get((method, "all"))
        if row is None:
            continue  # a channel without any target in this benchmark has no overall row
        overall = [
            _p2(row, column, DEV_RESULTS, run_id)
            for column in ("n", "families", "recall_1", "recall_3", "recall_10", "mrr", "complete_10")
        ]
        by_target = [
            _p2(search.rows.get((method, stratum)), "recall_10", DEV_RESULTS, run_id)
            for stratum in ("text", "figure")
        ]
        table.add(
            method,
            [
                label(method),
                Cell(roles.get(method, "")),
                *overall,
                *by_target,
                _p2(row, "delta_10", DEV_RESULTS, run_id),
                _p2_interval(row, DEV_RESULTS, run_id),
            ],
        )
    return table


def figure_text(addon: FigureText, search: Retrieval) -> Table:
    table = Table(
        "p2_dev_figure_text",
        "Supplementary BM25 channel over figure lettering (development, descriptive)",
        "A separate descriptive analysis. Lettering read from figure crops is searched with BM25 and "
        f"compared with the frozen search ({search.frozen['selected']}). This channel is not part of "
        "the frozen search, was not used for selection and its text is never shown as evidence.",
        [
            "Method",
            "Targets",
            "Questions",
            "Families",
            "Recall@10 (%)",
            "All pages in top 10 (%)",
            "MRR",
            "Δ Recall@10 vs frozen (pp)",
            "95% CI",
        ],
        notes=[P2_NOTE, SPLIT_NOTE["dev"], "No tuning or promotion followed from these secondary results."],
    )
    for row in addon.rows:
        measured = [
            _p2(row, column, FIGURE_TEXT_TABLE, addon.name)
            for column in ("n", "families", "recall_10", "complete_10", "mrr", "delta_10")
        ]
        table.add(
            f"{row['method']}:{row['stratum']}",
            [
                label(row["method"]),
                label(row["stratum"]),
                *measured,
                _p2_interval(row, FIGURE_TEXT_TABLE, addon.name),
            ],
        )
    return table


def concept_tables(addon):
    """Report only development aggregates. Identifiers and vocabulary stay private."""
    rank = Table(
        "p2_dev_concepts",
        "Exploratory concept retrieval",
        "UMLS concept matching and equal reciprocal rank fusion with the frozen search. "
        "No concept channel was eligible for selection or used to answer questions.",
        [
            "Method",
            "Targets",
            "Questions",
            "Families",
            "Recall@1 (%)",
            "Recall@3 (%)",
            "Recall@10 (%)",
            "All pages in top 10 (%)",
            "MRR",
            "Δ Recall@10 vs frozen (pp)",
            "95% CI",
        ],
        notes=[P2_NOTE, SPLIT_NOTE["dev"], "Differences are descriptive. All eligible misses count."],
    )
    columns = ("n", "families", "recall_1", "recall_3", "recall_10", "complete_10", "mrr", "delta_10")
    for row in addon.rows:
        rank.add(
            f"{row['method']}:{row['stratum']}",
            [
                label(row["method"]),
                label(row["stratum"]),
                *[_p2(row, metric, "scores.tsv", addon.name) for metric in columns],
                _p2_interval(row, "scores.tsv", addon.name),
            ],
        )
    coverage = Table(
        "p2_dev_concept_coverage",
        "Concept coverage before ranking",
        "Count of development questions with at least one mention, linked concept or match in the page index.",
        ["Subset", "Questions", "With mention", "With concept", "With indexed concept"],
        notes=[
            SPLIT_NOTE["dev"],
            "Gap questions have no positive page target and are excluded from recall.",
        ],
    )
    for group in ("all", "answerable", "gap"):
        cells = [label(group)]
        for metric in ("questions", "with_mention", "with_cui", "with_posting"):
            count = addon.coverage[group][metric]
            cells.append(
                Cell(str(count), count, (Source("coverage.json", f"{group}/{metric}", addon.name),))
            )
        coverage.add(group, cells)
    return [rank, coverage]
