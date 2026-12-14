"""Tests on fictitious runs only. No project data, no evaluation code, nothing outside a temp folder."""

from __future__ import annotations

import contextlib
import io
import json
import random
import statistics
import subprocess
import sys
import tempfile
import unittest
from pathlib import Path

HERE = Path(__file__).resolve().parents[1]
sys.path.insert(0, str(HERE / "infra"))
import citation_check as cc

ARMS = [f"arm{i}" for i in range(10)]
CONTRASTS = {f"c{i}": {"baseline": "arm0", "candidate": f"arm{i}", "skills": False} for i in range(1, 10)}
SEED, REPLICATES = 7, 200
STATES = (  # consistent indicator patterns in the order of cc.METRICS
    (0, 0, 0, 0, 0, 0, 0),  # nothing cited
    (0, 0, 0, 0, 0, 1, 0),  # only invalid citations
    (1, 1, 1, 1, 0, 0, 1),  # exact
    (0, 1, 1, 1, 1, 0, 1),  # complete with extra pages
    (0, 1, 1, 1, 0, 0, 1),  # complete pages, a claim without citation
    (0, 1, 0, 0, 0, 0, 1),  # partial
    (0, 0, 0, 1, 1, 0, 1),  # same image under another page ID
    (0, 0, 0, 0, 1, 1, 1),  # wrong pages
)


def dump(path, data):
    path.write_text(json.dumps(data, sort_keys=True, indent=2) + "\n", encoding="utf-8")


def write_rows(path, rows):
    path.write_text(
        "".join(json.dumps(r, sort_keys=True, separators=(",", ":")) + "\n" for r in rows), "utf-8"
    )


def read_rows(path):
    return [json.loads(line) for line in path.read_text("utf-8").splitlines()]


def reseal(folder):
    """A consistent rewrite: refresh the manifest hashes after changing bound files."""
    manifest = json.loads((folder / "manifest.json").read_text("utf-8"))
    manifest["outputs_sha256"] = {
        p.name: cc.sha(p) for p in sorted(folder.iterdir()) if p.is_file() and p.name != "manifest.json"
    }
    dump(folder / "manifest.json", manifest)


def build(root, *, plan_change=None, families=12, minimum=20):
    """A complete fictitious design run and audit run. Returns the audit folder."""
    rng = random.Random(1)
    runs = root / "runs"
    design = runs / "20260101T000000Z-citation-design-aaaaaaaaaa"
    audit = runs / "20260102T000000Z-citation-audit-bbbbbbbbbb"
    design.mkdir(parents=True)
    audit.mkdir()
    plan = {
        "version": 1,
        "description": "fictitious",
        "benchmark": "0" * 64,
        "code": "1" * 64,
        "statistics": "2" * 64,
        "seed": SEED,
        "replicates": REPLICATES,
        "arms": list(ARMS),
        "contrasts": json.loads(json.dumps(CONTRASTS)),
    }
    if plan_change:
        plan_change(plan)
    dump(design / "plan.json", plan)
    dump(
        design / "manifest.json",
        {
            "run_id": design.name,
            "abort": None,
            "finished": "2026-01-01T00:00:05+00:00",
            "parameters": {"selection": False, "exploratory": True},
            "outputs_sha256": {"plan.json": cc.sha(design / "plan.json")},
        },
    )
    data = {}
    for arm in ARMS:
        rows = []
        for f in range(families):
            for audience in cc.AUDIENCES:
                row = {
                    "question_id": f"q{f:02d}-{audience}",
                    "family_id": f"fam{f:02d}",
                    "answerable": True,
                    "audience": audience,
                }
                row.update(zip(cc.METRICS, map(bool, rng.choice(STATES))))
                rows.append(row)
        data[arm] = {r["question_id"]: r for r in rows}
        write_rows(audit / f"{arm}.jsonl", rows)
    summary = {"arms": {}, "contrasts": {}}
    for arm, rows in data.items():
        summary["arms"][arm] = {m: sum(r[m] for r in rows.values()) for m in cc.METRICS}
        values = [(r["family_id"], int(r["exact"])) for r in rows.values()]
        summary["arms"][arm]["interval"] = cc.bootstrap(values, SEED, REPLICATES, minimum)
    for key, pair in CONTRASTS.items():
        summary["contrasts"][key] = cc.paired(
            data[pair["baseline"]], data[pair["candidate"]], SEED, REPLICATES, minimum
        )
    dump(audit / "summary.json", summary)
    start = {
        "version": "cc-1",
        "run_id": audit.name,
        "started": "2026-01-02T00:00:00+00:00",
        "commit": "f" * 40,
        "seed": SEED,
        "abort": None,
        "parameters": {"phase": "test", "selection": False, "exploratory": True},
        "inputs_sha256": {
            f"runs/{design.name}/plan.json": cc.sha(design / "plan.json"),
            f"runs/{design.name}/manifest.json": cc.sha(design / "manifest.json"),
            "build/launch-review/citation_audit.py": "1" * 64,
            "eval/stats.py": "2" * 64,
        },
    }
    dump(audit / "start.json", start)
    dump(audit / "manifest.json", {**start, "finished": "2026-01-02T00:00:09+00:00", "outputs_sha256": {}})
    reseal(audit)
    return audit


class Fixture(unittest.TestCase):
    def setUp(self):
        self.tmp = tempfile.TemporaryDirectory()
        self.addCleanup(self.tmp.cleanup)
        self.audit = build(Path(self.tmp.name))

    def run_check(self, **options):
        found, facts = cc.check(self.audit, **options)
        return found.status(), " | ".join(message for _, message in found.items), facts

    def edit_rows(self, arm, change, seal=True):
        path = self.audit / f"{arm}.jsonl"
        rows = read_rows(path)
        change(rows)
        write_rows(path, rows)
        if seal:
            reseal(self.audit)

    def edit_summary(self, change):
        summary = json.loads((self.audit / "summary.json").read_text("utf-8"))
        change(summary)
        dump(self.audit / "summary.json", summary)
        reseal(self.audit)


class Agreement(Fixture):
    def test_clean_run_agrees(self):
        status, text, facts = self.run_check(minimum_families=20, expect_questions=24)
        self.assertEqual((status, text), (0, ""))
        self.assertEqual((facts["questions"], facts["families"]), (24, 12))
        self.assertEqual(facts["audiences"], {"expert": 12, "patient": 12})
        self.assertEqual((len(facts["arms"]), len(facts["contrasts"])), (10, 9))

    def test_threshold_is_optional(self):
        self.assertEqual(self.run_check()[0], 0)

    def test_wrong_threshold_deviates(self):
        status, text, _ = self.run_check(minimum_families=5)
        self.assertEqual(status, 1)
        self.assertIn("descriptive_only", text)

    def test_expected_question_count(self):
        status, text, _ = self.run_check(expect_questions=25)
        self.assertEqual(status, 2)
        self.assertIn("expected 25", text)


class Integrity(Fixture):
    def test_changed_rows_without_new_hash(self):
        self.edit_rows("arm3", lambda rows: rows[0].update(invalid=not rows[0]["invalid"]), seal=False)
        status, text, _ = self.run_check()
        self.assertEqual(status, 2)
        self.assertIn("arm3.jsonl: content differs", text)

    def test_pinned_manifest_detects_consistent_rewrite(self):
        pinned = cc.sha(self.audit / "manifest.json")
        self.assertEqual(self.run_check(expected_sha=pinned)[0], 0)
        self.edit_summary(lambda s: None)
        manifest = json.loads((self.audit / "manifest.json").read_text("utf-8"))
        manifest["commit"] = "e" * 40
        dump(self.audit / "manifest.json", manifest)
        start = json.loads((self.audit / "start.json").read_text("utf-8"))
        start["commit"] = "e" * 40
        dump(self.audit / "start.json", start)
        reseal(self.audit)
        self.assertEqual(self.run_check()[0], 0)  # undetectable without the external value
        status, text, _ = self.run_check(expected_sha=pinned)
        self.assertEqual(status, 2)
        self.assertIn("differs from the expected value", text)

    def test_extra_file(self):
        (self.audit / "notes.txt").write_text("x", "utf-8")
        self.assertIn("files and manifest outputs differ", self.run_check()[1])

    def test_missing_arm_file(self):
        (self.audit / "arm9.jsonl").unlink()
        reseal(self.audit)
        status, text, _ = self.run_check()
        self.assertEqual(status, 2)
        self.assertIn("one row file per registered arm", text)

    def test_aborted_run(self):
        manifest = json.loads((self.audit / "manifest.json").read_text("utf-8"))
        manifest["abort"] = "ValueError"
        dump(self.audit / "manifest.json", manifest)
        self.assertIn("aborted", self.run_check()[1])

    def test_plan_changed_after_registration(self):
        plan = self.audit.parent / "20260101T000000Z-citation-design-aaaaaaaaaa" / "plan.json"
        data = json.loads(plan.read_text("utf-8"))
        data["replicates"] = 100
        dump(plan, data)
        status, text, _ = self.run_check()
        self.assertEqual(status, 2)
        self.assertIn("plan.json: content differs", text)

    def test_plan_registered_after_audit(self):
        design = self.audit.parent / "20260101T000000Z-citation-design-aaaaaaaaaa"
        registration = json.loads((design / "manifest.json").read_text("utf-8"))
        registration["finished"] = "2026-01-03T00:00:00+00:00"
        dump(design / "manifest.json", registration)
        self.assertIn("not registered before", self.run_check()[1])

    def test_wrong_folder_kind(self):
        self.assertEqual(cc.check(self.audit.parent)[0].status(), 2)


class Registration(unittest.TestCase):
    def check(self, change):
        with tempfile.TemporaryDirectory() as tmp:
            found, _ = cc.check(build(Path(tmp), plan_change=change))
            return found.status(), " | ".join(message for _, message in found.items)

    def test_eight_contrasts(self):
        status, text = self.check(lambda plan: plan["contrasts"].pop("c9"))
        self.assertEqual(status, 2)
        self.assertIn("expected 9 contrasts, found 8", text)

    def test_nine_arms(self):
        self.assertIn("expected 10 distinct sorted arms", self.check(lambda plan: plan["arms"].pop())[1])

    def test_repeated_pair(self):
        def change(plan):
            plan["contrasts"]["c9"] = {"baseline": "arm1", "candidate": "arm0", "skills": False}

        self.assertIn("repeats another pair", self.check(change)[1])

    def test_writing_contrast(self):
        self.assertIn(
            "non-writing", self.check(lambda plan: plan["contrasts"]["c2"].update(skills=True))[1]
        )


class Cases(Fixture):
    def test_missing_case(self):
        self.edit_rows("arm4", lambda rows: rows.pop())
        status, text, facts = self.run_check()
        self.assertEqual(status, 2)
        self.assertIn("arm4: 1 missing and 0 extra cases", text)
        self.assertNotIn("arms", facts)

    def test_extra_case(self):
        self.edit_rows("arm4", lambda rows: rows.append({**rows[0], "question_id": "q99-expert"}))
        self.assertIn("arm4: 0 missing and 1 extra cases", self.run_check()[1])

    def test_duplicated_case(self):
        self.edit_rows("arm4", lambda rows: rows.append(dict(rows[0])))
        self.assertIn("duplicated case", self.run_check()[1])

    def test_missing_case_in_first_arm_is_not_masked(self):
        self.edit_rows("arm0", lambda rows: rows.pop())
        status, text, _ = self.run_check()
        self.assertEqual(status, 2)
        self.assertIn("1 extra cases", text)

    def test_family_differs_between_arms(self):
        self.edit_rows("arm7", lambda rows: rows[2].update(family_id="fam99"))
        self.assertIn("arm7: 1 cases differ in family or audience", self.run_check()[1])

    def test_non_boolean_indicator(self):
        self.edit_rows("arm1", lambda rows: rows[0].update(cited=int(rows[0]["cited"])))
        self.assertIn("non-boolean indicator", self.run_check()[1])

    def test_unanswerable_row(self):
        self.edit_rows("arm1", lambda rows: rows[0].update(answerable=False))
        self.assertEqual(self.run_check()[0], 2)

    def test_unexpected_field(self):
        self.edit_rows("arm1", lambda rows: rows[0].update(answer="text"))
        self.assertIn("unexpected fields", self.run_check()[1])

    def test_every_implication_is_enforced(self):
        for premise, consequence, value in cc.IMPLICATIONS:
            with (
                self.subTest(premise=premise, consequence=consequence),
                tempfile.TemporaryDirectory() as tmp,
            ):
                self.audit = build(Path(tmp))
                broken = {premise: True, consequence: not value}
                self.edit_rows("arm2", lambda rows, broken=broken: rows[0].update(broken))
                status, text, _ = self.run_check()
                self.assertEqual(status, 2)
                self.assertIn(f"{premise} requires {consequence}", text)

    def test_all_fixture_states_are_admissible(self):
        for state in STATES:
            row = dict(zip(cc.METRICS, map(bool, state)))
            self.assertTrue(all(not row[p] or row[c] is v for p, c, v in cc.IMPLICATIONS), state)


class Statistics(Fixture):
    def test_changed_count(self):
        self.edit_summary(lambda s: s["arms"]["arm5"].update(extra=s["arms"]["arm5"]["extra"] + 1))
        status, text, _ = self.run_check()
        self.assertEqual(status, 1)
        self.assertIn("arms.arm5.extra", text)

    def test_count_must_be_an_integer(self):
        self.edit_summary(lambda s: s["arms"]["arm5"].update(cited=float(s["arms"]["arm5"]["cited"])))
        self.assertIn("arms.arm5.cited", self.run_check()[1])

    def test_rows_changed_consistently_with_hashes(self):
        def change(rows):
            row = next(r for r in rows if not r["exact"])
            row.update(dict(zip(cc.METRICS, map(bool, STATES[2]))))

        self.edit_rows("arm0", change)
        status, text, _ = self.run_check()
        self.assertEqual(status, 1)
        self.assertIn("arms.arm0.exact", text)
        self.assertIn("contrasts.c1.baseline", text)

    def test_shifted_interval(self):
        self.edit_summary(
            lambda s: s["contrasts"]["c3"]["ci95"].__setitem__(0, s["contrasts"]["c3"]["ci95"][0] - 1e-9)
        )
        status, text, _ = self.run_check()
        self.assertEqual(status, 1)
        self.assertIn("contrasts.c3.ci95[0]", text)

    def test_swapped_direction(self):
        def change(summary):
            c = summary["contrasts"]["c4"]
            c.update(
                baseline=c["candidate"],
                candidate=c["baseline"],
                improved=c["worsened"],
                worsened=c["improved"],
                estimate=-c["estimate"],
                ci95=[-c["ci95"][1], -c["ci95"][0]],
            )

        self.edit_summary(change)
        self.assertEqual(self.run_check()[0], 1)

    def test_missing_and_extra_contrast(self):
        self.edit_summary(lambda s: s["contrasts"].update(c10=s["contrasts"].pop("c9")))
        self.assertIn("contrasts: expected the keys", self.run_check()[1])

    def test_other_seed_in_summary(self):
        self.edit_summary(lambda s: s["arms"]["arm0"]["interval"].update(seed=8))
        self.assertIn("arms.arm0.interval.seed", self.run_check()[1])

    def test_inconsistent_descriptive_flag_without_threshold(self):
        self.edit_summary(lambda s: s["arms"]["arm6"]["interval"].update(descriptive_only=False))
        status, text, _ = self.run_check()
        self.assertEqual(status, 1)
        self.assertIn("descriptive_only differs", text)


class Arithmetic(unittest.TestCase):
    def test_percentile_is_type_7(self):
        rng = random.Random(3)
        values = sorted(rng.random() for _ in range(137))
        cuts = statistics.quantiles(values, n=40, method="inclusive")
        self.assertAlmostEqual(cc.percentile(values, 0.025), cuts[0], places=12)
        self.assertAlmostEqual(cc.percentile(values, 0.975), cuts[-1], places=12)

    def test_bootstrap_by_hand(self):
        values = [("a", 1), ("a", 0), ("b", 1), ("c", 0), ("c", 0), ("c", 1)]
        result = cc.bootstrap(values, seed=5, replicates=400, minimum_families=2)
        self.assertEqual((result["estimate"], result["n"], result["families"]), (0.5, 6, 3))
        units, rng, draws = [(1.0, 2), (1.0, 1), (1.0, 3)], random.Random(5), []
        for _ in range(400):
            sample = [units[int(rng.random() * 3)] for _ in range(3)]
            draws.append(sum(t for t, _ in sample) / sum(n for _, n in sample))
        cuts = statistics.quantiles(draws, n=40, method="inclusive")
        self.assertAlmostEqual(result["ci95"][0], cuts[0], places=12)
        self.assertAlmostEqual(result["ci95"][1], cuts[-1], places=12)
        self.assertEqual((result["degenerate"], result["descriptive_only"]), (False, False))
        self.assertTrue(cc.bootstrap(values, 5, 400, minimum_families=4)["descriptive_only"])

    def test_single_family_and_degenerate(self):
        single = cc.bootstrap([("a", 1), ("a", 0)], 1, 50)
        self.assertEqual(
            (single["ci95"], single["replicates"], single["descriptive_only"]), (None, 0, True)
        )
        flat = cc.bootstrap([("a", 1), ("b", 1), ("c", 1)], 1, 50, minimum_families=1)
        self.assertEqual(
            (flat["ci95"], flat["degenerate"], flat["descriptive_only"]), ([1.0, 1.0], True, True)
        )

    def test_paired_counts_by_hand(self):
        def arm(*exact):
            return {f"q{i}": {"family_id": f"f{i // 2}", "exact": bool(v)} for i, v in enumerate(exact)}

        result = cc.paired(arm(1, 0, 0, 1, 0, 0), arm(1, 1, 1, 0, 0, 0), 2, 100)
        self.assertEqual([result[k] for k in cc.PAIRED], [2, 3, 2, 1])
        self.assertEqual((result["n"], result["families"]), (6, 3))
        self.assertAlmostEqual(result["estimate"], 1 / 6)

    def test_strict_comparison(self):
        found = cc.Findings()
        cc.compare("x", {"a": True, "b": 2.0, "c": [0.1]}, {"a": 1, "b": 2, "c": [0.1]}, found)
        self.assertEqual([message.split(":")[0] for _, message in found.items], ["x.a", "x.b"])


class CommandLine(Fixture):
    def call(self, *arguments):
        return subprocess.run(
            [sys.executable, "-B", str(HERE / "infra" / "citation_check.py"), *arguments],
            capture_output=True,
            text=True,
            check=False,
        )

    def test_two_folders_and_exit_codes(self):
        with tempfile.TemporaryDirectory() as other:
            second = build(Path(other))
            done = self.call(str(self.audit), str(second), "--minimum-families", "20")
            self.assertEqual(done.returncode, 0, done.stdout + done.stderr)
            self.assertEqual(done.stdout.count("result: AGREEMENT"), 2)
            self.assertIn("Scope limits:", done.stdout)
            (second / "arm0.jsonl").write_text("", "utf-8")
            self.assertEqual(self.call(str(self.audit), str(second)).returncode, 2)
        self.edit_summary(lambda s: s["arms"]["arm1"].update(exact=-1))
        self.assertEqual(self.call(str(self.audit)).returncode, 1)

    def test_plan_folder_elsewhere(self):
        design = self.audit.parent / "20260101T000000Z-citation-design-aaaaaaaaaa"
        moved = Path(self.tmp.name) / "elsewhere" / design.name
        moved.parent.mkdir()
        design.rename(moved)
        self.assertEqual(cc.check(self.audit)[0].status(), 2)
        self.assertEqual(cc.check(self.audit, plan_folder=moved)[0].status(), 0)

    def test_report_prints_no_row_content(self):
        out = io.StringIO()
        with contextlib.redirect_stdout(out):
            self.assertEqual(cc.main([str(self.audit)]), 0)
        self.assertNotIn("q00-expert", out.getvalue())


if __name__ == "__main__":
    unittest.main()
