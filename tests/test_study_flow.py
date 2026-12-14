"""Exercise the sealed study end to end using only fictional abstentions.

No network, model, protected file, installed harness or GPU is necessary. A
single family keeps the bootstrap inactive. The independent statistics suite
tests resampling with multiple families and nondegenerate comparisons.
"""

import shlex
import shutil
from types import SimpleNamespace

import pytest

from agent import screen_dev
from agent.harness import cli, config, loop
from agent.harness.tests import synthetic
from eval import ab_skills, core, parallel, score
from infra import study_design as design
from infra import study_eval as audit
from infra import study_run as run
from infra.retrieval_gpu.client import COMMAND, CONNECTION
from paper import build, figures, manuscript, measurements, register, spec, technical


@pytest.fixture
def study(tmp_path, monkeypatch):
    root = tmp_path
    source = config.REPO_ROOT
    for module in (design, audit, run, core, score, ab_skills):
        monkeypatch.setattr(module, "ROOT", root)
    monkeypatch.setattr(config, "REPO_ROOT", root)
    monkeypatch.setattr(config, "RUNS_DIR", root / "runs")
    monkeypatch.setattr(config, "DEFAULT_CORPUS", root / design.DB)
    monkeypatch.setattr(screen_dev, "SELECTED", root / "agent/models/SELECTED.yaml")
    monkeypatch.setattr(config, "git_commit", lambda: {"commit": "abc", "dirty_agent_or_protocols": False})
    monkeypatch.setattr(core, "git", lambda op, *_: "abc" if op == "rev-parse" else "")
    monkeypatch.setattr(loop, "utc_now", lambda: "2026-01-01T00:00:00+00:00")
    monkeypatch.setattr(core, "now", lambda: "2026-01-01T00:00:01+00:00")
    monkeypatch.chdir(root)
    for folder in ("agent/models", "corpus", "benchmark", "protocols", "retrieval", "runs"):
        (root / folder).mkdir(parents=True)
    for path in (
        "protocols/P4.md",
        "agent/.agents/skills/audience_adapter.py",
        "agent/harness/prompts.py",
        "agent/harness/loop.py",
    ):
        (root / path).parent.mkdir(parents=True, exist_ok=True)
        shutil.copyfile(source / path, root / path)
    synthetic.build((root / design.DB).parent)
    frozen = root / "retrieval/FROZEN.yaml"
    core.write(frozen, {"inputs_sha256": {"files": {design.DB: core.sha(root / design.DB)}}})
    for split in ("dev", "test"):
        core.write_rows(
            root / f"benchmark/{split}.jsonl",
            [
                {
                    "question_id": split + "-q1",
                    "question": "Is the fictional fruit purple?",
                    "family_id": split + "-family",
                    "audience": "expert",
                    "answerable": False,
                    "evidence": [],
                    "criteria": [],
                }
            ],
        )
    (root / "corpus/pages.tsv").write_text("page_id\timage_sha256\nP1\t" + "0" * 64 + "\n")
    for path in (
        "corpus/documents.tsv",
        "corpus/families.tsv",
        "protocols/P1.md",
        "benchmark/evidence.tsv",
        "benchmark/verification.tsv",
    ):
        (root / path).write_text("synthetic\n")
    lock = root / "benchmark/LOCK.sha256"
    files = [p for d in ("corpus", "benchmark", "protocols") for p in (root / d).iterdir()]
    lock.write_text("".join(f"{core.sha(p)}  {p.relative_to(root)}\n" for p in sorted(files)))
    monkeypatch.setattr(
        screen_dev, "_locks", lambda: {"benchmark": core.sha(lock), "retrieval": core.sha(frozen)}
    )
    monkeypatch.setattr(parallel.judge, "credentials", lambda _: "synthetic")
    monkeypatch.setattr(parallel, "verify_gemma_route", lambda _: None)
    monkeypatch.setattr(parallel.judge.Judge, "__call__", lambda *a, **k: pytest.fail("unexpected judge"))
    execute = loop.QuestionRun.execute

    def abstain(question):
        if question.spec.stage == "render":
            # The actual renderer should carry the abstention without requesting a model.
            return execute(question)
        row = question._base_record()
        row.update(
            **question._skill_meta(),
            status="insufficient",
            parse_status="ok",
            claims_sha256=core.digest(b"[]"),
            evidence_sha256=None,
            pages_unknown=[],
            pages_unseen=[],
        )
        return row

    monkeypatch.setattr(loop.QuestionRun, "execute", abstain)
    monkeypatch.setattr(loop, "get_adapter", lambda _: SimpleNamespace(versions=dict))
    monkeypatch.setenv("CARDIOCITE_PROVIDER_PORT", "1")
    monkeypatch.setenv("CARDIOCITE_PROVIDER_TOKEN", "synthetic")
    monkeypatch.setenv("CARDIOCITE_LFM3_BASE_URL", "http://127.0.0.1:1/v1")
    endpoint = root / "build/retrieval-socket-example/endpoint.json"
    endpoint.parent.mkdir()
    endpoint.touch()
    client = shlex.join(
        [
            "python",
            "-m",
            "infra.retrieval_gpu",
            "search",
            "--connection",
            str(endpoint),
            "--query={query}",
            "--k={k}",
        ]
    )
    monkeypatch.setenv(COMMAND, client)
    monkeypatch.setenv(CONNECTION, str(endpoint))
    return client


def generate(plan, client):
    for key, arm in plan["arms"].items():
        if "reuse_sha256" not in arm:
            args = run.command(plan, key, 1, client)
            assert cli.main(arm["stage"], "", args[3:]) == 0
        design.check_generation(plan, key)


def measure(plan):
    for key, arm in plan["arms"].items():
        if "reuse_sha256" not in arm:
            audit.measure(plan["phase"], "score", key, 2)
    for key in plan["comparisons"]:
        audit.measure(plan["phase"], "compare", key, 2)


@pytest.mark.xfail(
    strict=True,
    raises=ValueError,
    reason="Known defect: the current evaluator writes P5 v2 rows, but the P3-pinned agent/screen_dev.py "
    "still selects on the P5 v1 strict field. A new study run stops at model selection. See docs/study.md.",
)
def test_all_phases_and_reserved_test_once(study, monkeypatch):
    # Three candidates tie. The predeclared tie-break determines the open generator.
    design.register("screen")
    screen = design.verified("screen")
    generate(screen, study)
    audit.seal_screen()
    monkeypatch.setattr(core, "now", lambda: "2026-01-01T00:00:02+00:00")
    measure(screen)
    audit.select()
    assert config.load_yaml(screen_dev.SELECTED)["selected"] == "qwen4"
    assert str(design.ROOT) not in screen_dev.SELECTED.read_text()

    design.register("dev")
    dev = design.verified("dev")
    generate(dev, study)
    with pytest.raises(FileNotFoundError):
        design.register("test")
    measure(dev)
    audit.close("dev")
    assert len(core.read(design.location("dev") / "complete.json")["receipts"]) == 24

    design.register("test")
    test = design.verified("test")
    generate(test, study)
    design.scoring_plan()
    measure(test)
    audit.close("test")
    assert len(core.read(design.location("test") / "complete.json")["receipts"]) == 25
    # Carry every native receipt through the paper builder without a second inference.
    single = {"formulations": 1, "pairs_by_origin": {"gap": 1}, "families": 1, "primary_pairs": 0}
    summaries = {
        "split": {"dev": single, "test": single},
        "selection": config.load_yaml(screen_dev.SELECTED),
    }
    for phase in ("screen", "dev", "test"):
        path = design.ROOT / "build" / f"report-{phase}.json"
        register.create(phase, path)
        report = spec.load(path)
        assert len(report.panels[-1].arms) == (3 if phase == "screen" else 14)
        assert len(report.panels[-1].comparisons) == (0 if phase == "screen" else 11)
        # This fixture has no P2 table. Verify the complete generation and score panels.
        data = core.read(path)
        data.pop("retrieval", None)
        panels_only = path.with_suffix(".panels")
        core.write(panels_only, data)
        built = build.build(panels_only, design.ROOT / "build" / f"paper-{phase}")
        assert built["status"] == "verified"
        assert not built["relaxed_guards"]
        key = report.panels[-1].id
        measurements.load_panel(summaries, key, built)
        if phase != "screen":
            assert len(list(technical.matrix(summaries, key))) == 5
    assert "Astra" in technical.screen(summaries)
    assert "Locked answer evaluation" in manuscript.results_test(summaries)
    assert len(list(figures.outcome(summaries))) == 5
    with pytest.raises(ValueError, match="already exists"):
        audit.measure("test", "score", "open_s3", 1)
    audit.receipt("dev", "score", "astra_s3").write_text("{}")
    with pytest.raises(ValueError, match="Changed development receipt"):
        design.verified("test")
