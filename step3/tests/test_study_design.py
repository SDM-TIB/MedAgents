"""Small synthetic study with no real questions, model access or network."""

from concurrent.futures import ThreadPoolExecutor

import pytest

from step2.shared.records import LOCK
from step3.s2_answer_stages import study_design as design
from step3.s3_agent_loop import cli, config
from study_support.s3_scoring import core

QUESTIONS = "step1/s6_question_set"
FROZEN = "step2/s4_combined_search/FROZEN.yaml"


@pytest.fixture
def local(tmp_path, monkeypatch):
    for directory in ("runs", QUESTIONS, "build", "protocols", "step2/s4_combined_search"):
        (tmp_path / directory).mkdir(parents=True)
    monkeypatch.setattr(design, "ROOT", tmp_path)
    monkeypatch.setattr(design, "development_receipt", lambda: "d" * 64)
    monkeypatch.setattr(core, "ROOT", tmp_path)
    monkeypatch.setattr(core, "git", lambda *_: "")
    monkeypatch.setattr(config, "REPO_ROOT", tmp_path)
    monkeypatch.setattr(config, "RUNS_DIR", tmp_path / "runs")
    monkeypatch.chdir(tmp_path)
    locks = tmp_path / LOCK
    # The locked test file does not exist when the design is built. The lock keeps the study names.
    locks.write_text(f"{'f' * 64}  benchmark/test.jsonl\n{'b' * 64}  benchmark/dev.jsonl\n")
    db = tmp_path / design.DB
    db.parent.mkdir()
    db.write_bytes(b"synthetic database")
    core.write(tmp_path / FROZEN, {"inputs_sha256": {"files": {design.DB: core.sha(db)}}})
    monkeypatch.setattr(config, "DEFAULT_CORPUS", db)
    monkeypatch.setattr(design.screen_dev, "_locks", lambda: {"benchmark": core.sha(locks)})
    monkeypatch.setattr(design.screen_dev, "_head", lambda: "commit")
    monkeypatch.setattr(design, "_selection", lambda locks: ("inkling2", {}))
    monkeypatch.setattr(design.screen_dev, "SELECTED", db)
    return tmp_path


def test_select_only_open_candidates():
    arms, pairs = design.matrix("screen")
    assert set(arms) == {"inkling2", "qwen4", "lfm3"} and not pairs
    assert all(a["stage"] == "s3" and a["skills"] == "off" and a["images"] for a in arms.values())
    with pytest.raises(ValueError):
        design.matrix("test", "astra")


def test_register_before_any_holdout_bytes_and_reject_second_design(local):
    path = design.register("test")
    assert not (local / QUESTIONS / "test.jsonl").exists()
    plan = design.verified("test")
    assert len(plan["arms"]) == 14 and len(plan["comparisons"]) == 11
    assert plan["questions"] == QUESTIONS + "/test.jsonl" and plan["question_sha256"] == "f" * 64
    assert plan["arms"]["open_s3"]["model"] == "inkling2"
    assert plan["arms"]["astra_with"]["source"] == plan["arms"]["astra_without"]["source"] == "astra_s3"
    assert [a["skills"] for a in plan["comparisons"].values()].count(True) == 2
    assert all(
        x["baseline"] in plan["arms"] and x["candidate"] in plan["arms"]
        for x in plan["comparisons"].values()
    )
    with pytest.raises(FileExistsError):
        design.register("test")
    path.write_text("{}")
    with pytest.raises(ValueError, match="pinned design"):
        design.verified("test")


def test_one_generation_even_with_two_controllers(local):
    plan = core.read(design.register("test"))

    def reserve(_):
        try:
            design.reserve(plan, "astra_s0")
            return True
        except FileExistsError:
            return False

    with ThreadPoolExecutor(max_workers=2) as pool:
        assert sorted(pool.map(reserve, range(2))) == [False, True]


def test_real_cli_cannot_bypass_test_registration(local, monkeypatch):
    path = local / QUESTIONS / "test.jsonl"
    path.write_text("invalid json")
    monkeypatch.setattr(cli, "read_jsonl", lambda *_: pytest.fail("unregistered question read"))
    with pytest.raises(SystemExit, match="registered"):
        cli.main("s0", "", ["--model", "astra", "--benchmark", str(path), "--final-test"])


def test_wrong_flags_do_not_consume_arm_and_bad_digest_stops_before_prompt(local):
    plan = core.read(design.register("test"))
    key = "astra_no_image"
    arm = plan["arms"][key]
    command = [
        "--model", arm["model"], "--benchmark", plan["questions"], "--study-phase", "test", "--arm", key,
        "--run-id", arm["run_id"], "--images", "off", "--seed", str(plan["seed"]), "--final-test",
        "--retrieval-cmd", config.DEFAULT_RETRIEVAL_CMD, "--retrieval-cwd", str(local),
    ]  # fmt: skip
    args = cli.parser("s3", "").parse_args(command)
    reservation = design.location("test") / f"generate-{key}.json"
    args.limit = 1
    with pytest.raises(ValueError, match="Invocation"):
        design.admit("s3", args)
    args.limit = None
    args.retrieval_cmd = "python -m other search --query {query} --k {k}"
    with pytest.raises(ValueError, match="frozen P2 search"):
        design.admit("s3", args)
    assert not reservation.exists()
    args.retrieval_cmd = config.DEFAULT_RETRIEVAL_CMD
    (local / QUESTIONS / "test.jsonl").write_text("different bytes")
    with pytest.raises(ValueError, match="digest changed"):
        design.admit("s3", args)
    assert reservation.is_file()
    with pytest.raises(FileExistsError):
        design.admit("s3", args)


def test_scoring_plan_binds_every_original_arm_before_p5(local, monkeypatch):
    plan = core.read(design.register("test"))
    protocol = local / "protocols/P5.md"
    protocol.write_text("fixture")
    monkeypatch.setattr(core, "PROTOCOL", protocol)
    monkeypatch.setattr(design, "check_generation", lambda plan, key: "c" * 64)
    with pytest.raises(ValueError, match="Duplicate"):
        design.scoring_plan()
    monkeypatch.setattr(design, "check_generation", lambda plan, key: core.digest(key.encode()))
    result = core.read(design.scoring_plan())
    assert result["comparisons"] == plan["comparisons"]
    assert result["arms"] == {key: core.digest(key.encode()) for key in plan["arms"]}
    assert result["judge_provider"] == design.JUDGE
    with pytest.raises(FileExistsError):
        design.scoring_plan()


def test_refuse_uncommitted_work_before_registration(local, monkeypatch):
    # A documentation change is outside the agent tree but would invalidate P5.
    monkeypatch.setattr(core, "git", lambda *_: " M docs/audit.md")
    with pytest.raises(ValueError, match="clean working tree"):
        design.register("screen")
    assert not (design.location("screen") / "design.json").exists()
    monkeypatch.setattr(core, "git", lambda *_: "")
    design.register("screen")
