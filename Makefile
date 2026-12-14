PYTHON ?= .venv/bin/python
UV ?= uv
SANDBOX_PYTHON = build/harness-env/sandbox-venv/bin/python

.PHONY: corpus-release check-release check-corpus-release check-corpus
corpus-release:
	$(PYTHON) -m infra.corpus_release
check-corpus-release:
	@test -n "$(EXPORT)" || { echo 'Set EXPORT to the unpacked corpus software directory.'; exit 2; }
	$(PYTHON) -m infra.release_guard --scope corpus --candidate "$(EXPORT)"
check-corpus:
	$(PYTHON) -m pytest -q tests/test_portable_inputs.py tests/test_portable.py tests/test_figure_index.py tests/test_corpus_release.py tests/test_release_guard.py
check-release:
	$(PYTHON) -m infra.release_guard

# Install dependencies separately from the checks. UV_OFFLINE=1 uses a populated cache.
.PHONY: setup-tests
setup-tests:
	$(UV) sync --frozen --python 3.12
	@test -x $(SANDBOX_PYTHON) || $(UV) venv --python 3.12 build/harness-env/sandbox-venv
	$(UV) pip install --python $(SANDBOX_PYTHON) -r agent/harness/requirements-sandbox.txt

# Step 1, offline only. None of these targets starts a model or runs retrieval.
.PHONY: check-step1 step1-code replay-questions
check-step1:
	@mkdir -p build
	sha256sum --quiet --check benchmark/LOCK.sha256 protocols/P1*.sha256 protocols/captions.sha256 protocols/figure-ocr.sha256
	$(PYTHON) -m infra.step1_notes --check
	$(PYTHON) -m pytest -q corpus/tests benchmark/construct/tests tests/test_benchmark.py \
		tests/test_blocks.py tests/test_corpus_release.py tests/test_editor_audit.py \
		tests/test_figure_index.py tests/test_figures.py tests/test_native.py tests/test_paired_ocr.py \
		tests/test_portable.py tests/test_portable_inputs.py tests/test_proof_layout.py \
		tests/test_question_replay.py tests/test_release_guard.py tests/test_step1.py tests/private_step1.py

step1-code:
	$(PYTHON) -m infra.step1_notes

# Private study materials are needed for this stronger, byte-level comparison.
replay-questions:
	$(PYTHON) -B -m infra.replay_questions

# Explicit paths include the hidden skill directory and the offline demonstration.
.PHONY: check-offline
check-offline:
	@mkdir -p build
	CARDIOCITE_LIVE=0 CARDIOCITE_PRIVATE_IMAGE_SAMPLE=0 $(PYTHON) -m pytest -q -p no:cacheprovider \
		agent/harness/tests agent/.agents/skills/test_audience.py benchmark/construct/tests \
		corpus/tests demo/tests eval/tests infra retrieval paper/tests tests

# Read-only software locks. The fictional run never opens real test questions.
.PHONY: check-study check-paper
check-study:
	$(PYTHON) -m infra.study_locks
	sha256sum --quiet --check protocols/P2.sha256 protocols/P3.sha256 protocols/P4.sha256 protocols/P5.sha256
	$(PYTHON) -m pytest -q -p no:cacheprovider tests/test_study_design.py tests/test_study_flow.py tests/test_study_session.py tests/test_gpu_admission.py tests/test_index_archive.py tests/test_experiment_checks.py tests/test_delivery_audit.py tests/test_pixel_audit.py
check-paper:
	$(PYTHON) -m pytest -q -p no:cacheprovider paper/tests

# Each study step has a local check. Only check-step1 verifies private materials.
.PHONY: check-step2 check-step3 check-step4 check-step5
check-step2:
	sha256sum --quiet --check protocols/P2.sha256 protocols/umls-dev.sha256
	CARDIOCITE_PRIVATE_IMAGE_SAMPLE=0 $(PYTHON) -m pytest -q -p no:cacheprovider retrieval/tests retrieval/gpu/tests infra/retrieval_gpu/tests \
		tests/test_figure_search.py tests/test_experiment_checks.py tests/test_p2_statistics_check.py \
		tests/test_p2_ranking_check.py tests/test_concept_queries.py tests/test_concept_search.py \
		tests/test_supplement_check.py tests/test_dev_alignment.py
check-step3:
	sha256sum --quiet --check protocols/P3.sha256
	CARDIOCITE_LIVE=0 $(PYTHON) -m pytest -q -p no:cacheprovider agent/harness/tests infra/lfm tests/test_launch_audit.py
check-step4:
	sha256sum --quiet --check protocols/P4.sha256
	$(PYTHON) -m pytest -q -p no:cacheprovider agent/.agents/skills/test_audience.py eval/tests/test_ab_skills.py
check-step5:
	sha256sum --quiet --check protocols/P5.sha256
	$(PYTHON) -m pytest -q -p no:cacheprovider eval/tests infra/gemma paper/tests \
		tests/test_p5_level_check.py tests/test_p5_statistics_check.py tests/test_p5_statistics_crosscheck.py \
		tests/test_factual_probe.py tests/test_factual_labels.py tests/test_p5_controls.py tests/test_citation_check.py \
		tests/test_citation_sources.py tests/test_study_timing.py \
		tests/test_source_lineage.py tests/test_evidence_check.py

.PHONY: study-release
study-release:
	$(PYTHON) -m infra.study_release
