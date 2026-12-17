.PHONY: check-release
check-release:
	python3 core/check_release.py
	python3 -m pytest -q tests demo/desktop/test_desktop.py
	$(MAKE) -C 02_benchmark_construction/complexity_judging check-release
	$(MAKE) -C 03_retrieval/test_evaluation check-release
	@set -eu; tmp=$$(mktemp -d); trap 'rm -rf "$$tmp"' EXIT; \
	python3 reproduce.py --full --out "$$tmp/replay"; \
	cd "$$tmp/replay/study"; \
	python3 -m pytest -q -rs step1 step2 step3 step4 step5
