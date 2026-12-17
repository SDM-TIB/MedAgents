check-release: check-heatmaps
	sha256sum --quiet -c SHA256SUMS
	python3 check.py outputs
	@set -e; temp=$$(mktemp -d); trap 'rm -rf "$$temp"' EXIT; \
	python3 evaluate.py "$$temp/replay"; \
	python3 supplement.py "$$temp/replay"; \
	python3 figures.py "$$temp/replay"; \
	for name in per_question.csv top10.csv scores.csv paired.csv difficulty.csv difficulty.tex difficulty.svg mrr.svg recall_10.svg index.html inline.html; do cmp "outputs/$$name" "$$temp/replay/$$name"; done

.PHONY: check-heatmaps
check-heatmaps:
	@set -e; temp=$$(mktemp -d); trap 'rm -rf "$$temp"' EXIT; \
	python3 heatmaps.py outputs/per_question.csv "$$temp/heatmaps"; \
	python3 check_heatmaps.py outputs/per_question.csv "$$temp/heatmaps"; \
	for name in scores.csv difficulty.csv difficulty.svg difficulty.tex; do cmp "outputs/$$name" "$$temp/heatmaps/$$name"; done; \
	test -s "$$temp/heatmaps/difficulty.png"; \
	test -z "$$(find "$$temp/heatmaps" -name '*.html' -print)"
