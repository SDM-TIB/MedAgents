check-release:
	sha256sum --quiet -c SHA256SUMS
	python3 check.py outputs
	@set -e; temp=$$(mktemp -d); trap 'rm -rf "$$temp"' EXIT; \
	python3 evaluate.py "$$temp/replay"; \
	python3 supplement.py "$$temp/replay"; \
	python3 figures.py "$$temp/replay"; \
	for name in per_question.csv top10.csv scores.csv paired.csv difficulty.csv difficulty.tex difficulty.svg mrr.svg recall_10.svg index.html inline.html; do cmp "outputs/$$name" "$$temp/replay/$$name"; done
