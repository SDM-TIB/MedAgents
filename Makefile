.PHONY: check-release
check-release:
	python3 core/check_release.py
	sha256sum --quiet -c protocols/*-repo.sha256
