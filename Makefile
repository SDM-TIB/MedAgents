.PHONY: check-release
check-release:
	python3 benchmark/check.py
	python3 -m pytest -q docker/cloud/test_routes.py docker/test_providers.py docker/desktop/test_desktop.py
