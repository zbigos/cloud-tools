# One entry point for humans, agents and CI. `make check` is the definition of done.
PY ?= python3
# Workers wait on sockets and subprocesses a lot, so use more than there are cores.
# Several agents sharing one machine? Lower it: make test WORKERS=2
WORKERS ?= $(shell $(PY) -c "import os; print(min(16, 2 * (os.cpu_count() or 1)))")

.PHONY: setup test test-serial lint size readmes types check

setup:
	$(PY) -m pip install -e './podctl[dev,keyring]' -e './orchestrator[tools]' -r requirements-dev.txt

test:
	$(PY) -m pytest -n $(WORKERS) --dist loadgroup

test-serial:
	$(PY) -m pytest

lint:
	$(PY) -m ruff check .

size:
	$(PY) scripts/check_file_size.py

readmes:
	$(PY) scripts/check_readmes.py

types:
	$(PY) -m mypy podctl/src/podctl orchestrator/src/orchestrator scripts experiments

check: lint size readmes types test
