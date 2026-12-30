# One entry point for humans, agents and CI. `make check` is the definition of done.
PY ?= python3
# Workers wait on sockets and subprocesses a lot, so use more than there are cores.
# Several agents sharing one machine? Lower it: make test WORKERS=2
WORKERS ?= $(shell $(PY) -c "import os; print(min(16, 2 * (os.cpu_count() or 1)))")

.PHONY: install setup test test-serial lint size readmes types check

# Where `make install` puts the commands, so that they work without activating the venv.
BIN ?= $(HOME)/.local/bin
COMMANDS = podctl orchestrator cloudctl

# For using the tools. Later pulls need no new install, unless a pyproject.toml changed.
install:
	$(PY) -m venv .venv
	.venv/bin/python -m pip install -q -e './podctl[keyring]' -e './orchestrator[tools]'
	@mkdir -p "$(BIN)"
	@for c in $(COMMANDS); do \
		if [ -e "$(BIN)/$$c" ] && [ ! -L "$(BIN)/$$c" ]; then \
			echo "$(BIN)/$$c is not a link, so I left it alone. Remove it and run this again."; exit 1; \
		fi; \
		ln -sfn "$(CURDIR)/.venv/bin/$$c" "$(BIN)/$$c"; \
	done
	@echo "installed in $(BIN): $(COMMANDS)"
	@case ":$$PATH:" in *":$(BIN):"*) ;; *) \
		echo "$(BIN) is not on your PATH. Add this to ~/.bashrc and open a new terminal:"; \
		echo "  export PATH=\"$(BIN):\$$PATH\"";; esac

# For working on the tools: into the active venv, with the test and lint tools.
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
