UV ?= uv
PYTHON ?= .venv/bin/python
RUN_ID ?= r1-smoke
VISIBLE_TESTS ?= inputs_only
# Optional: a levels-v2 manifest whose validated task keys `make levels-v2` reuses.
VALIDATED_FROM ?=

.PHONY: levels levels-v2 test detector detector-smoothed smoke analysis figures lint format typecheck coverage check

# Rebuild results/levels/ from the pinned datasets.  Downloads are cached in data/raw/,
# canonical-solution checks are cached in data/cache/validation/, and hidden tests plus
# canonical solutions are written to gitignored data/derived/levels/.  The default
# `inputs_only` mode reproduces the committed levels (observed output, no expected values);
# pass VISIBLE_TESTS=full to rebuild the older full-mode visible tests.
levels:
	$(UV) sync
	$(UV) pip install --python .venv -r requirements-validation.txt
	PYTHONPATH=src $(PYTHON) -m wishrec.build --visible-tests "$(VISIBLE_TESTS)"

# Build the v2 levels (parser protocol v2, stable split v2) beside the committed v1 levels:
# results in results/levels-v2/, derived tests in data/derived/levels-v2/.  The pilot is
# pinned to the v1 pilot tasks so v1 and v2 runs compare the same tasks.  The manifest
# records the validated task keys; pass VALIDATED_FROM=results/levels-v2/manifest.json to
# reuse them instead of re-running validation, which reproduces the build on any machine.
levels-v2:
	$(UV) sync
	$(UV) pip install --python .venv -r requirements-validation.txt
	PYTHONPATH=src $(PYTHON) -m wishrec.build --visible-tests "$(VISIBLE_TESTS)" \
		--protocol v2 --split-version 2 \
		--pinned-pilot results/levels/tasks.jsonl \
		--out results/levels-v2 --derived data/derived/levels-v2 \
		$(if $(VALIDATED_FROM),--validated-from "$(VALIDATED_FROM)")

# Fast checks: no network, no downloaded datasets, no BigCodeBench validation libraries.
test:
	$(UV) run pytest

# Tests with a line/branch coverage report (terminal + coverage.xml for CI).
coverage:
	$(UV) run pytest --cov --cov-report=term --cov-report=xml

# Lint and check formatting without changing files (what CI runs).
lint:
	$(UV) run ruff check .
	$(UV) run ruff format --check .

# Apply safe lint fixes and reformat in place.
format:
	$(UV) run ruff check --fix .
	$(UV) run ruff format .

# Static type checking of src/ and scripts/ (configured in pyproject.toml).
typecheck:
	$(UV) run mypy

# The Python checks CI runs: lint, type-check and tests.  (CI also runs the pre-commit
# hygiene hooks and, for paper/ changes, the LaTeX build.)
check: lint typecheck test

# Fit the frozen Qwen3-Embedding detector on the 500 train tasks, calibrate it and write
# results/detector/.  CPU only; the encoder is cached locally and never trained.
detector:
	PYTHONPATH=src $(UV) run python -m wishrec.detector.train

# Refit the final detector on the committed smoothed train wishes and write
# results/detector-smoothed/.  CPU only; this reproduces the reported detector.
detector-smoothed:
	PYTHONPATH=src $(UV) run python -m wishrec.detector.train --run-id r2 \
		--smoothed-wishes results/runs/r2b-pilot/smoothing/wishes.jsonl \
		--output results/detector-smoothed

# Offline analyses of committed artifacts (CPU, no network): the detector's source-only
# baseline and the termination causes of NoSolution pilot units (results/analysis/),
# why clarification does not recover the r3 specification gap (results/analysis-r3/), and
# where B1's BigCodeBench advantage comes from (exploratory; results/analysis-bigcodebench/).
analysis:
	PYTHONPATH=src $(UV) run python -m wishrec.analysis.source_baseline
	PYTHONPATH=src $(UV) run python -m wishrec.analysis.nosolution_causes
	PYTHONPATH=src $(UV) run python -m wishrec.analysis.clarification
	PYTHONPATH=src $(UV) run python -m wishrec.analysis.bigcodebench_gap

# Regenerate the paper figures (vector PDFs in paper/figures/) from the committed r3 and
# R2b pilot bootstrap artifacts, the r4 held-out confirmatory analysis and unit tables.
# CPU only, no network; deterministic.
figures:
	PYTHONPATH=src $(UV) run python -m wishrec.analysis.figures

# Small local smoke run.  Requires `make levels` for the gitignored hidden tests and a
# running vLLM endpoint (configs/vllm.env.example).  It writes results/runs/<run-id>/.
smoke:
	PYTHONPATH=src $(UV) run python -m wishrec.harness.runner smoke --run-id "$(RUN_ID)" --limit 3 --workers 1
