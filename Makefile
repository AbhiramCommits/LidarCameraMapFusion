# LidarCameraMapFusion -- developer entry points.
#
#   make install   create .venv and install runtime + dev dependencies
#   make lint      ruff
#   make test      pytest with coverage on src/lcmf
#   make data      generate the synthetic logs into data/raw
#   make build     batch-process data/raw into partitioned Parquet
#   make eval      run scripts/run_evaluation.py -> results/
#   make qa        render QA images for one segment
#   make all       lint, test, data, build, eval
#
# Everything the pipeline produces under data/ is gitignored; only results/ is
# committed.

PYTHON      ?= python3.11
VENV        ?= .venv
PY          := $(VENV)/bin/python
PIP         := $(VENV)/bin/pip
WORKERS     ?= $(shell $(PY) -c "import os;print(os.cpu_count() or 1)" 2>/dev/null || echo 4)

SEGMENTS    ?= 1200
FRAMES      ?= 20
SEED        ?= 7
AZIMUTH     ?= 512
RAW         ?= data/raw
PROCESSED   ?= data/processed
QA_SEGMENT  ?= $(shell ls -d $(RAW)/seg_* 2>/dev/null | head -1)
OUT         ?= results
QA_OUT      ?= results/qa
LIMIT       ?=
LIMIT_ARG   := $(if $(LIMIT),--limit $(LIMIT),)

.PHONY: all install lint lint-fix test test-fast data data-small build build-small eval qa bench clean help

help:
	@grep -E '^[a-zA-Z_-]+:' Makefile | sed 's/:.*//' | sort -u | sed 's/^/  make /'

$(VENV):
	$(PYTHON) -m venv $(VENV)

install: $(VENV)
	$(PIP) install --upgrade pip setuptools wheel
	$(PIP) install -r requirements.txt
	$(PIP) install -e . --no-build-isolation

lint:
	$(PY) -m ruff check .

lint-fix:
	$(PY) -m ruff check . --fix --unsafe-fixes

test:
	$(PY) -m pytest -q --cov=src/lcmf --cov-report=term-missing

test-fast:
	$(PY) -m pytest -q -x

data:
	@mkdir -p results
	$(PY) -m lcmf.synth.generate --out $(RAW) --segments $(SEGMENTS) \
		--frames-per-segment $(FRAMES) --seed $(SEED) --azimuth-steps $(AZIMUTH) \
		| tee results/make_data.txt

data-small:
	$(PY) -m lcmf.synth.generate --out $(RAW) --segments 12 --frames-per-segment 8 \
		--seed $(SEED) --azimuth-steps 256 --quiet

# `build` always starts from an empty output directory: the writer appends files,
# so re-running against a populated directory would duplicate every row.
build:
	@mkdir -p results
	rm -rf $(PROCESSED)
	$(PY) -m lcmf.cli build --in $(RAW) --out $(PROCESSED) --workers $(WORKERS) \
		--backend process --flush-every 40 $(LIMIT_ARG) \
		--json-out results/make_build.json --quiet

build-small:
	rm -rf $(PROCESSED)
	$(PY) -m lcmf.cli build --in $(RAW) --out $(PROCESSED) --workers 4 --backend process --quiet

eval:
	$(PY) scripts/run_evaluation.py --raw $(RAW) --processed $(PROCESSED) --out $(OUT)

qa:
	$(PY) -m lcmf.cli qa --segment $(QA_SEGMENT) --frames 0,5,10 --out $(QA_OUT)

bench:
	$(PY) scripts/bench_projection.py --out-dir results

all: lint test data build eval

clean:
	rm -rf data/raw data/processed .pytest_cache .ruff_cache htmlcov .coverage
