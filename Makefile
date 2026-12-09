PYTHON ?= python
PROFILE ?= quick
JOBS ?= 4
TABLE ?= data/processed/guide_scored_gbm.parquet

.PHONY: help install test test-all lint format quick full main $(addprefix e,1 2 3 4 5 6 7) ablations guide guide-runs report docker clean

help:
	@echo "install     install the package with development tools"
	@echo "test        fast tests;  test-all: include the slow statistical tests"
	@echo "lint        ruff check and format check"
	@echo "quick       all experiments, quick profile (synthetic), then reports"
	@echo "full        all experiments, full profile (synthetic), then reports"
	@echo "main        main configuration of every experiment, 500 streams, then reports"
	@echo "e1 .. e7    one experiment (PROFILE=quick|full|main, JOBS=n); ablations likewise"
	@echo "guide       download and prepare GUIDE (needs the Kaggle CLI)"
	@echo "guide-runs  E1-E6 on the prepared GUIDE table (TABLE=...)"
	@echo "report      write results/*/*/report.md"

install:
	$(PYTHON) -m pip install -e ".[dev]"

test:
	$(PYTHON) -m pytest -m "not slow"

test-all:
	$(PYTHON) -m pytest

lint:
	ruff check src tests scripts
	ruff format --check src tests scripts

format:
	ruff format src tests scripts
	ruff check --fix src tests scripts

e1 e2 e3 e4 e5 e6 e7 ablations:
	$(PYTHON) -m autoclose.experiments.run --exp $@ --profile $(PROFILE) --jobs $(JOBS)

quick:
	$(MAKE) e1 e2 e3 e4 e5 e6 e7 ablations PROFILE=quick
	$(MAKE) report

full:
	$(MAKE) e1 e2 e3 e4 e5 e6 e7 ablations PROFILE=full
	$(MAKE) report

main:
	$(MAKE) e1 e2 e3 e4 e5 e6 ablations PROFILE=main
	$(MAKE) report

guide:
	bash scripts/download_guide.sh
	bash scripts/prepare_guide.sh

guide-runs:
	for e in e1 e2 e3 e4 e5 e6; do \
		$(PYTHON) -m autoclose.experiments.run --exp $$e --profile $(PROFILE) --jobs $(JOBS) --table $(TABLE) || exit 1; \
	done
	$(MAKE) report

report:
	$(PYTHON) -m autoclose.eval.report --results results --config-dir configs

docker:
	docker build -t soc-autoclose-risk-control .

clean:
	rm -rf results .pytest_cache .ruff_cache build dist src/*.egg-info
	find . -name __pycache__ -type d -prune -exec rm -rf {} +
