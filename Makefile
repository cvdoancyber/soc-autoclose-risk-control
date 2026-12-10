PYTHON ?= python
PROFILE ?= quick
JOBS ?= 4
TABLE ?= data/processed/guide_scored_gbm.parquet

.PHONY: help install test test-all lint format quick full main $(addprefix e,1 2 3 4 5 6 7) ablations guide guide-runs report docker clean

help:
	@echo "install     cài package kèm công cụ phát triển"
	@echo "test        kiểm thử nhanh;  test-all: gồm cả kiểm thử thống kê chậm"
	@echo "lint        ruff check và kiểm tra format"
	@echo "quick       mọi thực nghiệm, profile quick (dữ liệu tổng hợp), rồi sinh báo cáo"
	@echo "full        mọi thực nghiệm, profile full (dữ liệu tổng hợp), rồi sinh báo cáo"
	@echo "main        cấu hình chính của mọi thực nghiệm, 500 stream, rồi sinh báo cáo"
	@echo "e1 .. e7    một thực nghiệm (PROFILE=quick|full|main, JOBS=n); ablations tương tự"
	@echo "guide       tải và chuẩn bị GUIDE (cần Kaggle CLI)"
	@echo "guide-runs  E1-E6 trên bảng GUIDE đã chuẩn bị (TABLE=...)"
	@echo "report      ghi results/*/*/report.md"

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
