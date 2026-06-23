## File Path: Makefile
SHELL = cmd

INCLUDE_EXTRA ?= 0
EXTRA_FLAG = --no-extra
ifeq ($(INCLUDE_EXTRA),1)
EXTRA_FLAG =
endif

ALLOW_API ?= 0
LIMIT ?= 0

.PHONY: lint format type-check test fix check \
        clean-statutes build-statutes build-rules build-corpus \
        check-statutes check-corpus \
        build-faiss build-bm25 build-indices \
        build-phase3-safe build-all-fresh

# Phase 1: 과제 요구사항 이므로 수정 금지
lint:
	uv run ruff check --fix --exit-non-zero-on-fix --config=ruff.toml

format:
	uv run ruff format --check --config=ruff.toml

type-check:
	uv run pyright

test:
	uv run pytest -q

fix:
	uv run ruff format --config=ruff.toml
	uv run ruff check --fix --config=ruff.toml

check: lint format type-check test


# Phase 2: Data Generation
clean-statutes:
	@echo Cleaning statute artifacts...
	if exist artifacts\statutes.jsonl del /q artifacts\statutes.jsonl
	if exist artifacts\statutes_rejected.jsonl del /q artifacts\statutes_rejected.jsonl

build-statutes: clean-statutes
	@echo Building Statute Chunks...

	@echo [1. Core 3 Laws]
	uv run python -m scripts.build.02_build_statute_chunks --infile "data/statutes/criminal_act.txt" --law criminal_act --mode w $(EXTRA_FLAG)
	uv run python -m scripts.build.02_build_statute_chunks --infile "data/statutes/criminal_procedure_act.txt" --law criminal_procedure_act --mode a $(EXTRA_FLAG)
	uv run python -m scripts.build.02_build_statute_chunks --infile "data/statutes/constitution.txt" --law constitution --mode a $(EXTRA_FLAG)

	@echo [2. New Acts]
	uv run python -m scripts.build.02_build_statute_chunks --infile "data/statutes/security_services_act.txt" --law security_services_act --mode a $(EXTRA_FLAG)
	uv run python -m scripts.build.02_build_statute_chunks --infile "data/statutes/petition_police_act.txt" --law petition_police_act --mode a $(EXTRA_FLAG)
	uv run python -m scripts.build.02_build_statute_chunks --infile "data/statutes/fire_services_act.txt" --law fire_services_act --mode a $(EXTRA_FLAG)

	@echo [3. New Decrees]
	uv run python -m scripts.build.02_build_statute_chunks --infile "data/statutes/security_services_act_decree.txt" --law security_decree --mode a $(EXTRA_FLAG)
	uv run python -m scripts.build.02_build_statute_chunks --infile "data/statutes/petition_police_act_decree.txt" --law petition_decree --mode a $(EXTRA_FLAG)
	uv run python -m scripts.build.02_build_statute_chunks --infile "data/statutes/fire_services_act_decree.txt" --law fire_decree --mode a $(EXTRA_FLAG)

ifeq ($(ALLOW_API),0)
build-rules:
	@echo [ABORT] build-rules calls OpenAI API and may overwrite artifacts.
	@echo         Re-run with:  make build-rules ALLOW_API=1 [LIMIT=...]
	@exit /b 1
else
build-rules:
	@echo [WARNING] Building Rule Cards calls OpenAI API. This creates costs.
	@echo Building Rule Cards (Limit: $(LIMIT))...
	uv run python -m scripts.build.01_build_rule_cards --limit $(LIMIT)
endif

build-corpus:
	@if not exist artifacts\statutes.jsonl ( \
		echo [ABORT] Missing artifacts\statutes.jsonl. Run: make build-statutes & \
		exit /b 1 \
	)
	@if not exist artifacts\rule_cards.jsonl ( \
		echo [ABORT] Missing artifacts\rule_cards.jsonl. Run: make build-rules ALLOW_API=1 & \
		exit /b 1 \
	)
	@echo Merging Statutes and Rule Cards into Corpus...
	uv run python -m scripts.build.03_build_corpus --mode w

check-statutes:
	@echo Checking statute artifacts...
	powershell -NoProfile -ExecutionPolicy Bypass -File scripts\check\check_statutes.ps1 -File artifacts\statutes.jsonl

check-corpus:
	@echo Checking corpus artifacts...
	powershell -NoProfile -ExecutionPolicy Bypass -File scripts\check\check_corpus.ps1 -File artifacts\corpus.jsonl


# Phase 3: Indexing
build-faiss:
	@if not exist artifacts\corpus.jsonl ( \
		echo [ABORT] Missing artifacts\corpus.jsonl. Run: make build-corpus & \
		exit /b 1 \
	)
	@echo Building FAISS index...
	uv run python -m scripts.build.04_build_faiss_index --normalize

build-bm25:
	@if not exist artifacts\corpus.jsonl ( \
		echo [ABORT] Missing artifacts\corpus.jsonl. Run: make build-corpus & \
		exit /b 1 \
	)
	@echo Building BM25 index...
	uv run python -m scripts.build.05_build_bm25_index --use_char_ngrams

build-indices: build-faiss build-bm25

build-phase3-safe: build-corpus build-indices

# [Danger] 처음부터 다시 생성
build-all-fresh: build-statutes build-rules build-phase3-safe