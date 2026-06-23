


# legal-rag-agent

한국 법령(직접 수집한 statutes 텍스트) + Rule Card(train 기반) + Hybrid Retrieval(FAISS + BM25 + RRF)로 KMMLU(Law/Criminal-Law) 문제를 푸는 **Production 지향 RAG Agent**입니다.

-   Python **3.13**
    
-   Package manager: **uv**
    
-   Server: **FastAPI(Uvicorn)**
    
-   Index: **FAISS (dense)** + **BM25 (sparse)** + **RRF fusion**
    
-   Inference: **Answer-only 출력(“ANSWER: A|B|C|D”)** + **negative-question(부정문) 의도 강제(FORCED_INTENT)**
    
-   Knowledge sources:
    
    -   `data/statutes/*.txt` (직접 구축한 법령 텍스트)
        
    -   `artifacts/rule_cards.jsonl` (train 기반 LLM 생성)
        
    -   `artifacts/statutes.jsonl` / `artifacts/corpus.jsonl` (빌드 산출물)
        

## Quick Start (Docker)

> `docker run` 한 번에 서버가 떠야 한다는 전제에서 작성했습니다.  
> `.env` 파일을 컨테이너에 주입해서 `OPENAI_API_KEY`를 읽도록 구성합니다.

### 1) Dockerfile 추가 (프로젝트 루트)

루트에 `Dockerfile`을 아래 내용으로 추가하세요.

```dockerfile
# syntax=docker/dockerfile:1
FROM python:3.13-slim

ENV PYTHONDONTWRITEBYTECODE=1 \
    PYTHONUNBUFFERED=1 \
    UV_LINK_MODE=copy

WORKDIR /app

# System deps (필요 최소)
RUN apt-get update && apt-get install -y --no-install-recommends \
    ca-certificates curl \
    && rm -rf /var/lib/apt/lists/*

# Install uv
RUN pip install --no-cache-dir uv

# Copy dependency manifests first for better Docker layer caching
COPY pyproject.toml uv.lock* /app/

# Install deps
RUN uv sync --frozen || uv sync

# Copy project
COPY . /app

EXPOSE 8000

# Default: run API server
CMD ["uv", "run", "uvicorn", "src.api.app:app", "--host", "0.0.0.0", "--port", "8000"]

```

### 2) Build

```bash
docker build -t legal-rag-agent:latest .

```

### 3) Run

`.env`를 루트에 두고 실행(권장):

```bash
docker run --rm -p 8000:8000 --env-file .env legal-rag-agent:latest

```

-   API 문서(FastAPI): `http://localhost:8000/docs`
    

> 인덱스/아티팩트를 컨테이너 밖에 보존하고 싶으면(권장) 볼륨 마운트로 `artifacts`를 바깥에 연결하세요.

```bash
docker run --rm -p 8000:8000 \
  --env-file .env \
  -v "$(pwd)/artifacts:/app/artifacts" \
  legal-rag-agent:latest

```


## Local Setup (uv)

### 1) 설치

```bash
uv sync

```

### 2) 실행 예시

```bash
uv run uvicorn src.api.app:app --host 0.0.0.0 --port 8000

```


## Environment (.env / OPENAI_API_KEY)

이 프로젝트는 Pydantic Settings로 `.env` 파일에서 API Key를 읽습니다.

-   코드 위치: `src/core/config.py`
    
-   환경변수: `OPENAI_API_KEY`
    

### `.env` 예시

```bash
OPENAI_API_KEY=YOUR_KEY_HERE
APP_NAME=legal-rag-agent
APP_VERSION=0.1.0
APP_ENV=local

```


## Build Pipeline

### 0) Rule Card 만들기 (train 기반)

> train.csv를 바탕으로 “쟁점/요건/오답패턴” 형태의 rule_card를 생성합니다.

```bash
# (예시) 프로젝트에 정의된 Makefile/스크립트에 맞춰 실행
# make build-rule-cards
# 또는
# uv run python -m scripts.build_rule_cards

```

### 1) 지식베이스(Statutes) 구축

직접 넣은 법령 텍스트는 `data/statutes/*.txt` 입니다.

```bash
make build-statutes

```

### 2) Phase 3 — Indexing (FAISS + BM25 + Fusion)

```bash
make build-phase3-safe

```

-   embedding 생성 + FAISS index 저장
    
-   BM25 index 저장
    
-   RRF fusion + doc-type boost(meta 기반)
    
-   retrieval smoke test (top-k 확인)
    


## Run Server

```bash
uv run uvicorn src.api.app:app --host 0.0.0.0 --port 8000

```


## Evaluation (Dev)

### Dev 평가 실행 (추천 파라미터)

-   `top_k`는 **6**
    
-   동시성은 **20**
    
-   `min_interval_s`는 **1.9** 권장(레이트리밋 완화)
    

```bash
uv run python -m scripts.qa.eval_async --split dev --mode hybrid --top_k 6 --concurrency 20 --min_interval_s 1.9

```

요약 리포트:

```bash
uv run python -m scripts.qa.summarize_eval --dev data/dev.csv --pred artifacts/predictions.csv --debug artifacts/debug.ndjson --show-errors 10

```

추가 디버그 분석:

```bash
uv run python scripts/qa/analyze_debug.py --debug artifacts/debug.ndjson --top 20 --samples 5

```


## Latest Dev Accuracy

### 실행 로그 (요약)

```text
uv run python -m scripts.qa.eval_async --split dev --mode hybrid --top_k 6 --concurrency 20 --min_interval_s 1.9
Infer: 100%|...| 259/259 [08:13<00:00, 1.90s/it]
Saved: artifacts\predictions.csv
Saved: artifacts\debug.ndjson

```

```text
uv run python -m scripts.qa.summarize_eval --dev data/dev.csv --pred artifacts/predictions.csv --debug artifacts/debug.ndjson --show-errors 10

EVAL SUMMARY (answer-only output; no expected-law heuristic)
- total: 259
- accuracy: 0.540541 (140/259)
- repair_rate: 0.000000 (0/259)
- latency_ms: mean=833.12  p95=1516.00  max=5463.00
- llm_parse_mode_dist: Counter({'answer_only': 259})
- raw_normalized_dist: Counter({'False': 259})
- wrong_breakdown:
  - retrieval_empty: 4 (0.034)
  - retrieval_no_key_evidence: 0 (0.000)
  - distractor_overflow: 0 (0.000)
  - reasoning_miss: 115 (0.966)
  - unknown: 0 (0.000)
- evidence_coverage (on debug-present cases):
  - rule_card_any_rate: 0.691
  - statute_any_rate:    0.726
  - concept_any_rate:    0.000
  - key_evidence_any_rate(rule_card|statute): 0.961

```

### 핵심 해석

-   answer-only + fixed strategy + 게이트링/부스팅으로 **dev 정확도 0.540541(140/259)** 달성
    
-   출력 토큰을 최소화(max_tokens=16)하고 answer-only로 강제하여 **latency가 크게 감소**
    
-   오답의 대부분은 여전히 **reasoning_miss**이며, 나머지는 일부 **retrieval_irrelevant / context_wiped** 케이스가 존재합니다(디버그 분석으로 추적 가능)
    

----------

## Project Data / Artifacts Structure

### `data/` (입력/원천)

```text
data
│  dev.csv
│  dev_backup.csv
│  train.csv
│
└─statutes
   constitution.txt
   criminal_act.txt
   criminal_procedure_act.txt
   fire_services_act.txt
   fire_services_act_decree.txt
   petition_police_act.txt
   petition_police_act_decree.txt
   security_services_act.txt
   security_services_act_decree.txt

```

-   `data/statutes/*.txt` : 지식베이스 구축을 위해 직접 수집/정리한 법령 텍스트(UTF-8 텍스트)
    

### `artifacts/` (생성 산출물)

```text
artifacts
│  corpus.jsonl
│  corpus_rejected.jsonl
│  debug.ndjson
│  predictions.csv
│  repair_report.csv
│  rule_cards.jsonl
│  rule_cards_rejected.jsonl
│  statutes.jsonl
│  statutes_rejected.jsonl
│  triage.json
│
├─index
│  bm25.pkl
│  bm25_docs.jsonl
│  bm25_meta.json
│  docstore.jsonl
│  faiss.index
│  meta.json
│
└─qa
   doc_dumps_top20.txt

```

-   `artifacts/index/*` : Phase 3 인덱싱 결과(FAISS + BM25 + docstore/meta)
    
-   `artifacts/predictions.csv` : 평가 예측 결과
    
-   `artifacts/debug.ndjson` : 문항별 retrieval/LLM output/게이트/부스팅/패킹/latency 포함 디버그 로그
    


## Notes    
-   Docker 실행 시에도 동일하게 `--env-file .env`로 주입하는 것을 권장합니다.
    
-   `infer.py`는 기본 `top_k=6`, answer-only 출력, 부정문 의도 강제(FORCED_INTENT), query cleaning, dynamic boost, law anchor gate, overlap policy, budget-aware packing을 적용합니다.