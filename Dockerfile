# syntax=docker/dockerfile:1

FROM python:3.13-slim

# --- OS deps (faiss-cpu, numpy 등 기본 휠이 동작하는 범위에서 최소화) ---
RUN apt-get update && apt-get install -y --no-install-recommends \
    curl \
  && rm -rf /var/lib/apt/lists/*

WORKDIR /app

# --- uv 설치 ---
RUN curl -LsSf https://astral.sh/uv/install.sh | sh
ENV PATH="/root/.local/bin:${PATH}"

# --- 의존성 설치(캐시 효율 위해 먼저 복사) ---
COPY pyproject.toml ./
COPY uv.lock* ./

# 시스템 파이썬에 설치(가상환경 없이) -> 런타임 단순화
RUN uv sync --frozen --no-dev || uv sync --no-dev

# --- 소스/아티팩트/정적 UI 복사 ---
COPY src ./src
COPY scripts ./scripts
COPY static ./static
COPY artifacts ./artifacts

# 서버 실행에 필요한 기타 파일들(있다면)
COPY ruff.toml pyrightconfig.json Makefile ./

# 기본 포트
EXPOSE 8000

ENV APP_NAME="legal-rag-agent" \
    APP_VERSION="0.1.0" \
    APP_ENV="docker"

CMD ["uv", "run", "uvicorn", "src.api.app:app", "--host", "0.0.0.0", "--port", "8000"]