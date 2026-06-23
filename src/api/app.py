from __future__ import annotations

import asyncio
import logging
from contextlib import asynccontextmanager
from pathlib import Path

from fastapi import FastAPI, HTTPException
from fastapi.responses import FileResponse
from fastapi.staticfiles import StaticFiles
from openai import OpenAI

from src.core.config import settings
from src.core.logging import setup_logging
from src.domain.models import (
    AgentRequest,
    AgentResponse,
    QaRequest,
    QaResponse,
    SearchResponse,
)
from src.engine.infer import InferConfig, infer_core
from src.engine.service_qa import run_qa, run_search
from src.retrieval.bm25_retriever import Bm25Retriever
from src.retrieval.faiss_retriever import FaissRetriever
from src.retrieval.hybrid_retriever import HybridRetriever

logger = logging.getLogger(__name__)

ROOT_DIR = Path(__file__).resolve().parents[2]
STATIC_DIR = ROOT_DIR / "static"


class AppState:
    ready: bool = False
    faiss_ready: bool = False
    bm25_ready: bool = False
    retriever: HybridRetriever | None = None

    llm_client: OpenAI | None = None
    infer_cfg: InferConfig = InferConfig()

    # 동시 요청 제한 (서버 보호용)
    infer_semaphore: asyncio.Semaphore | None = None


state = AppState()


@asynccontextmanager
async def lifespan(app: FastAPI):
    setup_logging()
    logger.info("Starting %s (%s)", settings.app_name, settings.environment)

    # ---- init LLM client & semaphore ----
    try:
        # Sync Client 사용 (infer_core / service_qa 내부에서 사용)
        state.llm_client = OpenAI(api_key=settings.openai_api_key)
        state.infer_semaphore = asyncio.Semaphore(10)
        logger.info("LLM client initialized.")
    except Exception as e:
        state.llm_client = None
        state.infer_semaphore = None
        logger.exception("Failed to init LLM client: %s", e)

    # ---- load Retrievers ----
    faiss_r: FaissRetriever | None = None
    bm25_r: Bm25Retriever | None = None

    try:
        faiss_r = FaissRetriever(
            index_path="artifacts/index/faiss.index",
            docstore_path="artifacts/index/docstore.jsonl",
            openai_api_key=settings.openai_api_key,
            embed_model="text-embedding-3-small",
        )
        faiss_r.load()
        state.faiss_ready = True
        logger.info("FAISS loaded.")
    except Exception as e:
        state.faiss_ready = False
        logger.exception("Failed to load FAISS: %s", e)

    try:
        bm25_r = Bm25Retriever(
            bm25_path="artifacts/index/bm25.pkl",
            docs_path="artifacts/index/bm25_docs.jsonl",
            use_char_ngrams=True,
        )
        bm25_r.load()
        state.bm25_ready = True
        logger.info("BM25 loaded.")
    except Exception as e:
        state.bm25_ready = False
        logger.exception("Failed to load BM25: %s", e)

    if faiss_r and bm25_r and state.faiss_ready and state.bm25_ready:
        state.retriever = HybridRetriever(dense=faiss_r, sparse=bm25_r)
        state.ready = True
        logger.info("LegalInferenceEngine is READY.")
    else:
        state.retriever = None
        state.ready = False
        logger.error("Retrievers NOT ready.")

    yield

    state.ready = False
    state.retriever = None
    state.llm_client = None
    logger.info("Shutting down")


app = FastAPI(title=settings.app_name, version=settings.version, lifespan=lifespan)

app.mount("/static", StaticFiles(directory=STATIC_DIR), name="static")


@app.get("/")
async def index():
    index_path = STATIC_DIR / "index.html"
    if not index_path.exists():
        raise HTTPException(status_code=404, detail="static_index_not_found")
    return FileResponse(index_path)


@app.get("/health")
async def health():
    return {
        "status": "ok",
        "ready": state.ready,
        "faiss_ready": state.faiss_ready,
        "bm25_ready": state.bm25_ready,
        "app": settings.app_name,
        "version": settings.version,
    }


@app.get("/retrieve")
async def retrieve(q: str, k: int = 8, mode: str = "hybrid"):
    """기존 디버그용 검색 API"""
    if not state.retriever:
        raise HTTPException(status_code=503, detail="retriever_not_ready")

    hits = await asyncio.to_thread(state.retriever.search, q, top_k=k, mode=mode)

    return {
        "query": q,
        "k": k,
        "mode": mode,
        "hits": [
            {
                "doc_id": h.doc_id,
                "score": h.score,
                "type": h.type,
                "law": h.law,
                "article": h.article,
                "text_head": h.text[:100],
            }
            for h in hits
        ],
    }


@app.get("/search", response_model=SearchResponse)
async def search(
    q: str,
    k: int = 6,
    mode: str = "hybrid",
    include_debug: bool = True,
) -> SearchResponse:
    """
    UI 문서 검색용 API.
    LLM 호출 없이 retrieval 결과만 반환한다.
    """
    if not state.retriever:
        raise HTTPException(status_code=503, detail="retriever_not_ready")

    return await asyncio.to_thread(
        run_search,
        query=q,
        retriever=state.retriever,
        top_k=k,
        mode=mode,
        include_debug=include_debug,
    )


async def _infer_answer_only(query: str) -> AgentResponse:
    if not state.retriever or not state.llm_client:
        raise HTTPException(status_code=503, detail="engine_not_ready")

    sem = state.infer_semaphore
    if sem is None:
        sem = asyncio.Semaphore(1)

    async with sem:
        ans, debug = await asyncio.to_thread(
            infer_core,
            query=query,
            retriever=state.retriever,
            llm_client=state.llm_client,
            cfg=state.infer_cfg,
        )

        logger.info(
            "[INFER] Q: %s.. | A: %s | Docs: %s",
            query[:30],
            ans,
            debug.get("used_doc_ids"),
        )
        return AgentResponse(answer=ans)


@app.post("/inference", response_model=AgentResponse)
async def inference(req: AgentRequest) -> AgentResponse:
    """
    제출/평가용 메인 엔드포인트.
    기존 객관식 answer-only 계약을 유지한다.
    """
    return await _infer_answer_only(req.query)


@app.post("/qa", response_model=QaResponse)
async def qa(req: QaRequest) -> QaResponse:
    """
    UI 질의응답용 API.
    자연어 질문에 대해 근거 문서와 요약 답변을 함께 반환한다.
    """
    if not state.retriever or not state.llm_client:
        raise HTTPException(status_code=503, detail="engine_not_ready")

    sem = state.infer_semaphore
    if sem is None:
        sem = asyncio.Semaphore(1)

    async with sem:
        response = await asyncio.to_thread(
            run_qa,
            query=req.query,
            retriever=state.retriever,
            llm_client=state.llm_client,
            top_k=req.top_k,
            mode=req.mode,
            include_debug=req.include_debug,
        )

    logger.info(
        "[QA] Q: %s.. | docs=%d | latency=%s",
        req.query[:30],
        len(response.docs),
        response.debug.latency_ms if response.debug else None,
    )

    return response