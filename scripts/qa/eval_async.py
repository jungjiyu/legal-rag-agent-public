from __future__ import annotations

import argparse
import asyncio
import json
import re
import time
from pathlib import Path
from typing import Any

import pandas as pd
from openai import OpenAI
from tenacity import RetryError
from tqdm import tqdm

from src.core.config import settings
from src.engine.infer import InferConfig, infer_core
from src.retrieval.bm25_retriever import Bm25Retriever
from src.retrieval.faiss_retriever import FaissRetriever
from src.retrieval.hybrid_retriever import HybridRetriever


def _ensure_dir(p: Path) -> None:
    p.mkdir(parents=True, exist_ok=True)


def _build_query(row: dict[str, Any]) -> str:
    # 대소문자 허용 (question / Question)
    q = str(row.get("question") or row.get("Question") or "").strip()

    choices = []
    # 보기 처리 (A,B,C,D 혹은 1,2,3,4)
    for k in ["A", "B", "C", "D"]:
        val = str(row.get(k, "") or "").strip()
        choices.append(f"{k}. {val}")

    return f"[Question] {q}\n[Choices]\n" + "\n".join(choices)


def _retry_after_seconds(e: BaseException) -> float | None:
    m = re.search(r"try again in ([0-9.]+)s", str(e))
    if m:
        try:
            return float(m.group(1))
        except Exception:
            return None
    return None


def _unwrap_retry_error(e: BaseException) -> BaseException:
    if isinstance(e, RetryError):
        inner = e.last_attempt.exception()
        return inner if inner else e
    return e


async def main_async() -> None:
    parser = argparse.ArgumentParser(description="Async offline evaluation runner")

    group = parser.add_mutually_exclusive_group()
    group.add_argument("--infile", default=None)
    group.add_argument("--split", choices=["train", "dev", "test"], default=None)

    parser.add_argument("--out", default="artifacts/predictions.csv")
    parser.add_argument("--debug_out", default="artifacts/debug.ndjson")
    parser.add_argument("--resume", action="store_true")
    parser.add_argument("--concurrency", type=int, default=8)
    parser.add_argument("--top_k", type=int, default=8)
    parser.add_argument("--mode", default="hybrid", choices=["hybrid", "dense", "sparse"])
    parser.add_argument("--min_interval_s", type=float, default=1.4)
    parser.add_argument("--max_attempts", type=int, default=8)
    args = parser.parse_args()

    # 1. 파일 경로 설정
    if args.split:
        infile = Path(f"data/{args.split}.csv")
    else:
        infile = Path(args.infile or "data/test.csv")

    if not infile.exists():
        raise FileNotFoundError(f"input csv not found: {infile}")

    out_path = Path(args.out)
    debug_path = Path(args.debug_out)
    _ensure_dir(out_path.parent)
    _ensure_dir(debug_path.parent)

    # 2. Retriever 로드
    faiss_r = FaissRetriever(
        index_path="artifacts/index/faiss.index",
        docstore_path="artifacts/index/docstore.jsonl",
        openai_api_key=settings.openai_api_key,
        embed_model="text-embedding-3-small",
    )
    faiss_r.load()

    bm25_r = Bm25Retriever(
        bm25_path="artifacts/index/bm25.pkl",
        docs_path="artifacts/index/bm25_docs.jsonl",
        use_char_ngrams=True,
        ngram_min=2,
        ngram_max=3,
    )
    bm25_r.load()

    retriever = HybridRetriever(dense=faiss_r, sparse=bm25_r)
    llm_client = OpenAI(api_key=settings.openai_api_key)
    cfg = InferConfig(top_k=int(args.top_k), retrieve_mode=str(args.mode))

    # 3. 데이터 로드 및 ID 처리 (가장 중요한 부분)
    df = pd.read_csv(infile)

    # [Safety Logic] ID가 있으면 쓰고, 없으면 인덱스를 쓴다. (원본 파일 수정 안 함)
    if "id" not in df.columns:
        print(f"[Info] '{infile.name}' has no 'id' column. Using row index as id.")
        df["id"] = df.index
    else:
        # ID가 섞여있을 수 있으므로 문자열로 통일
        df["id"] = df["id"].astype(str)

    # 4. 이어하기(Resume) 처리
    done_ids: set[Any] = set()
    if args.resume and out_path.exists() and out_path.stat().st_size > 0:
        try:
            prev = pd.read_csv(out_path)
            if "id" in prev.columns:
                done_ids = set(prev["id"].astype(str).tolist())
        except Exception:
            done_ids = set()

    rows = df.to_dict(orient="records")
    if done_ids:
        rows = [r for r in rows if str(r.get("id")) not in done_ids]

    if not rows:
        print("Nothing to do. (all done)")
        print(f"Out: {out_path}")
        print(f"Debug: {debug_path}")
        return

    # 5. 비동기 추론 시작
    sem = asyncio.Semaphore(max(1, int(args.concurrency)))
    rate_lock = asyncio.Lock()
    next_allowed = 0.0

    async def _wait_slot(extra_wait: float = 0.0) -> None:
        nonlocal next_allowed
        async with rate_lock:
            now = time.perf_counter()
            wait = max(0.0, next_allowed - now, extra_wait)
            if wait > 0:
                await asyncio.sleep(wait)
            next_allowed = time.perf_counter() + float(args.min_interval_s)

    write_lock = asyncio.Lock()
    write_header = True
    if args.resume and out_path.exists() and out_path.stat().st_size > 0:
        write_header = False

    out_f = out_path.open("a" if args.resume else "w", encoding="utf-8", newline="")
    dbg_f = debug_path.open("a" if args.resume else "w", encoding="utf-8")

    try:
        if write_header:
            out_f.write("id,answer\n")
            out_f.flush()

        async def run_one(row: dict[str, Any]) -> None:
            async with sem:
                rid = row.get("id")
                q = _build_query(row)

                attempt = 0
                while True:
                    attempt += 1
                    await _wait_slot()
                    try:
                        # 추론 실행 (CoT 적용된 infer_core 호출)
                        ans, debug = await asyncio.to_thread(
                            infer_core,
                            query=q,
                            retriever=retriever,
                            llm_client=llm_client,
                            cfg=cfg,
                        )
                        debug["id"] = rid

                        async with write_lock:
                            out_f.write(f"{rid},{ans}\n")
                            dbg_f.write(json.dumps(debug, ensure_ascii=False) + "\n")
                            out_f.flush()
                            dbg_f.flush()
                        return

                    except Exception as e:
                        e2 = _unwrap_retry_error(e)
                        ra = _retry_after_seconds(e2)

                        if ra is None or attempt >= int(args.max_attempts):
                            # 실패 시 로그 남기고 종료 (raise)
                            print(f"[Error] ID {rid} failed after retries: {e}")
                            raise

                        await _wait_slot(extra_wait=float(ra) + 0.2)

        tasks = [run_one(r) for r in rows]
        for fut in tqdm(asyncio.as_completed(tasks), total=len(tasks), desc="Infer"):
            await fut

        print(f"Saved: {out_path}")
        print(f"Saved: {debug_path}")

    finally:
        out_f.close()
        dbg_f.close()


def main() -> None:
    asyncio.run(main_async())


if __name__ == "__main__":
    main()