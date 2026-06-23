# src/retrieval/faiss_retriever.py
from __future__ import annotations

import json
from dataclasses import dataclass
from pathlib import Path
from typing import Any

import faiss
import numpy as np
from openai import OpenAI
from tenacity import (
    retry,
    retry_if_exception_type,
    stop_after_attempt,
    wait_exponential,
)


@dataclass(frozen=True)
class RetrievedDoc:
    doc_id: str
    score: float
    type: str
    law: str | None
    article: str | None
    tags: list[str]
    source: str | None
    text: str


class FaissRetriever:
    def __init__(
        self,
        *,
        index_path: str,
        docstore_path: str,
        openai_api_key: str,
        embed_model: str = "text-embedding-3-small",
    ) -> None:
        self.index_path = Path(index_path)
        self.docstore_path = Path(docstore_path)
        self.embed_model = embed_model
        self.client = OpenAI(api_key=openai_api_key)

        self.index: Any = None  # faiss.Index 타입이 없으므로 Any
        self.docstore: list[dict[str, Any]] = []
        self.normalized: bool = False

    def _read_index_mmap(self, path: Path) -> Any:
        """
        Windows에서 read_index()가 통째로 메모리에 올리며 bad_alloc이 나는 경우가 있어
        가능하면 MMAP(그리고 read-only) 플래그로 로드한다.
        """
        flags = 0
        if hasattr(faiss, "IO_FLAG_MMAP"):
            flags |= faiss.IO_FLAG_MMAP
        if hasattr(faiss, "IO_FLAG_READ_ONLY"):
            flags |= faiss.IO_FLAG_READ_ONLY

        if flags:
            return faiss.read_index(str(path), flags)
        return faiss.read_index(str(path))

    def load(self) -> None:
        if not self.index_path.exists():
            raise FileNotFoundError(f"FAISS index not found: {self.index_path}")
        if not self.docstore_path.exists():
            raise FileNotFoundError(f"Docstore not found: {self.docstore_path}")

        # 여기만 핵심 변경 (mmap 로드)
        self.index = self._read_index_mmap(self.index_path)

        # docstore 로드
        self.docstore = []
        with self.docstore_path.open("r", encoding="utf-8") as f:
            for line in f:
                s = line.strip()
                if not s:
                    continue
                self.docstore.append(json.loads(s))

        # docstore[0]["normalized"]로 cosine/IP 사용 여부 확인 (없으면 False)
        self.normalized = bool(self.docstore and self.docstore[0].get("normalized", False))

    @retry(
        retry=retry_if_exception_type(Exception),
        stop=stop_after_attempt(5),
        wait=wait_exponential(multiplier=2, min=1, max=20),
    )
    def _embed(self, text: str) -> np.ndarray:
        res = self.client.embeddings.create(model=self.embed_model, input=[text])
        vec = np.array(res.data[0].embedding, dtype=np.float32)[None, :]
        if self.normalized:
            faiss.normalize_L2(vec)
        return vec

    def search(self, query: str, *, top_k: int = 8) -> list[RetrievedDoc]:
        if self.index is None:
            raise RuntimeError("Retriever not loaded. Call load() first.")
        q = (query or "").strip()
        if not q:
            return []

        qv = self._embed(q)
        k = max(1, top_k)

        distances, indices = self.index.search(qv, k)

        results: list[RetrievedDoc] = []
        dist_list: list[float] = distances[0].tolist()
        idx_list: list[int] = indices[0].tolist()

        for score, idx in zip(dist_list, idx_list, strict=True):
            if idx < 0:
                continue
            if idx >= len(self.docstore):
                continue

            rec = self.docstore[idx]
            doc_id = str(rec.get("doc_id", ""))
            doc_type = str(rec.get("type", ""))
            text = str(rec.get("text", ""))

            tags = rec.get("tags")
            if not isinstance(tags, list):
                tags = []

            results.append(
                RetrievedDoc(
                    doc_id=doc_id,
                    score=float(score),
                    type=doc_type,
                    law=rec.get("law"),  # type: ignore
                    article=rec.get("article"),  # type: ignore
                    tags=[str(t) for t in tags],
                    source=rec.get("source"),  # type: ignore
                    text=text,
                )
            )

        return results
