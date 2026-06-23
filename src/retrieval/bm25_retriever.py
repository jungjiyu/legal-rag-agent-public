from __future__ import annotations

import json
import pickle
import re
from dataclasses import dataclass
from pathlib import Path
from typing import Any

from rank_bm25 import BM25Okapi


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


_WS_RE = re.compile(r"\s+")
_PUNCT_RE = re.compile(r"[^\w가-힣]+", re.UNICODE)


def _basic_normalize(text: str) -> str:
    s = (text or "").strip()
    s = s.replace("\r\n", "\n").replace("\r", "\n")
    s = _PUNCT_RE.sub(" ", s)
    s = _WS_RE.sub(" ", s).strip()
    return s


def _tokenize(
    text: str, *, use_char_ngrams: bool, ngram_min: int, ngram_max: int
) -> list[str]:
    s = _basic_normalize(text)
    if not s:
        return []
    tokens = s.split(" ")
    if not use_char_ngrams:
        return [t for t in tokens if t]

    ngrams: list[str] = []
    for tok in tokens:
        t = tok.strip()
        if not t:
            continue
        L = len(t)
        if ngram_min > L:
            continue
        for n in range(ngram_min, min(ngram_max, L) + 1):
            for i in range(0, L - n + 1):
                ngrams.append(t[i : i + n])
    out = tokens + ngrams
    return [x for x in out if x]


class Bm25Retriever:
    def __init__(
        self,
        *,
        bm25_path: str,
        docs_path: str,
        use_char_ngrams: bool = False,
        ngram_min: int = 2,
        ngram_max: int = 3,
    ) -> None:
        self.bm25_path = Path(bm25_path)
        self.docs_path = Path(docs_path)

        self.use_char_ngrams = use_char_ngrams
        self.ngram_min = ngram_min
        self.ngram_max = ngram_max

        self.bm25: BM25Okapi | None = None
        self.docs: list[dict[str, Any]] = []

    def load(self) -> None:
        if not self.bm25_path.exists():
            raise FileNotFoundError(f"BM25 file not found: {self.bm25_path}")
        if not self.docs_path.exists():
            raise FileNotFoundError(f"BM25 docs not found: {self.docs_path}")

        with self.bm25_path.open("rb") as f:
            self.bm25 = pickle.load(f)

        self.docs = []
        with self.docs_path.open("r", encoding="utf-8") as f:
            for line in f:
                s = line.strip()
                if not s:
                    continue
                self.docs.append(json.loads(s))

    def search(self, query: str, *, top_k: int = 8) -> list[RetrievedDoc]:
        if self.bm25 is None:
            raise RuntimeError("BM25 retriever not loaded. Call load() first.")

        q = (query or "").strip()
        if not q:
            return []

        q_tokens = _tokenize(
            q,
            use_char_ngrams=self.use_char_ngrams,
            ngram_min=self.ngram_min,
            ngram_max=self.ngram_max,
        )
        if not q_tokens:
            return []

        scores = self.bm25.get_scores(q_tokens)
        k = max(1, top_k)

        # scores는 numpy array일 수 있음 -> 리스트로 변환하면 안전
        scores_list: list[float] = list(scores)

        idxs = sorted(range(len(scores_list)), key=lambda i: scores_list[i], reverse=True)[:k]

        out: list[RetrievedDoc] = []
        for idx in idxs:
            if idx < 0 or idx >= len(self.docs):
                continue
            rec = self.docs[idx]

            tags = rec.get("tags")
            if not isinstance(tags, list):
                tags = []

            out.append(
                RetrievedDoc(
                    doc_id=str(rec.get("doc_id", "")),
                    score=float(scores_list[idx]),
                    type=str(rec.get("type", "")),
                    law=rec.get("law"),  # type: ignore
                    article=rec.get("article"),  # type: ignore
                    tags=[str(t) for t in tags],
                    source=rec.get("source"),  # type: ignore
                    text=str(rec.get("text") or ""),
                )
            )
        return out
