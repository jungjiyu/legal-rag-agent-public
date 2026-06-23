# src/retrieval/hybrid_retriever.py
from __future__ import annotations

from collections.abc import Iterable
from dataclasses import dataclass

from src.retrieval.bm25_retriever import Bm25Retriever
from src.retrieval.bm25_retriever import RetrievedDoc as SparseDoc
from src.retrieval.faiss_retriever import FaissRetriever
from src.retrieval.faiss_retriever import RetrievedDoc as DenseDoc


@dataclass(frozen=True)
class RetrievedDoc:
    doc_id: str
    score: float  # fused score (RRF + tiny boosts)
    type: str
    law: str | None
    article: str | None
    tags: list[str]
    source: str | None
    text: str


def _type_boost(doc_type: str) -> float:
    """
    RRF score scale:
      rrf_k=60, top ranks ~ 1/(60+1) ~= 0.016

    Boost는 RRF를 압도하면 안 되므로 "작게" (RRF 몇 랭크 차이 정도)만 준다.
    """
    if doc_type == "rule_card":
        return 0.006
    if doc_type == "statute":
        return 0.003
    return 0.0


# -----------------------------
# (2) Query expansion (NO strong boosting)
# -----------------------------
# 의도:
# - "강부스팅" 없이, 쿼리 자체를 살짝 풍부하게 만들어
#   dense/sparse 양쪽 recall을 올리고 RRF가 좋은 후보를 뽑게 한다.
# - 확장된 토큰이 과하게 컨텍스트를 오염시키지 않도록 "짧고 안전한" 키워드만 추가한다.

_ANCHOR_HINTS: dict[str, str] = {
    # 기존 3법 정조준
    "영장주의": "헌법 제12조 제16조 체포 구속 압수 수색 영장",
    "살인죄 구성요건": "형법 제250조 살인 구성요건",
    "정당방위": "형법 제21조 정당방위",
    # [NEW] 추가 법령: 키워드만 "쿼리 확장"으로 주입 (부스팅 없음)
    "경비업": "경비업법 허가 등록 자본금 경비원 경비지도사 결격사유 행정처분 취소 영업정지",
    "청원경찰": "청원경찰법 임용 배치 직무 복무 결격사유 교육 감독",
    "소방": "소방기본법 화재 예방 소방활동 긴급구조 소방대장 권한 명령",
}


def _expand_query(query: str) -> str:
    q = (query or "").strip()
    if not q:
        return q

    # 1) anchor expansion: "포함"이면 확장
    for k, v in _ANCHOR_HINTS.items():
        if k in q:
            return f"{q} {v}"

    # 2) light heuristic expansions (기존 유지)
    if "구성요건" in q and "형법" not in q:
        return f"{q} 형법"

    if any(k in q for k in ["영장", "압수", "수색", "체포", "구속"]) and "헌법" not in q:
        return f"{q} 헌법 형사소송법"

    return q


# -----------------------------
# (3) NO law-boost (disabled)
# -----------------------------
def _law_boost(query: str, law: str | None) -> float:
    # 요청사항: "강부스팅 없이 쿼리 확장만"
    # => law 기반 부스팅은 완전히 0으로 비활성화.
    return 0.0


def _rrf_fuse(
    dense: list[DenseDoc],
    sparse: list[SparseDoc],
    *,
    k: int,
    query: str,
    rrf_k: int = 60,
) -> list[RetrievedDoc]:
    """
    Reciprocal Rank Fusion:
      score(doc) = Σ 1 / (rrf_k + rank_in_list)
    where rank starts at 1.
    """
    fused: dict[str, float] = {}
    meta: dict[str, RetrievedDoc] = {}

    def _add(list_docs: Iterable[DenseDoc | SparseDoc], weight: float = 1.0) -> None:
        for rank, d in enumerate(list_docs, start=1):
            key = d.doc_id
            fused[key] = fused.get(key, 0.0) + weight * (1.0 / (rrf_k + rank))
            if key not in meta:
                meta[key] = RetrievedDoc(
                    doc_id=d.doc_id,
                    score=0.0,
                    type=d.type,
                    law=d.law,
                    article=d.article,
                    tags=d.tags,
                    source=d.source,
                    text=d.text,
                )

    _add(dense, weight=1.0)
    _add(sparse, weight=1.0)

    out: list[RetrievedDoc] = []
    for doc_id, score in fused.items():
        m = meta[doc_id]
        # NOTE: law_boost는 0.0 고정(비활성화)
        out.append(
            RetrievedDoc(
                doc_id=doc_id,
                score=float(score + _type_boost(m.type) + _law_boost(query, m.law)),
                type=m.type,
                law=m.law,
                article=m.article,
                tags=m.tags,
                source=m.source,
                text=m.text,
            )
        )

    out.sort(key=lambda d: d.score, reverse=True)
    return out[: max(1, k)]


class HybridRetriever:
    def __init__(self, *, dense: FaissRetriever, sparse: Bm25Retriever) -> None:
        self.dense = dense
        self.sparse = sparse

    def load(self) -> None:
        self.dense.load()
        self.sparse.load()

    def search(
        self,
        query: str,
        *,
        top_k: int = 8,
        mode: str = "hybrid",
    ) -> list[RetrievedDoc]:
        m = (mode or "hybrid").lower()
        if m not in {"hybrid", "dense", "sparse"}:
            m = "hybrid"

        # query expansion only
        expanded_query = _expand_query(query)

        # candidate pool expansion
        candidate_k = min(max(top_k * 4, top_k), 50)

        if m == "dense":
            dd = self.dense.search(expanded_query, top_k=top_k)
            return [
                RetrievedDoc(
                    doc_id=d.doc_id,
                    score=float(d.score),
                    type=d.type,
                    law=d.law,
                    article=d.article,
                    tags=d.tags,
                    source=d.source,
                    text=d.text,
                )
                for d in dd
            ]

        if m == "sparse":
            sd = self.sparse.search(expanded_query, top_k=top_k)
            return [
                RetrievedDoc(
                    doc_id=d.doc_id,
                    score=float(d.score),
                    type=d.type,
                    law=d.law,
                    article=d.article,
                    tags=d.tags,
                    source=d.source,
                    text=d.text,
                )
                for d in sd
            ]

        # hybrid
        dd = self.dense.search(expanded_query, top_k=candidate_k)
        sd = self.sparse.search(expanded_query, top_k=candidate_k)

        # fuse (no law-boost)
        return _rrf_fuse(dd, sd, k=top_k, query=query)