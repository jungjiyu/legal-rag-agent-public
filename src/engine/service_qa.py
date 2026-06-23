from __future__ import annotations

import json
import re
import time
from collections import Counter
from typing import Any

from openai import OpenAI

from src.domain.models import (
    EvidenceDoc,
    QaDebugInfo,
    QaResponse,
    RetrieveMode,
    SearchDebugInfo,
    SearchResponse,
)
from src.retrieval.hybrid_retriever import HybridRetriever, RetrievedDoc

_LOOKUP_KWS = (
    "요건",
    "기준",
    "사유",
    "절차",
    "기간",
    "기한",
    "체포",
    "구속",
    "영장",
    "압수",
    "수색",
    "성립",
    "구성요건",
    "처벌",
    "벌금",
    "징역",
    "이하",
    "이상",
    "제",
    "조",
)

_ALLOWED_LAW_KEYWORDS = (
    "형법",
    "형사소송법",
    "criminal_act",
    "criminal_procedure_act",
)


def _now_ms() -> float:
    return time.perf_counter() * 1000.0


def _elapsed_ms(start_ms: float) -> float:
    return round(_now_ms() - start_ms, 2)


def _clamp_mode(mode: str) -> RetrieveMode:
    m = (mode or "hybrid").lower()
    if m in {"hybrid", "dense", "sparse"}:
        return m  # type: ignore[return-value]
    return "hybrid"


def _truncate(text: str, max_chars: int) -> str:
    s = (text or "").strip()
    if len(s) <= max_chars:
        return s
    return s[:max_chars].rstrip() + "..."


def _looks_like_lookup(query: str) -> bool:
    q = (query or "").strip()
    if not q:
        return False
    if any(k in q for k in _LOOKUP_KWS):
        return True
    return bool(re.search(r"\d+\s*(조|항|호|년|월|일)", q))


def _is_core_domain_doc(doc: RetrievedDoc) -> bool:
    law = (doc.law or "").strip()
    if not law:
        return True

    law_norm = re.sub(r"[^0-9A-Za-z가-힣]+", "", law).lower()
    return any(k.lower() in law_norm for k in _ALLOWED_LAW_KEYWORDS)


def _filter_core_domain_docs(docs: list[RetrievedDoc]) -> list[RetrievedDoc]:
    """
    UI/서비스 표면은 형법·형사소송법 중심으로 제한한다.
    다만 검색 결과가 모두 필터링되면 empty 응답 대신 원본을 유지해 디버깅 가능하게 둔다.
    """
    filtered = [doc for doc in docs if _is_core_domain_doc(doc)]
    return filtered if filtered else docs


def _prioritize_statutes_for_lookup(
    docs: list[EvidenceDoc],
    *,
    lookup: bool,
) -> list[EvidenceDoc]:
    """
    요건/기준/절차형 질의에서는 rule_card보다 조문 전문이 먼저 들어가야 답변이 안정적이다.
    검색 점수는 유지하고, QA context 구성용 순서만 statute 우선으로 재정렬한다.
    """
    if not lookup:
        return docs

    sorted_docs = sorted(
        docs,
        key=lambda doc: (
            0 if doc.type == "statute" else 1,
            doc.rank,
        ),
    )

    return [doc.model_copy(update={"rank": idx + 1}) for idx, doc in enumerate(sorted_docs)]


def _to_evidence_doc(doc: RetrievedDoc, rank: int) -> EvidenceDoc:
    return EvidenceDoc(
        rank=rank,
        doc_id=doc.doc_id,
        type=doc.type,
        law=doc.law,
        article=doc.article,
        score=float(doc.score),
        text=doc.text,
        tags=list(doc.tags),
        source=doc.source,
    )


def _to_evidence_docs(docs: list[RetrievedDoc]) -> list[EvidenceDoc]:
    return [_to_evidence_doc(doc, rank=i + 1) for i, doc in enumerate(docs)]


def _dominant_law(docs: list[EvidenceDoc]) -> str | None:
    laws = [doc.law for doc in docs if doc.law]
    if not laws:
        return None
    return Counter(laws).most_common(1)[0][0]


def _collect_tags(docs: list[EvidenceDoc], *, max_tags: int = 8) -> list[str]:
    out: list[str] = []
    seen: set[str] = set()

    def add(tag: str | None) -> None:
        if tag is None:
            return
        t = str(tag).strip()
        if not t or t in seen:
            return
        seen.add(t)
        out.append(t)

    for doc in docs:
        add(doc.law)
        add(doc.article)
        for tag in doc.tags:
            add(tag)
        if len(out) >= max_tags:
            break

    return out[:max_tags]


def _build_context(docs: list[EvidenceDoc], *, max_context_chars: int = 6400) -> str:
    chunks: list[str] = []
    used_chars = 0

    for doc in docs:
        title_parts = [f"[{doc.rank}]", doc.type]
        if doc.law:
            title_parts.append(doc.law)
        if doc.article:
            title_parts.append(doc.article)

        header = " | ".join(title_parts)
        body = _truncate(doc.text, 1400)
        chunk = f"{header}\n{body}"

        if used_chars + len(chunk) > max_context_chars:
            break

        chunks.append(chunk)
        used_chars += len(chunk)

    return "\n\n".join(chunks).strip()


def _fallback_answer(query: str, docs: list[EvidenceDoc]) -> tuple[str, str | None]:
    _ = query
    if not docs:
        return (
            "관련 근거 문서를 찾지 못했습니다.",
            "질문을 형법 또는 형사소송법의 조문명·절차명·요건 중심으로 다시 입력하면 검색 정확도가 높아질 수 있습니다.",
        )

    top = docs[0]
    law = top.law or "관련 법령"
    article = f" {top.article}" if top.article else ""

    return (
        f"{law}{article} 관련 근거가 우선 검색되었습니다.",
        "아래 근거 문서를 기준으로 내용을 확인하세요. 현재 응답은 법률 자문이 아니라 조문 탐색과 이해를 돕기 위한 요약입니다.",
    )


def _parse_qa_json(raw: str) -> dict[str, Any]:
    text = (raw or "").strip()
    if not text:
        return {}

    try:
        obj = json.loads(text)
        if isinstance(obj, dict):
            return obj
    except json.JSONDecodeError:
        pass

    fenced = re.search(r"```(?:json)?\s*(\{.*?\})\s*```", text, re.DOTALL)
    if fenced:
        try:
            obj = json.loads(fenced.group(1))
            if isinstance(obj, dict):
                return obj
        except json.JSONDecodeError:
            return {}

    return {}


def _safe_str(value: Any) -> str:
    if value is None:
        return ""
    if isinstance(value, str):
        return value.strip()
    return str(value).strip()


def _safe_str_list(value: Any) -> list[str]:
    if not isinstance(value, list):
        return []
    out: list[str] = []
    for item in value:
        s = _safe_str(item)
        if s:
            out.append(s)
    return out


def _generate_answer(
    *,
    query: str,
    docs: list[EvidenceDoc],
    llm_client: OpenAI,
    model: str = "gpt-4o-mini",
) -> tuple[str, str | None, list[str], bool]:
    context = _build_context(docs)
    if not context:
        answer_text, answer_sub = _fallback_answer(query, docs)
        return answer_text, answer_sub, [], False

    system_prompt = (
        "너는 한국 형법·형사소송법 중심의 법령 탐색 지원 시스템이다. "
        "전문 법률 자문을 제공하지 말고, 사용자가 관련 조문과 핵심 요건을 이해하도록 돕는다. "
        "반드시 제공된 근거 문서 안에서만 답변한다. "
        "근거가 부족하면 부족하다고 말한다. "
        "요건형 질문에서는 조문에 적힌 요건을 빠뜨리지 않는다. "
        "출력은 JSON 객체 하나만 반환한다."
    )

    user_prompt = f"""
[질문]
{query}

[근거 문서]
{context}

[출력 형식]
{{
  "answer_text": "핵심 답변 1문장. 요건형 질문이면 주요 요건을 모두 포함",
  "answer_sub": "근거 조문과 요건을 2~4문장으로 요약. 법률 자문이 아니라 탐색 지원임을 과하게 반복하지 말 것.",
  "tags": ["형법", "제21조", "정당방위"]
}}
""".strip()

    response = llm_client.chat.completions.create(
        model=model,
        messages=[
            {"role": "system", "content": system_prompt},
            {"role": "user", "content": user_prompt},
        ],
        temperature=0.0,
        max_tokens=700,
    )

    raw = response.choices[0].message.content or ""
    parsed = _parse_qa_json(raw)

    answer_text = _safe_str(parsed.get("answer_text"))
    answer_sub = _safe_str(parsed.get("answer_sub"))
    tags = _safe_str_list(parsed.get("tags"))

    repaired = False
    if not answer_text:
        repaired = True
        answer_text, fallback_sub = _fallback_answer(query, docs)
        answer_sub = answer_sub or fallback_sub

    return answer_text, answer_sub or None, tags, repaired


def run_search(
    *,
    query: str,
    retriever: HybridRetriever,
    top_k: int = 6,
    mode: str = "hybrid",
    include_debug: bool = True,
) -> SearchResponse:
    safe_mode = _clamp_mode(mode)
    safe_top_k = max(1, min(int(top_k), 20))

    start_ms = _now_ms()
    hits = retriever.search(query, top_k=safe_top_k, mode=safe_mode)
    retrieve_ms = _elapsed_ms(start_ms)

    docs = _to_evidence_docs(_filter_core_domain_docs(hits))

    debug = None
    if include_debug:
        debug = SearchDebugInfo(
            latency_ms=retrieve_ms,
            retrieve_ms=retrieve_ms,
            top_k=safe_top_k,
            mode=safe_mode,
        )

    return SearchResponse(
        query=query,
        mode=safe_mode,
        k=safe_top_k,
        docs=docs,
        debug=debug,
    )


def run_qa(
    *,
    query: str,
    retriever: HybridRetriever,
    llm_client: OpenAI,
    top_k: int = 6,
    mode: str = "hybrid",
    include_debug: bool = True,
) -> QaResponse:
    safe_mode = _clamp_mode(mode)
    safe_top_k = max(1, min(int(top_k), 20))
    lookup = _looks_like_lookup(query)

    total_start_ms = _now_ms()

    retrieve_start_ms = _now_ms()
    hits = retriever.search(query, top_k=safe_top_k, mode=safe_mode)
    retrieve_ms = _elapsed_ms(retrieve_start_ms)

    docs = _to_evidence_docs(_filter_core_domain_docs(hits))
    docs = _prioritize_statutes_for_lookup(docs, lookup=lookup)

    llm_start_ms = _now_ms()
    answer_text, answer_sub, llm_tags, repaired = _generate_answer(
        query=query,
        docs=docs,
        llm_client=llm_client,
    )
    llm_ms = _elapsed_ms(llm_start_ms)

    tags = llm_tags if llm_tags else _collect_tags(docs)

    debug = None
    if include_debug:
        debug = QaDebugInfo(
            latency_ms=_elapsed_ms(total_start_ms),
            retrieve_ms=retrieve_ms,
            llm_ms=llm_ms,
            top_k=safe_top_k,
            mode=safe_mode,
            repair=repaired,
            context_wiped=len(docs) == 0,
            law_anchor=_dominant_law(docs),
            overlap_top1=None,
            intent=None,
            lookup=lookup,
        )

    return QaResponse(
        query=query,
        answer_text=answer_text,
        answer_sub=answer_sub,
        tags=tags,
        docs=docs,
        debug=debug,
    )