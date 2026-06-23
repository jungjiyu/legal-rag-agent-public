# src/engine/infer.py
from __future__ import annotations

import dataclasses
import json
import random
import re
import threading
import time
from collections import Counter
from dataclasses import dataclass
from typing import Any, Literal

from openai import OpenAI, RateLimitError
from openai.types.chat import ChatCompletionMessageParam

from src.retrieval.hybrid_retriever import HybridRetriever, RetrievedDoc

Answer = Literal["A", "B", "C", "D"]

# ---------------------------
# Output parsing (ANSWER only)
# ---------------------------
# strict parsing only (no fallback "any A/B/C/D in text" in parser)
_ANSWER_LINE_RE = re.compile(r"^ANSWER\s*:\s*([ABCD])\s*$", re.IGNORECASE | re.MULTILINE)

# ---------------------------
# raw_output normalization (answer-only soft extraction)
# ---------------------------
_ANSWER_SOFT_RE = re.compile(r"\b([ABCD])\b", re.IGNORECASE)


def _extract_answer_soft(raw: str) -> Answer | None:
    s = (raw or "").strip()
    if not s:
        return None

    # 1) strict format
    m = _ANSWER_LINE_RE.search(s)
    if m:
        return m.group(1).upper()  # type: ignore

    # 2) JSON {"answer":"A"} / {"ANSWER":"A"}
    if s.startswith("{") and s.endswith("}"):
        try:
            obj = json.loads(s)
            if isinstance(obj, dict):
                a = obj.get("answer") or obj.get("ANSWER")
                if isinstance(a, str) and a.strip().upper() in {"A", "B", "C", "D"}:
                    return a.strip().upper()  # type: ignore
        except Exception:
            pass

    # 3) fallback: any standalone A/B/C/D token
    m2 = _ANSWER_SOFT_RE.search(s)
    if m2:
        return m2.group(1).upper()  # type: ignore

    return None


def _normalize_raw_to_answer_line(raw: str) -> str:
    """
    포맷만 정규화:
    - 이미 ANSWER: X가 있으면 원문 유지
    - 아니면 JSON/기타에서 answer 뽑아서 "ANSWER: X" 한 줄로 변환
    """
    s = (raw or "").strip()
    if not s:
        return s
    if _ANSWER_LINE_RE.search(s):
        return s

    a = _extract_answer_soft(s)
    if a in {"A", "B", "C", "D"}:
        return f"ANSWER: {a}"
    return s


# ---------------------------
# question/choices parsing
# ---------------------------
_RETR_Q_RE = re.compile(
    r"\[(?:QUESTION|Question)\]\s*(.*?)\s*(?:\n\[(?:CHOICES|Choices)\]|\Z)",
    re.IGNORECASE | re.DOTALL,
)
_CHOICES_BLOCK_RE = re.compile(r"\[(?:CHOICES|Choices)\]\s*(.*)\Z", re.IGNORECASE | re.DOTALL)
_CHOICE_LINE_RE = re.compile(r"^\s*([ABCD])\s*[\.\)]\s*(.+)\s*$", re.MULTILINE)

# ---------------------------
# Basic normalization helpers
# ---------------------------
_PUNCT_RE = re.compile(r"[^\w가-힣]+", re.UNICODE)
_WS_RE = re.compile(r"\s+")


def _basic_norm(t: str) -> str:
    s = (t or "").strip()
    s = s.replace("\r\n", "\n").replace("\r", "\n")
    s = _PUNCT_RE.sub(" ", s)
    s = _WS_RE.sub(" ", s).strip()
    return s


 # retrieval 키워드에서 제거하고 싶은 대표 표현들
_STOPWORDS_MIN = {"대한","설명","가장","옳은","옳지","않은","아닌","것","것은","다음","내용","없는","있는","관한","올바른","틀린","맞지","적절","부적절","해당","보기","선지","중","으로","에서","및","또는"}


# 붙어쓰는 케이스도 stopword로 제거(예: "옳지않은", "아닌것")
_STOPWORDS_GLUE = {"옳지않은","옳지않은것","옳지않은것은","옳지않은것이","맞지않은","맞지않은것","맞지않은것은","아닌것","아닌것은","틀린것","틀린것은","부적절한","적절하지않은","적절하지","잘못된"}


# 조사/어미로 변형된 stopword를 가볍게 제거하기 위한 suffix
_PARTICLE_SUFFIXES = ("으로써","으로서","으로부터","으로","에서","에게","에","의","은","는","이","가","을","를","과","와","도","만","까지","부터","중")

def _strip_particle(tok: str) -> str:
    t = tok.strip()
    for suf in _PARTICLE_SUFFIXES:
        if t.endswith(suf) and len(t) > len(suf) + 1:
            return t[: -len(suf)]
    return t


def _is_retrieval_noise_token(tok: str) -> bool:
    t = tok.strip()
    if not t:
        return True
    if t in _STOPWORDS_MIN or t in _STOPWORDS_GLUE:
        return True
    base = _strip_particle(t)
    return base in _STOPWORDS_MIN or base in _STOPWORDS_GLUE


# ---------------------------
# Config
# ---------------------------
@dataclass(frozen=True)
class InferConfig:
    # retrieval
    top_k: int = 6
    retrieve_mode: str = "hybrid"

    # overall context size budget (hard)
    max_context_chars: int = 6500

    # Phase 4/5 packing policy:
    min_doc_chars_rule: int = 520
    min_doc_chars_statute: int = 1200
    min_doc_chars_concept: int = 420
    min_doc_chars_other: int = 520

    max_doc_chars_rule: int = 1200
    max_doc_chars_statute: int = 2600
    max_doc_chars_concept: int = 900
    max_doc_chars_other: int = 1400

    extra_weight_rule: int = 2
    extra_weight_statute: int = 3
    extra_weight_concept: int = 1
    extra_weight_other: int = 1

    # DEPRECATED (스키마/호환 유지용)
    max_rule_cards_ratio: float = 1.0  # no longer used
    max_statutes_ratio: float = 1.0  # no longer used
    min_rule_cards_in_context: int = 3
    min_statutes_in_context: int = 1
    min_concepts_in_context: int = 0

    # LLM rate-limit 보호 옵션
    llm_max_concurrency: int = 0
    llm_max_retries: int = 12
    llm_retry_slack_s: float = 0.25
    llm_max_sleep_s: float = 20.0

    # llm
    model: str = "gpt-4o-mini"
    temperature: float = 0.0
    max_tokens: int = 16  # ANSWER 1줄만 필요

    # ---------------------------
    # Stage 1: toggles
    # ---------------------------
    enable_query_cleaning: bool = True
    enable_dynamic_boost: bool = True
    enable_fixed_strategy_prompt: bool = True
    force_temperature_zero_when_fixed_strategy: bool = True

    # Stage 1: dynamic boost multipliers
    boost_lookup_statute_mult: float = 1.20
    boost_lookup_rule_card_mult: float = 0.90
    boost_intent_law_match_mult: float = 1.15
    boost_intent_law_mismatch_mult: float = 0.95

    # retrieval query: choices token blend control
    choices_extra_tokens_non_lookup: int = 4
    choices_extra_tokens_lookup: int = 6

    # ---------------------------
    # (Existing) Law-anchor gate + overlap policy
    # ---------------------------
    law_anchor_gate: bool = True
    law_anchor_strict: bool = True  # 매칭이 존재하면 "그 law만 통과"
    law_anchor_min_hits_to_apply: int = 1  # 매칭이 이 개수 이상이면 strict 적용

    overlap_policy_enabled: bool = True
    overlap_metric: str = "recall"  # 현재는 recall만 지원
    overlap_min: float = 0.080
    overlap_min_q_tokens: int = 6
    misrank_check_topn: int = 3  # top3 내에서만 mis-rank 교정
    hard_drop_low_overlap: bool = True
    wipe_context_when_no_good_docs: bool = True


def _truncate(s: str, n: int) -> str:
    t = (s or "").strip()
    if n <= 0 or len(t) <= n:
        return t
    return t[:n].rstrip()


# ---------------------------
# Question intent (negative question) helpers
# ---------------------------
_NEG_PATTERNS = ("옳지 않은","옳지않은","틀린","틀린 것은","틀린것","아닌 것","아닌것","맞지 않은","맞지않은","적절하지 않은","부적절한","잘못된","틀린 설명","옳은 것은 아닌")

_DOUBLE_NEG_HINTS = ("틀리지 않은","옳지 않은 것 아닌","옳지않은것아닌")

def _is_negative_question(q: str) -> bool:
    s = _basic_norm(q)
    if any(x in s for x in _DOUBLE_NEG_HINTS):
        return False
    return any(p in s for p in _NEG_PATTERNS)


def _forced_intent(question: str) -> str:
    return "FALSE" if _is_negative_question(question) else "TRUE"


# ---------------------------
# Statute-lookup heuristic (budget adjustments)
# ---------------------------
_LOOKUP_KWS = {"법령상","규정","요건","사유","절차","기간","기한","기준","등록","허가","취소","정지","영업정지","결격","자본금","금액","과태료","벌금","징역","구류","과료","추징","몰수","열거","각 호","다음 각","몇","몇년","몇 월","일 이내","이내","이하","이상","미만","초과"}

def _looks_like_statute_lookup(text: str) -> bool:
    s = _basic_norm(text)
    if any(k in s for k in _LOOKUP_KWS):
        return True
    return bool(re.search(r"\d+\s*(년|월|일|원|조|항|호)", s))


def _adjust_config_for_query(full_text: str, cfg: InferConfig) -> InferConfig:
    """
    Mild adjustment only:
    - if statute-lookup-ish: context budget을 조금 늘린다.
    - + (Stage1) lookup이면 statute packing 우선순위를 살짝 더 준다(순서 유지, cap/weight만 미세조정).
    """
    if _looks_like_statute_lookup(full_text):
        return dataclasses.replace(
            cfg,
            max_context_chars=max(cfg.max_context_chars, 8200),
            max_doc_chars_statute=max(cfg.max_doc_chars_statute, 3600),
            max_doc_chars_rule=min(cfg.max_doc_chars_rule, 1100),
            extra_weight_statute=max(cfg.extra_weight_statute, 4),
            extra_weight_rule=min(cfg.extra_weight_rule, 2),
        )
    return cfg


# ---------------------------
# Split question/choices
# ---------------------------
def _split_question_choices(raw: str) -> tuple[str, str]:
    s = (raw or "").strip()
    if not s:
        return "", ""

    m_q = _RETR_Q_RE.search(s)
    if m_q:
        q_part = (m_q.group(1) or "").strip()
        m_c = _CHOICES_BLOCK_RE.search(s)
        c_part = (m_c.group(1) or "").strip() if m_c else ""
        lines = []
        for mm in _CHOICE_LINE_RE.finditer(c_part):
            lines.append(f"{mm.group(1).upper()}. {mm.group(2).strip()}")
        return q_part or s, "\n".join(lines) if lines else c_part

    lines = []
    for mm in _CHOICE_LINE_RE.finditer(s):
        lines.append(f"{mm.group(1).upper()}. {mm.group(2).strip()}")

    if lines:
        first = _CHOICE_LINE_RE.search(s)
        q_part = s[: first.start()].strip() if first else s
        return q_part, "\n".join(lines)

    return s, ""


# ---------------------------
# (Stage 1-1) Retrieval query policy: "설명/옳지 않은/다음 ..." 키워드 제거
# ---------------------------
def _clean_retrieval_question_text(question: str, *, max_tokens: int = 32) -> str:
    qn = _basic_norm(question)
    if not qn:
        return ""

    toks: list[str] = []
    for t in qn.split():
        if _is_retrieval_noise_token(t):
            continue
        toks.append(t)

    toks = toks[: max(0, int(max_tokens))]
    return " ".join(toks).strip()


_NUM_UNIT_RE = re.compile(r"(\d+\s*(?:년|월|일|원|조|항|호))")


def _extract_choice_numeric_signals(choices: str, *, max_n: int = 8) -> list[str]:
    """
    choices 전체를 섞지 말고, 룩업에 도움되는 '숫자+단위' 신호만 소량 추출.
    """
    s = _basic_norm(choices)
    if not s:
        return []
    cands = [m.group(1).replace(" ", "") for m in _NUM_UNIT_RE.finditer(s)]
    # de-dup, preserve order
    out: list[str] = []
    seen: set[str] = set()
    for x in cands:
        if not x or x in seen:
            continue
        out.append(x)
        seen.add(x)
        if len(out) >= max(0, int(max_n)):
            break
    return out


def _build_retrieval_query(
    question: str,
    choices: str,
    *,
    cfg: InferConfig,
    lookup: bool,
) -> str:
    """
    Stage 1-1 강화:
    - 기본은 Question 중심(노이즈 토큰 제거)
    - choices는 (기본) 소량만 섞거나, (lookup) 숫자/단위 신호 위주로만 섞는다
    """
    q_raw = (question or "").strip()
    c = (choices or "").strip()

    if bool(cfg.enable_query_cleaning):
        q_clean = _clean_retrieval_question_text(q_raw, max_tokens=32)
        base_q = q_clean if q_clean else _basic_norm(q_raw)
    else:
        base_q = _basic_norm(q_raw)

    if not c:
        return base_q

    # lookup이면 choices에서 숫자/단위 신호를 우선 추가(오염 최소)
    if lookup:
        sigs = _extract_choice_numeric_signals(c, max_n=int(cfg.choices_extra_tokens_lookup))
        if not sigs:
            return base_q
        q_set = set(_basic_norm(base_q).split())
        sigs = [x for x in sigs if x and x not in q_set]
        return (base_q + " " + " ".join(sigs)).strip() if sigs else base_q

    # non-lookup: 기존 방식(빈도 상위 토큰) but 더 보수적으로
    c_toks_raw = _basic_norm(c).split()
    c_toks: list[str] = []
    for t in c_toks_raw:
        if len(t) < 2:
            continue
        if _is_retrieval_noise_token(t):
            continue
        c_toks.append(t)

    if not c_toks:
        return base_q

    cnt = Counter(c_toks)
    extra_n = max(0, int(cfg.choices_extra_tokens_non_lookup))
    extra = [t for (t, _n) in cnt.most_common(extra_n)]

    q_set = set(_basic_norm(base_q).split())
    extra = [t for t in extra if t not in q_set]
    if not extra:
        return base_q

    return (base_q + " " + " ".join(extra)).strip()


# ---------------------------
# (Stage 1-4) Query type detection + dynamic boost
# ---------------------------
_PROC_KWS = ("영장","압수","수색","압수수색","압수 수색","구속","구속영장","체포","긴급체포","현행범","보석","구속적부","체포적부","증거","진술","신문","공소","기소","항소","상고","재심")

_ACT_KWS = ("정당방위","긴급피난","정당행위","자구행위","구성요건","위법성","책임","고의","과실","착오","미수","예비","음모","중지미수","불능미수","공범","공동정범","교사","방조","죄수","상상적경합","실체적경합")

def _detect_domain_intent(text: str) -> str:
    """
    returns: "criminal_procedure" | "criminal_act" | "unknown"
    """
    s = _basic_norm(text)
    if not s:
        return "unknown"
    proc = sum(1 for k in _PROC_KWS if k and k in s)
    act = sum(1 for k in _ACT_KWS if k and k in s)
    if proc == 0 and act == 0:
        return "unknown"
    if proc > act:
        return "criminal_procedure"
    if act > proc:
        return "criminal_act"
    return "unknown"


def _law_kind(law: str) -> str:
    """
    Normalize law field into:
      - "criminal_act"
      - "criminal_procedure_act"
      - "other"
    """
    lk = re.sub(r"[^0-9A-Za-z가-힣]+", "", (law or "").strip()).lower()
    if not lk:
        return "other"
    # tolerant matching
    if "criminal_procedure_act" in lk or "criminalprocedureact" in lk or "형사소송법" in lk or "형소" in lk:
        return "criminal_procedure_act"
    if "criminal_act" in lk or "criminalact" in lk or "형법" in lk:
        return "criminal_act"
    return "other"


def _set_or_replace_score(h: RetrievedDoc, new_score: float) -> RetrievedDoc:
    # dataclass replace if possible, otherwise setattr fallback
    try:
        if dataclasses.is_dataclass(h):
            return dataclasses.replace(h, score=new_score)  # type: ignore[arg-type]
    except Exception:
        pass
    try:
        object.__setattr__(h, "score", new_score)
    except Exception:
        # cannot set score -> just return original
        return h
    return h


def _apply_dynamic_boost(
    hits: list[RetrievedDoc],
    *,
    lookup: bool,
    intent: str,
    cfg: InferConfig,
) -> tuple[list[RetrievedDoc], dict[str, Any]]:
    info: dict[str, Any] = {
        "enabled": bool(cfg.enable_dynamic_boost),
        "lookup": bool(lookup),
        "intent": str(intent),
        "applied": False,
        "multipliers": {
            "lookup_statute": float(cfg.boost_lookup_statute_mult),
            "lookup_rule_card": float(cfg.boost_lookup_rule_card_mult),
            "intent_match": float(cfg.boost_intent_law_match_mult),
            "intent_mismatch": float(cfg.boost_intent_law_mismatch_mult),
        },
        "top_before": [],
        "top_after": [],
    }
    if not cfg.enable_dynamic_boost or not hits:
        return hits, info

    def m_for(h: RetrievedDoc) -> float:
        m = 1.0
        if lookup:
            if getattr(h, "type", None) == "statute":
                m *= float(cfg.boost_lookup_statute_mult)
            if getattr(h, "type", None) == "rule_card":
                m *= float(cfg.boost_lookup_rule_card_mult)

        if intent == "criminal_procedure":
            k = _law_kind(getattr(h, "law", "") or "")
            if k == "criminal_procedure_act":
                m *= float(cfg.boost_intent_law_match_mult)
            elif k == "criminal_act":
                m *= float(cfg.boost_intent_law_mismatch_mult)

        if intent == "criminal_act":
            k = _law_kind(getattr(h, "law", "") or "")
            if k == "criminal_act":
                m *= float(cfg.boost_intent_law_match_mult)
            elif k == "criminal_procedure_act":
                m *= float(cfg.boost_intent_law_mismatch_mult)

        return m

    # snapshot before (top5)
    def _snap(lst: list[RetrievedDoc]) -> list[dict[str, Any]]:
        out: list[dict[str, Any]] = []
        for h in lst[:5]:
            out.append(
                {
                    "doc_id": getattr(h, "doc_id", None),
                    "type": getattr(h, "type", None),
                    "law": getattr(h, "law", None),
                    "score": float(getattr(h, "score", 0.0)),
                }
            )
        return out

    info["top_before"] = _snap(hits)

    rescored: list[tuple[int, RetrievedDoc, float]] = []
    for i, h in enumerate(hits):
        base = float(getattr(h, "score", 0.0))
        mult = m_for(h)
        new_s = base * mult
        hh = _set_or_replace_score(h, new_s)
        rescored.append((i, hh, new_s))

    # stable sort by new score desc, then original order
    rescored.sort(key=lambda x: (-x[2], x[0]))
    hits2 = [h for (_i, h, _s) in rescored]

    info["top_after"] = _snap(hits2)
    info["applied"] = True
    return hits2, info


# ---------------------------
# NEW (1): Law-name anchor gate (existing)
# ---------------------------
_LAW_BRACKET_RE = re.compile(r"[「『](.+?)[」』]")
_LAW_PHRASE_RE = re.compile(r"([가-힣A-Za-z0-9·\s]{2,60}법(?:\s*시행령|\s*시행규칙)?)")


def _law_key(s: str) -> str:
    return re.sub(r"[^0-9A-Za-z가-힣]+", "", (s or "").strip())


def _extract_law_anchors(question_text: str) -> list[str]:
    q = (question_text or "").strip()
    if not q:
        return []

    cands: list[str] = []

    for m in _LAW_BRACKET_RE.finditer(q):
        inner = (m.group(1) or "").strip()
        if inner:
            cands.append(inner)

    for m in _LAW_PHRASE_RE.finditer(q):
        s = (m.group(1) or "").strip()
        if s:
            cands.append(s)

    keys: list[str] = []
    seen: set[str] = set()
    for s in cands:
        k = _law_key(s)
        if not k:
            continue
        if k not in seen:
            keys.append(k)
            seen.add(k)

        if k.endswith("시행령") and len(k) > len("시행령") + 1:
            base = k[: -len("시행령")]
            if base and base not in seen:
                keys.append(base)
                seen.add(base)
        if k.endswith("시행규칙") and len(k) > len("시행규칙") + 1:
            base = k[: -len("시행규칙")]
            if base and base not in seen:
                keys.append(base)
                seen.add(base)

    keys.sort(key=lambda x: (-len(x), x))
    return keys


def _law_matches_anchor(law: str, anchors: list[str]) -> bool:
    lk = _law_key(law)
    if not lk or not anchors:
        return False
    for a in anchors:
        if not a:
            continue
        if lk == a or lk.startswith(a) or a.startswith(lk):
            return True
    return False


def _apply_law_anchor_gate(
    hits: list[RetrievedDoc],
    *,
    question_text: str,
    cfg: InferConfig,
) -> tuple[list[RetrievedDoc], dict[str, Any]]:
    info: dict[str, Any] = {
        "enabled": bool(cfg.law_anchor_gate),
        "anchors": [],
        "strict": bool(cfg.law_anchor_strict),
        "applied": False,
        "matched_n": 0,
        "dropped_n": 0,
        "reason": "",
    }
    if not cfg.law_anchor_gate or not hits:
        info["reason"] = "disabled_or_no_hits"
        return hits, info

    anchors = _extract_law_anchors(question_text)
    info["anchors"] = anchors

    if not anchors:
        info["reason"] = "no_anchor_found_in_question"
        return hits, info

    matched = [h for h in hits if _law_matches_anchor(getattr(h, "law", "") or "", anchors)]
    info["matched_n"] = len(matched)

    if len(matched) >= int(cfg.law_anchor_min_hits_to_apply) and bool(cfg.law_anchor_strict):
        dropped_n = len(hits) - len(matched)
        info["dropped_n"] = dropped_n
        info["applied"] = True
        info["reason"] = "strict_keep_only_anchor_law"
        return matched, info

    if matched:
        others = [h for h in hits if h not in matched]
        info["applied"] = True
        info["dropped_n"] = 0
        info["reason"] = "soft_boost_anchor_law_to_front"
        return matched + others, info

    info["reason"] = "anchor_found_but_no_law_match_in_hits"
    return hits, info


# ---------------------------
# NEW (2)(3): overlap-based misrank fix + hard drop + context wipe (existing)
# ---------------------------
def _tokens_for_overlap(text: str) -> set[str]:
    s = _basic_norm(text)
    if not s:
        return set()
    out: set[str] = set()
    for t in s.split():
        if len(t) < 2:
            continue
        if t.isdigit():
            continue
        if _is_retrieval_noise_token(t):
            continue
        out.add(t)
    return out


def _overlap_recall(q_tokens: set[str], doc_text: str) -> float:
    if not q_tokens:
        return 0.0
    d_tokens = _tokens_for_overlap(doc_text)
    if not d_tokens:
        return 0.0
    inter = q_tokens & d_tokens
    return float(len(inter)) / float(max(1, len(q_tokens)))


def _apply_overlap_policy(
    hits: list[RetrievedDoc],
    *,
    question_text: str,
    cfg: InferConfig,
) -> tuple[list[RetrievedDoc], dict[str, Any], bool]:
    info: dict[str, Any] = {
        "enabled": bool(cfg.overlap_policy_enabled),
        "metric": str(cfg.overlap_metric),
        "overlap_min": float(cfg.overlap_min),
        "min_q_tokens": int(cfg.overlap_min_q_tokens),
        "misrank_check_topn": int(cfg.misrank_check_topn),
        "q_tokens_n": 0,
        "top_overlap": [],
        "top1_overlap": None,
        "max3_overlap": None,
        "misrank_applied": False,
        "misrank_moved_from": None,
        "hard_drop_applied": False,
        "dropped_n": 0,
        "kept_n": len(hits),
        "context_wiped": False,
        "reason": "",
    }

    if not cfg.overlap_policy_enabled or not hits:
        info["reason"] = "disabled_or_no_hits"
        return hits, info, False

    if str(cfg.overlap_metric).lower() != "recall":
        info["reason"] = "unsupported_metric"
        return hits, info, False

    q_tokens = _tokens_for_overlap(question_text)
    info["q_tokens_n"] = len(q_tokens)

    if len(q_tokens) < int(cfg.overlap_min_q_tokens):
        info["reason"] = "skip_short_question_tokens"
        return hits, info, False

    topn = min(int(cfg.misrank_check_topn), len(hits))
    overlaps_pre: list[float] = []
    for i in range(topn):
        h = hits[i]
        overlaps_pre.append(_overlap_recall(q_tokens, getattr(h, "text", "") or ""))

    info["top_overlap"] = [round(x, 6) for x in overlaps_pre]

    if overlaps_pre:
        ov_top1 = overlaps_pre[0]
        ov_best = max(overlaps_pre)
        best_idx = overlaps_pre.index(ov_best)

        if ov_top1 < float(cfg.overlap_min) and ov_best >= float(cfg.overlap_min) and best_idx > 0:
            best = hits[best_idx]
            new_hits = [best] + [h for j, h in enumerate(hits) if j != best_idx]
            hits = new_hits
            info["misrank_applied"] = True
            info["misrank_moved_from"] = int(best_idx + 1)
            info["reason"] = "misrank_fixed_by_overlap"
        else:
            info["reason"] = "no_misrank_fix_needed"

    top3 = min(3, len(hits))
    overlaps_post: list[float] = []
    for i in range(top3):
        h = hits[i]
        overlaps_post.append(_overlap_recall(q_tokens, getattr(h, "text", "") or ""))

    info["top1_overlap"] = round(overlaps_post[0], 6) if overlaps_post else None
    info["max3_overlap"] = round(max(overlaps_post), 6) if overlaps_post else None

    if bool(cfg.hard_drop_low_overlap):
        kept: list[RetrievedDoc] = []
        for h in hits:
            ov = _overlap_recall(q_tokens, getattr(h, "text", "") or "")
            if ov >= float(cfg.overlap_min):
                kept.append(h)

        info["hard_drop_applied"] = True
        info["dropped_n"] = int(len(hits) - len(kept))
        info["kept_n"] = int(len(kept))

        if not kept and bool(cfg.wipe_context_when_no_good_docs):
            info["context_wiped"] = True
            info["reason"] = (info["reason"] + " | " if info["reason"] else "") + "harddrop_empty_context_wipe"
            return [], info, True

        hits = kept if kept else hits
        if kept:
            info["reason"] = (info["reason"] + " | " if info["reason"] else "") + "harddrop_kept_overlap_ge_min"

    return hits, info, False


# ---------------------------
# Relevance filtering / thresholds (REMOVED)
# ---------------------------
def _filter_hits_by_relevance(
    hits: list[RetrievedDoc],
    *,
    retr_q: str,
    cfg: InferConfig,
) -> tuple[list[RetrievedDoc], dict[str, Any]]:
    _ = (retr_q, cfg)  # unused
    return hits, {
        "enabled": False,
        "reason": "disabled (relevance/threshold formula removed)",
        "kept": len(hits),
        "dropped": 0,
        "threshold": None,
        "top_n": None,
    }


def _select_hits_for_context(
    hits: list[RetrievedDoc],
    *,
    cfg: InferConfig,
) -> tuple[list[RetrievedDoc], dict[str, Any]]:
    if not hits:
        return [], {
            "enabled": True,
            "policy": "keep_order_no_mix_no_cap",
            "cap_enabled": False,
            "orig_type_dist": {},
            "selected_type_dist": {},
            "selected_first_k_type_dist": {},
            "dropped_rule": 0,
            "dropped_statute": 0,
            "dropped_other": 0,
            "fallback_force_first": False,
            "min_rule_cards_in_context": int(cfg.min_rule_cards_in_context),
            "min_statutes_in_context": int(cfg.min_statutes_in_context),
            "min_concepts_in_context": int(cfg.min_concepts_in_context),
            "max_rule_cards_ratio": float(cfg.max_rule_cards_ratio),
            "max_statutes_ratio": float(cfg.max_statutes_ratio),
            "cap_rule": None,
            "cap_statute": None,
        }

    orig_dist = Counter(str(h.type or "None") for h in hits)
    first_k_dist = Counter(str(h.type or "None") for h in hits[: min(6, len(hits))])

    info: dict[str, Any] = {
        "enabled": True,
        "policy": "keep_order_no_mix_no_cap",
        "cap_enabled": False,
        "orig_type_dist": dict(orig_dist),
        "selected_type_dist": dict(orig_dist),
        "selected_first_k_type_dist": dict(first_k_dist),
        "dropped_rule": 0,
        "dropped_statute": 0,
        "dropped_other": 0,
        "fallback_force_first": False,
        "min_rule_cards_in_context": int(cfg.min_rule_cards_in_context),
        "min_statutes_in_context": int(cfg.min_statutes_in_context),
        "min_concepts_in_context": int(cfg.min_concepts_in_context),
        "max_rule_cards_ratio": float(cfg.max_rule_cards_ratio),
        "max_statutes_ratio": float(cfg.max_statutes_ratio),
        "cap_rule": None,
        "cap_statute": None,
    }
    return hits, info


# ---------------------------
# (4) Capacity policy (UPDATED):
# - header: "[{k}] {T}\n"
# - baseline min cap -> tail drop -> weighted expand
# ---------------------------
def _doc_type_key(h: RetrievedDoc) -> str:
    t = str(getattr(h, "type", "") or "").strip()
    return t if t else "other"


def _min_cap_for_type(t: str, cfg: InferConfig) -> int:
    if t == "statute":
        return int(cfg.min_doc_chars_statute)
    if t == "rule_card":
        return int(cfg.min_doc_chars_rule)
    if t == "concept":
        return int(cfg.min_doc_chars_concept)
    return int(cfg.min_doc_chars_other)


def _max_cap_for_type(t: str, cfg: InferConfig) -> int:
    if t == "statute":
        return int(cfg.max_doc_chars_statute)
    if t == "rule_card":
        return int(cfg.max_doc_chars_rule)
    if t == "concept":
        return int(cfg.max_doc_chars_concept)
    return int(cfg.max_doc_chars_other)


def _weight_for_type(t: str, cfg: InferConfig) -> int:
    if t == "statute":
        return max(0, int(cfg.extra_weight_statute))
    if t == "rule_card":
        return max(0, int(cfg.extra_weight_rule))
    if t == "concept":
        return max(0, int(cfg.extra_weight_concept))
    return max(0, int(cfg.extra_weight_other))


@dataclass
class _PackDoc:
    rank: int
    doc: RetrievedDoc
    tkey: str
    header: str
    body: str
    cap: int
    max_cap: int
    weight: int


def _pack_context(
    hits: list[RetrievedDoc],
    *,
    cfg: InferConfig,
    orig_rank_by_id: dict[str, int] | None = None,
) -> tuple[str, list[dict[str, Any]]]:
    if not hits:
        return "", []

    sep = "\n\n"
    max_total = int(cfg.max_context_chars)

    docs: list[_PackDoc] = []
    for rank, h in enumerate(hits, start=1):
        tkey = _doc_type_key(h)
        header = f"[{rank}] {tkey}\n"
        body_full = (getattr(h, "text", "") or "").strip()

        min_cap = _min_cap_for_type(tkey, cfg)
        max_cap = min(len(body_full), _max_cap_for_type(tkey, cfg))
        base_cap = min(len(body_full), min_cap, max_cap)

        docs.append(
            _PackDoc(
                rank=rank,
                doc=h,
                tkey=tkey,
                header=header,
                body=body_full,
                cap=int(base_cap),
                max_cap=int(max_cap),
                weight=int(_weight_for_type(tkey, cfg)),
            )
        )

    def _total_len(dlist: list[_PackDoc]) -> int:
        if not dlist:
            return 0
        body_sum = sum(len(d.header) + d.cap for d in dlist)
        sep_sum = len(sep) * (len(dlist) - 1)
        return body_sum + sep_sum

    kept = docs[:]
    total = _total_len(kept)

    while kept and total > max_total:
        kept.pop()
        total = _total_len(kept)

    if not kept:
        d0 = docs[0]
        avail = max_total - len(d0.header)
        if avail <= 0:
            ctx = d0.header[:max_total]
            used = [
                {
                    "rank": 1,
                    "orig_rank": (
                        orig_rank_by_id.get(d0.doc.doc_id)
                        if orig_rank_by_id and d0.doc.doc_id in orig_rank_by_id
                        else None
                    ),
                    "doc_id": d0.doc.doc_id,
                    "type": d0.doc.type,
                    "law": d0.doc.law,
                    "article": d0.doc.article,
                    "score": float(getattr(d0.doc, "score", 0.0)),
                    "char_budget": 0,
                    "text_head": "",
                    "full_text_included": False,
                    "truncated_first_doc": True,
                    "orig_text_len": int(len(d0.body)),
                    "included_text_len": 0,
                }
            ]
            return ctx, used

        cap = min(len(d0.body), avail)
        body_used = _truncate(d0.body, cap)
        ctx = d0.header + body_used
        used = [
            {
                "rank": 1,
                "orig_rank": (
                    orig_rank_by_id.get(d0.doc.doc_id)
                    if orig_rank_by_id and d0.doc.doc_id in orig_rank_by_id
                    else None
                ),
                "doc_id": d0.doc.doc_id,
                "type": d0.doc.type,
                "law": d0.doc.law,
                "article": d0.doc.article,
                "score": float(getattr(d0.doc, "score", 0.0)),
                "char_budget": int(len(body_used)),
                "text_head": body_used[:220],
                "full_text_included": bool(len(body_used) >= len(d0.body)),
                "truncated_first_doc": True,
                "orig_text_len": int(len(d0.body)),
                "included_text_len": int(len(body_used)),
            }
        ]
        return ctx, used

    remaining = max_total - total

    while remaining > 0:
        active: list[_PackDoc] = []
        for d in kept:
            room = min(d.max_cap, len(d.body)) - d.cap
            if room > 0:
                active.append(d)

        if not active:
            break

        W = sum(max(0, d.weight) for d in active)
        if W <= 0:
            break

        ideals: list[tuple[_PackDoc, float]] = [(d, (remaining * d.weight) / W) for d in active]
        floors: dict[int, int] = {}
        frac: list[tuple[float, int]] = []

        used_alloc = 0
        for d, ideal in ideals:
            f = int(ideal)
            room = d.max_cap - d.cap
            f2 = min(f, room)
            floors[id(d)] = f2
            used_alloc += f2
            frac.append((ideal - f, id(d))) # ideal - f는 “소수점(나머지)”

        left = remaining - used_alloc
        if left <= 0:
            for d in active:
                add = floors.get(id(d), 0)
                d.cap += add
            break

        frac.sort(key=lambda x: (-x[0], x[1])) # 소수점 큰 순
        for d in active:
            d.cap += floors.get(id(d), 0)

        i = 0
        while left > 0 and active:
            picked_id = frac[i % len(frac)][1] # 라운드 로빈
            pick: _PackDoc | None = None
            for d in active:
                if id(d) == picked_id:
                    pick = d
                    break
            if pick is None:
                i += 1
                continue

            room = min(pick.max_cap, len(pick.body)) - pick.cap
            if room <= 0:
                active = [d for d in active if min(d.max_cap, len(d.body)) - d.cap > 0]
                if not active:
                    break
                W2 = sum(max(0, d.weight) for d in active)
                if W2 <= 0:
                    break
                ideals = [(d, (left * d.weight) / W2) for d in active]
                floors = {}
                frac = []
                used_alloc2 = 0
                for d, ideal in ideals:
                    f = int(ideal)
                    room2 = min(d.max_cap, len(d.body)) - d.cap
                    f2 = min(f, room2)
                    floors[id(d)] = f2
                    used_alloc2 += f2
                    frac.append((ideal - f, id(d)))
                frac.sort(key=lambda x: (-x[0], x[1]))
                for d in active:
                    d.cap += floors.get(id(d), 0)
                left -= used_alloc2
                if left <= 0:
                    break
                i = 0
                continue

            pick.cap += 1
            left -= 1
            i += 1

        remaining = max_total - _total_len(kept)
        if remaining <= 0:
            break

    ctx_parts: list[str] = []
    used: list[dict[str, Any]] = []
    for d in kept:
        body_used = _truncate(d.body, d.cap)
        ctx_parts.append(d.header + body_used)

        h = d.doc
        orig_rank = None
        if orig_rank_by_id is not None and getattr(h, "doc_id", None) in orig_rank_by_id:
            orig_rank = orig_rank_by_id[h.doc_id]

        used.append(
            {
                "rank": d.rank,
                "orig_rank": orig_rank,
                "doc_id": h.doc_id,
                "type": h.type,
                "law": h.law,
                "article": h.article,
                "score": float(getattr(h, "score", 0.0)),
                "char_budget": int(len(body_used)),
                "text_head": body_used[:220],
                "full_text_included": bool(len(body_used) >= len(d.body)),
                "truncated_first_doc": False,
                "orig_text_len": int(len(d.body)),
                "included_text_len": int(len(body_used)),
            }
        )

    return sep.join(ctx_parts), used


# ---------------------------
# Answer-only parsing
# ---------------------------
def _parse_answer(raw: str) -> Answer | None:
    m = _ANSWER_LINE_RE.search(raw or "")
    if not m:
        return None
    return m.group(1).upper()  # type: ignore


def _parse_llm_output(
    raw: str,
    *,
    forced_intent: str,
) -> tuple[Answer | None, dict[str, Any]]:
    ans = _parse_answer(raw)
    meta: dict[str, Any] = {
        "forced_intent": forced_intent,
        "answer": ans,
        "mode": "answer_only",
        "evidence": None,
        "quote": None,
        "citation_valid": None,
        "citation_reason": "answer_only",
    }
    return ans, meta


# ---------------------------
# (Stage 1-3) Prompt: fixed strategy (T/F per choice internally)
# ---------------------------
def _build_prompt(
    *,
    question: str,
    choices: str,
    context: str,
    forced_intent: str,
    cfg: InferConfig,
) -> list[ChatCompletionMessageParam]:
    if bool(cfg.enable_fixed_strategy_prompt):
        system = (
            "너는 한국 법/규정 기반 4지선다(객관식) 풀이기다.\n"
            "[FORCED_INTENT]를 반드시 따른다.\n"
            "- FORCED_INTENT=TRUE : '옳은 것(참/정답인 진술)'을 고른다.\n"
            "- FORCED_INTENT=FALSE : '옳지 않은 것(거짓/오답인 진술)'을 고른다.\n"
            "\n"
            "풀이 규칙(내부적으로만 수행, 출력에는 쓰지 말 것):\n"
            "1) A~D 각 보기를 [CONTEXT]와 비교해 '일치/모순/불명확'으로 판정한다.\n"
            "2) TRUE면: 가장 '일치'가 강한 보기를 고른다.\n"
            "   FALSE면: 가장 '모순'이 강한 보기를 고른다.\n"
            "3) 숫자/기간/금액/조문(조/항/호)처럼 룩업 성격이면, [CONTEXT]의 정확한 문구·수치 매칭을 최우선한다.\n"
            "4) [CONTEXT]에 직접 근거가 없거나 전부 불명확이면, 질문/보기의 의미를 가장 잘 만족하는 보기를 고른다.\n"
            "\n"
            "중요: 추론은 내부적으로만 하고, 출력은 반드시 한 줄만.\n"
            "출력 형식(추가 텍스트 금지):\n"
            "ANSWER: A|B|C|D\n"
        )
    else:
        # fallback (기존 톤 유지)
        system = (
            "너는 법/규정 기반 객관식(4지선다) 풀이기다.\n"
            "[FORCED_INTENT]를 반드시 따른다.\n"
            "- FORCED_INTENT=TRUE : '옳은 것(참/정답인 진술)'을 고른다.\n"
            "- FORCED_INTENT=FALSE : '옳지 않은 것(거짓/오답인 진술)'을 고른다.\n"
            "\n"
            "출력은 아래 1줄만(추가 텍스트 금지):\n"
            "ANSWER: A|B|C|D\n"
        )

    user = (
        f"[QUESTION]\n{question.strip()}\n\n"
        f"[FORCED_INTENT]\n{forced_intent}\n\n"
        f"[CHOICES]\n{choices.strip() if choices.strip() else '(choices not provided)'}\n\n"
        f"[CONTEXT]\n{context.strip() if context.strip() else '(no context)'}\n"
    )

    return [{"role": "system", "content": system}, {"role": "user", "content": user}]


# ---------------------------
# LLM concurrency + rate-limit helpers
# ---------------------------
_SEM_LOCK = threading.Lock()
_SEM_CACHE: dict[int, threading.BoundedSemaphore] = {}


def _get_llm_semaphore(max_conc: int) -> threading.BoundedSemaphore | None:
    if max_conc <= 0:
        return None
    with _SEM_LOCK:
        sem = _SEM_CACHE.get(max_conc)
        if sem is None:
            sem = threading.BoundedSemaphore(max_conc)
            _SEM_CACHE[max_conc] = sem
        return sem


_TRY_AGAIN_RE = re.compile(r"try again in\s+(\d+)\s*(ms|s)", re.IGNORECASE)
_RESET_RE = re.compile(r"^\s*(\d+(?:\.\d+)?)\s*(ms|s)?\s*$", re.IGNORECASE)


def _parse_seconds(v: str) -> float | None:
    m = _RESET_RE.match((v or "").strip())
    if not m:
        return None
    num = float(m.group(1))
    unit = (m.group(2) or "").lower()
    if unit == "ms":
        return num / 1000.0
    return num


def _retry_after_seconds(err: Exception) -> float | None:
    resp = getattr(err, "response", None)
    if resp is not None:
        try:
            headers = getattr(resp, "headers", None)
            if headers:
                ra = headers.get("retry-after")
                if ra:
                    sec = _parse_seconds(ra)
                    if sec is not None:
                        return sec
                for k in ("x-ratelimit-reset-tokens", "x-ratelimit-reset-requests", "x-ratelimit-reset"):
                    rv = headers.get(k)
                    if rv:
                        sec = _parse_seconds(rv)
                        if sec is not None:
                            return sec
        except Exception:
            pass

    msg = str(err)
    m = _TRY_AGAIN_RE.search(msg)
    if m:
        num = float(m.group(1))
        unit = m.group(2).lower()
        return num / 1000.0 if unit == "ms" else num

    return None


def _call_llm(client: OpenAI, *, messages: list[ChatCompletionMessageParam], cfg: InferConfig) -> str:
    sem = _get_llm_semaphore(int(cfg.llm_max_concurrency))
    last_err: Exception | None = None

    for attempt in range(1, int(cfg.llm_max_retries) + 1):
        try:
            if sem is None:
                res = client.chat.completions.create(
                    model=cfg.model,
                    messages=messages,
                    temperature=cfg.temperature,
                    max_tokens=cfg.max_tokens,
                )
            else:
                with sem:
                    res = client.chat.completions.create(
                        model=cfg.model,
                        messages=messages,
                        temperature=cfg.temperature,
                        max_tokens=cfg.max_tokens,
                    )
            return (res.choices[0].message.content or "").strip()

        except RateLimitError as e:
            last_err = e
            base = _retry_after_seconds(e)
            if base is None:
                base = min(8.0, 1.3 ** (attempt - 1))
            sleep_s = min(
                float(cfg.llm_max_sleep_s),
                float(base) + float(cfg.llm_retry_slack_s) + random.uniform(0.0, 0.35),
            )
            time.sleep(max(0.2, sleep_s))
            continue

        except Exception as e:
            last_err = e
            if attempt >= int(cfg.llm_max_retries):
                raise
            sleep_s = min(8.0, 1.5 ** (attempt - 1)) + random.uniform(0.0, 0.2)
            time.sleep(max(0.2, sleep_s))
            continue

    raise last_err if last_err else RuntimeError("LLM call failed")


def _repair_prompt(*, fixed_answer: Answer | None) -> str:
    """
    정책:
    - 오직 "정답(A/B/C/D) 자체를 못 뽑는 경우"에만 2차 호출(리페어) 1회.
    - ANSWER-only 포맷 강제.
    """
    if fixed_answer:
        return (
            "형식 검증 실패.\n"
            f"중요: ANSWER는 이미 {fixed_answer} 로 결정되었으니 절대 바꾸지 마라.\n"
            "아래 1줄만 다시 출력하라(추가 텍스트 금지):\n"
            f"ANSWER: {fixed_answer}\n"
        )

    return (
        "형식 검증 실패.\n"
        "- ANSWER는 반드시 'ANSWER: A'처럼 A/B/C/D 중 하나여야 함(템플릿 그대로 출력 금지)\n"
        "아래 1줄만 다시 출력하라(추가 텍스트 금지):\n"
        "ANSWER: A|B|C|D\n"
    )


def infer_core(
    *,
    query: str,
    retriever: HybridRetriever,
    llm_client: OpenAI,
    cfg: InferConfig,
) -> tuple[Answer, dict[str, Any]]:
    t0 = time.perf_counter()
    q_raw = (query or "").strip()
    if not q_raw:
        return "A", {"error": "empty_query"}

    question_text, choices_text = _split_question_choices(q_raw)

    forced_intent = _forced_intent(question_text)

    # Stage1: lookup/intent detection (for retrieval+boost+prompt)
    lookup = _looks_like_statute_lookup(q_raw)
    intent = _detect_domain_intent(f"{question_text}\n{choices_text}")

    # Stage1: lookup이면 packing budget/weights 조정
    cfg = _adjust_config_for_query(q_raw, cfg)

    # Stage1: fixed-strategy면 temperature=0 강제(혹시 외부에서 cfg를 바꿔 호출해도 안정)
    if (
        bool(cfg.enable_fixed_strategy_prompt)
        and bool(cfg.force_temperature_zero_when_fixed_strategy)
        and float(cfg.temperature) != 0.0
    ):
        cfg = dataclasses.replace(cfg, temperature=0.0)

    # Stage1: retrieval query (Question 중심 + (lookup) 숫자신호만 소량)
    retr_q = _build_retrieval_query(question_text, choices_text, cfg=cfg, lookup=lookup)

    # ---- retrieve
    t_retr0 = time.perf_counter()
    hits0 = retriever.search(retr_q, top_k=cfg.top_k, mode=cfg.retrieve_mode)
    t_retr1 = time.perf_counter()

    orig_rank_by_id: dict[str, int] = {}
    for idx, h in enumerate(hits0, start=1):
        if getattr(h, "doc_id", None):
            orig_rank_by_id[h.doc_id] = idx

    # Stage1-4: dynamic boost (rerank by adjusted score)
    hits1, dyn_boost_info = _apply_dynamic_boost(hits0, lookup=lookup, intent=intent, cfg=cfg)

    # expected_law: removed
    expected_law: str | None = None
    law_info: dict[str, Any] = {
        "enabled": False,
        "reason": "disabled (no expected_law guess / no law-consistency filter)",
    }

    # ---- (existing) law-anchor gate
    hits_law, law_anchor_info = _apply_law_anchor_gate(hits1, question_text=question_text, cfg=cfg)

    # ---- (existing) overlap policy
    hits_overlap, overlap_info, context_wiped = _apply_overlap_policy(
        hits_law, question_text=question_text, cfg=cfg
    )

    # ---- legacy relevance filter (still disabled)
    filt_hits, rel_info = _filter_hits_by_relevance(hits_overlap, retr_q=retr_q, cfg=cfg)

    # ---- context selection + packing (skip/empty if wiped)
    if context_wiped:
        selected_hits, mix_info = _select_hits_for_context([], cfg=cfg)
        packed_context, used_hits = "", []
    else:
        selected_hits, mix_info = _select_hits_for_context(filt_hits, cfg=cfg)
        packed_context, used_hits = _pack_context(selected_hits, cfg=cfg, orig_rank_by_id=orig_rank_by_id)

    messages = _build_prompt(
        question=question_text,
        choices=choices_text,
        context=packed_context,
        forced_intent=forced_intent,
        cfg=cfg,
    )

    # ---- llm
    t_llm0 = time.perf_counter()
    raw0 = _call_llm(llm_client, messages=messages, cfg=cfg)
    raw = _normalize_raw_to_answer_line(raw0)
    raw_normalized = (raw != (raw0 or "").strip())
    t_llm1 = time.perf_counter()

    ans, parse_meta = _parse_llm_output(raw, forced_intent=forced_intent)

    # ANSWER 자체를 못 뽑는 경우에만 1회 리페어
    repair_used = False
    fallback_ans: Answer = (ans or "A")

    if ans is None:
        repair_used = True
        repair_msg: ChatCompletionMessageParam = {
            "role": "user",
            "content": _repair_prompt(fixed_answer=None),
        }
        repair_messages = messages + [repair_msg]
        raw1 = _call_llm(llm_client, messages=repair_messages, cfg=cfg)
        raw2 = _normalize_raw_to_answer_line(raw1)
        raw2_normalized = (raw2 != (raw1 or "").strip())

        ans2, parse_meta2 = _parse_llm_output(raw2, forced_intent=forced_intent)

        if ans2 in {"A", "B", "C", "D"}:
            parse_meta_first = parse_meta
            parse_meta = {
                **parse_meta2,
                "repaired": True,
                "repair_strategy": "answer_missing_only",
                "raw_normalized": raw2_normalized,
                "first": parse_meta_first,
            }
            ans = ans2
            raw = raw2
            raw_normalized = raw2_normalized
        else:
            parse_meta_first = parse_meta
            parse_meta = {
                **parse_meta2,
                "repaired": True,
                "repair_strategy": "answer_missing_only_failed",
                "raw_normalized": raw2_normalized,
                "first": parse_meta_first,
            }
            ans = fallback_ans
            raw = (raw[:350] + " || repair=" + raw2[:350])

    t1 = time.perf_counter()
    parse_meta = {**parse_meta, "raw_normalized": bool(raw_normalized)}

    debug: dict[str, Any] = {
        "query": q_raw[:4000],
        "question": question_text[:3000],
        "choices": choices_text[:3000],
        "answer": ans,
        "stage1": {
            "lookup": bool(lookup),
            "intent": str(intent),
            "dynamic_boost": dyn_boost_info,
            "enable_query_cleaning": bool(cfg.enable_query_cleaning),
            "enable_fixed_strategy_prompt": bool(cfg.enable_fixed_strategy_prompt),
        },
        "retrieve": {
            "mode": cfg.retrieve_mode,
            "top_k": cfg.top_k,
            "n_hits": len(hits0),
            "n_hits_after_dynamic_boost": len(hits1),
            "n_hits_after_law_anchor": len(hits_law),
            "n_hits_after_overlap_policy": len(hits_overlap),
            "query": retr_q[:4000],
            "used": used_hits,
            "used_doc_ids": [h["doc_id"] for h in used_hits],
            "expected_law": expected_law,
            "law_filter": law_info,  # legacy placeholder
            "law_anchor_gate": law_anchor_info,
            "overlap_policy": overlap_info,
            "relevance_filter": rel_info,
            "pack_mix": mix_info,
            "context_wiped": bool(context_wiped),
            "pack_policy": "min_cap_then_tail_drop_then_weighted_expand",
            "max_context_chars": int(cfg.max_context_chars),
            "packed_context_chars": int(len(packed_context or "")),
            "max_rule_cards_ratio": float(cfg.max_rule_cards_ratio),
            "max_statutes_ratio": float(cfg.max_statutes_ratio),
        },
        "llm": {
            "model": cfg.model,
            "temperature": cfg.temperature,
            "max_tokens": cfg.max_tokens,
            "forced_intent": forced_intent,
            "repair_used": repair_used,
            "parse_meta": parse_meta,
            "raw_output": (raw or "")[:500],
        },
        "latency_ms": {
            "retrieve": int((t_retr1 - t_retr0) * 1000),
            "llm": int((t_llm1 - t_llm0) * 1000),
            "total": int((t1 - t0) * 1000),
        },
    }

    return (ans or "A"), debug