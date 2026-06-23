from __future__ import annotations

import argparse
import csv
import json
import re
from collections import Counter
from pathlib import Path
from typing import Any


# ---- helpers (summarize_eval와 호환) ----
def _normalize_id(x: Any) -> str | None:
    if x is None:
        return None
    s = str(x).strip()
    if not s:
        return None
    if re.fullmatch(r"\d+(\.0+)?", s):
        try:
            return str(int(float(s)))
        except Exception:
            return s
    return s


def _pick_first_key(row: dict[str, Any], keys: list[str]) -> str | None:
    for k in keys:
        v = row.get(k)
        if v not in (None, ""):
            return str(v)
    return None


def _norm_choice(x: Any) -> str | None:
    if x is None:
        return None
    s = str(x).strip().upper()
    if not s:
        return None
    if s in {"A", "B", "C", "D"}:
        return s
    digit_map = {"1": "A", "2": "B", "3": "C", "4": "D"}
    if s in digit_map:
        return digit_map[s]
    for ch in reversed(s):
        if ch in {"A", "B", "C", "D"}:
            return ch
        if ch in digit_map:
            return digit_map[ch]
    return None


# ---- text utils (Phase 3: retr_query policy) ----
_WS_RE = re.compile(r"\s+")


# Phase 3: retrieval query에서 제거하기로 한 지시문성(노이즈) 표현들
_NOISE_TERMS = (
    "설명",
    "옳지 않은",
    "옳지않은",
    "옳은",
    "아닌",
    "아닌 것",
    "아닌것",
    "틀린",
    "틀린 것",
    "틀린것",
    "다음",
    "것은",
    "보기",
)


def _noise_hits(text: str) -> list[str]:
    t = _WS_RE.sub(" ", (text or "").strip())
    hit: list[str] = []
    for w in _NOISE_TERMS:
        if w and w in t:
            hit.append(w)
    return hit


def _safe_int(x: Any) -> int | None:
    if x is None:
        return None
    try:
        return int(x)
    except Exception:
        try:
            s = str(x).strip()
            if not s:
                return None
            return int(float(s))
        except Exception:
            return None


def _boolish(x: Any) -> bool | None:
    if x is None:
        return None
    if isinstance(x, bool):
        return x
    s = str(x).strip().lower()
    if s in {"true", "1", "yes", "y"}:
        return True
    if s in {"false", "0", "no", "n"}:
        return False
    return None


def main() -> None:
    ap = argparse.ArgumentParser()
    ap.add_argument("--dev", default="data/dev.csv")
    ap.add_argument("--pred", default="artifacts/predictions.csv")
    ap.add_argument("--debug", default="artifacts/debug.ndjson")
    ap.add_argument("--docstore", default="artifacts/index/docstore.jsonl")
    ap.add_argument("--out", default="artifacts/triage.json")
    ap.add_argument("--n", type=int, default=20)
    args = ap.parse_args()

    with Path(args.dev).open("r", encoding="utf-8", newline="") as f:
        dev = list(csv.DictReader(f))

    with Path(args.pred).open("r", encoding="utf-8", newline="") as f:
        pred = list(csv.DictReader(f))

    dbg_by_id: dict[str, dict[str, Any]] = {}
    with Path(args.debug).open("r", encoding="utf-8") as f:
        for line in f:
            if not line.strip():
                continue
            o = json.loads(line)
            rid = _normalize_id(o.get("id"))
            if rid is not None:
                dbg_by_id[rid] = o

    dev_by_id: dict[str, dict[str, Any]] = {}
    for i, r in enumerate(dev):
        rid = _normalize_id(_pick_first_key(r, ["id", "qid", "question_id", "uid"])) or str(i)
        dev_by_id[rid] = r

    pred_by_id: dict[str, str] = {}
    for i, r in enumerate(pred):
        rid = _normalize_id(_pick_first_key(r, ["id", "qid", "question_id", "uid"])) or str(i)
        pred_by_id[rid] = _norm_choice(_pick_first_key(r, ["answer", "pred", "prediction", "y_pred"])) or ""

    # docstore map (optional)
    doc_text: dict[str, str] = {}
    if Path(args.docstore).exists():
        with Path(args.docstore).open("r", encoding="utf-8") as f:
            for line in f:
                if not line.strip():
                    continue
                o = json.loads(line)
                did = str(o.get("doc_id", ""))
                if did:
                    doc_text[did] = str(o.get("text") or "")

    wrong: list[dict[str, Any]] = []
    type_top1 = Counter()
    law_top1 = Counter()

    # Phase 3 diagnostics
    rel_filter_present = 0
    rel_filter_enabled = 0
    rel_filter_disabled = 0

    noise_q_present = 0
    noise_q_term_cnt = Counter()

    # Phase 4 diagnostics (capacity policy: full text then drop tail)
    pack_policy_present = 0
    pack_policy_cnt = Counter()
    max_ctx_seen = Counter()
    packed_len_seen = Counter()

    full_text_true = 0
    full_text_false = 0
    truncated_first_true = 0
    truncated_first_false = 0

    # tail-drop signal: used 개수가 top_k보다 적은 경우(대개 context budget 때문에 중단)
    tail_drop_cases_wrong = 0
    tail_drop_amount = Counter()

    # 포함 텍스트 길이 통계(used items)
    included_chars_total = 0
    included_items_total = 0

    for rid, drow in dev_by_id.items():
        gold = _norm_choice(_pick_first_key(drow, ["answer", "label", "gold", "y", "target"]))
        if gold is None:
            continue
        pr = pred_by_id.get(rid)
        if not pr:
            continue
        if pr == gold:
            continue

        dbg = dbg_by_id.get(rid, {})
        rnode = dbg.get("retrieve", {}) if isinstance(dbg.get("retrieve", {}), dict) else {}
        used = rnode.get("used", [])
        top1 = used[0] if isinstance(used, list) and used else {}
        type_top1[str(top1.get("type") or "None")] += 1
        law_top1[str(top1.get("law") or "None")] += 1

        q_full = str(dbg.get("query") or "")[:4000]
        retr_q = str(rnode.get("query") or "")

        # ---- Phase 3: relevance_filter(임계치) 제거 추적 ----
        rf = rnode.get("relevance_filter")
        if isinstance(rf, dict):
            rel_filter_present += 1
            if bool(rf.get("enabled", False)):
                rel_filter_enabled += 1
            else:
                rel_filter_disabled += 1

        # ---- Phase 3: retr_query 노이즈(설명/옳지 않은/다음...) 잔존 추적 ----
        hits_noise = _noise_hits(retr_q)
        if hits_noise:
            noise_q_present += 1
            for h in hits_noise:
                noise_q_term_cnt[h] += 1

        # ---- Phase 4: pack 정책(전문 + tail drop) 추적 ----
        pack_policy = rnode.get("pack_policy")
        if isinstance(pack_policy, str) and pack_policy.strip():
            pack_policy_present += 1
            pack_policy_cnt[pack_policy.strip()] += 1

        max_ctx = _safe_int(rnode.get("max_context_chars"))
        packed_len = _safe_int(rnode.get("packed_context_chars"))
        if max_ctx is not None:
            max_ctx_seen[str(max_ctx)] += 1
        if packed_len is not None:
            # 길이가 너무 다양하면 bucket으로
            bucket = f"{(packed_len // 500) * 500}~{((packed_len // 500) * 500) + 499}"
            packed_len_seen[bucket] += 1

        top_k = _safe_int(rnode.get("top_k"))
        if top_k is not None and isinstance(used, list):
            if len(used) < top_k:
                tail_drop_cases_wrong += 1
                tail_drop_amount[str(top_k - len(used))] += 1

        used_out = []
        for u in used[:6] if isinstance(used, list) else []:
            did = str(u.get("doc_id") or "")
            full = doc_text.get(did, "")
            excerpt = full[:2000] if full else ""

            full_included = _boolish(u.get("full_text_included"))
            trunc_first = _boolish(u.get("truncated_first_doc"))

            if full_included is True:
                full_text_true += 1
            elif full_included is False:
                full_text_false += 1

            if trunc_first is True:
                truncated_first_true += 1
            elif trunc_first is False:
                truncated_first_false += 1

            inc_len = _safe_int(u.get("included_text_len"))
            if inc_len is None:
                # 호환 fallback: char_budget를 "실제 포함된 본문 길이"로 사용(Phase 4 infer.py에서 그렇게 기록)
                inc_len = _safe_int(u.get("char_budget"))
            if inc_len is not None:
                included_chars_total += int(inc_len)
                included_items_total += 1

            used_out.append(
                {
                    "rank": u.get("rank"),
                    "orig_rank": u.get("orig_rank"),
                    "doc_id": did,
                    "type": u.get("type"),
                    "law": u.get("law"),
                    "article": u.get("article"),
                    "score": u.get("score"),
                    # Phase 3: relevance/임계치 수식 제거 → triage에서는 더 이상 재계산하지 않음
                    "relevance": None,
                    "text_head": u.get("text_head"),
                    "doc_len": len(full),
                    "doc_excerpt_2000": excerpt,
                    # Phase 4: pack 정책 관련 필드(있으면 그대로 노출)
                    "char_budget": u.get("char_budget"),
                    "full_text_included": u.get("full_text_included"),
                    "truncated_first_doc": u.get("truncated_first_doc"),
                    "orig_text_len": u.get("orig_text_len"),
                    "included_text_len": u.get("included_text_len"),
                }
            )

        wrong.append(
            {
                "id": rid,
                "gold": gold,
                "pred": pr,
                "query_full": q_full,
                "retr_query": retr_q,
                "retr_query_noise_hits": hits_noise,
                "used_top6": used_out,
                # Phase 4: case-level 요약
                "pack_policy": pack_policy,
                "max_context_chars": max_ctx,
                "packed_context_chars": packed_len,
                "top_k": top_k,
                "used_n": len(used) if isinstance(used, list) else None,
            }
        )

    wrong = wrong[: max(1, int(args.n))]

    out = {
        "wrong_sample": wrong,
        "wrong_top1_type_dist": dict(type_top1),
        "wrong_top1_law_dist": dict(law_top1),
        "phase3_diagnostics": {
            "relevance_filter_field_present": int(rel_filter_present),
            "relevance_filter_enabled": int(rel_filter_enabled),
            "relevance_filter_disabled": int(rel_filter_disabled),
            "retr_query_noise_present_in_wrong": int(noise_q_present),
            "retr_query_noise_term_counts_in_wrong": dict(noise_q_term_cnt),
            "noise_terms": list(_NOISE_TERMS),
        },
        "phase4_diagnostics": {
            "pack_policy_field_present_in_wrong": int(pack_policy_present),
            "pack_policy_counts_in_wrong": dict(pack_policy_cnt),
            "max_context_chars_seen_in_wrong": dict(max_ctx_seen),
            "packed_context_chars_bucketed_in_wrong": dict(packed_len_seen),
            "tail_drop_cases_in_wrong": int(tail_drop_cases_wrong),
            "tail_drop_amount_counts_in_wrong": dict(tail_drop_amount),
            "used_item_full_text_included_true": int(full_text_true),
            "used_item_full_text_included_false": int(full_text_false),
            "used_item_truncated_first_doc_true": int(truncated_first_true),
            "used_item_truncated_first_doc_false": int(truncated_first_false),
            "used_item_included_text_len_avg": (
                round(included_chars_total / included_items_total, 2) if included_items_total else None
            ),
        },
        "notes": {
            "phase3": [
                "infer.py에서 relevance/임계치 기반 필터(수식)를 제거했으므로 dump_triage에서는 relevance를 재계산하지 않고 None으로 둔다.",
                "infer.py에서 retr_query 노이즈 토큰(설명/옳지 않은/다음...) 제거 정책이 들어갔으므로, triage에 retr_query_noise_hits로 잔존 여부를 기록한다.",
            ],
            "phase4": [
                "infer.py의 pack 정책이 '전문 우선 + tail drop'으로 바뀌었으므로, triage에서 pack_policy/max_context_chars/packed_context_chars를 수집한다.",
                "used 항목에 full_text_included/truncated_first_doc/orig_text_len/included_text_len이 있으면 그대로 덤프하고, 없으면 char_budget를 included_text_len의 fallback으로 사용한다.",
                "tail drop 여부는 (len(used) < top_k)로 간접 추정하여 집계한다(정확한 드롭 수는 retriever 결과 전체를 함께 보지 않으면 한계가 있음).",
            ],
        },
    }

    Path(args.out).write_text(json.dumps(out, ensure_ascii=False, indent=2), encoding="utf-8")
    print(f"wrote: {args.out}")


if __name__ == "__main__":
    main()