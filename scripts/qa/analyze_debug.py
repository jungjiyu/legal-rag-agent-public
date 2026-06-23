# scripts/qa/analyze_debug.py
# Usage:
#   uv run python scripts/qa/analyze_debug.py --debug artifacts/debug.ndjson --top 20 --samples 5
#   uv run python scripts/qa/analyze_debug.py --debug artifacts/debug.ndjson --dev data/dev.csv --pred artifacts/predictions.csv
#
# Notes:
# - dev.csv: id, question, answer(1~4), A,B,C,D,...
# - predictions.csv: id, answer(A~D)
# - debug.ndjson: infer_core debug with debug["id"], debug["retrieve"]["used"], ...
#
# Update (Overlap-based irrelevant retrieval diagnosis):
# - question vs retrieved-doc text overlap(토큰 기반) 계산
# - 오답 분류에 "retrieval_irrelevant" 버킷 추가:
#     * key evidence(rule_card/statute)가 top3에 존재하지만
#     * top1/top3 문서 텍스트가 질문 토큰과 거의 겹치지 않는(low-overlap) 경우
# - overlap 분포(전체/오답/버킷별) 출력 + 샘플 출력
#
# Existing changes:
# - expected_law(휴리스틱) 제거 유지
# - answer_only 런에서는 evidence/quote/citation 진단 스킵(조건부)

from __future__ import annotations

import argparse
import csv
import json
import re
from collections import Counter, defaultdict
from dataclasses import dataclass
from pathlib import Path
from typing import Any

# ----------------------------
# Pattern detectors (question-level)
# ----------------------------
NEG_PAT = (
    "옳지 않은",
    "옳지않은",
    "틀린",
    "틀린 것은",
    "틀린것",
    "아닌 것",
    "아닌것",
    "맞지 않은",
    "맞지않은",
    "적절하지 않은",
    "부적절한",
    "잘못된",
    "옳은 것은 아닌",
)

PAIR_PAT = (
    "옳게 짝지어진",
    "옳게짝지어진",
    "올바르게 짝지어진",
    "짝지어진",
    "바르게 짝지어진",
    "각각 옳게",
    "올바르게 연결",
    "알맞게 짝지은",
)

LOOKUP_KWS = (
    "법령상",
    "규정",
    "요건",
    "사유",
    "절차",
    "기간",
    "기한",
    "기준",
    "등록",
    "허가",
    "취소",
    "정지",
    "결격",
    "금액",
    "과태료",
    "벌금",
    "징역",
    "구류",
    "과료",
    "추징",
    "몰수",
    "열거",
    "각 호",
    "다음 각",
    "필요적",
    "임의적",
)

NUM_RE = re.compile(r"\d+\s*(년|월|일|시간|분|초|원|조|항|호|회|명|개|퍼센트|%)")
ENUM_RE = re.compile(r"(?:가|나|다|라|마)\s*[\)\.]|①|②|③|④|⑤|⑥|⑦|⑧|⑨|⑩")


def norm(s: str) -> str:
    return (s or "").strip()


def detect_patterns(question: str) -> list[str]:
    q = norm(question)
    out: list[str] = []
    if any(p in q for p in NEG_PAT):
        out.append("negative_q")
    if any(p in q for p in PAIR_PAT):
        out.append("pairing")
    if any(k in q for k in LOOKUP_KWS):
        out.append("lookup_kw")
    if NUM_RE.search(q):
        out.append("has_number_unit")
    if ENUM_RE.search(q):
        out.append("has_enumeration")
    if "해당하는" in q:
        out.append("has_해당하는")
    if "필요적" in q or "임의적" in q:
        out.append("necessary_vs_discretionary")
    return out or ["(none)"]


# ----------------------------
# Robust getters / normalization
# ----------------------------
def safe_get(d: Any, path: list[str], default: Any = None) -> Any:
    cur = d
    for k in path:
        if not isinstance(cur, dict) or k not in cur:
            return default
        cur = cur[k]
    return cur


_ABCD = {"A", "B", "C", "D"}
_NUM_TO_ABCD = {"1": "A", "2": "B", "3": "C", "4": "D", 1: "A", 2: "B", 3: "C", 4: "D"}


def normalize_id(v: Any) -> str:
    if v is None:
        return ""
    s = str(v).strip()
    if re.fullmatch(r"\d+\.0+", s):
        s = s.split(".", 1)[0]
    return s


def normalize_choice(v: Any) -> str | None:
    if v is None:
        return None
    s = str(v).strip()
    if not s:
        return None
    s_up = s.upper()
    if s_up in _ABCD:
        return s_up
    if s in _NUM_TO_ABCD:
        return _NUM_TO_ABCD[s]  # type: ignore[index]
    if re.fullmatch(r"[1-4]", s):
        return _NUM_TO_ABCD[s]  # type: ignore[index]
    if re.fullmatch(r"[0-3]", s):
        return {"0": "A", "1": "B", "2": "C", "3": "D"}[s]
    return None


def top3_law_type(d: dict[str, Any]) -> tuple[list[str], list[str]]:
    used = safe_get(d, ["retrieve", "used"], []) or []
    top3 = used[:3] if isinstance(used, list) else []
    laws: list[str] = []
    types: list[str] = []
    for u in top3:
        if isinstance(u, dict):
            laws.append(str(u.get("law") or ""))
            types.append(str(u.get("type") or ""))
    return laws, types


# ----------------------------
# CSV loaders
# ----------------------------
def read_csv_rows(path: Path) -> list[dict[str, str]]:
    rows: list[dict[str, str]] = []
    with path.open("r", encoding="utf-8", newline="") as f:
        reader = csv.DictReader(f)
        for r in reader:
            if r:
                rows.append({k: (v if v is not None else "") for k, v in r.items()})
    return rows


def pick_id_field(rows: list[dict[str, str]]) -> str:
    if not rows:
        return "id"
    keys = list(rows[0].keys())
    if "id" in keys:
        return "id"
    best = ("id", -1)
    for k in keys:
        vals = [normalize_id(r.get(k, "")) for r in rows]
        uniq = len(set(v for v in vals if v != ""))
        numish = sum(1 for v in vals if re.fullmatch(r"\d+", v))
        score = uniq + numish
        if score > best[1]:
            best = (k, score)
    return best[0]


def pick_gold_field(rows: list[dict[str, str]]) -> str:
    if not rows:
        return "answer"
    keys = list(rows[0].keys())
    if "answer" in keys:
        return "answer"
    best = ("answer", -1.0)
    for k in keys:
        vals = [normalize_choice(r.get(k, "")) for r in rows]
        ok = sum(1 for v in vals if v in _ABCD)
        ratio = ok / max(1, len(vals))
        if ratio > best[1]:
            best = (k, ratio)
    return best[0]


def load_dev_gold(
    dev_path: Path, *, id_field: str | None, gold_field: str | None
) -> tuple[dict[str, str], dict[str, str], list[str]]:
    rows = read_csv_rows(dev_path)
    if not rows:
        return {}, {}, []

    sel_id = id_field or pick_id_field(rows)
    sel_gold = gold_field or pick_gold_field(rows)

    gold_map: dict[str, str] = {}
    q_map: dict[str, str] = {}
    missing: list[str] = []

    for r in rows:
        rid = normalize_id(r.get(sel_id, ""))
        if not rid:
            continue
        g = normalize_choice(r.get(sel_gold, ""))
        if g is None:
            missing.append(rid)
            continue
        gold_map[rid] = g
        q_map[rid] = norm(r.get("question", "") or r.get("Question", "") or "")

    return gold_map, q_map, missing


def load_predictions(pred_path: Path, *, id_field: str = "id", pred_field: str = "answer") -> dict[str, str]:
    rows = read_csv_rows(pred_path)
    pred_map: dict[str, str] = {}
    for r in rows:
        rid = normalize_id(r.get(id_field, ""))
        if not rid:
            continue
        p = normalize_choice(r.get(pred_field, ""))
        if p is None:
            continue
        pred_map[rid] = p
    return pred_map


# ----------------------------
# Overlap (token-based relevance) utilities
# ----------------------------
_WS = re.compile(r"\s+")
# 토큰: (1) '제12조' 같은 조문 패턴 (2) 연속 한글 (3) 영문 (4) 숫자
_TOKEN_RE = re.compile(r"제\d+조|[가-힣]{2,}|[A-Za-z]{2,}|\d+")
# 너무 흔해서 relevance 측정에 방해되는 단어(최소)
_STOPWORDS = {
    "다음",
    "보기",
    "설명",
    "것은",
    "것",
    "중",
    "대한",
    "관한",
    "관련",
    "아닌",
    "옳은",
    "옳지",
    "틀린",
    "맞는",
    "맞지",
    "경우",
    "다음의",
    "하여",
    "한다",
    "있다",
    "없다",
    "및",
    "또는",
    "등",
    "의",
}


def compact(s: str) -> str:
    return _WS.sub(" ", (s or "").strip())


def tokenize_ko_en(text: str) -> set[str]:
    t = compact(text).lower()
    toks = _TOKEN_RE.findall(t)
    out: set[str] = set()
    for x in toks:
        x = x.strip()
        if not x:
            continue
        if x in {"a", "b", "c", "d"}:
            continue
        if x in _STOPWORDS:
            continue
        out.add(x)
    return out


def overlap_scores(question: str, doc_text: str) -> tuple[float, float, int, int]:
    """
    Returns: (recall_q, jaccard, |Q|, |D|)
      - recall_q = |Q ∩ D| / |Q|
      - jaccard  = |Q ∩ D| / |Q ∪ D|
    """
    qt = tokenize_ko_en(question)
    dt = tokenize_ko_en(doc_text)
    if not qt or not dt:
        return 0.0, 0.0, len(qt), len(dt)
    inter = len(qt & dt)
    union = len(qt | dt)
    recall_q = inter / max(1, len(qt))
    jacc = inter / max(1, union)
    return float(recall_q), float(jacc), len(qt), len(dt)


def percentile(values: list[float], p: float) -> float | None:
    if not values:
        return None
    vs = sorted(values)
    idx = int(round((p / 100.0) * (len(vs) - 1)))
    idx = max(0, min(idx, len(vs) - 1))
    return float(vs[idx])


def doc_text_from_used(u: dict[str, Any]) -> str:
    """
    다양한 스키마 대응:
      - text, content, chunk, body, passage, snippet, text_head 등
      - 없으면 title/name까지 fallback
    """
    for k in (
        "text",
        "content",
        "chunk",
        "body",
        "passage",
        "snippet",
        "text_head",
        "head",
        "summary",
    ):
        v = u.get(k)
        if isinstance(v, str) and v.strip():
            return v
    for k in ("title", "name", "law", "article", "id"):
        v = u.get(k)
        if isinstance(v, str) and v.strip():
            return v
    return ""


# ----------------------------
# Wrong-reason reconstruction (NO expected-law heuristic)
# ----------------------------
_KEY_TYPES = {"rule_card", "statute"}


def _has_key_evidence(used: list[dict[str, Any]], *, topn: int | None = None) -> bool:
    span = used if topn is None else used[:topn]
    for u in span:
        t = str(u.get("type") or "").strip()
        if t in _KEY_TYPES:
            return True
    return False


def _max_overlap_in_topn(
    used: list[dict[str, Any]],
    question: str,
    *,
    topn: int,
    metric: str,
) -> tuple[float, float, float, str]:
    """
    Return:
      - max_score (metric)
      - top1_score (metric on used[0])
      - top1_recall (for display)
      - top1_text (head)
    """
    if not used:
        return 0.0, 0.0, 0.0, ""

    t1 = doc_text_from_used(used[0])
    r1, j1, _qsz, _dsz = overlap_scores(question, t1)
    top1_metric = r1 if metric == "recall" else j1

    mx = 0.0
    for u in used[:topn]:
        txt = doc_text_from_used(u)
        r, j, _a, _b = overlap_scores(question, txt)
        sc = r if metric == "recall" else j
        if sc > mx:
            mx = sc

    return float(mx), float(top1_metric), float(r1), t1


def classify_wrong_reason(
    debug_obj: dict[str, Any],
    gold: str,
    pred: str,
    question: str,
    *,
    overlap_metric: str,
    overlap_min: float,
    overlap_min_q_tokens: int,
) -> str | None:
    """
    Return:
      - None if correct
      - categories otherwise

    Priority:
      1) context_wiped
      2) retrieval_empty
      3) retrieval_no_key_evidence
      4) distractor_overflow
      5) retrieval_irrelevant
      6) reasoning_miss
      7) unknown
    """
    if not gold or not pred:
        return "unknown"
    if gold == pred:
        return None

    if bool(safe_get(debug_obj, ["retrieve", "context_wiped"], False)):
        return "context_wiped"

    used_raw = safe_get(debug_obj, ["retrieve", "used"], []) or []
    used: list[dict[str, Any]] = [u for u in used_raw if isinstance(u, dict)]

    if not used:
        return "retrieval_empty"

    if not _has_key_evidence(used, topn=None):
        return "retrieval_no_key_evidence"

    if not _has_key_evidence(used, topn=3):
        return "distractor_overflow"

    q_toks = tokenize_ko_en(question)
    if len(q_toks) >= overlap_min_q_tokens:
        max3, top1_sc, _top1_recall, _t1 = _max_overlap_in_topn(
            used, question, topn=3, metric=overlap_metric
        )
        if max3 < overlap_min and top1_sc < overlap_min:
            return "retrieval_irrelevant"

    return "reasoning_miss"


# ----------------------------
# Retrieval-query diagnostics (Phase 3)
# ----------------------------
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


def get_retr_query(d: dict[str, Any]) -> str:
    return str(safe_get(d, ["retrieve", "query"], "") or "")


def get_question_text(d: dict[str, Any]) -> str:
    q = d.get("question") or d.get("query") or ""
    return str(q)


def contains_noise_terms(text: str) -> list[str]:
    t = compact(text)
    hit: list[str] = []
    for w in _NOISE_TERMS:
        if w and w in t:
            hit.append(w)
    return hit


def retr_query_differs_from_question(question: str, retr_q: str) -> bool:
    return compact(question) != compact(retr_q)


# ----------------------------
# Main
# ----------------------------
@dataclass
class JoinedRow:
    rid: str
    gold: str
    pred: str
    wrong_reason: str | None
    question: str
    debug: dict[str, Any]
    ov_top1: float = 0.0
    ov_max3: float = 0.0
    ov_top1_recall: float = 0.0
    ov_q_tokens: int = 0
    ov_doc_tokens_top1: int = 0
    ov_top1_head: str = ""


def main() -> None:
    ap = argparse.ArgumentParser()
    ap.add_argument("--debug", default="artifacts/debug.ndjson")
    ap.add_argument("--dev", default="data/dev.csv")
    ap.add_argument("--pred", default="artifacts/predictions.csv")
    ap.add_argument("--top", type=int, default=20, help="top-N for distributions")
    ap.add_argument("--samples", type=int, default=5, help="samples per bucket")
    ap.add_argument("--id_field", default=None, help="override dev id field")
    ap.add_argument("--gold_field", default=None, help="override dev gold field")
    ap.add_argument(
        "--overlap_metric",
        choices=["recall", "jaccard"],
        default="recall",
        help="overlap score metric (default=recall w.r.t question tokens)",
    )
    ap.add_argument(
        "--overlap_min",
        type=float,
        default=0.08,
        help="threshold below which we call retrieval_irrelevant (default=0.08)",
    )
    ap.add_argument(
        "--overlap_min_q_tokens",
        type=int,
        default=6,
        help="minimum #question tokens to apply overlap classification (default=6)",
    )
    args = ap.parse_args()

    debug_path = Path(args.debug)
    dev_path = Path(args.dev)
    pred_path = Path(args.pred)

    if not debug_path.exists():
        raise SystemExit(f"debug file not found: {debug_path}")
    if not dev_path.exists():
        raise SystemExit(f"dev csv not found: {dev_path}")
    if not pred_path.exists():
        raise SystemExit(f"pred csv not found: {pred_path}")

    gold_map, q_map, gold_missing_ids = load_dev_gold(dev_path, id_field=args.id_field, gold_field=args.gold_field)
    pred_map = load_predictions(pred_path, id_field="id", pred_field="answer")

    debug_map: dict[str, dict[str, Any]] = {}
    for line in debug_path.open("r", encoding="utf-8"):
        line = line.strip()
        if not line:
            continue
        try:
            o = json.loads(line)
        except json.JSONDecodeError:
            continue
        rid = normalize_id(o.get("id"))
        if not rid:
            continue
        debug_map[rid] = o

    debug_ids = sorted(debug_map.keys())
    print("=" * 80)
    print("DEV LOAD DIAGNOSTICS")
    print(f"- dev_path: {dev_path} (exists=True)")
    print(f"- debug_ids: {len(debug_ids)} (sample={debug_ids[:8]})")
    if gold_missing_ids:
        print(f"- gold_missing_in_dev: {len(gold_missing_ids)} (sample={gold_missing_ids[:8]})")
    print(f"- gold_loaded: {len(gold_map)}")
    print(f"- pred_loaded: {len(pred_map)}")
    print("=" * 80)
    print()

    joined: list[JoinedRow] = []
    missing_gold: list[str] = []
    missing_pred: list[str] = []

    for rid, dbg in debug_map.items():
        gold = gold_map.get(rid)
        pred = pred_map.get(rid)

        if pred is None:
            pred = normalize_choice(dbg.get("answer")) or normalize_choice(safe_get(dbg, ["llm", "parse_meta", "answer"]))

        if gold is None:
            missing_gold.append(rid)
            continue
        if pred is None:
            missing_pred.append(rid)
            continue

        q = q_map.get(rid) or norm(dbg.get("question") or dbg.get("query") or "")

        used_raw = safe_get(dbg, ["retrieve", "used"], []) or []
        used: list[dict[str, Any]] = [u for u in used_raw if isinstance(u, dict)]
        ov_max3, ov_top1_metric, ov_top1_recall, t1 = _max_overlap_in_topn(
            used, q, topn=3, metric=args.overlap_metric
        )
        qtoks = tokenize_ko_en(q)
        dtoks = tokenize_ko_en(t1) if t1 else set()

        wr = classify_wrong_reason(
            dbg,
            gold,
            pred,
            q,
            overlap_metric=args.overlap_metric,
            overlap_min=float(args.overlap_min),
            overlap_min_q_tokens=int(args.overlap_min_q_tokens),
        )

        joined.append(
            JoinedRow(
                rid=rid,
                gold=gold,
                pred=pred,
                wrong_reason=wr,
                question=q,
                debug=dbg,
                ov_top1=float(ov_top1_metric),
                ov_max3=float(ov_max3),
                ov_top1_recall=float(ov_top1_recall),
                ov_q_tokens=len(qtoks),
                ov_doc_tokens_top1=len(dtoks),
                ov_top1_head=compact(t1)[:240],
            )
        )

    total = len(debug_map)
    joined_n = len(joined)
    correct = sum(1 for r in joined if r.wrong_reason is None)
    wrong = joined_n - correct
    acc = correct / max(1, joined_n)

    context_wiped_cnt = sum(1 for r in joined if bool(safe_get(r.debug, ["retrieve", "context_wiped"], False)))
    repair_used_cnt = sum(1 for r in joined if bool(safe_get(r.debug, ["llm", "repair_used"], False)))

    print("=" * 80)
    print(f"DEBUG ANALYSIS: {debug_path}")
    print(f"- total debug lines: {total}")
    print(f"- joined(gold+pred): {joined_n}")
    print(
        f"- missing_gold(debug-level): {len(missing_gold)} ({len(missing_gold) / max(1, total):.3f}) "
        f"sample={missing_gold[:8]}"
    )
    print(
        f"- missing_pred(debug-level): {len(missing_pred)} ({len(missing_pred) / max(1, total):.3f}) "
        f"sample={missing_pred[:8]}"
    )
    print(f"- accuracy: {acc:.6f} ({correct}/{joined_n})")
    print(f"- wrong_total: {wrong} ({wrong / max(1, joined_n):.3f})")
    print(f"- repair_used(debug field): {repair_used_cnt} ({repair_used_cnt / max(1, joined_n):.3f})")
    print(f"- context_wiped(debug field): {context_wiped_cnt} ({context_wiped_cnt / max(1, joined_n):.3f})")
    if context_wiped_cnt > 0:
        wiped_ids = [r.rid for r in joined if bool(safe_get(r.debug, ["retrieve", "context_wiped"], False))]
        print(f"  ! context_wiped sample ids: {wiped_ids[:10]}")
    print("=" * 80)

    if joined_n == 0:
        print("\n[!] joined=0 이라서 오답/정확도 분석이 불가능합니다.")
        return

    reason_cnt: Counter[str] = Counter()
    reason_examples = defaultdict(list)
    for r in joined:
        if r.wrong_reason is None:
            continue
        reason = r.wrong_reason
        reason_cnt[reason] += 1
        if len(reason_examples[reason]) < args.samples:
            reason_examples[reason].append(r)

    print("\n[0] Wrong reason distribution (no expected-law heuristic + overlap bucket)")
    for reason, c in reason_cnt.most_common(args.top):
        print(f"- {reason:24s} : {c:4d} ({c / max(1, wrong):.3f})")

    print("\n[0b] Wrong reason examples (samples)")
    for reason, _c in reason_cnt.most_common(min(args.top, 10)):
        exs = reason_examples.get(reason, [])
        if not exs:
            continue
        print(f"\n  - reason: {reason} (showing {len(exs)})")
        for rr in exs:
            laws, types = top3_law_type(rr.debug)
            print(
                f"    id={rr.rid} gold={rr.gold} pred={rr.pred} "
                f"| ov_top1={rr.ov_top1:.3f} ov_max3={rr.ov_max3:.3f} qtok={rr.ov_q_tokens} "
                f"| q={rr.question[:120]}"
            )
            if laws or types:
                print(f"      top3_law={laws} top3_type={types}")
            if rr.ov_top1_head:
                print(f"      top1_head={rr.ov_top1_head}")

    print("\n[OV] Overlap diagnostics (token-based)")
    print(
        f"- metric={args.overlap_metric}  overlap_min={args.overlap_min:.3f}  "
        f"min_q_tokens={args.overlap_min_q_tokens}"
    )

    ov_all = [r.ov_top1 for r in joined]
    ov_wrong = [r.ov_top1 for r in joined if r.wrong_reason is not None]
    ov_irrel = [r.ov_top1 for r in joined if r.wrong_reason == "retrieval_irrelevant"]

    def _summ(name: str, xs: list[float]) -> None:
        if not xs:
            print(f"- {name}: (empty)")
            return
        p50 = percentile(xs, 50)
        p90 = percentile(xs, 90)
        p95 = percentile(xs, 95)
        mean = sum(xs) / max(1, len(xs))
        print(
            f"- {name}: n={len(xs)} mean={mean:.3f} p50={p50:.3f} "
            f"p90={p90:.3f} p95={p95:.3f} min={min(xs):.3f} max={max(xs):.3f}"
        )

    _summ("top1_overlap_all", ov_all)
    _summ("top1_overlap_wrong", ov_wrong)
    _summ("top1_overlap_retrieval_irrelevant", ov_irrel)

    low_overlap_cnt = sum(
        1
        for r in joined
        if (r.ov_q_tokens >= args.overlap_min_q_tokens)
        and (r.ov_top1 < args.overlap_min)
        and (r.ov_max3 < args.overlap_min)
    )
    print(
        f"- low_overlap_cases(qtok>=min & top1<min & max3<min): "
        f"{low_overlap_cnt}/{joined_n} ({low_overlap_cnt / max(1, joined_n):.3f})"
    )

    mode_cnt = Counter()
    raw_norm_cnt = Counter()
    pm_present = 0
    for r in joined:
        pm = safe_get(r.debug, ["llm", "parse_meta"], None)
        if isinstance(pm, dict):
            pm_present += 1
            mode_cnt[str(pm.get("mode"))] += 1
            raw_norm_cnt[str(pm.get("raw_normalized"))] += 1
        else:
            mode_cnt["(no_parse_meta)"] += 1

    print("\n[LLM] parse_meta diagnostics")
    print(f"- parse_meta_present: {pm_present}/{joined_n}")
    print(f"- mode_dist: {mode_cnt}")
    print(f"- raw_normalized_dist: {raw_norm_cnt}")

    ev_like_present = False
    for r in joined:
        pm = safe_get(r.debug, ["llm", "parse_meta"], None)
        if isinstance(pm, dict):
            if pm.get("evidence", None) is not None or pm.get("citation_valid", None) is not None:
                ev_like_present = True
                break

    if ev_like_present:
        ev_cnt = Counter()
        cit_ok = Counter()
        cit_reason = Counter()
        ev_oob = 0
        ev_present = 0
        cit_present = 0

        for r in joined:
            pm = safe_get(r.debug, ["llm", "parse_meta"], {}) or {}
            if isinstance(pm, dict):
                ev = pm.get("evidence", None)
                ev_cnt[str(ev)] += 1
                if ev is not None:
                    ev_present += 1

                ok = pm.get("citation_valid", None)
                cit_ok[str(ok)] += 1
                if ok is not None:
                    cit_present += 1

                rsn = pm.get("citation_reason", None)
                cit_reason[str(rsn)] += 1

                used = safe_get(r.debug, ["retrieve", "used"], []) or []
                used_n = len(used)
                if isinstance(ev, int) and ev > 0 and used_n > 0 and ev > used_n:
                    ev_oob += 1
            else:
                ev_cnt["None"] += 1
                cit_ok["None"] += 1
                cit_reason["None"] += 1

        print("\n[EV] Evidence/Citation diagnostics (legacy runs)")
        print(f"- evidence_present: {ev_present}/{joined_n}")
        print(f"- citation_valid_present: {cit_present}/{joined_n}")
        print(f"- evidence_dist: {ev_cnt}")
        print(f"- citation_valid_dist: {cit_ok}")
        print("- citation_reason_top:")
        for k, c in cit_reason.most_common(10):
            print(f"  - {k}: {c}")
        print(f"- ev_out_of_bounds(vs used_n): {ev_oob}")
    else:
        print("\n[EV] Evidence/Citation diagnostics: skipped (answer-only run or no evidence fields)")

    pat_total: Counter[str] = Counter()
    pat_wrong: Counter[str] = Counter()
    pat_reason_cnt: Counter[tuple[str, str]] = Counter()
    pat_reason_examples = defaultdict(list)

    for r in joined:
        pats = detect_patterns(r.question)
        for p in pats:
            pat_total[p] += 1
            if r.wrong_reason is not None:
                pat_wrong[p] += 1
                pat_reason_cnt[(p, r.wrong_reason)] += 1
                key = (p, r.wrong_reason)
                if len(pat_reason_examples[key]) < args.samples:
                    pat_reason_examples[key].append(r)

    print("\n[1] Pattern-level accuracy")
    rows: list[tuple[str, int, int, float]] = []
    for pat, tot in pat_total.items():
        w = pat_wrong.get(pat, 0)
        rows.append((pat, tot, w, (tot - w) / max(1, tot)))

    rows.sort(key=lambda x: (-x[1], x[0]))
    for pat, tot, w, a in rows[: args.top]:
        print(f"- {pat:24s} : total={tot:4d} wrong={w:4d} acc={a:.3f}")

    print("\n[2] Top pattern x reason combos")
    for (pat, reason), c in pat_reason_cnt.most_common(args.top):
        print(f"- {pat:24s} x {reason:20s} : {c:4d}")

    print("\n[2b] Pattern x reason examples (samples)")
    for (pat, reason), _c in pat_reason_cnt.most_common(min(args.top, 12)):
        exs = pat_reason_examples.get((pat, reason), [])
        if not exs:
            continue
        print(f"\n  - {pat} x {reason} (showing {len(exs)})")
        for rr in exs:
            laws, types = top3_law_type(rr.debug)
            print(
                f"    id={rr.rid} gold={rr.gold} pred={rr.pred} "
                f"| ov_top1={rr.ov_top1:.3f} ov_max3={rr.ov_max3:.3f} qtok={rr.ov_q_tokens} "
                f"| q={rr.question[:140]}"
            )
            print(f"      top3_law={laws} top3_type={types}")
            if rr.ov_top1_head:
                print(f"      top1_head={rr.ov_top1_head}")

    print("\n[3] Retrieval query diagnostics (Phase 3)")
    diff_cnt = 0
    noise_cnt = 0
    noise_term_cnt: Counter[str] = Counter()
    noise_examples: list[tuple[str, str, str]] = []

    rel_enabled_cnt = 0
    rel_disabled_cnt = 0

    for r in joined:
        dq = get_retr_query(r.debug)
        qq = get_question_text(r.debug)

        if retr_query_differs_from_question(qq, dq):
            diff_cnt += 1

        rf = safe_get(r.debug, ["retrieve", "relevance_filter"], None)
        if isinstance(rf, dict):
            if bool(rf.get("enabled", False)):
                rel_enabled_cnt += 1
            else:
                rel_disabled_cnt += 1

        hits = contains_noise_terms(dq)
        if hits:
            noise_cnt += 1
            for h in hits:
                noise_term_cnt[h] += 1
            if len(noise_examples) < args.samples:
                noise_examples.append((r.rid, dq[:220], ", ".join(hits)))

    print(f"- joined_n: {joined_n}")
    print(f"- retr_query_diff_rate(vs question_text): {diff_cnt}/{joined_n} ({diff_cnt / max(1, joined_n):.3f})")
    print(f"- retr_query_contains_noise_terms: {noise_cnt}/{joined_n} ({noise_cnt / max(1, joined_n):.3f})")
    if rel_enabled_cnt + rel_disabled_cnt > 0:
        print(f"- relevance_filter_enabled(debug): {rel_enabled_cnt} | disabled: {rel_disabled_cnt}")

    if noise_term_cnt:
        print("  top noise terms in retr_query:")
        for term, c in noise_term_cnt.most_common(min(args.top, 10)):
            print(f"  - {term:14s} : {c}")

    if noise_examples:
        print("\n  noise examples (retr_query still contains instruction-like terms):")
        for rid, rq, hits in noise_examples:
            print(f"  - id={rid} hits=[{hits}] retr_query={rq}")

    print("\nDone.")


if __name__ == "__main__":
    main()