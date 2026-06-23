# scripts/qa/summarize_eval.py
from __future__ import annotations

import argparse
import contextlib
import csv
import io
import json
import re
import statistics
import sys
from collections import Counter
from collections.abc import Iterable
from pathlib import Path
from typing import Any, cast


def _ensure_utf8_stdout() -> None:
    if hasattr(sys.stdout, "reconfigure"):
        with contextlib.suppress(Exception):
            cast(io.TextIOWrapper, sys.stdout).reconfigure(encoding="utf-8")


def _read_csv_rows(path: Path) -> list[dict[str, str]]:
    with path.open("r", encoding="utf-8", newline="") as f:
        return list(csv.DictReader(f))


def _read_ndjson(path: Path) -> list[dict[str, Any]]:
    rows: list[dict[str, Any]] = []
    with path.open("r", encoding="utf-8") as f:
        for line in f:
            s = line.strip()
            if s:
                rows.append(json.loads(s))
    return rows


def _pick_first_key(row: dict[str, Any], keys: Iterable[str]) -> str | None:
    for k in keys:
        v = row.get(k)
        if v not in (None, ""):
            return str(v)
    return None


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


def _normalize_choice(x: str | None) -> str | None:
    if x is None:
        return None
    s = str(x).strip().upper()
    if not s:
        return None

    digit_map = {"1": "A", "2": "B", "3": "C", "4": "D"}
    circled_map = {"①": "A", "②": "B", "③": "C", "④": "D"}

    if s in {"A", "B", "C", "D"}:
        return s
    if s in digit_map:
        return digit_map[s]
    if s in circled_map:
        return circled_map[s]

    for ch in reversed(s):
        if ch in {"A", "B", "C", "D"}:
            return ch
        if ch in digit_map:
            return digit_map[ch]
        if ch in circled_map:
            return circled_map[ch]
    return None


def _percentile(values: list[float], p: float) -> float | None:
    if not values:
        return None
    vs = sorted(values)
    idx = int(round((p / 100) * (len(vs) - 1)))
    idx = max(0, min(idx, len(vs) - 1))
    return float(vs[idx])


def _get_path(obj: Any, path: str) -> Any:
    cur: Any = obj
    for key in path.split("."):
        if not isinstance(cur, dict):
            return None
        cur = cur.get(key)
    return cur


def _norm_law(x: Any) -> str:
    s = str(x or "None").strip()
    if s in {"형소", "형사소", "형사소송"}:
        return "형사소송법"
    return s


def _norm_dtype(x: Any) -> str:
    s = str(x or "None").strip().lower()
    mapping = {
        "rule": "rule_card",
        "rulecard": "rule_card",
        "rule-card": "rule_card",
        "rule_card": "rule_card",
        "statute": "statute",
        "law": "statute",
        "article": "statute",
        "concept": "concept",
        "note": "concept",
        "concept_note": "concept",
    }
    return mapping.get(s, s)


def _iter_retrieved_docs(debug_row: dict[str, Any]) -> list[dict[str, Any]]:
    for p in ("retrieve.used", "retrieve.hits", "used"):
        v = _get_path(debug_row, p)
        if isinstance(v, list) and all(isinstance(x, dict) for x in v):
            return list(v)
    return []


def _extract_latency_total_ms(debug_row: dict[str, Any]) -> float | None:
    lat = debug_row.get("latency_ms")
    if isinstance(lat, dict):
        total = lat.get("total")
        if isinstance(total, (int, float)):
            return float(total)

    for key in ("latency_total_ms", "total_latency_ms", "latency"):
        v = debug_row.get(key)
        if isinstance(v, (int, float)):
            return float(v)
    return None


def _detect_repair(debug_row: dict[str, Any]) -> bool:
    for key in ("repaired", "repair", "did_repair"):
        v = debug_row.get(key)
        if isinstance(v, bool):
            return v

    v2 = _get_path(debug_row, "llm.repair_used")
    if isinstance(v2, bool):
        return v2

    v3 = _get_path(debug_row, "llm.parse_meta.repaired")
    if isinstance(v3, bool):
        return v3

    raw = _get_path(debug_row, "llm.raw_output")
    if isinstance(raw, str) and "repair" in raw.lower():
        return True
    raw2 = debug_row.get("raw_output")
    return isinstance(raw2, str) and "repair" in raw2.lower()


def _extract_question_text(dev_row: dict[str, str]) -> str:
    for k in ("question", "query", "q", "prompt"):
        v = dev_row.get(k)
        if v and v.strip():
            return v
    for v in dev_row.values():
        if len(v.strip()) >= 2:
            return v
    return ""


KEY_EVIDENCE_TYPES = {"rule_card", "statute"}


def _summarize_docs(docs: list[dict[str, Any]]) -> dict[str, Any]:
    laws = Counter()
    dtypes = Counter()

    top3_laws: list[str] = []
    top3_types: list[str] = []

    for i, d in enumerate(docs):
        law = _norm_law(d.get("law"))
        dtype = _norm_dtype(d.get("type"))
        laws[law] += 1
        dtypes[dtype] += 1
        if i < 3:
            top3_laws.append(law)
            top3_types.append(dtype)

    has_key_evidence = any(_norm_dtype(d.get("type")) in KEY_EVIDENCE_TYPES for d in docs)
    has_rule_card = any(_norm_dtype(d.get("type")) == "rule_card" for d in docs)
    has_statute = any(_norm_dtype(d.get("type")) == "statute" for d in docs)
    has_concept = any(_norm_dtype(d.get("type")) == "concept" for d in docs)

    return {
        "count": len(docs),
        "laws": dict(laws),
        "types": dict(dtypes),
        "top3_laws": top3_laws,
        "top3_types": top3_types,
        "has_key_evidence": has_key_evidence,
        "has_rule_card": has_rule_card,
        "has_statute": has_statute,
        "has_concept": has_concept,
    }


def _has_key_evidence(docs: list[dict[str, Any]], *, topn: int | None = None) -> bool:
    span = docs if topn is None else docs[:topn]
    for d in span:
        if _norm_dtype(d.get("type")) in KEY_EVIDENCE_TYPES:
            return True
    return False


def classify_wrong_case(*, debug_row: dict[str, Any] | None) -> str:
    if debug_row is None:
        return "unknown"

    docs = _iter_retrieved_docs(debug_row)
    if not docs:
        return "retrieval_empty"

    if not _has_key_evidence(docs, topn=None):
        return "retrieval_no_key_evidence"

    if not _has_key_evidence(docs, topn=3):
        return "distractor_overflow"

    return "reasoning_miss"


def main() -> None:
    _ensure_utf8_stdout()

    ap = argparse.ArgumentParser()
    ap.add_argument("--dev", type=Path, required=True, help="dev.csv path")
    ap.add_argument("--pred", type=Path, required=True, help="predictions.csv path")
    ap.add_argument("--debug", type=Path, required=True, help="debug.ndjson path")
    ap.add_argument("--json", type=Path, default=None, help="write summary json to path")
    ap.add_argument("--show-errors", type=int, default=0, help="print N wrong examples (0=off)")
    args = ap.parse_args()

    dev_rows = _read_csv_rows(args.dev)
    pred_rows = _read_csv_rows(args.pred)
    debug_rows = _read_ndjson(args.debug)

    dev_by_id: dict[str, dict[str, str]] = {}
    for idx, r in enumerate(dev_rows):
        rid = _normalize_id(_pick_first_key(r, ("id", "qid", "question_id", "uid")))
        if rid is None:
            rid = str(idx)
        dev_by_id[rid] = r

    def _gold_from_dev(r: dict[str, str]) -> str | None:
        return _normalize_choice(_pick_first_key(r, ("answer", "label", "gold", "y", "target")))

    gold_by_id: dict[str, str] = {}
    qtext_by_id: dict[str, str] = {}
    for rid, r in dev_by_id.items():
        g = _gold_from_dev(r)
        if g is not None:
            gold_by_id[rid] = g
        qtext_by_id[rid] = _extract_question_text(r)

    pred_by_id: dict[str, str] = {}
    for idx, r in enumerate(pred_rows):
        rid = _normalize_id(_pick_first_key(r, ("id", "qid", "question_id", "uid")))
        if rid is None:
            rid = str(idx)
        pred = _normalize_choice(_pick_first_key(r, ("answer", "pred", "prediction", "y_pred")))
        if pred is not None:
            pred_by_id[rid] = pred

    debug_by_id: dict[str, dict[str, Any]] = {}
    for idx, r in enumerate(debug_rows):
        rid = _normalize_id(_pick_first_key(r, ("id", "qid", "question_id", "uid")))
        if rid is None:
            rid = str(idx)
        debug_by_id[rid] = r

    ids = sorted(set(gold_by_id) & set(pred_by_id))
    total = len(ids)
    if total == 0:
        print("No overlapping ids between dev and predictions.")
        sys.exit(1)

    correct = 0
    repairs = 0
    latency_vals: list[float] = []

    wrong_reason = Counter()
    evidence_any = Counter()

    # answer-only friendly stats
    parse_mode = Counter()
    raw_normalized = Counter()

    wrong_examples: list[dict[str, Any]] = []

    for rid in ids:
        gold = gold_by_id.get(rid)
        pred = pred_by_id.get(rid)
        if gold is None or pred is None:
            continue

        qtext = qtext_by_id.get(rid, "")
        dbg = debug_by_id.get(rid)

        if dbg is not None:
            repairs += 1 if _detect_repair(dbg) else 0
            lat = _extract_latency_total_ms(dbg)
            if lat is not None:
                latency_vals.append(lat)

            pm = _get_path(dbg, "llm.parse_meta")
            if isinstance(pm, dict):
                parse_mode[str(pm.get("mode"))] += 1
                raw_normalized[str(pm.get("raw_normalized"))] += 1

            docs = _iter_retrieved_docs(dbg)
            s = _summarize_docs(docs)

            if s["has_rule_card"]:
                evidence_any["rule_card"] += 1
            if s["has_statute"]:
                evidence_any["statute"] += 1
            if s["has_concept"]:
                evidence_any["concept"] += 1
            if s["has_key_evidence"]:
                evidence_any["key_evidence_any"] += 1

        is_ok = pred == gold
        if is_ok:
            correct += 1
            continue

        reason = classify_wrong_case(debug_row=dbg)
        wrong_reason[reason] += 1

        if args.show_errors > 0 and len(wrong_examples) < args.show_errors:
            docs2 = _iter_retrieved_docs(dbg or {})
            s2 = _summarize_docs(docs2)
            wrong_examples.append(
                {
                    "id": rid,
                    "gold": gold,
                    "pred": pred,
                    "reason": reason,
                    "top3_law": s2["top3_laws"],
                    "top3_type": s2["top3_types"],
                    "has_rule_card": s2["has_rule_card"],
                    "has_statute": s2["has_statute"],
                    "q_head": (qtext[:80] + "…") if len(qtext) > 80 else qtext,
                }
            )

    acc = correct / total
    repair_rate = repairs / total

    lat_mean = statistics.mean(latency_vals) if latency_vals else None
    lat_p95 = _percentile(latency_vals, 95) if latency_vals else None
    lat_max = max(latency_vals) if latency_vals else None

    wrong_total = total - correct
    print("=" * 80)
    print("EVAL SUMMARY (answer-only output; no expected-law heuristic)")
    print(f"- total: {total}")
    print(f"- accuracy: {acc:.6f} ({correct}/{total})")
    print(f"- repair_rate: {repair_rate:.6f} ({repairs}/{total})")

    if lat_mean is not None:
        print(f"- latency_ms: mean={lat_mean:.2f}  p95={lat_p95:.2f}  max={lat_max:.2f}")
    else:
        print("- latency_ms: N/A (no latency info in debug)")

    if parse_mode:
        print(f"- llm_parse_mode_dist: {parse_mode}")
    if raw_normalized:
        print(f"- raw_normalized_dist: {raw_normalized}")

    print("- wrong_breakdown:")
    for k in (
        "retrieval_empty",
        "retrieval_no_key_evidence",
        "distractor_overflow",
        "reasoning_miss",
        "unknown",
    ):
        v = int(wrong_reason.get(k, 0))
        frac = (v / wrong_total) if wrong_total > 0 else 0.0
        print(f"  - {k}: {v} ({frac:.3f})")

    debug_n = len([1 for rid in ids if rid in debug_by_id])
    print("- evidence_coverage (on debug-present cases):")
    if debug_n == 0:
        print("  - N/A (no debug rows matched by id)")
    else:
        rc = evidence_any.get("rule_card", 0) / debug_n
        st = evidence_any.get("statute", 0) / debug_n
        cp = evidence_any.get("concept", 0) / debug_n
        ke = evidence_any.get("key_evidence_any", 0) / debug_n
        print(f"  - rule_card_any_rate: {rc:.3f}")
        print(f"  - statute_any_rate:    {st:.3f}")
        print(f"  - concept_any_rate:    {cp:.3f}")
        print(f"  - key_evidence_any_rate(rule_card|statute): {ke:.3f}")

    if wrong_examples:
        print("- wrong_examples:")
        for ex in wrong_examples:
            print(f"  - id={ex['id']} gold={ex['gold']} pred={ex['pred']} reason={ex['reason']}")
            print(f"    q: {ex['q_head']}")
            print(f"    top3_law={ex['top3_law']} | top3_type={ex['top3_type']}")
            print(f"    has_rule_card={ex['has_rule_card']} has_statute={ex['has_statute']}")

    out = {
        "total": total,
        "correct": correct,
        "accuracy": acc,
        "repair_count": repairs,
        "repair_rate": repair_rate,
        "latency_ms": {
            "count": len(latency_vals),
            "mean": lat_mean,
            "p95": lat_p95,
            "max": lat_max,
        },
        "llm_parse_meta": {
            "mode_dist": dict(parse_mode),
            "raw_normalized_dist": dict(raw_normalized),
        },
        "wrong_breakdown": dict(wrong_reason),
        "evidence_coverage": {
            "debug_n": debug_n,
            "rule_card_any": int(evidence_any.get("rule_card", 0)),
            "statute_any": int(evidence_any.get("statute", 0)),
            "concept_any": int(evidence_any.get("concept", 0)),
            "key_evidence_any": int(evidence_any.get("key_evidence_any", 0)),
        },
    }

    if args.json is not None:
        args.json.parent.mkdir(parents=True, exist_ok=True)
        args.json.write_text(json.dumps(out, ensure_ascii=False, indent=2), encoding="utf-8")
        print(f"- wrote_json: {args.json}")

    print("=" * 80)


if __name__ == "__main__":
    main()
