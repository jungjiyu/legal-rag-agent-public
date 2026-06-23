from __future__ import annotations

import argparse
import json
import re
from collections import Counter
from pathlib import Path
from typing import Any

LOOKUP_RE = re.compile(r"(요건|기준|사유|자본금|기간|허가|등록|취소|결격|영업정지)")


def _read_json(path: Path) -> dict[str, Any]:
    if not path.exists():
        raise FileNotFoundError(f"triage json not found: {path}")
    with path.open("r", encoding="utf-8") as f:
        obj = json.load(f)
    if not isinstance(obj, dict):
        raise ValueError("triage json must be a JSON object")
    return obj


def _as_list(x: Any) -> list[Any]:
    return x if isinstance(x, list) else []


def _as_dict(x: Any) -> dict[str, Any]:
    return x if isinstance(x, dict) else {}


def _safe_float(x: Any, default: float = 0.0) -> float:
    try:
        return float(x)
    except Exception:
        return default


def _ensure_dir(p: Path) -> None:
    p.mkdir(parents=True, exist_ok=True)


def _top1_doc_id_freq(wrong_sample: list[dict[str, Any]], n: int) -> list[dict[str, Any]]:
    c: Counter[str] = Counter()
    for ex in wrong_sample:
        used = _as_list(ex.get("used_top6"))
        if not used:
            continue
        top1 = _as_dict(used[0])
        did = str(top1.get("doc_id") or "").strip()
        if did:
            c[did] += 1

    out: list[dict[str, Any]] = []
    for doc_id, cnt in c.most_common(max(1, n)):
        out.append({"doc_id": doc_id, "count": int(cnt)})
    return out


def _high_relevance_wrong(
    wrong_sample: list[dict[str, Any]],
    n: int,
    *,
    min_rel: float,
) -> list[dict[str, Any]]:
    scored: list[tuple[float, dict[str, Any]]] = []
    for ex in wrong_sample:
        used = _as_list(ex.get("used_top6"))
        if not used:
            continue
        top1 = _as_dict(used[0])
        rel = _safe_float(top1.get("relevance"), default=-1.0)
        if rel < min_rel:
            continue
        scored.append((rel, ex))

    scored.sort(key=lambda x: x[0], reverse=True)
    picked = scored[: max(1, n)]

    out: list[dict[str, Any]] = []
    for rel, ex in picked:
        used = _as_list(ex.get("used_top6"))
        top1 = _as_dict(used[0]) if used else {}
        out.append(
            {
                "id": ex.get("id"),
                "gold": ex.get("gold"),
                "pred": ex.get("pred"),
                "top1": {
                    "doc_id": top1.get("doc_id"),
                    "type": top1.get("type"),
                    "law": top1.get("law"),
                    "article": top1.get("article"),
                    "relevance": rel,
                },
                "query_head": (str(ex.get("query_full") or "")[:140] + "…"),
            }
        )
    return out


def _lookup_statute_wrong(
    wrong_sample: list[dict[str, Any]],
    n: int,
) -> list[dict[str, Any]]:
    out: list[dict[str, Any]] = []
    for ex in wrong_sample:
        q = str(ex.get("query_full") or "")
        if not LOOKUP_RE.search(q):
            continue
        used = _as_list(ex.get("used_top6"))
        if not used:
            continue
        top1 = _as_dict(used[0])
        if str(top1.get("type") or "") != "statute":
            continue

        out.append(
            {
                "id": ex.get("id"),
                "gold": ex.get("gold"),
                "pred": ex.get("pred"),
                "top1": {
                    "doc_id": top1.get("doc_id"),
                    "type": top1.get("type"),
                    "law": top1.get("law"),
                    "article": top1.get("article"),
                    "relevance": _safe_float(top1.get("relevance"), default=0.0),
                },
                "query_head": (q[:140] + "…"),
            }
        )
        if len(out) >= max(1, n):
            break
    return out


def _collect_unique_doc_ids(payload: dict[str, Any]) -> list[str]:
    """
    payload에서 doc_id들을 모아서 중복 제거 후 반환.
    """
    seen: set[str] = set()
    ids: list[str] = []

    # top1_freq
    for r in _as_list(payload.get("top1_freq")):
        if not isinstance(r, dict):
            continue
        did = str(r.get("doc_id") or "").strip()
        if did and did not in seen:
            seen.add(did)
            ids.append(did)

    # high_rel
    for r in _as_list(payload.get("high_relevance_wrong")):
        if not isinstance(r, dict):
            continue
        top1 = _as_dict(r.get("top1"))
        did = str(top1.get("doc_id") or "").strip()
        if did and did not in seen:
            seen.add(did)
            ids.append(did)

    # lookup+statute
    for r in _as_list(payload.get("lookup_statute_wrong")):
        if not isinstance(r, dict):
            continue
        top1 = _as_dict(r.get("top1"))
        did = str(top1.get("doc_id") or "").strip()
        if did and did not in seen:
            seen.add(did)
            ids.append(did)

    return ids


def main() -> None:
    ap = argparse.ArgumentParser(
        description="Pick doc_id candidates from triage.json for deeper inspection",
    )
    ap.add_argument(
        "--triage",
        type=Path,
        default=Path("artifacts/triage.json"),
        help="Path to artifacts/triage.json",
    )
    ap.add_argument(
        "--out",
        type=Path,
        default=Path("artifacts/qa/doc_ids.json"),
        help="Output JSON path",
    )

    ap.add_argument("--top1_n", type=int, default=20, help="Top1 doc_id freq top-N")
    ap.add_argument("--highrel_n", type=int, default=10, help="High relevance wrong top-N")
    ap.add_argument("--lookup_n", type=int, default=10, help="Lookup+statute wrong top-N")
    ap.add_argument(
        "--min_rel",
        type=float,
        default=0.12,
        help="Minimum relevance threshold for high-relevance selection",
    )

    args = ap.parse_args()

    triage = _read_json(args.triage)
    wrong_sample_raw = triage.get("wrong_sample")
    if not isinstance(wrong_sample_raw, list):
        raise ValueError("triage.json must contain list field: wrong_sample")
    wrong_sample: list[dict[str, Any]] = [x for x in wrong_sample_raw if isinstance(x, dict)]

    payload: dict[str, Any] = {
        "meta": {
            "triage_path": str(args.triage),
            "wrong_sample_n": len(wrong_sample),
            "min_rel": float(args.min_rel),
        },
        "top1_freq": _top1_doc_id_freq(wrong_sample, int(args.top1_n)),
        "high_relevance_wrong": _high_relevance_wrong(
            wrong_sample, int(args.highrel_n), min_rel=float(args.min_rel)
        ),
        "lookup_statute_wrong": _lookup_statute_wrong(wrong_sample, int(args.lookup_n)),
    }
    payload["doc_ids"] = _collect_unique_doc_ids(payload)

    _ensure_dir(args.out.parent)
    args.out.write_text(json.dumps(payload, ensure_ascii=False, indent=2), encoding="utf-8")

    print(f"[OK] wrote: {args.out}")
    print(f"     doc_ids: {len(payload['doc_ids'])}")
    print("     next: uv run python -m scripts.qa.extract_docstore --ids", args.out)


if __name__ == "__main__":
    main()
