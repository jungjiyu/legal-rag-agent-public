# scripts/qa/dump_doc_dumps_all.py
from __future__ import annotations

import argparse
import json
from collections import Counter
from pathlib import Path
from typing import Any


def _ensure_dir(p: Path) -> None:
    p.mkdir(parents=True, exist_ok=True)


def _read_lines(path: Path) -> list[str]:
    out: list[str] = []
    for line in path.read_text(encoding="utf-8").splitlines():
        s = line.strip()
        if s and not s.startswith("#"):
            out.append(s)
    return out


def _safe_str(x: Any) -> str:
    if x is None:
        return ""
    if isinstance(x, (str, int, float, bool)):
        return str(x)
    return json.dumps(x, ensure_ascii=False)


def _pick_doc_id(o: dict[str, Any]) -> str | None:
    did = o.get("doc_id")
    if isinstance(did, str) and did.strip():
        return did.strip()
    return None


def _format_doc_block(o: dict[str, Any], *, max_chars: int | None) -> str:
    doc_id = _safe_str(o.get("doc_id"))
    doc_type = _safe_str(o.get("type"))
    law = _safe_str(o.get("law"))
    article = _safe_str(o.get("article"))
    source = _safe_str(o.get("source"))
    tags = o.get("tags")
    if not isinstance(tags, list):
        tags = []
    tags_s = ", ".join(_safe_str(t) for t in tags if _safe_str(t))

    text = _safe_str(o.get("text") or "")
    if max_chars is not None and max_chars > 0 and len(text) > max_chars:
        text = text[:max_chars].rstrip() + "\n... [TRUNCATED]\n"

    lines: list[str] = []
    lines.append("=" * 100)
    lines.append(f"doc_id: {doc_id}")
    lines.append(f"type:   {doc_type}")
    if law:
        lines.append(f"law:    {law}")
    if article:
        lines.append(f"article:{article}")
    if source:
        lines.append(f"source: {source}")
    if tags_s:
        lines.append(f"tags:   {tags_s}")
    lines.append("-" * 100)
    lines.append(text)
    lines.append("")  # trailing newline
    return "\n".join(lines)


def _top_doc_ids_from_triage(triage: dict[str, Any], *, top: int) -> list[str]:
    """
    triage.json 구조(네 dump_triage.py 기준):
      triage["wrong_sample"][i]["used_top6"][j]["doc_id"]
    """
    counter: Counter[str] = Counter()
    wrong_sample = triage.get("wrong_sample")
    if not isinstance(wrong_sample, list):
        return []

    for ex in wrong_sample:
        if not isinstance(ex, dict):
            continue
        used_top6 = ex.get("used_top6")
        if not isinstance(used_top6, list) or not used_top6:
            continue
        # top1만 카운트 (원하면 전체 used_top6로 바꿔도 됨)
        top1 = used_top6[0]
        if not isinstance(top1, dict):
            continue
        did = top1.get("doc_id")
        if isinstance(did, str) and did.strip():
            counter[did.strip()] += 1

    return [doc_id for (doc_id, _) in counter.most_common(max(1, top))]


def main() -> None:
    ap = argparse.ArgumentParser(
        description="Dump docstore.jsonl into a single doc_dumps_all.txt (optionally subset by ids/triage)."
    )
    ap.add_argument(
        "--docstore",
        type=Path,
        default=Path("artifacts/index/docstore.jsonl"),
        help="Path to artifacts/index/docstore.jsonl",
    )
    ap.add_argument(
        "--out",
        type=Path,
        default=Path("artifacts/qa/doc_dumps_all.txt"),
        help="Output text file path",
    )
    ap.add_argument(
        "--ids",
        type=Path,
        default=None,
        help="Optional text file with doc_ids (one per line). If provided, only those docs are dumped.",
    )
    ap.add_argument(
        "--triage",
        type=Path,
        default=None,
        help="Optional artifacts/triage.json. If provided (and --ids not set), dumps top-N doc_ids from triage.",
    )
    ap.add_argument(
        "--top",
        type=int,
        default=20,
        help="Top-N doc_ids to dump when --triage is used (default: 20). Ignored if --ids is set.",
    )
    ap.add_argument(
        "--max_chars",
        type=int,
        default=0,
        help="Max chars per doc text (0 = no truncation).",
    )

    args = ap.parse_args()

    if not args.docstore.exists():
        raise FileNotFoundError(f"docstore not found: {args.docstore}")

    max_chars: int | None = None
    if int(args.max_chars) > 0:
        max_chars = int(args.max_chars)

    target_ids: set[str] | None = None
    missing_ids: set[str] = set()

    if args.ids is not None:
        if not args.ids.exists():
            raise FileNotFoundError(f"ids file not found: {args.ids}")
        ids_list = _read_lines(args.ids)
        target_ids = set(ids_list)
        missing_ids = set(ids_list)

    elif args.triage is not None:
        if not args.triage.exists():
            raise FileNotFoundError(f"triage json not found: {args.triage}")
        triage = json.loads(args.triage.read_text(encoding="utf-8"))
        ids_list = _top_doc_ids_from_triage(triage, top=int(args.top))
        target_ids = set(ids_list)
        missing_ids = set(ids_list)

    _ensure_dir(args.out.parent)
    tmp = args.out.with_suffix(args.out.suffix + ".tmp")

    written = 0
    seen = 0

    with args.docstore.open("r", encoding="utf-8") as f, tmp.open(
        "w", encoding="utf-8", newline="\n"
    ) as out:
        for line in f:
            s = line.strip()
            if not s:
                continue
            try:
                o = json.loads(s)
            except json.JSONDecodeError:
                continue
            if not isinstance(o, dict):
                continue

            did = _pick_doc_id(o)
            # docstore 첫 줄에 normalized 같은 메타 레코드가 있을 수 있음 -> doc_id 없으면 스킵
            if did is None:
                continue

            seen += 1
            if target_ids is not None and did not in target_ids:
                continue

            out.write(_format_doc_block(o, max_chars=max_chars))
            written += 1
            if did in missing_ids:
                missing_ids.discard(did)

    # atomic replace
    tmp.replace(args.out)

    print("=" * 80)
    print("DUMP DONE")
    print(f"- docstore: {args.docstore}")
    print(f"- out:      {args.out}")
    print(f"- docs_seen:    {seen}")
    print(f"- docs_written: {written}")

    if target_ids is not None:
        print(f"- target_ids:   {len(target_ids)}")
        if missing_ids:
            # 너무 길어지지 않게 일부만 출력
            sample = sorted(list(missing_ids))[:20]
            print(f"- missing_ids:  {len(missing_ids)} (sample: {sample})")
        else:
            print("- missing_ids:  0")

    print("=" * 80)


if __name__ == "__main__":
    main()
