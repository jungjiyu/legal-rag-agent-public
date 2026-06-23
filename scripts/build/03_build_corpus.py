"""
Build final corpus.jsonl by merging:
- statutes.jsonl (from 02_build_statute_chunks)
- rule_cards.jsonl (from 01_build_rule_cards)
- (optional) concept_notes.jsonl (if you add later)

What this script guarantees:
- No duplicate doc_id across ALL sources (hard fail by default)
- No empty/whitespace-only text docs (rejected to reject log)
- Uniform output schema = CorpusDoc JSONL
- Summary stats printed (counts by type/law)

Typical usage:
  uv run python -m scripts.03_build_corpus
  uv run python -m scripts.03_build_corpus --out artifacts/corpus.jsonl --mode w
  uv run python -m scripts.03_build_corpus --concept artifacts/concept_notes.jsonl
"""

from __future__ import annotations

import argparse
import json
from collections import Counter
from collections.abc import Iterable, Iterator
from datetime import UTC, datetime
from pathlib import Path
from typing import Any

from src.ingestion.schemas import CorpusDoc


def _now_iso() -> str:
    return datetime.now(UTC).isoformat()


def _ensure_dir(p: Path) -> None:
    p.mkdir(parents=True, exist_ok=True)


def _read_jsonl(path: Path) -> Iterator[dict[str, Any]]:
    with path.open("r", encoding="utf-8") as f:
        for ln_no, line in enumerate(f, start=1):
            s = line.strip()
            if not s:
                continue
            try:
                yield json.loads(s)
            except json.JSONDecodeError as e:
                raise ValueError(f"Invalid JSONL at {path} line {ln_no}: {e}") from e


def _write_reject(
    log_f: Any, *, doc_id: str, reason: str, extra: dict[str, Any] | None = None
) -> None:
    rec = {"doc_id": doc_id, "reason": reason, "created_at": _now_iso()}
    if extra:
        rec.update(extra)
    log_f.write(json.dumps(rec, ensure_ascii=False) + "\n")


_ALLOWED_LAWS = {"형법", "형사소송법", "헌법"}
_LAW_ALIASES = {
    "형법": "형법",
    "형사소송법": "형사소송법",
    "형소법": "형사소송법",
    "형사소송": "형사소송법",
    "헌법": "헌법",
    "criminal_act": "형법",
    "criminal_procedure_act": "형사소송법",
    "constitution": "헌법",
}


def _canonicalize_law(law: str | None) -> str | None:
    if not law:
        return None
    key = str(law).strip().replace(" ", "")
    return _LAW_ALIASES.get(key, str(law).strip())


def _backfill_law_from_tags(doc: CorpusDoc) -> bool:
    if doc.law:
        return False
    if doc.type != "rule_card":
        return False

    tags = getattr(doc, "tags", None) or []
    if not isinstance(tags, list) or not tags:
        return False

    first = str(tags[0]).strip()
    if not first:
        return False

    mapped = _canonicalize_law(first)
    if mapped in _ALLOWED_LAWS:
        doc.law = mapped
        return True
    return False


def _as_corpus_doc(raw: dict[str, Any], *, default_source: str) -> CorpusDoc:
    doc = CorpusDoc(**raw)
    if not getattr(doc, "source", None):
        doc.source = default_source
    return doc


def _iter_inputs(
    *,
    statutes: Path,
    rules: Path,
    concept: Path | None,
) -> Iterable[tuple[str, Path]]:
    yield ("statutes", statutes)
    yield ("rule_cards", rules)
    if concept is not None:
        yield ("concept_notes", concept)


def _load_docs_from_file(label: str, path: Path) -> Iterator[CorpusDoc]:
    for raw in _read_jsonl(path):
        yield _as_corpus_doc(raw, default_source=path.name)


def _sort_key(doc: CorpusDoc) -> tuple[int, str, str, str]:
    type_rank = {"statute": 0, "rule_card": 1, "concept": 2}.get(doc.type, 9)
    law = doc.law or ""
    article = doc.article or ""
    return (type_rank, law, article, doc.doc_id)


def main() -> None:
    parser = argparse.ArgumentParser(
        description="Merge statute chunks + rule cards into a single corpus.jsonl"
    )
    parser.add_argument(
        "--statutes", default="artifacts/statutes.jsonl", help="Input statutes jsonl"
    )
    parser.add_argument(
        "--rules", default="artifacts/rule_cards.jsonl", help="Input rule_cards jsonl"
    )
    parser.add_argument(
        "--concept", default=None, help="(Optional) Input concept_notes jsonl"
    )
    parser.add_argument(
        "--out", default="artifacts/corpus.jsonl", help="Output corpus jsonl"
    )
    parser.add_argument(
        "--reject_log",
        default="artifacts/corpus_rejected.jsonl",
        help="Reject log jsonl",
    )
    parser.add_argument(
        "--mode", choices=["w", "a"], default="w", help="Write mode for output"
    )
    parser.add_argument(
        "--on-dup",
        choices=["fail", "skip", "log"],
        default="fail",
        help="Duplicate doc_id policy across merged sources: fail | skip | log",
    )
    parser.add_argument(
        "--allow-empty",
        action="store_true",
        help="Allow empty text docs (not recommended). Default: reject empties.",
    )
    args = parser.parse_args()

    statutes_path = Path(args.statutes)
    rules_path = Path(args.rules)
    concept_path = Path(args.concept) if args.concept else None

    out_path = Path(args.out)
    rej_path = Path(args.reject_log)

    _ensure_dir(out_path.parent)
    _ensure_dir(rej_path.parent)

    if not statutes_path.exists():
        raise FileNotFoundError(f"statutes file not found: {statutes_path}")
    if not rules_path.exists():
        raise FileNotFoundError(f"rule_cards file not found: {rules_path}")
    if concept_path and not concept_path.exists():
        raise FileNotFoundError(f"concept_notes file not found: {concept_path}")

    seen: set[str] = set()

    total_kept = 0
    total_rejected = 0

    counts_by_type: Counter[str] = Counter()
    counts_by_law: Counter[str] = Counter()
    counts_by_label: Counter[str] = Counter()

    dup_examples: list[tuple[str, str]] = []

    buffer: list[CorpusDoc] = []

    with rej_path.open("a", encoding="utf-8") as rej_f:
        for label, path in _iter_inputs(
            statutes=statutes_path, rules=rules_path, concept=concept_path
        ):
            counts_by_label[label] = 0

            for doc in _load_docs_from_file(label, path):
                counts_by_label[label] += 1

                if (not args.allow_empty) and (not (doc.text or "").strip()):
                    total_rejected += 1
                    _write_reject(
                        rej_f,
                        doc_id=doc.doc_id,
                        reason="reject:empty_text",
                        extra={"label": label, "file": path.name, "type": doc.type},
                    )
                    continue

                if doc.doc_id in seen:
                    total_rejected += 1
                    dup_examples.append((doc.doc_id, label))

                    if args.on_dup == "fail":
                        _write_reject(
                            rej_f,
                            doc_id=doc.doc_id,
                            reason="reject:duplicate_doc_id",
                            extra={"label": label, "file": path.name, "type": doc.type},
                        )
                        raise ValueError(
                            f"Duplicate doc_id found while merging: {doc.doc_id} (label={label})"
                        )

                    if args.on_dup == "log":
                        _write_reject(
                            rej_f,
                            doc_id=doc.doc_id,
                            reason="reject:duplicate_doc_id",
                            extra={"label": label, "file": path.name, "type": doc.type},
                        )
                        continue

                    continue

                seen.add(doc.doc_id)

                if not getattr(doc, "created_at", None):
                    doc.created_at = _now_iso()

                doc.law = _canonicalize_law(doc.law)
                _backfill_law_from_tags(doc)

                buffer.append(doc)
                total_kept += 1
                counts_by_type[doc.type] += 1
                if doc.law:
                    counts_by_law[doc.law] += 1

    buffer.sort(key=_sort_key)

    with out_path.open(args.mode, encoding="utf-8") as out_f:
        for doc in buffer:
            out_f.write(doc.model_dump_json(ensure_ascii=False) + "\n")

    print(f"Saved to {out_path} (mode={args.mode})")
    print(f"Reject log: {rej_path}")
    print(f"Kept: {total_kept}, Rejected: {total_rejected}")
    print()

    print("== 1) Input counts ==")
    for k in ["statutes", "rule_cards", "concept_notes"]:
        if k in counts_by_label:
            print(f"- {k}: {counts_by_label[k]}")

    print()
    print("== 2) Counts by type ==")
    if counts_by_type:
        for t, c in sorted(counts_by_type.items(), key=lambda x: (-x[1], x[0])):
            print(f"- {t}: {c}")
    else:
        print("(none)")

    print()
    print("== 3) Counts by law (if present) ==")
    if counts_by_law:
        for law, c in sorted(counts_by_law.items(), key=lambda x: (-x[1], x[0])):
            print(f"- {law}: {c}")
    else:
        print("(none)")

    if dup_examples and args.on_dup != "fail":
        print()
        print("== 4) Duplicate doc_id examples (non-fatal due to --on-dup policy) ==")
        for doc_id, label in dup_examples[:10]:
            print(f"- {doc_id} (from {label})")
        if len(dup_examples) > 10:
            print(f"... and {len(dup_examples) - 10} more")


if __name__ == "__main__":
    main()
