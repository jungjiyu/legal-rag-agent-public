from __future__ import annotations

import argparse
import hashlib
import json
import pickle
import re
from collections.abc import Iterator
from datetime import UTC, datetime
from pathlib import Path
from typing import Any

from rank_bm25 import BM25Okapi

from src.ingestion.schemas import CorpusDoc


def _now_iso() -> str:
    return datetime.now(UTC).isoformat()


def _ensure_dir(p: Path) -> None:
    p.mkdir(parents=True, exist_ok=True)


def _read_jsonl(path: Path) -> Iterator[dict[str, Any]]:
    with path.open("r", encoding="utf-8") as f:
        for ln, line in enumerate(f, start=1):
            s = line.strip()
            if not s:
                continue
            try:
                yield json.loads(s)
            except json.JSONDecodeError as e:
                raise ValueError(f"Invalid JSONL at {path} line {ln}: {e}") from e


def _load_docs(corpus_path: Path) -> list[CorpusDoc]:
    docs: list[CorpusDoc] = []
    for raw in _read_jsonl(corpus_path):
        docs.append(CorpusDoc(**raw))
    return docs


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
    """
    Simple tokenizer:
    - normalize -> split by whitespace
    - optionally add character n-grams for Hangul/words
    """
    s = _basic_normalize(text)
    if not s:
        return []

    tokens = s.split(" ")
    if not use_char_ngrams:
        return [t for t in tokens if t]

    # add char ngrams for each token (only for length>=ngram_min)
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
    # Combine: original tokens + ngrams
    out = tokens + ngrams
    return [x for x in out if x]


def _hash_corpus_texts(texts: list[str]) -> str:
    h = hashlib.sha256()
    for t in texts:
        h.update(t.encode("utf-8"))
        h.update(b"\n")
    return h.hexdigest()


def main() -> None:
    parser = argparse.ArgumentParser(
        description="Build BM25 index from artifacts/corpus.jsonl"
    )
    parser.add_argument("--corpus", default="artifacts/corpus.jsonl")
    parser.add_argument("--out_dir", default="artifacts/index")
    parser.add_argument("--bm25_name", default="bm25.pkl")
    parser.add_argument("--bm25_docs_name", default="bm25_docs.jsonl")
    parser.add_argument("--meta_name", default="bm25_meta.json")

    parser.add_argument(
        "--use_char_ngrams",
        action="store_true",
        help="Add char n-grams to tokens (Korean-friendly)",
    )
    parser.add_argument("--ngram_min", type=int, default=2)
    parser.add_argument("--ngram_max", type=int, default=3)
    parser.add_argument(
        "--max_chars",
        type=int,
        default=0,
        help="Optional truncate for BM25 input (0=no truncate)",
    )

    args = parser.parse_args()

    corpus_path = Path(args.corpus)
    if not corpus_path.exists():
        raise FileNotFoundError(f"corpus not found: {corpus_path}")

    out_dir = Path(args.out_dir)
    _ensure_dir(out_dir)

    bm25_path = out_dir / args.bm25_name
    bm25_docs_path = out_dir / args.bm25_docs_name
    meta_path = out_dir / args.meta_name

    docs = _load_docs(corpus_path)
    texts_full = [(d.text or "").strip() for d in docs]
    kept: list[tuple[CorpusDoc, str]] = [
        (d, t) for d, t in zip(docs, texts_full, strict=True) if t
    ]
    if not kept:
        raise RuntimeError("No documents with non-empty text found.")

    # BM25 input text (optional truncate)
    bm25_texts: list[str] = []
    for _, t in kept:
        if args.max_chars and args.max_chars > 0 and len(t) > args.max_chars:
            bm25_texts.append(t[: args.max_chars].rstrip())
        else:
            bm25_texts.append(t)

    print(f"Tokenizing {len(kept)} docs (use_char_ngrams={args.use_char_ngrams})...")
    tokenized = [
        _tokenize(
            t,
            use_char_ngrams=bool(args.use_char_ngrams),
            ngram_min=args.ngram_min,
            ngram_max=args.ngram_max,
        )
        for t in bm25_texts
    ]

    print("Building BM25 object...")
    bm25 = BM25Okapi(tokenized)

    # Save bm25 object
    with bm25_path.open("wb") as f:
        pickle.dump(bm25, f)

    # Save docs mapping (row_id aligns with tokenized)
    print("Saving document mapping...")
    with bm25_docs_path.open("w", encoding="utf-8") as f:
        for row_id, ((doc, full_text), bm25_text) in enumerate(
            zip(kept, bm25_texts, strict=True)
        ):
            rec = {
                "row_id": row_id,
                "doc_id": doc.doc_id,
                "type": doc.type,
                "law": doc.law,
                "article": doc.article,
                "tags": doc.tags,
                "source": doc.source,
                "created_at": doc.created_at,
                "version": doc.version,
                # Keep full text for runtime return
                "text": full_text,
                # For traceability
                "bm25_text_len": len(bm25_text),
                "original_text_len": len(full_text),
            }
            f.write(json.dumps(rec, ensure_ascii=False) + "\n")

    # meta
    meta = {
        "created_at": _now_iso(),
        "bm25_class": "rank_bm25.BM25Okapi",
        "docs_indexed": len(kept),
        "tokenizer": {
            "type": "basic_whitespace_plus_optional_char_ngrams",
            "use_char_ngrams": bool(args.use_char_ngrams),
            "ngram_min": int(args.ngram_min),
            "ngram_max": int(args.ngram_max),
            "max_chars": int(args.max_chars),
        },
        "corpus_hash": _hash_corpus_texts([t for _, t in kept]),
    }

    meta_path.write_text(
        json.dumps(meta, ensure_ascii=False, indent=2), encoding="utf-8"
    )

    print(f"Saved bm25: {bm25_path}")
    print(f"Saved bm25 docs: {bm25_docs_path}")
    print(f"Saved bm25 meta: {meta_path}")
    print(f"Docs indexed: {len(kept)} (use_char_ngrams={bool(args.use_char_ngrams)})")


if __name__ == "__main__":
    main()