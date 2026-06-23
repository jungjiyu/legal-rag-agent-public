from __future__ import annotations

import argparse
import hashlib
import json
import os
from collections import Counter
from collections.abc import Iterator
from datetime import UTC, datetime
from pathlib import Path
from typing import Any

import faiss
import numpy as np
from openai import OpenAI
from tenacity import (
    retry,
    retry_if_exception_type,
    stop_after_attempt,
    wait_exponential,
)

from src.ingestion.schemas import CorpusDoc

try:
    from dotenv import load_dotenv
except ImportError:
    load_dotenv = None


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


def _truncate_for_embedding(text: str, *, max_chars: int) -> str:
    """
    Truncate text ONLY for embedding input.
    Keeps the head part of the document (most informative for statutes/rulecards),
    while keeping docstore text untouched elsewhere.
    """
    t = (text or "").strip()
    if max_chars <= 0:
        return t
    if len(t) <= max_chars:
        return t
    return t[:max_chars].rstrip()


def _corpus_sha256(corpus_path: Path) -> str:
    """Hash of corpus.jsonl file bytes for reproducibility."""
    h = hashlib.sha256()
    with corpus_path.open("rb") as f:
        for chunk in iter(lambda: f.read(1024 * 1024), b""):
            h.update(chunk)
    return h.hexdigest()


@retry(
    retry=retry_if_exception_type(Exception),
    stop=stop_after_attempt(5),
    wait=wait_exponential(multiplier=2, min=2, max=30),
)
def _embed_batch(client: OpenAI, model: str, texts: list[str]) -> list[list[float]]:
    res = client.embeddings.create(model=model, input=texts)
    return [d.embedding for d in res.data]


def main() -> None:
    parser = argparse.ArgumentParser(
        description="Build FAISS index from artifacts/corpus.jsonl"
    )
    parser.add_argument("--corpus", default="artifacts/corpus.jsonl")
    parser.add_argument("--out_dir", default="artifacts/index")
    parser.add_argument("--index_name", default="faiss.index")
    parser.add_argument("--docstore_name", default="docstore.jsonl")
    parser.add_argument("--meta_name", default="meta.json")
    parser.add_argument("--model", default="text-embedding-3-small")
    parser.add_argument("--batch_size", type=int, default=128)
    parser.add_argument(
        "--normalize",
        action="store_true",
        help="Use cosine similarity via L2-normalization",
    )
    parser.add_argument(
        "--truncate_chars",
        type=int,
        default=3000,
        help="Max characters for embedding input (0 = no truncate). Docstore keeps full text.",
    )
    args = parser.parse_args()

    if load_dotenv:
        load_dotenv()

    api_key = os.getenv("OPENAI_API_KEY")
    if not api_key:
        try:
            from src.core.config import settings  # type: ignore

            api_key = settings.openai_api_key
        except Exception:
            api_key = None

    if not api_key:
        raise RuntimeError("OPENAI_API_KEY가 없습니다.")

    corpus_path = Path(args.corpus)
    if not corpus_path.exists():
        raise FileNotFoundError(f"corpus not found: {corpus_path}")

    out_dir = Path(args.out_dir)
    _ensure_dir(out_dir)

    index_path = out_dir / args.index_name
    docstore_path = out_dir / args.docstore_name
    meta_path = out_dir / args.meta_name

    docs = _load_docs(corpus_path)
    texts_full = [(d.text or "").strip() for d in docs]

    # Empty text 방어 (Phase 2에서 이미 reject했지만 안전)
    kept: list[tuple[CorpusDoc, str]] = [
        (d, t) for d, t in zip(docs, texts_full, strict=True) if t
    ]
    if not kept:
        raise RuntimeError("No documents with non-empty text found.")

    client = OpenAI(api_key=api_key)

    # embedding input은 truncate 적용
    embed_texts = [
        _truncate_for_embedding(t, max_chars=args.truncate_chars) for _, t in kept
    ]

    # ---- embed ----
    all_vecs: list[list[float]] = []
    batch_size = max(1, args.batch_size)

    for i in range(0, len(embed_texts), batch_size):
        batch_texts = embed_texts[i : i + batch_size]
        embs = _embed_batch(client, args.model, batch_texts)
        all_vecs.extend(embs)

    mat = np.array(all_vecs, dtype=np.float32)
    if mat.ndim != 2:
        raise RuntimeError("Embedding matrix has invalid shape.")

    dim = mat.shape[1]

    if args.normalize:
        faiss.normalize_L2(mat)

    # ---- build index ----
    index = faiss.IndexFlatIP(dim) if args.normalize else faiss.IndexFlatL2(dim)
    index.add(mat)  # type: ignore
    faiss.write_index(index, str(index_path))

    # ---- docstore ----
    indexed_at = _now_iso()
    with docstore_path.open("w", encoding="utf-8") as f:
        for row_id, ((doc, full_text), emb_text) in enumerate(
            zip(kept, embed_texts, strict=True)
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
                # 런타임에서 바로 쓰도록 원문 전체 유지
                "text": full_text,
                # 임베딩 설정/추적 정보
                "indexed_at": indexed_at,
                "embed_model": args.model,
                "normalized": bool(args.normalize),
                "truncate_chars": int(args.truncate_chars),
                "embedded_text_len": len(emb_text),
                "original_text_len": len(full_text),
            }
            f.write(json.dumps(rec, ensure_ascii=False) + "\n")

    # ---- meta.json ----
    # counts / config / reproducibility
    counts_by_type: Counter[str] = Counter()
    counts_by_law: Counter[str] = Counter()
    for doc, _ in kept:
        counts_by_type[str(doc.type)] += 1
        if doc.law:
            counts_by_law[str(doc.law)] += 1

    meta = {
        "created_at": indexed_at,
        "corpus_path": str(corpus_path).replace("\\", "/"),
        "corpus_sha256": _corpus_sha256(corpus_path),
        "n_docs": len(kept),
        "dim": int(dim),
        "embed_model": args.model,
        "faiss": {
            "index_type": "IndexFlatIP" if bool(args.normalize) else "IndexFlatL2",
            "normalized": bool(args.normalize),
            "index_file": str(index_path.name),
            "docstore_file": str(docstore_path.name),
        },
        "truncate": {
            "enabled": int(args.truncate_chars) > 0,
            "truncate_chars": int(args.truncate_chars),
            "policy": "head",
        },
        "batch_size": int(batch_size),
        "stats": {
            "counts_by_type": dict(counts_by_type),
            "counts_by_law": dict(counts_by_law),
        },
    }

    with meta_path.open("w", encoding="utf-8") as f:
        json.dump(meta, f, ensure_ascii=False, indent=2)

    print(f"Saved index: {index_path}")
    print(f"Saved docstore: {docstore_path}")
    print(f"Saved meta: {meta_path}")
    print(
        f"Docs indexed: {len(kept)} (dim={dim}, normalize={bool(args.normalize)}, truncate_chars={int(args.truncate_chars)})"
    )


if __name__ == "__main__":
    main()