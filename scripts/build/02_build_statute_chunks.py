## File Path: scripts/build/02_build_statute_chunks.py
import argparse
import json
import re
from collections.abc import Iterable
from datetime import UTC, datetime
from pathlib import Path
from typing import Any

from src.ingestion.schemas import CorpusDoc


def _now_iso() -> str:
    return datetime.now(UTC).isoformat()


def _ensure_dir(p: Path) -> None:
    p.mkdir(parents=True, exist_ok=True)


# --- Law name normalization (input alias -> stored canonical) ---
_LAW_ALIASES: dict[str, str] = {
    # 기존 3법
    "criminal_act": "형법",
    "형법": "형법",
    "criminal_procedure_act": "형사소송법",
    "형사소송법": "형사소송법",
    "형소법": "형사소송법",
    "constitution": "헌법",
    "헌법": "헌법",
    # 신규 법령
    "security_services_act": "경비업법",
    "경비업법": "경비업법",
    "petition_police_act": "청원경찰법",
    "청원경찰법": "청원경찰법",
    "fire_services_act": "소방기본법",
    "소방기본법": "소방기본법",
    # 신규 시행령
    "security_decree": "경비업법시행령",
    "경비업법시행령": "경비업법시행령",
    "petition_decree": "청원경찰법시행령",
    "청원경찰법시행령": "청원경찰법시행령",
    "fire_decree": "소방기본법시행령",
    "소방기본법시행령": "소방기본법시행령",
}


def _normalize_law_name(raw: str) -> str:
    key = (raw or "").strip()
    key2 = key.replace(" ", "")
    # 매핑에 있으면 변환, 없으면 입력값 그대로 사용
    return _LAW_ALIASES.get(key, _LAW_ALIASES.get(key2, key))


# --- Text normalization ---
def _normalize_text(t: str) -> str:
    s = (t or "").replace("\r\n", "\n").replace("\r", "\n")
    s = re.sub(r"\n{3,}", "\n\n", s)
    return s.strip()


# --- Patterns (Updated for [별표] support) ---

# 1. Combined Split Pattern: (제N조... OR [별표...])
#    - Group 1 captures the header keyword to identify type
SPLIT_RE = re.compile(r"(?m)^((?:제\s*\d+\s*조(?:의\s*\d+)?)|(?:\[\s*별[표지]\s*[^\]]+\]))")

# 2. Preamble / Addenda
PREAMBLE_RE = re.compile(r"(?m)^\s*전문\s*$")
ADDENDA_RE = re.compile(r"(?m)^\s*부칙\b.*$")

# 3. Header Parsers
# Article: 제1조(목적) ...
ARTICLE_HEADER_RE = re.compile(r"^\s*(제\s*\d+\s*조(?:의\s*\d+)?)(?:\s*\(([^)]+)\))?\s*(.*)$")
# Appendix: [별표 1] 시설기준...
APPENDIX_HEADER_RE = re.compile(r"^\[\s*(별[표지]\s*[^\]]+)\]\s*(.*)$")


def _extract_preamble_and_addenda(text: str) -> tuple[str | None, str | None, str]:
    """
    Return: (preamble, addenda, body_text_without_addenda)
    """
    addenda = None
    add_m = ADDENDA_RE.search(text)
    body = text
    if add_m:
        addenda = text[add_m.start():].strip()
        body = text[: add_m.start()]

    preamble = None
    prem_m = PREAMBLE_RE.search(body)
    if prem_m:
        # Find first article or appendix start
        first_split = SPLIT_RE.search(body)
        end = first_split.start() if first_split else len(body)
        preamble = body[prem_m.start(): end].strip()

    return preamble, addenda, body


def _parse_chunk_header(block: str) -> tuple[str, str | None, str]:
    """
    Parse a text block to extract (article_id, title, body_text).
    Handles both 'Article' and 'Appendix' formats.
    """
    lines = block.strip().splitlines()
    if not lines:
        return "Unknown", None, ""

    first = lines[0].strip()
    rest = "\n".join(lines[1:]).strip()

    # Case 1: Article (제N조)
    art_m = ARTICLE_HEADER_RE.match(first)
    if art_m:
        aid = art_m.group(1).replace(" ", "")  # 제1조
        title = (art_m.group(2) or "").strip() or None  # 목적
        trailing = (art_m.group(3) or "").strip()
        if trailing:
            rest = (trailing + "\n" + rest).strip()
        return aid, title, rest

    # Case 2: Appendix ([별표 ...])
    app_m = APPENDIX_HEADER_RE.match(first)
    if app_m:
        aid = app_m.group(1).strip()  # 별표 1 (공백 포함 유지 or 제거 선택 가능, 여기선 유지)
        # 별표 제목 (괄호 포함 내용 등)
        title_cand = app_m.group(2).strip()
        title = title_cand if title_cand else None
        return aid, title, rest

    # Fallback (should typically not happen if regex is correct)
    return "Unknown", None, block


def _split_into_chunks(body_text: str, law: str) -> Iterable[CorpusDoc]:
    """
    Iterate over the body text, splitting by SPLIT_RE (Articles or Appendices).
    """
    # Using finditer to locate boundaries
    matches = list(SPLIT_RE.finditer(body_text))
    if not matches:
        return

    for i, m in enumerate(matches):
        start = m.start()
        # End is the start of the next match, or end of string
        end = matches[i + 1].start() if i + 1 < len(matches) else len(body_text)

        block = body_text[start:end].strip()
        if not block:
            continue

        aid, title, body = _parse_chunk_header(block)

        # ID generation: Remove spaces for safer IDs (e.g., 별표 1 -> 별표1)
        doc_key = aid.replace(" ", "")

        # Markdown formatting
        title_str = f" ({title})" if title else ""
        final_text = f"# {law} {aid}{title_str}\n\n{body}"

        yield CorpusDoc(
            doc_id=f"statute:{law}:{doc_key}",
            type="statute",
            text=final_text,
            law=law,
            article=aid,
            tags=[law],
            source=None,
            created_at=_now_iso(),
            version="v1",
        )


def _write_reject(
        log_f: Any, *, doc_id: str, reason: str, extra: dict[str, Any] | None = None
) -> None:
    rec = {"doc_id": doc_id, "reason": reason, "created_at": _now_iso()}
    if extra:
        rec.update(extra)
    log_f.write(json.dumps(rec, ensure_ascii=False) + "\n")


def main() -> None:
    parser = argparse.ArgumentParser(
        description="Build statute chunks including Articles and Appendices."
    )
    parser.add_argument("--infile", required=True, help="Input text file path")
    parser.add_argument(
        "--law",
        required=True,
        help="Law name (alias allowed, stored as canonical Korean name)",
    )
    parser.add_argument(
        "--out", default="artifacts/statutes.jsonl", help="Output jsonl"
    )
    parser.add_argument(
        "--reject_log",
        default="artifacts/statutes_rejected.jsonl",
        help="Reject log jsonl",
    )
    parser.add_argument("--mode", choices=["w", "a"], default="a", help="Write mode")
    parser.add_argument(
        "--no-extra", action="store_true", help="Do not include preamble/addenda chunks"
    )
    # Paragraph splitting is simplified/disabled in this robust version
    # to avoid fragmenting tables in Appendices.
    parser.add_argument("--para-threshold", type=int, default=900)

    args = parser.parse_args()

    in_path = Path(args.infile)
    out_path = Path(args.out)
    rej_path = Path(args.reject_log)

    _ensure_dir(out_path.parent)
    _ensure_dir(rej_path.parent)

    if not in_path.exists():
        print(f"Error: 파일을 찾을 수 없습니다: {in_path}")
        return

    law = _normalize_law_name(args.law)
    raw = in_path.read_text(encoding="utf-8", errors="ignore")

    # Sanity check: Ensure at least one Article OR Appendix exists
    if not SPLIT_RE.search(raw):
        with rej_path.open("a", encoding="utf-8") as rej_f:
            _write_reject(
                rej_f,
                doc_id=f"statute:{law}:__file__",
                reason="reject:no_articles_or_appendices_found",
                extra={"file": in_path.name},
            )
        print(f"Warning: {law} - 조문이나 별표를 찾지 못했습니다. 텍스트 형식을 확인하세요.")
        return

    kept = 0
    rejected = 0

    preamble, addenda, body = _extract_preamble_and_addenda(_normalize_text(raw))

    with (
        out_path.open(args.mode, encoding="utf-8") as out_f,
        rej_path.open("a", encoding="utf-8") as rej_f,
    ):
        seen: set[str] = set()

        # 1. Preamble
        if not args.no_extra and preamble:
            doc = CorpusDoc(
                doc_id=f"statute:{law}:전문",
                type="statute",
                text=f"# {law} 전문\n\n{preamble}",
                law=law,
                article="전문",
                tags=[law],
                source=in_path.name,
                created_at=_now_iso(),
                version="v1",
            )
            out_f.write(doc.model_dump_json(ensure_ascii=False) + "\n")
            kept += 1

        # 2. Articles & Appendices (Main Body)
        for doc in _split_into_chunks(body, law):
            if not doc.text.strip():
                rejected += 1
                continue

            if doc.doc_id in seen:
                rejected += 1
                _write_reject(
                    rej_f,
                    doc_id=doc.doc_id,
                    reason="reject:duplicate_doc_id",
                    extra={"law": law},
                )
                continue

            seen.add(doc.doc_id)
            doc.source = in_path.name
            out_f.write(doc.model_dump_json(ensure_ascii=False) + "\n")
            kept += 1

        # 3. Addenda
        if not args.no_extra and addenda:
            doc = CorpusDoc(
                doc_id=f"statute:{law}:부칙",
                type="statute",
                text=f"# {law} 부칙\n\n{addenda}",
                law=law,
                article="부칙",
                tags=[law],
                source=in_path.name,
                created_at=_now_iso(),
                version="v1",
            )
            out_f.write(doc.model_dump_json(ensure_ascii=False) + "\n")
            kept += 1

    print(f"Generated {kept} chunks for {law} (Mode: {args.mode})")


if __name__ == "__main__":
    main()