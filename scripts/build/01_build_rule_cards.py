## File Path: scripts/01_build_rule_cards.py
import argparse
import csv
import json
import os
import re
from datetime import UTC, datetime
from pathlib import Path
from typing import Any, cast

from openai import OpenAI
from tenacity import (
    retry,
    retry_if_exception_type,
    stop_after_attempt,
    wait_exponential,
)
from tqdm import tqdm

try:
    from dotenv import load_dotenv
except ImportError:
    load_dotenv = None

from src.ingestion.schemas import CorpusDoc


def _now_iso() -> str:
    return datetime.now(UTC).isoformat()


def _mk_doc_id(i: int) -> str:
    return f"rulecard:{i:06d}"


def _ensure_dir(p: Path) -> None:
    p.mkdir(parents=True, exist_ok=True)


def _normalize_tags(tags: Any) -> list[str]:
    if not tags:
        return []
    if isinstance(tags, list):
        return [str(t).strip() for t in tags if str(t).strip()]
    if isinstance(tags, str):
        return [t.strip() for t in tags.split(",") if t.strip()]
    return []


def _write_reject(
    log_f: Any, *, doc_id: str, reason: str, extra: dict[str, Any] | None = None
) -> None:
    rec = {
        "doc_id": doc_id,
        "reason": reason,
        "created_at": _now_iso(),
    }
    if extra:
        rec.update(extra)
    log_f.write(json.dumps(rec, ensure_ascii=False) + "\n")


def _try_parse_json(raw: str) -> dict[str, Any] | None:
    try:
        obj = json.loads(raw)
        if isinstance(obj, dict):
            return cast(dict[str, Any], obj)
        return None
    except Exception:
        return None


_ALLOWED_DOMAINS = {"형법", "형사소송법", "헌법"}

_DOMAIN_ALIASES = {
    "형소법": "형사소송법",
    "형사소송": "형사소송법",
    "형사소송법": "형사소송법",
    "형법": "형법",
    "헌법": "헌법",
}

_AUX_TAG_BLACKLIST = {
    "선거법",
    "공직선거법",
}


def _pick_and_normalize_domain(tags: list[str]) -> str | None:
    for t in tags:
        k = t.replace(" ", "")
        if k in _DOMAIN_ALIASES:
            mapped = _DOMAIN_ALIASES[k]
            if mapped in _ALLOWED_DOMAINS:
                return mapped
    return None


def _apply_domain_allowlist(tags: list[str]) -> list[str]:
    domain = _pick_and_normalize_domain(tags)
    if not domain:
        return []

    rest: list[str] = []
    seen = {domain}
    for t in tags:
        tt = t.strip()
        if not tt:
            continue
        if tt.replace(" ", "") in _DOMAIN_ALIASES:
            continue
        if tt in _AUX_TAG_BLACKLIST:
            continue
        if tt not in seen:
            rest.append(tt)
            seen.add(tt)
        if len(rest) >= 4:
            break

    return [domain] + rest


_THRESH = {"형사소송법": 2, "헌법": 2, "형법": 3}

_CRIMINAL_PROCEDURE_KWS = [
    "영장",
    "압수",
    "수색",
    "압수수색",
    "체포",
    "구속",
    "긴급체포",
    "현행범",
    "피의자",
    "피고인",
    "진술거부",
    "변호인",
    "조력권",
    "자백",
    "임의성",
    "전문증거",
    "증거능력",
    "증명력",
    "위법수집",
    "독수독과",
    "공판",
    "수사",
    "적법절차",
    "임의동행",
]

_CRIMINAL_LAW_KWS = [
    "구성요건",
    "고의",
    "과실",
    "위법성",
    "책임",
    "정당방위",
    "긴급피난",
    "공범",
    "교사",
    "방조",
    "미수",
    "기수",
    "실행착수",
    "불능미수",
    "착오",
    "인과관계",
    "상당인과관계",
    "결과발생",
    "위법성조각",
    "책임조각",
    "위법성조각사유",
]

_CONSTITUTION_KWS = [
    "기본권",
    "신체의 자유",
    "적법절차",
    "영장주의",
    "진술거부권",
    "변호인의 조력",
    "과잉금지",
    "명확성",
    "평등권",
    "표현의 자유",
    "재판청구권",
    "무죄추정",
    "이중처벌금지",
    "법치주의",
    "신뢰보호",
]


def _keyword_score(text: str, kws: list[str]) -> int:
    t = text or ""
    return sum(1 for kw in kws if kw in t)


def _infer_domain_by_keywords(text: str) -> str | None:
    t = text or ""
    sp = _keyword_score(t, _CRIMINAL_PROCEDURE_KWS)
    co = _keyword_score(t, _CONSTITUTION_KWS)
    cl = _keyword_score(t, _CRIMINAL_LAW_KWS)

    candidates: list[tuple[str, int]] = []
    if sp >= _THRESH["형사소송법"]:
        candidates.append(("형사소송법", sp))
    if co >= _THRESH["헌법"]:
        candidates.append(("헌법", co))
    if cl >= _THRESH["형법"]:
        candidates.append(("형법", cl))

    if not candidates:
        return None

    max_score = max(sc for _, sc in candidates)
    top = [d for d, sc in candidates if sc == max_score]

    if "형사소송법" in top:
        return "형사소송법"
    if "헌법" in top:
        return "헌법"
    return "형법"


def _repair_tags_with_keywords(
    tags: list[str], *, rule_summary: str, elimination: list[str]
) -> list[str]:
    domain_from_tags = _pick_and_normalize_domain(tags)
    merged_text = (rule_summary or "") + "\n" + "\n".join(elimination or [])
    domain_by_kw = _infer_domain_by_keywords(merged_text)

    if not domain_from_tags and domain_by_kw:
        new_tags = [domain_by_kw] + [t for t in tags if t.strip()]
        return _apply_domain_allowlist(new_tags)

    if domain_from_tags and domain_by_kw and domain_by_kw != domain_from_tags:
        new_tags = [domain_by_kw] + [t for t in tags if t.strip()]
        return _apply_domain_allowlist(new_tags)

    if domain_from_tags:
        return _apply_domain_allowlist(tags)

    return []


_NORMATIVE_MARKERS = [
    "요건",
    "성립",
    "해당",
    "인정",
    "판단",
    "기준",
    "효과",
    "결과",
    "처벌",
    "위법",
    "책임",
    "원칙",
    "원칙적으로",
    "다만",
    "예외",
    "한하여",
    "한정",
    "필요",
    "요한다",
    "요함",
    "그러나",
    "따라서",
]

_NON_NORMATIVE_FLUFF = [
    "중요합니다",
    "중요하다",
    "이해하는 것이 중요",
    "면밀히 검토",
    "명확히 이해",
    "유의해야",
    "필요가 있다",
    "검토해야",
    "신중함이 요구",
]

_ELIM_REASON_MARKERS = [
    "때문",
    "이유",
    "근거",
    "따라",
    "위반",
    "요건",
    "해당",
    "인정",
    "불인정",
    "성립",
    "요하지",
    "요구",
    "필요",
    "불가",
    "허용",
    "금지",
    "판단",
    "법리",
    "규정",
    "조문",
    "원칙",
    "다만",
    "예외",
    "그러나",
    "따라서",
]

# 헌법/형소는 '명시/보장/포함' 근거 문장이 자주 나오므로 조건부로만 인정
_ELIM_REASON_EXTRA_CONS_PROC = ["명시", "보장", "포함"]


def _elim_markers_for_domain(domain: str | None) -> list[str]:
    if domain in {"헌법", "형사소송법"}:
        return _ELIM_REASON_MARKERS + _ELIM_REASON_EXTRA_CONS_PROC
    return _ELIM_REASON_MARKERS


def _normative_score(text: str) -> int:
    t = text or ""
    return sum(1 for m in _NORMATIVE_MARKERS if m in t)


def _is_normatively_thin(rule_summary: str, elimination: list[str]) -> bool:
    merged = (rule_summary or "") + "\n" + "\n".join(elimination or [])
    score = _normative_score(merged)
    fluff_hits = sum(1 for f in _NON_NORMATIVE_FLUFF if f in merged)

    if score <= 2 and fluff_hits >= 1:
        return True
    return score <= 1


def _looks_like_fluff(s: str, *, markers: list[str]) -> bool:
    ss = (s or "").strip()
    if not ss:
        return True
    if any(f in ss for f in _NON_NORMATIVE_FLUFF):
        return True

    generic_endings = ["입니다", "됩니다", "볼 수 있다", "할 수 있다", "중요", "필요"]
    return any(g in ss for g in generic_endings) and not any(m in ss for m in markers)


def _has_elim_reason(s: str, *, min_len: int, markers: list[str]) -> bool:
    ss = (s or "").strip()
    if len(ss) < min_len:
        return False
    if any(m in ss for m in markers):
        return True
    return "라서" in ss or "므로" in ss or "하여" in ss


def _elimination_is_unreasoned(
    elimination: list[str], *, domain_hint: str | None
) -> bool:
    if not elimination:
        return True

    domain = domain_hint if domain_hint in _ALLOWED_DOMAINS else None
    markers = _elim_markers_for_domain(domain)

    if domain in {"헌법", "형사소송법"}:
        min_len = 18
        good = 0
        for e in elimination:
            s = (e or "").strip()
            if not s:
                continue
            if _looks_like_fluff(s, markers=markers):
                continue
            if _has_elim_reason(s, min_len=min_len, markers=markers):
                good += 1
        return good < 1

    min_len = 25
    good = sum(
        1 for e in elimination if _has_elim_reason(e, min_len=min_len, markers=markers)
    )
    return good < min(2, len(elimination))


_NON_LAW_PATTERNS = [
    r"외곽\s*경비",
    r"시설\s*경비",
    r"침입자",
    r"경보\s*장치",
    r"출입문",
    r"유리\s*창문",
    r"방호\s*시설",
    r"경비\s*목적",
    r"보안\s*설계",
    r"자연적\s*장벽",
    r"인공적\s*장벽",
    r"경비\s*업무",
    r"교통유도\s*경비",
    r"특수\s*경비",
    r"호송\s*경비",
    r"신변\s*보호",
    r"순찰",
    r"경호",
    r"경비\s*구역",
    r"근무일지",
    r"순찰표",
    r"무기[ㆍ·\s]*탄약",
    r"경비\s*지도사",
    r"민간\s*경비",
    r"기계\s*경비",
    r"CCTV",
    r"패드록",
    r"잠금\s*장치",
    r"조명등",
    r"센서",
    r"출입\s*통제",
    r"방화벽",
    r"멀웨어",
    r"악성\s*코드",
    r"사이버\s*보안",
    r"정보\s*보호",
    r"트로이목마",
    r"논리폭탄",
    r"함정문",
    r"데이터\s*디들링",
    r"스니핑",
    r"피싱",
    r"랜섬웨어",
    r"DDoS",
    r"서비스\s*거부",
    r"SQL\s*인젝션",
    r"백도어",
    r"키로거",
    r"고대",
    r"삼국시대",
    r"고려시대",
    r"조선시대",
    r"역사적\s*배경",
]


def _is_domain_contaminated(text: str) -> bool:
    t = text or ""
    return any(re.search(pat, t) for pat in _NON_LAW_PATTERNS)


_STRONG_OUT_OF_SCOPE_PATTERNS = [
    r"민법",
    r"민사소송법",
    r"상법",
    r"행정법",
    r"행정절차법",
    r"행정소송",
    r"근로기준법",
    r"노동조합",
    r"산업안전",
    r"공직선거법",
    r"\b선거법\b",
    r"소방법",
    r"소방시설",
    r"소방시설공사업법",
    r"교정",
    r"형의\s*집행",
    r"경비업법",
    r"민간경비",
    r"특수경비",
    r"기계경비",
    r"경비지도사",
    r"경비업\b",
    r"경찰관\s*직무집행법",
    r"경찰관직무집행법",
    r"변호사법",
    r"국제법",
    r"국제형사재판소",
    r"\bICC\b",
    r"해양법",
    r"대륙붕",
    r"조약",
    r"범죄학",
    r"차별적\s*접촉",
    r"차별적\s*강화",
    r"재통합적\s*수치심",
    r"학자",
    r"이론",
    r"젠더폭력",
    r"데이트강간",
    r"리벤지포르노",
    r"학교폭력",
]

_WEAK_ELECTION_SIGNALS = [
    r"선거운동",
    r"후보자",
    r"비례대표",
    r"선거공보",
    r"선거벽보",
]


def _strong_out_of_scope_hit(text: str) -> str | None:
    t = text or ""
    for pat in _STRONG_OUT_OF_SCOPE_PATTERNS:
        if re.search(pat, t):
            return pat
    return None


def _is_out_of_scope(text: str) -> bool:
    hit = _strong_out_of_scope_hit(text)
    return bool(hit)


def _has_out_of_scope_token_anywhere(
    tags_raw: list[str], rule_summary: str, elimination: list[str]
) -> bool:
    if any(str(t).strip().upper() == "OUT_OF_SCOPE" for t in (tags_raw or [])):
        return True
    merged = (rule_summary or "") + "\n" + "\n".join(elimination or [])
    return "OUT_OF_SCOPE" in merged


_EXPLICIT_NON_ALLOWED_LAW_NAMES = [
    "변호사법",
    "경찰관 직무집행법",
    "경찰관직무집행법",
    "경비업법",
    "민법",
    "민사소송법",
    "상법",
    "행정절차법",
    "행정소송법",
    "근로기준법",
]


def _mentions_explicit_non_allowed_law(text: str) -> str | None:
    t = text or ""
    for name in _EXPLICIT_NON_ALLOWED_LAW_NAMES:
        if name in t:
            return name
    return None


_ARTICLE_ANCHOR_RE = re.compile(
    r"(헌법|형법|형사소송법|형소법)\s*제\s*(\d+)\s*조(?:\s*의\s*(\d+))?"
)


def _extract_law_article(text: str) -> tuple[str | None, str | None]:
    t = text or ""
    m = _ARTICLE_ANCHOR_RE.search(t)
    if not m:
        return None, None

    law_raw = m.group(1)
    art_main = m.group(2)
    art_sub = m.group(3)

    law = _DOMAIN_ALIASES.get(law_raw.replace(" ", ""), law_raw)
    if law not in _ALLOWED_DOMAINS:
        return None, None

    if art_sub:
        return law, f"{art_main}-{art_sub}"
    return law, art_main


_BARE_ARTICLE_RE = re.compile(r"제\s*\d+\s*조(?:\s*의\s*\d+)?")


def _second_stage_reject_reason(
    *,
    tags_raw: list[str],
    rule_summary: str,
    elimination: list[str],
    scope_text: str,
) -> tuple[str | None, dict[str, Any]]:
    merged = (rule_summary or "") + "\n" + "\n".join(elimination or [])
    scope = scope_text or merged

    if _has_out_of_scope_token_anywhere(
        tags_raw, rule_summary, elimination
    ) and _is_out_of_scope(scope):
        return "reject:postfilter_out_of_scope_verified", {
            "tags": tags_raw,
            "summary_head": rule_summary[:200],
        }

    hit_law = _mentions_explicit_non_allowed_law(scope)
    if hit_law:
        return "reject:postfilter_explicit_non_allowed_law", {
            "hit": hit_law,
            "summary_head": rule_summary[:200],
        }

    if _BARE_ARTICLE_RE.search(scope):
        law, article = _extract_law_article(scope)
        if not law or not article:
            return "reject:postfilter_article_unanchored", {
                "summary_head": rule_summary[:200]
            }

    return None, {}


def _low_quality_reason(payload: dict[str, Any], *, min_summary_len: int = 150) -> str | None:
    summary = str(payload.get("rule_summary", "") or "").strip()

    if len(summary) < min_summary_len:
        return "low_quality:summary_too_short"
    if len(summary) > 1200:
        return "low_quality:summary_too_long"
    if re.search(r"[甲乙丙丁戊己庚辛壬癸]", summary):
        return "low_quality:hanja_names_present"

    elimination = payload.get("elimination_clues", [])
    if not isinstance(elimination, list) or len(elimination) == 0:
        return "low_quality:elimination_missing"

    short_cnt = 0
    valid_cnt = 0
    for e in elimination:
        s = str(e or "").strip()
        if not s:
            continue
        if len(s) < 20:
            short_cnt += 1
        else:
            valid_cnt += 1

    if valid_cnt == 0:
        return "low_quality:elimination_all_too_short"
    if short_cnt >= max(2, len(elimination) - 1):
        return "low_quality:elimination_mostly_too_short"

    return None


def _build_rewrite_prompt(*, qblock: str, raw_json: dict[str, Any]) -> str:
    raw_dump = json.dumps(raw_json, ensure_ascii=False)

    return f"""
당신은 대한민국 법률 전문가(형법, 형사소송법, 헌법)입니다.
아래는 어떤 문제로부터 생성된 Rule Card 초안(JSON)입니다. 현재 rule_summary가 너무 짧아 검색 품질이 떨어집니다.
초안을 바탕으로 rule_summary를 반드시 확장/구체화하여 JSON을 다시 작성하세요.

[입력 문제]
{qblock}

[초안 JSON]
{raw_dump}

[리라이트 지시사항]
1. rule_summary는 최소 6문장, 분량은 220~500자로 작성하세요.
2. rule_summary에는 반드시 아래 요소를 포함하세요:
   - (요건/조건) 최소 1문장
   - (효과/결론) 최소 1문장
   - (예외/한계/주의) 최소 1문장
3. 구체적 인물(甲/乙 등), 날짜, 장소는 포함하지 마세요.
4. elimination_clues는 너무 짧지 않게(각 25자 이상 권장) 유지/보강하세요.
5. issue_tags 첫 항목은 반드시 ["형법" | "형사소송법" | "헌법"] 중 하나여야 합니다.
6. 형법/형사소송법/헌법 범위를 벗어나는 문제라면 issue_tags 첫 항목에 반드시 "OUT_OF_SCOPE"를 넣으세요.
7. 반드시 아래 JSON 포맷으로만 출력하세요(마크다운 금지).

{{
  "issue_tags": ["형법|형사소송법|헌법|OUT_OF_SCOPE", "핵심키워드1", "핵심키워드2"],
  "rule_summary": "확장된 핵심 법리 요약(최소 6문장, 220~500자)",
  "elimination_clues": ["오답 선지 1이 틀린 법리적 이유", "오답 선지 2가 틀린 법리적 이유"]
}}
""".strip()


def _clean_question_for_query(q: str) -> str:
    q = (q or "").strip()
    q = re.sub(r"\[.*?\]", " ", q)
    q = re.sub(r"\(.*?\)", " ", q)
    q = re.sub(r"(다음|아래)\s*중\s*", " ", q)
    q = re.sub(r"(옳은|틀린)\s*것(은|을)\s*고르시오\.?", " ", q)
    q = re.sub(r"(가장)\s*(적절한|타당한)\s*것(은|을)\s*고르시오\.?", " ", q)
    q = re.sub(r"설명(으로)?\s*(옳은|틀린)\s*것(은|을)\s*고르시오\.?", " ", q)
    q = re.sub(r"\s+", " ", q).strip()
    return q


def _derive_canonical_queries(question: str) -> list[str]:
    base = _clean_question_for_query(question)
    queries: list[str] = []
    if base and len(base) >= 8:
        queries.append(base)
    if base and len(base) > 80:
        queries.append(base[:80].rstrip())
    uniq: list[str] = []
    seen: set[str] = set()
    for qq in queries:
        if qq not in seen:
            uniq.append(qq)
            seen.add(qq)
    return uniq


def _build_prompt(qblock: str) -> str:
    return f"""
당신은 대한민국 법률 전문가(형법, 형사소송법, 헌법)입니다.
주어진 문제(Question)와 정답(Answer)을 분석하여, 검색 엔진이 정답을 찾을 때 사용할 '핵심 법리(Rule Card)'를 작성하세요.

[입력 문제]
{qblock}

[지시사항]
1. 일반화 필수: 구체적 인물(甲, 乙 등)·날짜·장소는 제거하고, '피고인', '피해자', '공무원' 등 법률 용어로 일반화하세요.
2. 과도한 일반화 금지: 확실하지 않거나 근거가 불명확한 예외/확장을 창작하지 마세요. 이 문제에 적용된 법리 범위 내에서만 서술하세요.
3. 법리 요약: 핵심 결론과 판단기준(요건/효과)을 3~5문장으로 명확히 작성하세요. 가능하면 '원칙적으로 ~. 다만 ~한 경우 예외.' 형태를 사용하세요.
4. 오답 분석: 오답 선지가 틀린 이유를 법리적으로 구체적으로 적으세요(짧은 감상문 금지).
5. 태그: issue_tags 첫 항목은 반드시 아래 3개 중 하나로 작성하세요: ["형법" | "형사소송법" | "헌법"]
   - 만약 입력 문제가 이 3개 범위를 벗어나면 issue_tags 첫 항목에 반드시 "OUT_OF_SCOPE"를 넣으세요.
6. JSON 출력: 반드시 아래 포맷의 JSON으로만 응답하세요.

{{
  "issue_tags": ["형법|형사소송법|헌법|OUT_OF_SCOPE", "핵심키워드1", "핵심키워드2"],
  "rule_summary": "판례/법리의 핵심 요약(일반화된 문장). 구체적 사실관계(甲, 乙) 포함 금지.",
  "elimination_clues": ["오답 선지 1이 틀린 법리적 이유", "오답 선지 2가 틀린 법리적 이유"]
}}
""".strip()


@retry(
    retry=retry_if_exception_type(Exception),
    stop=stop_after_attempt(5),
    wait=wait_exponential(multiplier=2, min=5, max=60),
)
def _call_llm(client: OpenAI, prompt: str) -> str:
    res = client.chat.completions.create(
        model="gpt-4o-mini",
        messages=[
            {
                "role": "system",
                "content": "You are a helpful legal assistant. Output valid JSON only.",
            },
            {"role": "user", "content": prompt},
        ],
        temperature=0.0,
        response_format={"type": "json_object"},
    )
    return res.choices[0].message.content or "{}"


def main() -> None:
    parser = argparse.ArgumentParser(description="Generate Rule Cards from train.csv")
    parser.add_argument("--train", default="data/train.csv", help="Path to train.csv")
    parser.add_argument(
        "--out", default="artifacts/rule_cards.jsonl", help="Output file path"
    )
    parser.add_argument(
        "--reject_log",
        default="artifacts/rule_cards_rejected.jsonl",
        help="Rejected log JSONL",
    )
    parser.add_argument(
        "--limit", type=int, default=0, help="Number of items to process (0=all)"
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
        print("Error: OPENAI_API_KEY가 없습니다.")
        return

    client = OpenAI(api_key=api_key)

    train_path = Path(args.train)
    out_path = Path(args.out)
    rej_path = Path(args.reject_log)
    _ensure_dir(out_path.parent)
    _ensure_dir(rej_path.parent)

    if not train_path.exists():
        print(f"Error: 데이터 파일을 찾을 수 없습니다: {train_path}")
        return

    with open(train_path, encoding="utf-8") as f:
        reader = csv.DictReader(f)
        rows = list(reader)

    target_rows = rows if args.limit <= 0 else rows[: args.limit]
    print(f"Rule Card 생성 시작: {len(target_rows)}개 (전체: {len(rows)}개)")

    kept = 0
    rejected = 0
    reason_counts: dict[str, int] = {}

    def _count(reason: str) -> None:
        reason_counts[reason] = reason_counts.get(reason, 0) + 1

    with (
        out_path.open("w", encoding="utf-8") as out_f,
        rej_path.open("w", encoding="utf-8") as rej_f,
    ):
        for i, row in enumerate(tqdm(target_rows, desc="Processing")):
            doc_id = _mk_doc_id(i)
            try:
                q = (row.get("question", "") or "").strip()
                ans = (row.get("answer", "") or "").strip()

                choices_text = ""
                for k in ["A", "B", "C", "D"]:
                    val = (row.get(k, "") or "").strip()
                    choices_text += f"{k}. {val}\n"

                qblock = f"[Question] {q}\n[Choices]\n{choices_text}[Answer] {ans}"

                prompt = _build_prompt(qblock)
                raw = _call_llm(client, prompt)
                payload = _try_parse_json(raw)
                if payload is None:
                    rejected += 1
                    reason = "reject:json_parse_failed"
                    _count(reason)
                    _write_reject(
                        rej_f,
                        doc_id=doc_id,
                        reason=reason,
                        extra={"raw_head": raw[:200]},
                    )
                    continue

                tags_raw = _normalize_tags(payload.get("issue_tags"))
                rule_summary = str(payload.get("rule_summary", "") or "").strip()
                elimination = payload.get("elimination_clues", [])
                if not isinstance(elimination, list):
                    elimination = []
                elimination_strs = [
                    str(e).strip() for e in elimination if str(e).strip()
                ]

                merged_for_scope = (
                    q
                    + "\n"
                    + choices_text
                    + "\n"
                    + rule_summary
                    + "\n"
                    + "\n".join(elimination_strs)
                )

                model_oos = bool(tags_raw and tags_raw[0] == "OUT_OF_SCOPE")
                if model_oos and _is_out_of_scope(merged_for_scope):
                    rejected += 1
                    reason = "reject:out_of_scope_model_flag_verified"
                    _count(reason)
                    _write_reject(
                        rej_f,
                        doc_id=doc_id,
                        reason=reason,
                        extra={"tags": tags_raw, "summary_head": rule_summary[:200]},
                    )
                    continue

                if _is_out_of_scope(merged_for_scope):
                    rejected += 1
                    reason = "reject:out_of_scope_not_3laws"
                    _count(reason)
                    _write_reject(
                        rej_f,
                        doc_id=doc_id,
                        reason=reason,
                        extra={"tags": tags_raw, "summary_head": rule_summary[:200]},
                    )
                    continue

                merged_text_for_domain = (
                    rule_summary + "\n" + "\n".join(elimination_strs)
                )
                if _is_domain_contaminated(merged_text_for_domain):
                    rejected += 1
                    reason = "reject:domain_contamination_non_law"
                    _count(reason)
                    _write_reject(
                        rej_f,
                        doc_id=doc_id,
                        reason=reason,
                        extra={"tags": tags_raw, "summary_head": rule_summary[:200]},
                    )
                    continue

                lq_reason = _low_quality_reason(payload)
                if lq_reason == "low_quality:summary_too_short":
                    rewrite_prompt = _build_rewrite_prompt(
                        qblock=qblock, raw_json=payload
                    )
                    raw2 = _call_llm(client, rewrite_prompt)
                    payload2 = _try_parse_json(raw2)

                    if payload2 is None:
                        rejected += 1
                        reason = "reject:rewrite_json_parse_failed"
                        _count(reason)
                        _write_reject(
                            rej_f,
                            doc_id=doc_id,
                            reason=reason,
                            extra={"raw_head": raw2[:200]},
                        )
                        continue

                    payload = payload2
                    tags_raw = _normalize_tags(payload.get("issue_tags"))
                    rule_summary = str(payload.get("rule_summary", "") or "").strip()
                    elimination = payload.get("elimination_clues", [])
                    if not isinstance(elimination, list):
                        elimination = []
                    elimination_strs = [
                        str(e).strip() for e in elimination if str(e).strip()
                    ]

                    merged_for_scope = (
                        q
                        + "\n"
                        + choices_text
                        + "\n"
                        + rule_summary
                        + "\n"
                        + "\n".join(elimination_strs)
                    )

                    model_oos2 = bool(tags_raw and tags_raw[0] == "OUT_OF_SCOPE")
                    if model_oos2 and _is_out_of_scope(merged_for_scope):
                        rejected += 1
                        reason = "reject:out_of_scope_model_flag_verified:after_rewrite"
                        _count(reason)
                        _write_reject(
                            rej_f,
                            doc_id=doc_id,
                            reason=reason,
                            extra={
                                "tags": tags_raw,
                                "summary_head": rule_summary[:200],
                            },
                        )
                        continue

                    if _is_out_of_scope(merged_for_scope):
                        rejected += 1
                        reason = "reject:out_of_scope_not_3laws:after_rewrite"
                        _count(reason)
                        _write_reject(
                            rej_f,
                            doc_id=doc_id,
                            reason=reason,
                            extra={
                                "tags": tags_raw,
                                "summary_head": rule_summary[:200],
                            },
                        )
                        continue

                    merged_text_for_domain = (
                        rule_summary + "\n" + "\n".join(elimination_strs)
                    )
                    if _is_domain_contaminated(merged_text_for_domain):
                        rejected += 1
                        reason = "reject:domain_contamination_non_law:after_rewrite"
                        _count(reason)
                        _write_reject(
                            rej_f,
                            doc_id=doc_id,
                            reason=reason,
                            extra={
                                "tags": tags_raw,
                                "summary_head": rule_summary[:200],
                            },
                        )
                        continue

                lq_reason = _low_quality_reason(payload)
                if lq_reason:
                    rejected += 1
                    reason = f"reject:{lq_reason}"
                    _count(reason)
                    _write_reject(
                        rej_f,
                        doc_id=doc_id,
                        reason=reason,
                        extra={"tags": tags_raw, "summary_head": rule_summary[:200]},
                    )
                    continue

                if _is_normatively_thin(rule_summary, elimination_strs):
                    rejected += 1
                    reason = "reject:gate_normatively_thin"
                    _count(reason)
                    _write_reject(
                        rej_f,
                        doc_id=doc_id,
                        reason=reason,
                        extra={"tags": tags_raw, "summary_head": rule_summary[:200]},
                    )
                    continue

                domain_hint = _pick_and_normalize_domain(tags_raw)
                if _elimination_is_unreasoned(
                    elimination_strs, domain_hint=domain_hint
                ):
                    rejected += 1
                    reason = "reject:gate_elimination_unreasoned"
                    _count(reason)
                    _write_reject(
                        rej_f,
                        doc_id=doc_id,
                        reason=reason,
                        extra={"tags": tags_raw, "summary_head": rule_summary[:200]},
                    )
                    continue

                post_reason, post_extra = _second_stage_reject_reason(
                    tags_raw=tags_raw,
                    rule_summary=rule_summary,
                    elimination=elimination_strs,
                    scope_text=merged_for_scope,
                )
                if post_reason:
                    rejected += 1
                    _count(post_reason)
                    _write_reject(
                        rej_f, doc_id=doc_id, reason=post_reason, extra=post_extra
                    )
                    continue

                tags = _repair_tags_with_keywords(
                    tags_raw, rule_summary=rule_summary, elimination=elimination_strs
                )
                if not tags:
                    rejected += 1
                    reason = "reject:domain_not_in_allowlist_or_uninferable"
                    _count(reason)
                    _write_reject(
                        rej_f,
                        doc_id=doc_id,
                        reason=reason,
                        extra={"tags": tags_raw, "summary_head": rule_summary[:200]},
                    )
                    continue

                canonical = _derive_canonical_queries(q)
                law, article = _extract_law_article(merged_for_scope)

                # -------------------------------------------------------------
                # [FIX]: law extraction fallback
                # 조문 번호(제N조)가 없어서 regex가 실패하면, 도메인 태그(tags[0])를 law로 사용
                # -------------------------------------------------------------
                if not law and tags:
                    law = tags[0]
                # -------------------------------------------------------------

                text_parts = [
                    f"# Rule Summary\n{rule_summary}",
                    f"\n# Issue Tags\n{', '.join(tags)}",
                ]
                if elimination_strs:
                    text_parts.append(
                        "\n# Elimination Clues\n"
                        + "\n".join(f"- {e}" for e in elimination_strs)
                    )
                if canonical:
                    text_parts.append(
                        "\n# Canonical Queries\n"
                        + "\n".join(f"- {c}" for c in canonical)
                    )

                full_text = "\n".join(text_parts)

                try:
                    doc = CorpusDoc(
                        doc_id=doc_id,
                        type="rule_card",
                        text=full_text,
                        tags=tags,
                        source="train.csv",
                        created_at=_now_iso(),
                        version="v1",
                        law=law,
                        article=article,
                    )
                except TypeError:
                    doc = CorpusDoc(
                        doc_id=doc_id,
                        type="rule_card",
                        text=full_text,
                        tags=tags,
                        source="train.csv",
                        created_at=_now_iso(),
                        version="v1",
                    )

                out_f.write(doc.model_dump_json(ensure_ascii=False) + "\n")
                kept += 1

            except Exception as e:
                rejected += 1
                reason = "reject:exception"
                _count(reason)
                _write_reject(
                    rej_f, doc_id=doc_id, reason=reason, extra={"error": str(e)[:300]}
                )
                continue

    print(f"완료, 저장된 경로: {out_path}")
    print(f"반려 로그: {rej_path}")
    print(f"총 {len(target_rows)}개 중 {kept}개 생성, {rejected}개 반려.")
    if reason_counts:
        print("\n[반려 사유 집계]")
        for k, v in sorted(reason_counts.items(), key=lambda x: (-x[1], x[0])):
            print(f"- {k}: {v}")


if __name__ == "__main__":
    main()