# scripts/qa/tmp_top10_wiped_laws_v2.py
# Usage:
#   uv run python scripts/qa/tmp_top10_wiped_laws_v2.py artifacts/debug.ndjson

import json
import re
import sys
from collections import Counter
from typing import Any

# 1) 법령명 후보 추출: 괄호(「」/『』) + 문장 내 패턴
LAW_BRACKET_RE = re.compile(r"[「『](.+?)[」』]")

# "화재예방, 소방시설 설치·유지 및 안전관리에 관한 법률" 같은 긴 이름도 잡고,
# "A경비법인" 같은 오탐을 막기 위해 '한글로 시작'하도록 제한
LAW_PHRASE_RE = re.compile(
    r"(?:^|[\s\(\[\{<\"'“”‘’])"
    r"([가-힣][가-힣0-9·,ㆍ･\-\s]{1,90}?"
    r"(?:법률|기본법|특별법|법)"
    r"(?:\s*시행령|\s*시행규칙)?)"
    r"(?=$|[\s\)\]\}>\"'“”‘’\.,;:])"
)

# 2) 오탐 제거(필요하면 더 추가)
BLACKLIST_EXACT = {
    "방법", "기법", "문법", "용법", "수법", "요법", "해결법", "접근법", "활용법", "사용법", "운용법",
    "공부법", "암기법", "학습법", "기출풀이법",
}
# "위법/불법" 같은 일반 단어가 섞인 경우 법률명으로 보지 않기
BAD_CONTAINS = ("위법", "불법", "적법", "합법")

def norm(s: str) -> str:
    s = (s or "").strip()
    s = re.sub(r"\s+", " ", s)
    # 끝 구두점 정리
    s = s.strip(" .,;:·")
    return s

def looks_like_law(name: str) -> bool:
    name = norm(name)
    if not name or len(name) < 2:
        return False
    if name in BLACKLIST_EXACT:
        return False
    # suffix 체크
    if not (name.endswith("법") or name.endswith("법률") or name.endswith("기본법") or name.endswith("특별법")
            or name.endswith("법 시행령") or name.endswith("법 시행규칙")
            or name.endswith("법률 시행령") or name.endswith("법률 시행규칙")
            or name.endswith("기본법 시행령") or name.endswith("기본법 시행규칙")
            or name.endswith("특별법 시행령") or name.endswith("특별법 시행규칙")):
        return False
    # "부작위위법" 같은 케이스 제거: '위법/불법/적법/합법' 포함이면 법률명일 확률 낮음
    if any(x in name for x in BAD_CONTAINS):
        return False
    return True

def extract_laws(text: str) -> list[str]:
    text = text or ""
    cands = []

    for m in LAW_BRACKET_RE.finditer(text):
        inner = norm(m.group(1))
        if looks_like_law(inner):
            cands.append(inner)

    for m in LAW_PHRASE_RE.finditer(text):
        nm = norm(m.group(1))
        if looks_like_law(nm):
            cands.append(nm)

    out = []
    seen = set()
    for nm in cands:
        if nm not in seen:
            out.append(nm); seen.add(nm)

        # 시행령/시행규칙이면 모법도 같이 카운트
        if nm.endswith(" 시행령"):
            base = nm[:-len(" 시행령")].strip()
            if looks_like_law(base) and base not in seen:
                out.append(base); seen.add(base)
        if nm.endswith(" 시행규칙"):
            base = nm[:-len(" 시행규칙")].strip()
            if looks_like_law(base) and base not in seen:
                out.append(base); seen.add(base)

    return out

def is_context_wiped(o: dict[str, Any]) -> bool:
    """
    debug 구조 차이를 흡수:
    - retrieve.context_wiped (infer.py)
    - top-level context_wiped (혹시 다른 스키마)
    - route/overlap_policy가 wipe를 의미하는 경우까지 포함
    """
    r = o.get("retrieve", {}) or {}
    if "context_wiped" in r:
        return bool(r.get("context_wiped"))
    if "context_wiped" in o:
        return bool(o.get("context_wiped"))

    # fallback: route가 applied면 사실상 context empty로 간주하는 구현도 있음
    route = r.get("route", {}) or {}
    if bool(route.get("applied")) and route.get("mode") in ("missing_law", "ood"):
        return True

    ov = r.get("overlap_policy", {}) or {}
    if bool(ov.get("context_wiped")):
        return True

    return False

def main():
    if len(sys.argv) < 2:
        print("Usage: uv run python scripts/qa/tmp_top10_wiped_laws_v2.py artifacts/debug.ndjson")
        sys.exit(1)

    p = sys.argv[1]
    cnt = Counter()
    wiped = 0

    # sanity counters: 어떤 필드가 실제로 살아있는지 바로 보이게
    wiped_by_retrieve_field = 0
    wiped_by_top_field = 0

    with open(p, encoding="utf-8") as f:
        for line in f:
            o = json.loads(line)

            r = o.get("retrieve", {}) or {}
            if bool(r.get("context_wiped")):
                wiped_by_retrieve_field += 1
            if bool(o.get("context_wiped")):
                wiped_by_top_field += 1

            if not is_context_wiped(o):
                continue

            wiped += 1
            q = o.get("question", "") or ""
            c = o.get("choices", "") or ""
            txt = f"{q}\n{c}"
            for law in extract_laws(txt):
                cnt[law] += 1

    print(f"total_context_wiped: {wiped}")
    print(f"(sanity) wiped_by_retrieve.context_wiped: {wiped_by_retrieve_field}")
    print(f"(sanity) wiped_by_top_level.context_wiped: {wiped_by_top_field}")
    print("Top10 laws in context_wiped questions:")
    for law, n in cnt.most_common(10):
        print(f"{n:>3}  {law}")

if __name__ == "__main__":
    main()