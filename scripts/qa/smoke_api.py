import io
import json
import sys
import urllib.parse
import urllib.request
from collections import Counter
from contextlib import suppress
from typing import Any, cast

BASE = "http://127.0.0.1:8000/retrieve"
MODES = ["sparse", "dense", "hybrid"]


def _fetch(url: str) -> dict[str, Any]:
    with urllib.request.urlopen(url) as response:
        if response.status != 200:
            raise RuntimeError(f"HTTP {response.status}")
        data = response.read().decode("utf-8", errors="replace")
        return json.loads(data)


def _build_url(query: str, *, k: int, mode: str) -> str:
    # 공백/긴 쿼리에도 안정적인 인코딩
    encoded_query = urllib.parse.quote_plus(query)
    return f"{BASE}?q={encoded_query}&k={k}&mode={mode}"


def _summarize_hits(hits: list[dict[str, Any]]) -> tuple[Counter[str], Counter[str]]:
    law: Counter[str] = Counter()
    dtype: Counter[str] = Counter()
    for h in hits:
        law[str(h.get("law") or "None")] += 1
        dtype[str(h.get("type") or "None")] += 1
    return law, dtype


def run_one(query: str, expected_law: str | None = None, k: int = 8) -> bool:
    print("=" * 80)
    print(f"Q: {query}")
    ok = True

    for mode in MODES:
        url = _build_url(query, k=k, mode=mode)
        try:
            res = _fetch(url)
        except Exception as e:
            print(f"[{mode}] FAIL: {e}")
            ok = False
            continue

        hits = res.get("hits")
        if not isinstance(hits, list):
            print(f"[{mode}] FAIL: invalid hits type={type(hits)}")
            ok = False
            continue

        # 리스트 내부 요소가 dict인지 보장 (타입 안정성 확보)
        valid_hits: list[dict[str, Any]] = [h for h in hits if isinstance(h, dict)]
        laws, types = _summarize_hits(valid_hits)

        top3 = valid_hits[:3]
        top3_laws = [str(h.get("law") or "None") for h in top3]
        top3_types = [str(h.get("type") or "None") for h in top3]

        print(f"[{mode}] top3 law={top3_laws} | top3 type={top3_types}")
        print(f"        law_dist={dict(laws)} | type_dist={dict(types)}")

        if expected_law and expected_law not in top3_laws:
            print(f"        !! EXPECTED_LAW_MISS (expected: {expected_law})")
            ok = False

    return ok


def main() -> None:
    # Windows PowerShell 콘솔 UTF-8 출력 깨짐 방지 (ruff SIM105 대응)
    # sys.stdout이 런타임에는 TextIOWrapper이지만, 타입 체커는 TextIO로 볼 수 있음 -> cast로 해결
    if hasattr(sys.stdout, "reconfigure"):
        with suppress(Exception):
            cast(io.TextIOWrapper, sys.stdout).reconfigure(encoding="utf-8")

    # 기본 smoke 세트 (원하면 더 추가)
    tests: list[tuple[str, str | None]] = [
        ("정당방위 요건", "형법"),
        ("긴급피난 성립요건", "형법"),
        ("압수수색 영장 예외", "형사소송법"),
        ("긴급체포 요건", "형사소송법"),
        ("영장주의 헌법상 근거", "헌법"),
        ("과잉금지원칙 판단", "헌법"),
        ("정당", None),  # 다의어/노이즈
        ("영장", None),  # 짧은 키워드
    ]

    # CLI로 단일 쿼리도 가능: python smoke_api.py "살인죄 구성요건"
    if len(sys.argv) > 1:
        q = sys.argv[1]
        ok = run_one(q, expected_law=None, k=8)
        sys.exit(0 if ok else 1)

    all_ok = True
    for q, exp in tests:
        ok = run_one(q, expected_law=exp, k=8)
        all_ok = all_ok and ok

    print("=" * 80)
    print("SMOKE RESULT:", "PASS" if all_ok else "FAIL")
    sys.exit(0 if all_ok else 1)


if __name__ == "__main__":
    main()