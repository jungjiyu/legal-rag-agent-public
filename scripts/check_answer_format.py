import collections
import json
import re

p = "artifacts/debug.ndjson"
ans_re = re.compile(r"^ANSWER\s*:\s*([ABCD])\s*$", re.M)
c = collections.Counter()
bad = []

with open(p, encoding="utf-8") as f:
    for line in f:
        o = json.loads(line)
        raw = o.get("llm", {}).get("raw_output", "") or ""
        if ans_re.search(raw):
            c["fmt_ok"] += 1
        else:
            c["fmt_bad"] += 1
            if len(bad) < 3:
                bad.append(raw[:200])

print(c)
print("bad_samples:", bad)