#!/usr/bin/env python3
# Rewrites a ledger written by older builds: one short entry per issue, with the same rules as
# src/common/issue_ledger.cpp. Called by scripts/issues.sh compact.   ledger_compact.py <in> <out>
import json
import re
import sys


def shape(s):
    s = re.sub(r"'[^']*'|\"[^\"]*\"", "''", s or "")
    return re.sub(r"\d+", "0", s)[:512]


def clip(s, limit):
    return s if len(s) <= limit else s[:limit] + f"...[{len(s) - limit} bytes cut]"


def too_small(entry):
    # Same rule as PhysicalOperator: an error on fewer than 10,000 rows is noise.
    detail = entry.get("detail") or {}
    try:
        return max(float(detail.get("estimated", 0)), float(detail.get("actual", 0))) < 10000
    except (TypeError, ValueError):
        return False


seen = set()
kept = total = 0
with open(sys.argv[1], errors="replace") as src, open(sys.argv[2], "w") as out:
    for line in src:
        total += 1
        try:
            entry = json.loads(line)
        except ValueError:
            continue
        kind = entry.get("kind")
        if kind == "cardinality_error" and too_small(entry):
            continue
        where = entry.get("where", "")
        query = entry.get("query", "")
        by_shape = kind in ("cardinality_error", "cpu_fallback")
        key = (kind, shape(where) if by_shape else where, shape(query) if by_shape else query)
        if key in seen:
            continue
        seen.add(key)
        for field in ("query", "parameters", "data"):
            entry[field] = clip(entry.get(field) or "", 2048)
        if isinstance(entry.get("detail"), dict):
            entry["detail"] = {k: clip(str(v), 4096) for k, v in entry["detail"].items()}
        out.write(json.dumps(entry, ensure_ascii=False, separators=(",", ":")) + "\n")
        kept += 1
print(f"kept {kept} of {total} entries")
