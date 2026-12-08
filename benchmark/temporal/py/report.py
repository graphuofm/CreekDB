#!/usr/bin/env python3
"""Summarises <dir>/*.tsv of a tbench run into <dir>/REPORT.md. Only verified lines count in a summary; every comparison
names both systems. Lines of phase smoke are refused unless --allow-smoke (their timings are not results).
  report.py <dir> [--allow-smoke]
"""
import csv, glob, math, os, sys, collections

d = sys.argv[1]
allow = "--allow-smoke" in sys.argv
rows = []
for f in sorted(glob.glob(d + "/*.tsv")):
    if os.path.basename(f).startswith("summary"):
        continue
    with open(f, newline="") as h:
        for r in csv.DictReader(h, delimiter="\t", quoting=csv.QUOTE_NONE):
            r["file"] = os.path.basename(f)
            rows.append(r)
if not allow:
    rows = [r for r in rows if r["phase"] == "final"]


def num(x):
    try:
        v = float(x)
        return v
    except (TypeError, ValueError):
        return None


def geo(v):
    v = [x for x in v if x and x > 0]
    return math.exp(sum(math.log(x) for x in v) / len(v)) if v else None


def fm(x, p=2):
    return "-" if x is None else f"{x:,.{p}f}"


def verified(r):
    return r["verdict"].startswith("verified")


out = []
out.append("# Temporal benchmarks: results\n")
out.append(f"From {d}. Phase: {'final' if not allow else 'including smoke'}. `verified` lines had their answers compared before timing; "
           "anything else does not count in a summary. Speedup = baseline time / ours, or ours qps / baseline qps; below 1 means we lose.\n")
by = collections.defaultdict(list)
for r in rows:
    by[r["row"]].append(r)


def load_table(rs):
    """Load seen during the row's measurements."""
    u = [num(r["gpu_util_mean"]) for r in rs if num(r["gpu_util_mean"]) is not None]
    mx = [num(r["gpu_util_max"]) for r in rs if num(r["gpu_util_max"]) is not None]
    mem = [num(r["gpu_mem_max_mib"]) for r in rs if num(r["gpu_mem_max_mib"]) is not None]
    procs = [num(r["gpu_procs"]) for r in rs if num(r["gpu_procs"]) is not None]
    cpu = [num(r["cpu_load"]) for r in rs if num(r["cpu_load"]) is not None]
    others = collections.Counter(p.split(",")[0] for r in rs for p in (r["other_gpu_procs"] or "").split(";") if p)
    return (f"GPU util mean {fm(sum(u) / len(u), 0) if u else '-'}%, max {fm(max(mx), 0) if mx else '-'}%; "
            f"GPU memory max {fm(max(mem), 0) if mem else '-'} MiB; compute processes max {fm(max(procs), 0) if procs else '-'}; "
            f"other PIDs on the GPU {sorted(others) if others else 'none'}; CPU load max {fm(max(cpu), 1) if cpu else '-'}")


# Pairs: one system against another on the same case.
def pair(rs, ours, base, key=("dataset", "case", "n"), use="time"):
    b = {tuple(r[k] for k in key): r for r in rs if r["system"] == base}
    res = []
    for r in rs:
        if r["system"] != ours or not verified(r):
            continue
        k = tuple(r[x] for x in key)
        if k in b:
            if use == "time":
                x, y = num(b[k]["median_ms"]), num(r["median_ms"])
                sp = x / y if x and y else None
            else:
                x, y = num(r["qps"]), num(b[k]["qps"])
                sp = x / y if x and y else None
            res.append((r, b[k], sp))
    return res


for row in sorted(by):
    rs = by[row]
    v = [r for r in rs if r["system"].startswith("ours") and verified(r)]
    bad = [r for r in rs if r["system"].startswith("ours") and r["verdict"].startswith("MISMATCH")]
    failed = [r for r in rs if r["system"].startswith("ours") and r["verdict"].startswith("failed")]
    other = [r for r in rs if r["system"].startswith("ours") and not verified(r) and r not in bad and r not in failed]
    out.append(f"\n## {row}\n")
    out.append(f"Ours: {len(v)} verified lines, {len(bad)} mismatches, {len(failed)} failed, {len(other)} other (not counted).")
    out.append("Load during the row: " + load_table(rs) + ".\n")
    for r in bad + failed + other:
        out.append(f"- {r['dataset']} {r['case']} n={r['n']} {r['system']}: {r['verdict'][:220]}")
    systems = sorted({r["system"] for r in rs})
    ours_sys = [s for s in systems if s.startswith("ours")]
    bases = [s for s in systems if not s.startswith("ours")]
    usage = "qps" if row in ("BM-21", "BM-22", "BM-T07", "BM-T06", "BM-20") else "time"
    if row in ("BM-T08",):
        usage = "qps"
    out.append("\n| ours | baseline | compared (verified) | geomean speedup | ours loses |\n|---|---|---|---|---|")
    for o in ours_sys:
        for b in bases:
            p = [x for x in pair(rs, o, b, use=usage) if x[2]]
            if p:
                lost = sum(1 for x in p if x[2] < 1)
                out.append(f"| {o} | {b} | {len(p)} | {fm(geo([x[2] for x in p]))}x | {lost} |")
    # Every line where we lose.
    losses = []
    for o in ours_sys:
        for b in bases:
            for r, base, sp in pair(rs, o, b, use=usage):
                if sp and sp < 1:
                    losses.append((sp, r, base))
    if losses:
        out.append("\nLosses (ours slower):\n\n| dataset | case | n | ours | baseline | ours | baseline | ratio |\n|---|---|---|---|---|---|---|---|")
        for sp, r, b in sorted(losses, key=lambda x: x[0])[:60]:
            a, c = (r["qps"], b["qps"]) if usage == "qps" else (r["median_ms"], b["median_ms"])
            unit = " /s" if usage == "qps" else " ms"
            out.append(f"| {r['dataset']} | {r['case']} | {r['n']} | {r['system']} | {b['system']} | {fm(num(a))}{unit} | {fm(num(c))}{unit} | {sp:.3f} |")
        if len(losses) > 60:
            out.append(f"\n... and {len(losses) - 60} more; see the TSV.")
    if row == "BM-21":
        # Curves and the batch size where a batch beats the COST baseline.
        out.append("\nBatch curves (queries/s; COST = best of the strategies at that N, one thread):\n")
        cases = sorted({(r["dataset"], r["case"]) for r in rs})
        for ds, cs in cases:
            sel = [r for r in rs if r["dataset"] == ds and r["case"] == cs]
            batch = sorted([r for r in sel if r["system"] == "ours_batch" and verified(r)], key=lambda r: int(r["n"]))
            one = {r["system"]: r for r in sel if r["n"] == "1" and r["system"] not in ("ours_batch", "cost_bitparallel")}
            def q(s):
                return num(one[s]["qps"]) if s in one else None
            cost_one = max([q(s) or 0 for s in one if s.startswith("cost")] or [0])
            bits = {r["n"]: num(r["qps"]) for r in sel if r["system"] == "cost_bitparallel" and verified(r)}
            out.append(f"\n**{ds} / {cs}**: ours one-by-one {fm(q('ours_one_by_one_call'))}/s, pattern one-by-one {fm(q('ours_one_by_one_pattern'))}/s, reference Cypher one-by-one {fm(q('ref_cypher_one_by_one'))}/s ({one['ref_cypher_one_by_one']['note'][:80] if 'ref_cypher_one_by_one' in one else ''}), COST one-by-one {fm(cost_one)}/s\n")
            out.append("| N | ours batch /s | p50 ms | p99 ms | COST bit-parallel /s | ours / best COST | ours / own one-by-one | ours / reference | rows |\n|---|---|---|---|---|---|---|---|---|")
            cross = None
            for r in batch:
                n = r["n"]
                qp = num(r["qps"])
                best = max(cost_one, bits.get(n) or 0)
                if cross is None and qp and best and qp > best:
                    cross = n
                own = q("ours_one_by_one_call")
                ref = q("ref_cypher_one_by_one")
                out.append(f"| {n} | {fm(qp)} | {fm(num(r['p50_ms']))} | {fm(num(r['p99_ms']))} | {fm(bits.get(n))} | {fm(qp / best if qp and best else None)} | {fm(qp / own if qp and own else None)} | {fm(qp / ref if qp and ref else None)} | {r['rows']} |")
            out.append(f"\nBatch size where ours passes COST: {cross if cross else 'not reached in the sizes measured'}.")
    if row == "BM-20":
        out.append("\nRows/s and bandwidth, batch 65536 (or the largest measured):\n\n| dataset | case | n | rows/s | ms | note |\n|---|---|---|---|---|---|")
        top = {}
        for r in v:
            k = (r["dataset"], r["case"])
            if k not in top or int(r["n"]) > int(top[k]["n"]):
                top[k] = r
        for k, r in sorted(top.items()):
            out.append(f"| {r['dataset']} | {r['case']} | {r['n']} | {fm(num(r['qps']), 0)} | {fm(num(r['median_ms']), 3)} | {r['note'][:60]} |")
    if row in ("BM-T01", "BM-T02", "BM-T03", "BM-T05", "BM-T06", "BM-T07", "BM-T08", "BM-T09", "BM-22"):
        out.append("\nAll lines:\n\n| dataset | case | n | system | verdict | median ms | p99 ms | qps | rows |\n|---|---|---|---|---|---|---|---|---|")
        for r in rs:
            out.append(f"| {r['dataset']} | {r['case']} | {r['n']} | {r['system']} | {r['verdict'][:60]} | {fm(num(r['median_ms']), 3)} | {fm(num(r['p99_ms']), 3)} | {fm(num(r['qps']), 1)} | {r['rows']} |")
pr = os.path.join(d, "progress.txt")
if os.path.exists(pr):
    lines = [l for l in open(pr).read().splitlines() if l.startswith("==")]
    out.append("\n## Limits, skipped and killed rows (progress.txt)\n")
    out += ["- " + l[3:] for l in lines]
g = os.path.join(d, "gradoop_citibike.txt")
if os.path.exists(g):
    out.append("\n## Gradoop on CitiBike (local Flink, CPU only)\n\n```")
    out += [l for l in open(g).read().splitlines() if l.startswith(("RESULT", "RUN", "load"))]
    out.append("```")
    c = os.path.join(d, "gradoop_citibike_check.txt")
    if os.path.exists(c):
        out.append("\nIndependent check (check.py):\n\n```")
        out += open(c).read().splitlines()[-12:]
        out.append("```")
notes = []
for f in sorted(glob.glob(d + "/*.notes.md")):
    notes += open(f).read().splitlines()
if notes:
    out.append("\n## Notes from the runs\n")
    out += ["- " + n for n in notes if n.strip()]
open(os.path.join(d, "REPORT.md"), "w").write("\n".join(out) + "\n")
print("wrote", os.path.join(d, "REPORT.md"), len(rows), "lines")
