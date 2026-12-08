#!/usr/bin/env python3
"""Summaries of a benchmark results directory. Only verified queries count: a query that failed, gave a
different answer, or that the reference could not answer appears in the counts of what was not counted,
never in a geometric mean. Writes SUMMARY.md next to the results.

Usage: summarize.py <results dir>"""
import csv, glob, math, os, re, sys

out_dir = sys.argv[1]
lines = []


def num(x):
    try:
        v = float(x)
        return v if v >= 0 else None
    except (TypeError, ValueError):
        return None


def geomean(values):
    values = [v for v in values if v and v > 0]
    return math.exp(sum(math.log(v) for v in values) / len(values)) if values else None


def fmt(v, d=2):
    return "n/a" if v is None else f"{v:.{d}f}"


def rows(path):
    with open(path, newline="", encoding="utf-8", errors="replace") as f:
        header = None
        out = []
        for line in f:
            if line.startswith("#"):
                continue
            fields = line.rstrip("\n").split("\t")
            if header is None:
                header = fields
                continue
            out.append(dict(zip(header, fields + [""] * (len(header) - len(fields)))))
    return out


def gpu_note(rs):
    """The worst GPU state seen in before / after, from strings like '99% 11502MiB 17p load 12.3'."""
    util, mem, procs, load = 0, 0, 0, 0.0
    for r in rs:
        for key in ("gpu_before", "gpu_after"):
            m = re.match(r"(\d+)% (\d+)MiB (\d+)p load ([\d.]+)", r.get(key, ""))
            if m:
                util = max(util, int(m[1]))
                mem = max(mem, int(m[2]))
                procs = max(procs, int(m[3]))
                load = max(load, float(m[4]))
    return f"GPU at most {util}% busy, {mem} MiB in use, {procs} processes; load average up to {load:.1f}"


lines.append(f"# Summary of {os.path.basename(os.path.abspath(out_dir))}\n")
lines.append("Only verified queries are in the means. speedup = reference warm median / ours warm median, ours measured until the result is on the host. Values below 1 mean ours is slower.\n")
for path in sorted(glob.glob(os.path.join(out_dir, "**/*.tsv"), recursive=True)):
    base = os.path.basename(path)
    label = os.path.relpath(path, out_dir)
    if base.endswith(".batch.tsv") or base.endswith(".operators.tsv"):
        continue
    if not os.path.exists(path[:-4] + ".environment.md"):
        continue
    rs = rows(path)
    verified = [r for r in rs if r["verdict"].startswith("verified")]
    empty = [r for r in verified if "empty" in r["verdict"]]
    others = [r for r in rs if not r["verdict"].startswith("verified")]
    ratios = [num(r["speedup"]) for r in verified if num(r["speedup"])]
    nonempty = [num(r["speedup"]) for r in verified if num(r["speedup"]) and "empty" not in r["verdict"]]
    slower = sorted([r for r in verified if (num(r["speedup"]) or 9e9) < 1], key=lambda r: num(r["speedup"]))
    lines.append(f"## {label}\n")
    lines.append(f"- {len(verified)} verified of {len(rs)} ({len(empty)} of them with an empty answer); not counted: {len(others)}")
    lines.append(f"- geometric mean speedup over all verified: {fmt(geomean(ratios))}x; without empty answers: {fmt(geomean(nonempty))}x; slower than the reference: {len(slower)}, of which 10x or more: {sum(1 for r in slower if num(r['speedup']) <= 0.1)}")
    cold = []
    for r in verified:
        rc, oc = num(r.get("ref_cold_ms")), num(r.get("ours_cold_ms"))
        if rc and oc:
            cold.append(rc / oc)
    lines.append(f"- cold (first run after opening the database; OS page cache not dropped): geometric mean speedup {fmt(geomean(cold))}x over {len(cold)}")
    unstable = [r["name"] for r in verified if "one thread" in r["verdict"]]
    if unstable:
        lines.append(f"- verified against the reference with one thread, because its answer with all threads differs: {unstable}")
    lines.append(f"- {gpu_note(rs)}")
    if others:
        lines.append("- not counted:")
        for r in others:
            lines.append(f"  - {r['name']}: {r['verdict'][:200]}")
    if slower:
        lines.append("- slower than the reference (ours ms, reference ms):")
        for r in slower:
            lines.append(f"  - {r['name']}: {r['ours_warm_ms']} vs {r['ref_warm_ms']} ({r['speedup']}x)")
    bp = path[:-4] + ".batch.tsv"
    if os.path.exists(bp):
        br = rows(bp)
        v = [r for r in br if r["verdict"].startswith("verified")]
        lines.append(f"- batches: {len(v)} verified of {len(br)} points")
        lines.append("\n| batch | n | verdict | reference one process ms | reference best ms (config) | ours executeBatch ms | ours one by one ms | speedup vs best | vs one process |")
        lines.append("|---|---|---|---|---|---|---|---|---|")
        for r in br:
            lines.append(f"| {r['name']} | {r['n']} | {r['verdict'][:60]} | {r.get('ref_seq_ms','')} | {r.get('ref_best_ms','')} ({r.get('ref_best_config','')}) | {r.get('ours_batch_ms','')} | {r.get('ours_single_ms','')} | {r.get('speedup_best','')} | {r.get('speedup_seq','')} |")
    lines.append("")

# BM-30: cost model accuracy over the operators of all verified queries.
def rank(values):
    order = sorted(range(len(values)), key=lambda i: values[i])
    ranks = [0.0] * len(values)
    i = 0
    while i < len(order):
        j = i
        while j + 1 < len(order) and values[order[j + 1]] == values[order[i]]:
            j += 1
        for k in range(i, j + 1):
            ranks[order[k]] = (i + j) / 2.0 + 1
        i = j + 1
    return ranks


def spearman(x, y):
    if len(x) < 3:
        return None
    rx, ry = rank(x), rank(y)
    mx, my = sum(rx) / len(rx), sum(ry) / len(ry)
    cov = sum((a - mx) * (b - my) for a, b in zip(rx, ry))
    vx = sum((a - mx) ** 2 for a in rx)
    vy = sum((b - my) ** 2 for b in ry)
    return cov / math.sqrt(vx * vy) if vx > 0 and vy > 0 else None


def quantile(values, q):
    values = sorted(values)
    return values[min(len(values) - 1, int(q * (len(values) - 1) + 0.5))] if values else None


qerrors, est, act, by_op, query_est, query_act, devices = [], [], [], {}, {}, {}, {}
n_queries = set()
for path in glob.glob(os.path.join(out_dir, "**/*.operators.tsv"), recursive=True):
    set_name = os.path.basename(path)[: -len(".operators.tsv")]
    verified = {r["name"] for r in rows(path.replace(".operators.tsv", ".tsv")) if r["verdict"].startswith("verified")}
    for r in rows(path):
        if r["query"] not in verified:
            continue
        key = set_name + "/" + r["query"]
        n_queries.add(key)
        e, a = num(r["est_rows"]), num(r["rows"])
        if e is not None and a is not None:
            q = max(max(e, 1), max(a, 1)) / min(max(e, 1), max(a, 1))
            qerrors.append(q)
            by_op.setdefault(r["name"], []).append(q)
        em, sm = num(r["est_ms"]), num(r["self_ms"])
        if em is not None and sm is not None:
            est.append(em)
            act.append(sm)
            query_est[key] = query_est.get(key, 0) + em
            query_act[key] = query_act.get(key, 0) + sm
        devices.setdefault(r["device"], 0)
        devices[r["device"]] += 1
if qerrors:
    lines.append("## Cost model (BM-30): plans of all verified queries in this directory\n")
    lines.append(f"- {len(n_queries)} queries, {len(qerrors)} operators with a row estimate")
    lines.append(f"- cardinality q-error: median {fmt(quantile(qerrors, .5))}, p90 {fmt(quantile(qerrors, .9))}, p95 {fmt(quantile(qerrors, .95))}, p99 {fmt(quantile(qerrors, .99))}, max {fmt(max(qerrors))}; over 10x: {sum(1 for q in qerrors if q > 10)}")
    lines.append(f"- time, Spearman between estimated and measured ms: operators {fmt(spearman(est, act), 3)} ({len(est)}); whole queries {fmt(spearman(list(query_est.values()), list(query_act.values())), 3)} ({len(query_est)})")
    lines.append(f"- operators by device: {devices}")
    lines.append("\n| operator | n | median q-error | p90 | max |\n|---|---|---|---|---|")
    for name, q in sorted(by_op.items(), key=lambda kv: -quantile(kv[1], 0.9)):
        lines.append(f"| {name} | {len(q)} | {fmt(quantile(q, .5))} | {fmt(quantile(q, .9))} | {fmt(max(q))} |")
    lines.append("")

# BM-10: where the point queries ran.
for path in glob.glob(os.path.join(out_dir, "**/point.operators.tsv"), recursive=True):
    per = {}
    for r in rows(path):
        per.setdefault(r["query"], {}).setdefault(r["device"], 0)
        per[r["query"]][r["device"]] += 1
    lines.append("## Point queries (BM-10): device of each plan's operators\n")
    for q, d in per.items():
        lines.append(f"- {q}: {d}")
    lines.append("")

# BM-06: load.
for path in sorted(glob.glob(os.path.join(out_dir, "**/import_*.tsv"), recursive=True)):
    rs = rows(path)
    lines.append(f"## {os.path.relpath(path, out_dir)}\n")
    by = {}
    for r in rs:
        by.setdefault(r["system"], []).append(r)
    table = {}
    for system, group in by.items():
        ok = [r for r in group if r["verified"] in ("verified", "reference")]
        ms = sorted(num(r["copy_ms"]) for r in ok if num(r["copy_ms"]))
        table[system] = ms[len(ms) // 2] if ms else None
        rss = max((num(r["peak_rss_mib"]) or 0) for r in group) if group else 0
        gpu = max((num(r["peak_gpu_mib"]) or 0) for r in group) if group else 0
        rate = (num(group[0]["rows"]) or 0) * 1000 / table[system] if table[system] else None
        lines.append(f"- {system}: {len(ok)} of {len(group)} runs counted; COPY median {fmt(table[system], 0)} ms, {fmt(rate, 0)} rows/s; peak RSS {rss:.0f} MiB, peak device {gpu:.0f} MiB")
        for r in group:
            if r["verified"] not in ("verified", "reference"):
                lines.append(f"  - run {r['run']}: {r['verified']}: {r.get('note', '')[:600]}")
    if table.get("ours") and table.get("reference"):
        lines.append(f"- speedup: {table['reference'] / table['ours']:.2f}x")
    lines.append(f"- {gpu_note(rs)}")
    lines.append("")

# BM-07: ours, the reference's algo extension, cuGraph alone.
for path in sorted(glob.glob(os.path.join(out_dir, "**/cugraph.tsv"), recursive=True)):
    d = os.path.dirname(path)
    algo = {r["name"]: r for r in rows(os.path.join(d, "algo.tsv"))} if os.path.exists(os.path.join(d, "algo.tsv")) else {}
    cg = {r["algorithm"]: r for r in rows(path)}
    lines.append(f"## Algorithms on {os.path.relpath(d, out_dir)} (warm median ms; the query's roll-up is included for ours and the reference)\n")
    lines.append("| algorithm | verdict | reference | ours | cuGraph alone | ours / cuGraph | check |\n|---|---|---|---|---|---|---|")
    for q, c in [("page_rank_top", "page_rank"), ("wcc_sizes", "wcc"), ("scc_kosaraju_sizes", "scc"), ("kcore_histogram", "k_core"), ("louvain_groups", "louvain")]:
        a = algo.get(q, {})
        b = cg.get(c, {})
        o, base = num(a.get("ours_warm_ms")), num(b.get("algo_ms"))
        lines.append(f"| {q} | {a.get('verdict', 'n/a')[:50]} | {a.get('ref_warm_ms', 'n/a')} | {a.get('ours_warm_ms', 'n/a')} | {b.get('algo_ms', 'n/a')} | {fmt(o / base) if o and base else 'n/a'} | {b.get('check', '')} |")
    q = os.path.join(d, "louvain_quality.txt")
    if os.path.exists(q):
        lines.append("\nModularity of each system's Louvain partition, one formula:\n")
        for l in open(q):
            lines.append("- " + l.strip())
    lines.append("")

# BM-08: recall against throughput.
for path in sorted(glob.glob(os.path.join(out_dir, "**/ann.tsv"), recursive=True)):
    lines.append(f"## {os.path.relpath(path, out_dir)}\n")
    with open(path, encoding="utf-8") as f:
        for line in f:
            if line.startswith("#"):
                lines.append("- " + line[1:].strip())
    rs = rows(path)
    lines.append("\n| system | mode | efs | recall@k | QPS | note |\n|---|---|---|---|---|---|")
    for r in rs:
        lines.append(f"| {r['system']} | {r['mode']} | {r['efs']} | {r['recall']} | {r['qps']} | {r['note'][:100]} |")
    lines.append(f"\n- {gpu_note(rs)}\n")

# BM-40: latency against throughput.
for path in sorted(glob.glob(os.path.join(out_dir, "**/agent_replay.tsv"), recursive=True)):
    lines.append(f"## {os.path.relpath(path, out_dir)}\n")
    with open(path, encoding="utf-8") as f:
        for line in f:
            if line.startswith("#"):
                lines.append("- " + line[1:].strip())
    rs = rows(path)
    cells = {}
    for r in rs:
        cells.setdefault((float(r["window_ms"]), float(r["speed"])), []).append(r)
    lines.append("\n| window ms | speed | throughput req/s | p50 ms | p99 ms | batches | failed |\n|---|---|---|---|---|---|---|")
    for (w, sp), group in sorted(cells.items()):
        def med(k):
            v = sorted(num(r[k]) or 0 for r in group)
            return v[len(v) // 2]
        lines.append(f"| {w:g} | {sp:g} | {med('throughput_rps'):.1f} | {med('p50_ms'):.2f} | {med('p99_ms'):.2f} | {med('batches'):.0f} | {med('failed'):.0f} |")
    lines.append(f"\n- {gpu_note(rs)}\n")

# The machine during the measurement.
sampler = os.path.join(out_dir, "gpu_load.tsv")
if os.path.exists(sampler):
    rs = rows(sampler)
    util = [num(r["gpu_util"]) or 0 for r in rs]
    mem = [num(r["gpu_mem_mib"]) or 0 for r in rs]
    load = [num(r["load1"]) or 0 for r in rs]
    if util:
        names = set()
        for r in rs:
            for token in r.get("processes(pid:name:mib:sm%)", "").split("|")[0].split():
                parts = token.split(":")
                if len(parts) >= 2:
                    names.add(parts[1])
        lines.append("## GPU and CPU load over the whole run (benchmark/gpu_sampler.sh)\n")
        lines.append(f"- {len(rs)} samples; GPU utilization median {fmt(quantile(util, .5), 0)}% p90 {fmt(quantile(util, .9), 0)}%; memory in use median {fmt(quantile(mem, .5), 0)} MiB, max {fmt(max(mem), 0)} MiB; CPU load median {fmt(quantile(load, .5), 1)}, max {fmt(max(load), 1)}")
        lines.append(f"- processes seen on the GPU: {sorted(names)}")
        # What the others did: compute utilization (pmon sm%) of processes that are not ours.
        ours = {"bench", "ann_bench", "import_bench", "agent_bench", "cugraph_baseline", "creekdb"}
        foreign_sm, foreign_mem = [], []
        for r in rs:
            text = r.get("processes(pid:name:mib:sm%)", "")
            procs, _, sm = text.partition("| sm%")
            sm_by_pid = {}
            for token in sm.split():
                pid, _, value = token.partition(":")
                if value.isdigit():
                    sm_by_pid[pid] = int(value)
            total_sm, total_mem = 0, 0
            for token in procs.split():
                parts = token.split(":")
                if len(parts) >= 3 and parts[1] not in ours:
                    total_sm += sm_by_pid.get(parts[0], 0)
                    total_mem += int(parts[2]) if parts[2].isdigit() else 0
            foreign_sm.append(total_sm)
            foreign_mem.append(total_mem)
        lines.append(f"- other processes on the GPU: compute utilization (sum of pmon sm%) median {fmt(quantile(foreign_sm, .5), 0)}, p90 {fmt(quantile(foreign_sm, .9), 0)}, max {fmt(max(foreign_sm), 0)}; memory median {fmt(quantile(foreign_mem, .5), 0)} MiB, max {fmt(max(foreign_mem), 0)} MiB\n")

for name, title in (("skipped.txt", "Rows skipped for lack of room"), ("guard.txt", "Rows the memory guard stopped"), ("limits.txt", "Device limit of each row")):
    path = os.path.join(out_dir, name)
    if os.path.exists(path):
        lines.append(f"## {title}\n")
        lines.extend("- " + l.strip() for l in open(path, encoding="utf-8") if l.strip())
        lines.append("")

with open(os.path.join(out_dir, "SUMMARY.md"), "w", encoding="utf-8") as f:
    f.write("\n".join(lines) + "\n")
print("\n".join(lines))
