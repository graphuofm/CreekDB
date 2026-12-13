#!/usr/bin/env python3
"""Cross-checks the three systems and writes results.csv, crosscheck.txt and summary.md.

    summarize.py <outdir> <resultdir> <edges> <reps> <warmup> <timeout_ms> <threads>

<outdir> holds seq.csv, q7.csv, loads.csv, not_expressible.csv, params.json, gpu.txt,
worker_status.json, queries.tsv (written by run.sh / pgdrv). <resultdir> holds the sorted result
rows of the first measured run of every job and the Q7 per-statement results.
"""
import csv
import json
import os
import subprocess
import sys
from collections import defaultdict

out, res, edges, reps, warm, tmo, threads = sys.argv[1:8]
SYS = ("creek", "age", "sql")


def read(name):
    p = os.path.join(out, name)
    return list(csv.DictReader(open(p))) if os.path.exists(p) else []


seq, q7, loads, params = read("seq.csv"), read("q7.csv"), read("loads.csv"), json.load(open(os.path.join(out, "params.json")))
nexp = [r for r in csv.reader(open(os.path.join(out, "not_expressible.csv")))] if os.path.exists(os.path.join(out, "not_expressible.csv")) else []
queries = {}
if os.path.exists(os.path.join(out, "queries.tsv")):
    for line in open(os.path.join(out, "queries.tsv")):
        s, q, p, sql = line.rstrip("\n").split("\t", 3)
        queries[(s, q, p)] = sql


def rows_file(s, q, p):
    f = os.path.join(res, f"{s}.{q}.{p}.txt")
    return open(f).read().splitlines() if os.path.exists(f) else None


# ---- cross-check ----
check = []          # lines for crosscheck.txt
verdict = {}        # (q, p) -> text
by = defaultdict(dict)
for r in seq:
    by[(r["query"], r["params"])][r["system"]] = r
q5_expect = {f"{x['src']['id']}{x['src']['class'][0]}-{x['dst']['id']}{x['dst']['class'][0]}": x["bfs_hops"]
             for x in params["q5_pairs"]}
for (q, p), d in sorted(by.items()):
    got = {s: r for s, r in d.items() if r["status"] in ("ok",)}
    other = {s: r["status"] if r["status"] not in ("", None) else "error" for s, r in d.items() if s not in got}
    digests = {s: r["digest"] for s, r in got.items()}
    agree = len(set(digests.values())) <= 1
    note = ""
    if q == "Q5" and p in q5_expect:
        for s in got:
            rows = rows_file(s, q, p)
            if rows != [str(q5_expect[p])]:
                agree = False
                note += f" {s} gave {rows} but BFS in the generator says {q5_expect[p]};"
    if len(got) < 2 and len(d) > 1:
        v = "not comparable (" + ", ".join(f"{s}: {st[:60]}" for s, st in other.items()) + ")"
    elif agree:
        v = f"agree ({', '.join(sorted(got))}; {next(iter(got.values()))['rows']} rows)" + (
            f"; not run: {', '.join(f'{s} {st[:40]}' for s, st in other.items())}" if other else "")
    else:
        v = "DISAGREE" + note
    verdict[(q, p)] = v
    check.append(f"{q} {p}: {v}")
    if not agree:
        for s in got:
            check.append(f"  {s}: {queries.get((s, q, p), '?')}")
            rows = rows_file(s, q, p) or []
            check.append(f"    {len(rows)} rows: {rows[:20]}")

q7_res = {}
for s in SYS + ("creek_inline",):
    f = os.path.join(res, f"q7.{s}.txt")
    if os.path.exists(f):
        q7_res[s] = dict(line.rstrip("\n").split("\t", 1) for line in open(f) if "\t" in line)
if q7_res:
    keys = sorted(set().union(*[set(v) for v in q7_res.values()]), key=int)
    # A statement that timed out or failed in one system has no answer there: that is reported, but
    # only two different answers are a disagreement.
    def answers(k):
        return {q7_res[s].get(k) for s in q7_res} - {None, "TIMEOUT", "ERROR"}
    bad = [k for k in keys if len(answers(k)) > 1]
    missing = [k for k in keys if k not in bad and any(q7_res[s].get(k) in (None, "TIMEOUT", "ERROR") for s in q7_res)]
    v = f"agree on all {len(keys)} statements" if not bad else f"DISAGREE on {len(bad)} of {len(keys)} statements"
    if missing:
        v += f"; {len(missing)} without an answer in some system (timeout or error), the others agree"
    verdict[("Q7", "batch")] = v
    check.append(f"Q7 batch: {v}")
    for k in (bad + missing)[:10]:
        start = params["q7_starts"][int(k)]
        check.append(f"  statement {k} (start {start}): " + ", ".join(f"{s}={q7_res[s].get(k)}" for s in q7_res))
open(os.path.join(out, "crosscheck.txt"), "w").write("\n".join(check) + "\n")

# ---- results.csv ----
size = edges
with open(os.path.join(out, "results.csv"), "w", newline="") as f:
    w = csv.writer(f)
    w.writerow(["system", "query", "size", "params", "median_ms", "p99_ms", "timeouts", "rows",
                "reps", "status", "throughput_qps", "crosscheck"])
    for r in seq:
        w.writerow([r["system"], r["query"], size, r["params"], r["median_ms"], r["p99_ms"], r["timeouts"],
                    r["rows"], r["reps"], r["status"], "", verdict.get((r["query"], r["params"]), "")])
    for r in q7:
        w.writerow([r["label"], "Q7", size, f"{r['statements']} starts x {r['threads']} sessions", r["p50_ms"],
                    r["p99_ms"], r["timeouts"], r["statements"], 1,
                    "ok" if r["errors"] == "0" and r["timeouts"] == "0" else f"errors={r['errors']}",
                    r["throughput_qps"], verdict.get(("Q7", "batch"), "")])
    for s, q, p, why in nexp:
        w.writerow([s, q, size, p, "", "", "", "", 0, why, "", ""])
    for r in loads:
        w.writerow([r["system"], "load:" + r["step"], size, "", r["ms"], "", "", "", 1, "ok", "", ""])


# ---- summary.md ----
def sh(cmd):
    try:
        return subprocess.run(cmd, shell=True, capture_output=True, text=True, timeout=30).stdout.strip()
    except Exception:
        return "?"


cpu = sh("lscpu | sed -n 's/^Model name: *//p' | head -1")
ncpu = os.cpu_count()
mem = sh("free -g | awk '/Mem:/ {print $2}'")
gpu = open(os.path.join(out, "gpu.txt")).read() if os.path.exists(os.path.join(out, "gpu.txt")) else ""
ws = json.load(open(os.path.join(out, "worker_status.json"))) if os.path.exists(os.path.join(out, "worker_status.json")) else {}

L = []
L.append(f"# creek / AGE / SQL, {int(edges):,} edges\n")
L.append(f"Graph: {params['persons']:,} persons, {params['edges']:,} knows edges (seed {params['seed']}, "
         f"out-degree max {params['outdeg_max']}, median {params['outdeg_median']}).")
L.append(f"Each Q1-Q6/Q8 cell: {warm} warm-up runs, then {reps} measured runs, client wall time (pgdrv, libpq); "
         f"median / p99 in ms; per-query timeout {int(tmo) // 1000} s (a timed-out run ends that cell and counts "
         f"as the timeout value). Q7: 1,000 Q2 statements over {threads} sessions.\n")
L.append(f"Machine: {cpu}, {ncpu} logical CPUs, {mem} GiB RAM; "
         f"PostgreSQL {sh(os.environ.get('PGBIN', os.path.expanduser('~/miniforge3/envs/creekdb-pg/bin')) + '/postgres --version').split()[-1]}, "
         f"AGE 1.8.0, creek worker {ws.get('engine', '?')} with creek.gpu_memory_mb={ws.get('gpu_memory_mb', '?')}.\n")
L.append("GPU (shared with other users; numbers are indicative only when it is busy):\n```\n" + gpu.strip() + "\n```\n")
L.append("## Load (not included in query times)\n")
L.append("| system | step | ms | detail |\n|---|---|---|---|")
for r in loads:
    L.append(f"| {r['system']} | {r['step']} | {r['ms']} | {r['detail'][:120]} |")
L.append("\n## Queries (median / p99 ms)\n")
L.append("| query | params | creek | AGE | SQL | rows | cross-check |\n|---|---|---|---|---|---|---|")


def cell(r):
    if r is None:
        return "—"
    if r["status"] == "timeout":
        return f"timeout ({tmo} ms)"
    if r["status"] not in ("ok", "some_timeouts"):
        return "error"
    return f"{float(r['median_ms']):.2f} / {float(r['p99_ms']):.2f}" + (f" ({r['timeouts']} t/o)" if r["timeouts"] != "0" else "")


nx = {(s, q): why for s, q, p, why in nexp}
for (q, p), d in sorted(by.items()):
    rows = next((r["rows"] for r in d.values() if r["rows"]), "")
    cells = []
    for s in SYS:
        cells.append(cell(d.get(s)) if s in d else ("n/e" if (s, q) in nx else "—"))
    L.append(f"| {q} | {p} | {' | '.join(cells)} | {rows} | {verdict.get((q, p), '')} |")
if q7:
    L.append("\n## Q7: 1,000 x Q2 from concurrent sessions\n")
    L.append("| system | sessions | wall ms | queries/s | p50 ms | p99 ms | timeouts | errors |\n|---|---|---|---|---|---|---|---|")
    for r in q7:
        L.append(f"| {r['label']} | {r['threads']} | {r['wall_ms']} | {r['throughput_qps']} | {r['p50_ms']} | "
                 f"{r['p99_ms']} | {r['timeouts']} | {r['errors']} |")
    L.append(f"\nQ7 cross-check: {verdict.get(('Q7', 'batch'), 'not run')}")
if nexp:
    L.append("\nn/e = not expressible: " + "; ".join(f"{s} {q}: {why}" for s, q, p, why in nexp))
L.append("\nParameters (degree class: high = top 1% by out-degree, low = out-degree <= median): " +
         ", ".join(f"{x['id']} ({x['class']}, outdeg {x['outdeg']})" for x in params["starts"]) +
         "; Q5 pairs: " + ", ".join(f"{x['src']['id']}->{x['dst']['id']} (BFS {x['bfs_hops']} hops)" for x in params["q5_pairs"]) +
         f"; Q6 window {params['q6_window'][0]} .. {params['q6_window'][1]}; Q7 starts: {params['q7_note']}.")
if any("DISAGREE" in v for v in verdict.values()):
    L.append("\n**Cross-check found disagreements; see crosscheck.txt.**")
open(os.path.join(out, "summary.md"), "w").write("\n".join(L) + "\n")
print("\n".join(check))
