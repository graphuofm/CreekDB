#!/usr/bin/env python3
"""BM-T09: graphs from the owner's SAGA generator (a checkout at $SAGA_ROOT, default ~/SAGA2.0, read-only) with controlled burstiness
and skew. Writes rule-base variants of the finance domain into <out>/rules, runs `saga generate`, and converts the
edge stream to node.csv + edge.csv (from,to,ts; in stream order, times in seconds, ties kept).

  prep_saga.py <saga binary> <out dir> <edges> [--quick]

Knobs (only numbers in a copy of crates/saga-rules/domains/finance.yaml change):
  burst low:  burst_p 0, flat diurnal and weekly profiles   default: the rule base   high: burst_p 0.6, burst_mean_len 8
  skew  low:  activity sigma x 0.25, zipf exponent 0.6      default: the rule base   high: activity sigma x 2.5, zipf exponent 1.8
"""
import csv, glob, json, os, re, shutil, subprocess, sys

saga, out, edges = sys.argv[1], sys.argv[2], int(sys.argv[3])
quick = "--quick" in sys.argv
BASE = os.path.join(os.environ.get("SAGA_ROOT", os.path.expanduser("~/SAGA2.0")), "crates/saga-rules/domains/finance.yaml")
os.makedirs(out + "/rules", exist_ok=True)
text = open(BASE).read()


def variant(burst, skew):
    t = text
    if burst == "low":
        t = re.sub(r"burst_p: [0-9.]+", "burst_p: 0.0", t)
        t = re.sub(r"burst_mean_len: [0-9.]+", "burst_mean_len: 1.0", t)
        t = re.sub(r"diurnal: \[[^\]]*\]", "diurnal: [" + ",".join(["1.0"] * 24) + "]", t)
        t = re.sub(r"weekly: \[[^\]]*\]", "weekly: [" + ",".join(["1.0"] * 7) + "]", t)
    elif burst == "high":
        t = re.sub(r"burst_p: [0-9.]+", "burst_p: 0.6", t)
        t = re.sub(r"burst_mean_len: [0-9.]+", "burst_mean_len: 8.0", t)
    f = {"low": 0.25, "default": 1.0, "high": 2.5}[skew]
    if skew != "default":
        t = re.sub(r"(activity: !log_normal \{ mu: [-0-9.]+, sigma: )([0-9.]+)", lambda m: m.group(1) + f"{float(m.group(2)) * f:.3f}", t)
        e = "0.6" if skew == "low" else "1.8"
        t = re.sub(r"(!zipf \{ n: [0-9]+, exponent: )[0-9.]+", lambda m: m.group(1) + e, t)
    return t


grid = [("default", "default"), ("low", "default"), ("high", "default"), ("default", "low"), ("default", "high")]
if quick:
    grid = [("default", "default"), ("high", "high")]
else:
    grid.append(("high", "high"))
for burst, skew in grid:
    name = f"finance_b{burst}_s{skew}_m{edges}"
    dst = os.path.join(out, name)
    if os.path.exists(dst + "/edge.csv"):
        continue
    rule = os.path.join(out, "rules", f"finance_b{burst}_s{skew}.yaml")
    open(rule, "w").write(variant(burst, skew))
    raw = dst + "_raw"
    shutil.rmtree(raw, ignore_errors=True)
    subprocess.check_call([saga, "generate", "--domain", rule, "--edges", str(edges), "--nodes", str(max(1000, edges // 10)), "--seed", "42",
                           "--format", "csv", "--no-gpu", "--out", raw, "--threads", "4"], stdout=subprocess.DEVNULL)
    os.makedirs(dst, exist_ok=True)
    n = -1
    m = 0
    with open(dst + "/edge.csv", "w") as g:
        g.write("from,to,ts\n")
        for f in sorted(glob.glob(raw + "/edges_*.csv")):
            with open(f) as h:
                head = h.readline().strip().split(",")
                si, di, ti = head.index("src"), head.index("dst"), head.index("t")
                for line in h:
                    p = line.split(",", max(si, di, ti) + 1)
                    g.write(f"{p[si]},{p[di]},{p[ti]}\n")
                    n = max(n, int(p[si]), int(p[di]))
                    m += 1
    with open(dst + "/node.csv", "w") as g:
        g.write("id\n")
        for i in range(n + 1):
            g.write(f"{i}\n")
    meta = {}
    try:
        meta = json.load(open(raw + "/saga_meta.json"))
    except Exception:
        pass
    open(dst + "/INFO", "w").write(f"burst={burst} skew={skew} edges={m} nodes={n + 1} seed=42 saga_commit={meta.get('git_commit', '?')}\n")
    shutil.rmtree(raw, ignore_errors=True)
    print(name, m, n + 1, flush=True)
