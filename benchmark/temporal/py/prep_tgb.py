#!/usr/bin/env python3
"""TGB datasets as node.csv + edge.csv (from,to,ts), sorted by time, stable. Vertex ids as TGB's loaders give them: integer ids
kept, tgbl-wiki's item ids after its users, tgbl-coin's addresses numbered by first appearance.
  prep_tgb.py <raw csv> <out dir>
"""
import os, sys

import numpy as np
import pandas as pd

raw, out = sys.argv[1], sys.argv[2]
os.makedirs(out, exist_ok=True)
head = open(raw).readline().strip().split(",")


def col(*names):
    return next(i for i, h in enumerate(head) if h in names)


ti, si, di = col("ts", "timestamp", "day"), col("src", "source", "user_id"), col("dst", "target", "item_id")
# Rows may have more fields than the header; only these three columns are read.
df = pd.read_csv(raw, usecols=[ti, si, di], header=0, names=None, index_col=False)
t = df.iloc[:, list(sorted([ti, si, di])).index(ti)].to_numpy()
s = df.iloc[:, list(sorted([ti, si, di])).index(si)]
d = df.iloc[:, list(sorted([ti, si, di])).index(di)]
integer = pd.api.types.is_integer_dtype(s) and pd.api.types.is_integer_dtype(d)
if not integer or max(int(s.max()), int(d.max())) > 2 * (pd.concat([s, d], ignore_index=True).nunique()):
    # Addresses, or sparse ids (tgbl-comment): numbered by first appearance, as TGB's loaders do.
    codes, _ = pd.factorize(pd.concat([s, d], ignore_index=True))
    s, d = codes[: len(s)].astype(np.int64), codes[len(s) :].astype(np.int64)
else:
    s, d = s.to_numpy(np.int64), d.to_numpy(np.int64)
if head[si] == "user_id":  # tgbl-wiki: items follow the users
    d = d + s.max() + 1
order = np.argsort(t, kind="stable")
t = t.astype(np.int64)[order]
s, d = s[order], d[order]
pd.DataFrame({"from": s, "to": d, "ts": t}).to_csv(out + "/edge.csv", index=False)
n = int(max(s.max(), d.max())) + 1
pd.DataFrame({"id": np.arange(n)}).to_csv(out + "/node.csv", index=False)
print("edges", len(t), "nodes", n, "first_dst", int(d.min()), "last_dst", int(d.max()), "time span", int(t[-1] - t[0]))
