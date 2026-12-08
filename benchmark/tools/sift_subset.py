#!/usr/bin/env python3
"""Smoke-test data: the first N SIFT vectors with exact ground truth for the first Q queries (brute
force). Usage: sift_subset.py <sift dir> <out dir> <n> <q>"""
import os, site, sys
sys.path.append(site.getusersitepackages())
import numpy as np

src, out, n, q = sys.argv[1], sys.argv[2], int(sys.argv[3]), int(sys.argv[4])
os.makedirs(out, exist_ok=True)
base = np.load(os.path.join(src, "base.npy"), mmap_mode="r")[:n].copy()
queries = np.load(os.path.join(src, "queries.npy"))[:q]
truth = np.zeros((q, 100), dtype=np.int32)
for i in range(q):
    d = ((base - queries[i]) ** 2).sum(axis=1)
    truth[i] = np.argsort(d, kind="stable")[:100]
np.save(os.path.join(out, "base.npy"), base)
np.save(os.path.join(out, "ids.npy"), np.arange(n, dtype=np.int64))
np.save(os.path.join(out, "queries.npy"), queries)
np.save(os.path.join(out, "groundtruth.npy"), truth)
