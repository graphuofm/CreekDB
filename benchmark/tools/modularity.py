#!/usr/bin/env python3
"""Modularity of a partition on the undirected simple graph of an edge list, for BM-07 (Louvain has no
unique answer, so both systems' partitions are scored with one formula, gamma = 1).
Usage: modularity.py <edges.csv: src,dst[,..]> <assignment.csv: vertex,community>"""
import site, sys
sys.path.append(site.getusersitepackages())
import numpy as np

edges = np.loadtxt(sys.argv[1], delimiter=",", usecols=(0, 1), dtype=np.int64)
assign = np.loadtxt(sys.argv[2], delimiter=",", dtype=np.int64, skiprows=1)
n = int(max(edges.max(), assign[:, 0].max())) + 1
community = np.full(n, -1, dtype=np.int64)
community[assign[:, 0]] = assign[:, 1]
mask = edges[:, 0] != edges[:, 1]
a = np.minimum(edges[mask, 0], edges[mask, 1])
b = np.maximum(edges[mask, 0], edges[mask, 1])
pairs = np.unique(a.astype(np.uint64) << np.uint64(32) | b.astype(np.uint64))
a = (pairs >> np.uint64(32)).astype(np.int64)
b = (pairs & np.uint64(0xFFFFFFFF)).astype(np.int64)
m = pairs.size
degree = np.bincount(a, minlength=n) + np.bincount(b, minlength=n)
inside = community[a] == community[b]
_, inverse = np.unique(community, return_inverse=True)
internal = np.bincount(inverse[a[inside]], minlength=inverse.max() + 1)
total = np.bincount(inverse, weights=degree)
q = (internal / m - (total / (2.0 * m)) ** 2).sum()
print("%.6f modularity, %d communities, %d vertices, %d undirected edges" % (q, inverse.max() + 1, n, m))
