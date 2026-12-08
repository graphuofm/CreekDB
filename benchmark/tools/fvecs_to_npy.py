#!/usr/bin/env python3
"""TEXMEX .fvecs / .ivecs to .npy. Usage: fvecs_to_npy.py <dir with sift_*.?vecs> <out dir>
Writes base.npy (N x 128 float32), ids.npy (int64), queries.npy, groundtruth.npy (Q x 100 int32)."""
import os, site, sys
sys.path.append(site.getusersitepackages())  # python3 -I leaves the user's packages out
import numpy as np

src, out = sys.argv[1], sys.argv[2]

def read_vecs(path, dtype):
    raw = np.fromfile(path, dtype=dtype)
    # Every record starts with its dimension as int32 (same width as the values).
    dim = np.frombuffer(raw[:1].tobytes(), dtype=np.int32)[0]
    return raw.reshape(-1, dim + 1)[:, 1:].copy()

base = read_vecs(os.path.join(src, "sift_base.fvecs"), np.float32)
np.save(os.path.join(out, "base.npy"), base)
np.save(os.path.join(out, "ids.npy"), np.arange(base.shape[0], dtype=np.int64))
np.save(os.path.join(out, "queries.npy"), read_vecs(os.path.join(src, "sift_query.fvecs"), np.float32))
np.save(os.path.join(out, "groundtruth.npy"), read_vecs(os.path.join(src, "sift_groundtruth.ivecs"), np.int32))
print(base.shape)
