# Zero-copy hand-over lifetime and DLPack protocol.
import gc, sys
from common import *

db, conn = open_db()
g = conn.export_graph("G")
print("shares_storage", g.shares_storage, "num_vertices", g.num_vertices, "num_edges", g.num_edges)
s = creekdb.ml.sample_neighbors(g, [0, 3, 3, 7], [2, 2], rng_seed=5)
nodes_before = s.nodes.clone()
minor_before = s.minor.clone()
fs = creekdb.ml.FeatureStore(conn, chunk_rows=7)
chunks = list(fs.chunks("N", "x"))
x0 = chunks[0][1]
x0_copy = x0.clone()
res = conn.execute("MATCH (n:N) RETURN n.y ORDER BY n.id")
ty = res.to_torch("n.y")
ty_copy = ty.clone()
arr = res.column_array("n.y")
print("dlpack_device", arr.__dlpack_device__(), "torch device", ty.device)
# stream argument, max_version, copy
attempt("dlpack(stream=1)", lambda: torch.from_dlpack(arr.__dlpack__(stream=1)).sum().item())
attempt("dlpack(stream=None,max_version=(1,0))", lambda: type(arr.__dlpack__(stream=None, max_version=(1, 0))).__name__)
cap = arr.__dlpack__()
t1 = torch.from_dlpack(cap)
attempt("consume capsule twice", lambda: torch.from_dlpack(cap))
del cap
cap2 = arr.__dlpack__()
del cap2  # unconsumed capsule: its deleter must run
gc.collect()
import numpy as np
attempt("numpy.from_dlpack of a CUDA array", lambda: np.from_dlpack(arr))
import cupy
attempt("cupy.asarray", lambda: int(cupy.asarray(arr).sum()))
attempt("cupy.from_dlpack", lambda: int(cupy.from_dlpack(arr).sum()))
# the tensor after its result, its connection and its database are gone
del res, arr, t1
gc.collect()
conn.execute("MATCH (n:N) SET n.y = n.y + 1")       # a write after the tensors were taken
conn.execute("MATCH (n:N) WHERE n.id >= 10 DELETE n") if False else None
print("result tensor unchanged after a SET:", bool((ty == ty_copy).all()))
print("chunk tensor unchanged after a SET:", bool((x0 == x0_copy).all()))
print("sample unchanged after a SET:", bool((s.nodes == nodes_before).all()))
conn.execute("MATCH (a:N {id: 0})-[e:E]->(b:N {id: 1}) DELETE e")
conn.execute("MATCH (a:N {id: 0}), (b:N {id: 9}) CREATE (a)-[:E {w: 2.0}]->(b)")
gi = g.to_torch()
print("graph arrays after edge delete+create: offsets[1]", int(gi["offsets"][1]), "indices[:3]", gi["indices"][:3].tolist())
s2 = creekdb.ml.sample_neighbors(g, [0], [-1])
print("sampling the OLD export after the write: neighbours of 0:", s2.minor.tolist())
g2 = conn.export_graph("G")
s3 = creekdb.ml.sample_neighbors(g2, [0], [-1])
print("sampling a NEW export: neighbours of 0:", s3.minor.tolist(), "shares_storage", g2.shares_storage)
conn.close()
db.close()
del conn, db
gc.collect()
print("after close: result tensor ok:", bool((ty == ty_copy).all()), "chunk ok:", bool((x0 == x0_copy).all()),
      "sample ok:", bool((s.nodes == nodes_before).all() and (s.minor == minor_before).all()))
attempt("sample from the export after the database closed", lambda: creekdb.ml.sample_neighbors(g, [0, 1], [2]).minor.tolist())
print("graph arrays after close:", gi["offsets"][:4].tolist())
del s, s2, s3, g, g2, gi, ty, x0, chunks, fs
gc.collect()
torch.cuda.synchronize()
print("freed everything after close: ok")
