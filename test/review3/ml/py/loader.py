# NeighborLoader: prefetch thread lifetime, exceptions, early break, epochs, determinism.
import threading, time, gc
from common import *

db, conn = open_db(n=50, edges=[(i, (i + j) % 50) for i in range(50) for j in (1, 2, 5, 11)])
def threads():
    return sorted(t.name for t in threading.enumerate() if t.name.startswith("creek-prefetch"))

seeds = torch.arange(50)
# one epoch covers every seed once; last partial batch; drop_last
for kw in (dict(batch_size=8), dict(batch_size=8, drop_last=True), dict(batch_size=8, shuffle=True), dict(batch_size=8, shuffle=True, prefetch=0), dict(batch_size=64), dict(batch_size=50, drop_last=True)):
    L = creekdb.ml.NeighborLoader(conn, "G", seeds, [3, 2], x=("N", "x"), y=("N", "y"), **kw)
    seen = []; sizes = []; ok = True
    for d in L:
        ids = (d.n_id[: d.batch_size] & creekdb.graphs.OFFSET_MASK).tolist()
        seen += ids; sizes.append(d.batch_size)
        ok &= d.y[: d.batch_size].tolist() == [i * 10 for i in ids] and d.x.shape[0] == d.num_nodes and int(d.edge_index.max()) < d.num_nodes
        ok &= seeds[d.input_id.cpu()].tolist() == ids
    print(kw, "len", len(L), "batches", len(sizes), "sizes", sizes[:2], "..", sizes[-1:], "every seed once:", sorted(seen) == list(range(50)), "distinct", len(set(seen)), "consistent:", ok, "threads left:", threads())

# shuffle determinism: same rng_seed -> same order and same samples; epochs differ
def epoch_signature(L):
    return [(d.input_id.tolist(), d.n_id.tolist(), d.edge_index.tolist()) for d in L]
a = creekdb.ml.NeighborLoader(conn, "G", seeds, [3, 2], batch_size=8, shuffle=True, rng_seed=3)
b = creekdb.ml.NeighborLoader(conn, "G", seeds, [3, 2], batch_size=8, shuffle=True, rng_seed=3, prefetch=0)
a1, a2 = epoch_signature(a), epoch_signature(a)
b1, b2 = epoch_signature(b), epoch_signature(b)
print("same rng_seed, prefetch vs not: epoch 1 equal:", a1 == b1, " epoch 2 equal:", a2 == b2, " epochs differ:", a1 != a2)

# breaking out early
L = creekdb.ml.NeighborLoader(conn, "G", seeds, [3, 2], batch_size=4, prefetch=2)
for i, d in enumerate(L):
    if i == 1: break
time.sleep(0.5); gc.collect()
print("after break: threads", threads())
it = iter(L); next(it)
time.sleep(0.3)
print("iterator abandoned but alive: threads", threads())
del it; gc.collect(); time.sleep(0.3)
print("iterator dropped: threads", threads())
# two iterators at once over one loader
it1, it2 = iter(L), iter(L)
d1, d2 = next(it1), next(it2)
print("two iterators at once: epochs", L.epoch, "input_id", d1.input_id.tolist(), d2.input_id.tolist())
del it1, it2, d1, d2; gc.collect(); time.sleep(0.3)
print("threads", threads())

# an exception in the worker
bad = creekdb.ml.NeighborLoader(conn, "G", torch.tensor([1, 2, 3, 4, 999, 5, 6, 7]), [2], batch_size=2, prefetch=2)
got = []
def run_bad():
    for d in bad:
        got.append(d.input_id.tolist())
t0 = time.time()
attempt("seed 999 in the third batch", run_bad)
print("   batches before the error:", got, "elapsed %.2f s" % (time.time() - t0), "threads", threads())
# exception in the consumer
def run_consumer_error():
    for d in creekdb.ml.NeighborLoader(conn, "G", seeds, [2], batch_size=2, prefetch=2):
        raise KeyError("consumer")
attempt("consumer raises", run_consumer_error)
gc.collect(); time.sleep(0.3)
print("   threads", threads())
# features missing for a table / NULL features
conn.execute("MATCH (n:N {id: 49}) SET n.f = NULL")
attempt("NULL feature at construction", lambda: creekdb.ml.NeighborLoader(conn, "G", seeds, [2], f=("N", "f")))
# duplicates in a batch
L = creekdb.ml.NeighborLoader(conn, "G", torch.tensor([5, 5, 6, 5]), [2], batch_size=4, prefetch=0)
d = next(iter(L))
print("duplicate seeds [5,5,6,5]: batch_size", d.batch_size, "input_id", d.input_id.tolist(), "n_id[:batch_size]", (d.n_id[:d.batch_size] & creekdb.graphs.OFFSET_MASK).tolist())
attempt("batch_size 0", lambda: len(creekdb.ml.NeighborLoader(conn, "G", seeds, [2], batch_size=0)))
attempt("empty seeds", lambda: [d for d in creekdb.ml.NeighborLoader(conn, "G", torch.tensor([], dtype=torch.int64), [2])])
attempt("2-D seeds", lambda: creekdb.ml.NeighborLoader(conn, "G", torch.zeros((2, 2), dtype=torch.int64), [2]))
attempt("negative rng_seed shuffle", lambda: len(list(creekdb.ml.NeighborLoader(conn, "G", seeds, [2], shuffle=True, rng_seed=-7))))
attempt("huge rng_seed shuffle", lambda: len(list(creekdb.ml.NeighborLoader(conn, "G", seeds, [2], shuffle=True, rng_seed=2**62))))
# the connection used by the training loop while prefetching (cache=False features need the connection in the worker)
L = creekdb.ml.NeighborLoader(conn, "G", seeds, [3, 2], batch_size=2, features=creekdb.ml.FeatureStore(conn, cache=False, chunk_rows=7), y=("N", "y"))
def concurrent():
    n = 0
    for d in L:
        conn.execute("MATCH (n:N) RETURN count(*)").get_all()
        ids = (d.n_id[: d.batch_size] & creekdb.graphs.OFFSET_MASK).tolist()
        assert d.y[: d.batch_size].tolist() == [i * 10 for i in ids], (ids, d.y[: d.batch_size].tolist())
        n += 1
    return n
attempt("connection used in the loop while the worker reads features (cache=False)", concurrent)
print("threads at exit:", threads())
