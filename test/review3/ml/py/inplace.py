# Are the zero-copy tensors writable views of the engine's own data?
from common import *

db, conn = open_db()
def ys():
    return [r[0] for r in conn.execute("MATCH (n:N) RETURN n.y ORDER BY n.id").get_all()][:5]
print("y before:", ys())
t = conn.execute("MATCH (n:N) RETURN n.y").to_torch("n.y")
t += 1000
print("after in-place += 1000 on the tensor of MATCH (n) RETURN n.y:", ys())
t2 = conn.execute("MATCH (n:N) RETURN n.id, n.y ORDER BY n.id").to_torch("n.y")
t2 += 5000
print("after in-place on an ORDER BY result:", ys())
fs = creekdb.ml.FeatureStore(conn, chunk_rows=7, cache=False)
for off, val in fs.chunks("N", "y"):
    val += 7000
print("after in-place on FEATURE_CHUNK tensors:", ys())
full = creekdb.ml.FeatureStore(conn).tensor("N", "y")
full += 9000
print("after in-place on FeatureStore.tensor:", ys())
x = conn.execute("MATCH (n:N) RETURN n.x").to_torch("n.x")
x.zero_()
print("x after zero_() on RETURN n.x tensor:", conn.execute("MATCH (n:N) RETURN n.x ORDER BY n.id LIMIT 2").get_all())
# The exported topology (shares_storage).
g = conn.export_graph("G")
ga = g.to_torch()
def nbrs():
    return sorted(r[0] for r in conn.execute("MATCH (a:N {id: 0})-[:E]->(b:N) RETURN b.id").get_all())
print("cuda array interface of indices:", g.indices.__cuda_array_interface__["data"], "shares_storage", g.shares_storage)
print("neighbours of 0 before:", nbrs())
ga["indices"][0] = 17
print("neighbours of 0 after indices[0] = 17 on the exported tensor:", nbrs())
print("count(*) of edges into 17:", conn.execute("MATCH (a:N)-[:E]->(b:N {id: 17}) RETURN count(*)").get_all())
