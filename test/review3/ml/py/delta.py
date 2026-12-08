# FEATURE_CHUNK / FeatureStore right after small autocommit writes (host delta), and rel-table features against MATCH.
from common import *
db, conn = open_db(n=20)
conn.execute("CREATE (:N {id: 200, x: [7.0, 8.0, 9.0], y: 1, f: 0.5})")      # offset 20, no edges
conn.execute("CREATE (:N {id: 201, x: [1.0, 1.0, 1.0], y: 2, f: 0.5})")      # offset 21
def chunk():
    return conn.execute("CALL FEATURE_CHUNK('N', ['y', 'x'], start := 17) RETURN offset, y, x").get_all()
print("after two single-row CREATEs:", chunk())
conn.execute("MATCH (n:N {id: 200}) DELETE n")
print("after a single-row DELETE of offset 20:", chunk())
conn.execute("MATCH (n:N {id: 19}) SET n.x = [-1.0, -2.0, -3.0]")
conn.execute("MATCH (n:N {id: 18}) SET n.y = NULL")
print("after SET x of offset 19 and y = NULL of offset 18:", chunk())
fs = creekdb.ml.FeatureStore(conn, chunk_rows=5)
x = fs.tensor("N", "x")
print("store x rows 19..21:", x[19:].tolist(), "rows", x.shape[0])
attempt("store y (a NULL in row 18)", lambda: fs.tensor("N", "y").shape)
# inside an explicit transaction: uncommitted writes are visible to the same connection, gone after ROLLBACK
conn.execute("BEGIN TRANSACTION")
conn.execute("MATCH (n:N {id: 0}) SET n.f = 99.5")
conn.execute("MATCH (n:N {id: 201}) DELETE n")
inside = creekdb.ml.FeatureStore(conn, cache=False, chunk_rows=5)
print("inside the transaction: f[0] =", float(inside.tensor("N", "f", [0])[0]), " rows:", inside.num_rows("N"))
conn.execute("ROLLBACK")
print("after ROLLBACK: f[0] =", float(inside.tensor("N", "f", [0])[0]), " rows:", inside.num_rows("N"))
# rel-table features: row i = the rel with offset i
rel = {r[0]: r[1] for r in conn.execute("MATCH ()-[e:E]->() RETURN offset(id(e)), e.w").get_all()}
w = creekdb.ml.FeatureStore(conn, chunk_rows=16).tensor("E", "w")
print("rel property equals MATCH by offset:", all(float(w[i]) == v for i, v in rel.items()), "rows", w.shape[0], "rels", len(rel))
conn.execute("MATCH (a:N {id: 3})-[e:E]->(b:N {id: 4}) DELETE e")
conn.execute("MATCH (a:N {id: 3}), (b:N {id: 9}) CREATE (a)-[:E {w: 42.0}]->(b)")
rel = {r[0]: r[1] for r in conn.execute("MATCH ()-[e:E]->() RETURN offset(id(e)), e.w").get_all()}
w = creekdb.ml.FeatureStore(conn, chunk_rows=16).tensor("E", "w")
print("after a rel DELETE + CREATE: equals MATCH:", all(float(w[i]) == v for i, v in rel.items()), "rows", w.shape[0], "rels", len(rel),
      "deleted rows zero:", all(float(w[i]) == 0.0 for i in range(w.shape[0]) if i not in rel))
# get_tensor_size reads row 0 only for the shape
import torch_geometric
fs2 = creekdb.ml.FeatureStore(conn)
print("get_tensor_size(N.x) with row 0 live:", fs2.get_tensor_size(group_name="N", attr_name="x"))
conn.execute("MATCH (n:N {id: 0}) DETACH DELETE n")
print("get_tensor_size(N.x) with row 0 deleted:", fs2.get_tensor_size(group_name="N", attr_name="x"), " tensor shape:", tuple(creekdb.ml.FeatureStore(conn).tensor("N", "x").shape))
