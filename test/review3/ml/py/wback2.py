from common import *
db, conn = open_db(n=20)
def col(p):
    return [r[0] for r in conn.execute(f"MATCH (n:N) RETURN n.{p} ORDER BY n.id").get_all()]
def props():
    return [r[0] for r in conn.execute("CALL TABLE_INFO('N') RETURN name").get_all()]

# A Python exception between batches of a write that creates the property.
def between():
    saved = creekdb.ml._write_names
    creekdb.ml._write_names = iter(["_creekdb_review3_once"])   # the second batch's next() raises StopIteration
    try:
        return creekdb.ml.write_back(conn, "N", "emb2", torch.tensor([[1.0, 2.0], [3.0, 4.0]]), index=[0, 1], batch_rows=1)
    finally:
        creekdb.ml._write_names = saved
attempt("exception between batches, new property emb2", between)
print("   'emb2' in the table after the rollback:", "emb2" in props(), " values:", col("emb2")[:3] if "emb2" in props() else None)
attempt("a statement after it", lambda: conn.execute("MATCH (n:N) RETURN count(*)").get_all())

# The connection is already in a transaction.
conn.execute("BEGIN TRANSACTION")
conn.execute("MATCH (n:N {id: 0}) SET n.y = -5")
print("inside the caller's transaction: y[0] =", col("y")[0])
attempt("write_back (default transaction=True) inside the caller's transaction", lambda: creekdb.ml.write_back(conn, "N", "y", torch.tensor([42]), index=[1]))
attempt("   y[0:2] seen by the connection now", lambda: col("y")[:2])
attempt("   the caller's COMMIT", lambda: conn.execute("COMMIT") and "ok")
print("   committed y[0:2] =", col("y")[:2])

conn.execute("BEGIN TRANSACTION")
attempt("write_back(transaction=False) inside the caller's transaction", lambda: creekdb.ml.write_back(conn, "N", "y", torch.tensor([43]), index=[1], transaction=False))
print("   inside: y[1] =", col("y")[1])
conn.execute("ROLLBACK")
print("   after the caller's ROLLBACK y[1] =", col("y")[1])
conn.execute("BEGIN TRANSACTION")
attempt("write_back(transaction=False, new property p3)", lambda: creekdb.ml.write_back(conn, "N", "p3", torch.tensor([1.5]), index=[1], transaction=False))
conn.execute("ROLLBACK")
print("   after the caller's ROLLBACK: 'p3' in the table:", "p3" in props())

# rel table with two FROM-TO pairs: offsets are per pair
conn.execute("CREATE NODE TABLE M(id INT64 PRIMARY KEY)")
conn.execute("CREATE REL TABLE R(FROM N TO N, FROM N TO M, w DOUBLE)")
conn.execute("CREATE (:M {id: 0})")
conn.execute("MATCH (a:N {id: 0}), (b:N {id: 1}) CREATE (a)-[:R {w: 0.5}]->(b)")
conn.execute("MATCH (a:N {id: 0}), (b:M {id: 0}) CREATE (a)-[:R {w: 0.25}]->(b)")
attempt("rel table with two pairs: write_back index [0]", lambda: creekdb.ml.write_back(conn, "R", "w", torch.tensor([99.0], dtype=torch.float64), index=[0]))
print("   R.w =", conn.execute("MATCH ()-[r:R]->() RETURN r.w ORDER BY r.w").get_all())
attempt("FeatureStore on the two-pair rel table", lambda: creekdb.ml.FeatureStore(conn).tensor("R", "w"))
attempt("empty values", lambda: creekdb.ml.write_back(conn, "N", "y", torch.tensor([], dtype=torch.int64)))
attempt("unsupported dtype (float16)", lambda: creekdb.ml.write_back(conn, "N", "h", torch.tensor([1.0], dtype=torch.float16)))
attempt("3-D values", lambda: creekdb.ml.write_back(conn, "N", "h3", torch.zeros((2, 2, 2))))
attempt("prop name with a backtick", lambda: creekdb.ml.write_back(conn, "N", "we`ird", torch.tensor([1.0]), index=[0]))
attempt("NaN float into a new FLOAT property", lambda: creekdb.ml.write_back(conn, "N", "nanp", torch.tensor([float('nan'), float('inf')]), index=[0, 1]))
print("   nanp:", col("nanp")[:3] if "nanp" in props() else None)
attempt("bool values", lambda: creekdb.ml.write_back(conn, "N", "flag", torch.tensor([True, False]), index=[0, 1]))
print("   flag:", col("flag")[:3] if "flag" in props() else None)
attempt("uint8 values", lambda: creekdb.ml.write_back(conn, "N", "u8", torch.tensor([200, 7], dtype=torch.uint8), index=[0, 1]))
print("   u8:", col("u8")[:3] if "u8" in props() else None)
attempt("non-contiguous values (a column of a matrix)", lambda: creekdb.ml.write_back(conn, "N", "nc", torch.arange(40, dtype=torch.float32, device="cuda").reshape(20, 2)[:, 1]))
print("   nc:", col("nc")[:4] if "nc" in props() else None)
attempt("non-contiguous index (every second)", lambda: creekdb.ml.write_back(conn, "N", "nc2", torch.tensor([1.0, 2.0, 3.0]), index=torch.arange(20, device="cuda")[::2][:3]))
print("   nc2:", col("nc2")[:6] if "nc2" in props() else None)
print("props:", props())
