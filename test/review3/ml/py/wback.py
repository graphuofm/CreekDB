# creekdb.ml.write_back: transactionality, partial failure, ids not found, duplicates, type and dimension mismatch.
from common import *

db, conn = open_db(n=20)
def col(p, where=""):
    return [r[0] for r in conn.execute(f"MATCH (n:N) {where} RETURN n.{p} ORDER BY n.id").get_all()]
def props():
    return [r[0] for r in conn.execute("CALL TABLE_INFO('N') RETURN name").get_all()]

# 1. ids not found / deleted rows: return value
conn.execute("MATCH (n:N {id: 7}) DETACH DELETE n")
r = attempt("index with a deleted row (7) and rows past the table (50, 60)", lambda: creekdb.ml.write_back(conn, "N", "y", torch.tensor([1, 2, 3, 4]), index=[6, 7, 50, 60]))
print("   rows really changed:", [(i, v) for i, v in zip([r[0] for r in conn.execute('MATCH (n:N) RETURN n.id ORDER BY n.id').get_all()], col('y')) if v in (1, 2, 3, 4)])

# 2. duplicate ids
attempt("duplicate index [3, 3, 3]", lambda: creekdb.ml.write_back(conn, "N", "y", torch.tensor([100, 200, 300]), index=[3, 3, 3]))
print("   row 3 =", conn.execute("MATCH (n:N {id: 3}) RETURN n.y").get_all())
attempt("duplicate index, two batches (batch_rows=1)", lambda: creekdb.ml.write_back(conn, "N", "y", torch.tensor([100, 200, 300]), index=[3, 3, 3], batch_rows=1))
print("   row 3 =", conn.execute("MATCH (n:N {id: 3}) RETURN n.y").get_all())

# 3. type mismatch: float values into the INT64 property y, int into DOUBLE f, wrong vector length into x FLOAT[3]
attempt("float32 [1.7, -2.2] into INT64 y", lambda: creekdb.ml.write_back(conn, "N", "y", torch.tensor([1.7, -2.2]), index=[0, 1]))
print("   y[0:2] =", col("y")[:2])
attempt("int64 into DOUBLE f", lambda: creekdb.ml.write_back(conn, "N", "f", torch.tensor([5, 6]), index=[0, 1]))
print("   f[0:2] =", col("f")[:2])
attempt("FLOAT[2] values into FLOAT[3] x", lambda: creekdb.ml.write_back(conn, "N", "x", torch.tensor([[9.0, 9.0]]), index=[0]))
print("   x[0] =", col("x")[:1])
attempt("FLOAT[4] values into FLOAT[3] x", lambda: creekdb.ml.write_back(conn, "N", "x", torch.tensor([[9.0, 9.0, 9.0, 9.0]]), index=[0]))
print("   x[0] =", col("x")[:1])
attempt("float64 [3] values into FLOAT[3] x", lambda: creekdb.ml.write_back(conn, "N", "x", torch.tensor([[1.5, 2.5, 3.5]], dtype=torch.float64), index=[0]))
print("   x[0] =", col("x")[:1])
attempt("1-D values into FLOAT[3] x", lambda: creekdb.ml.write_back(conn, "N", "x", torch.tensor([1.0]), index=[1]))
print("   x[1] =", col("x")[1:2])

# 4. a failing batch after good ones: everything rolled back? and the property created before BEGIN?
before = col("y")
def failing():
    # batch 2 (rows 2, 3) fails: NaN -> INT64? use a value that cannot be cast: 1e30 into INT64
    return creekdb.ml.write_back(conn, "N", "y", torch.tensor([11.0, 12.0, 1e30, 14.0], dtype=torch.float64), index=[10, 11, 12, 13], batch_rows=2)
attempt("second batch fails (1e30 into INT64)", failing)
print("   y unchanged:", col("y") == before, " y[10:14] =", [v for i, v in zip([r[0] for r in conn.execute('MATCH (n:N) RETURN n.id ORDER BY n.id').get_all()], col('y')) if i in (10, 11, 12, 13)])
def failing_new():
    return creekdb.ml.write_back(conn, "N", "brandnew", torch.tensor([1.0, 2.0]), index=[0, 1, 2])
attempt("create=True then failure before the transaction (index length)", failing_new)
print("   'brandnew' in table:", "brandnew" in props())
attempt("a statement after the failed write_back (transaction state)", lambda: conn.execute("MATCH (n:N) RETURN count(*)").get_all())

# The caller's transaction, a failure between batches and rel tables with two pairs: wback2.py
