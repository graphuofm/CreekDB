# FeatureStore: chunk boundaries, deleted rows, NULLs, cache after writes, index forms.
from common import *
import torch_geometric
print("pyg", torch_geometric.__version__)

db, conn = open_db(n=20)
def table_y():
    return {r[0]: r[1] for r in conn.execute("MATCH (n:N) RETURN n.id, n.y").get_all()}

# chunk boundaries: 20 rows, chunk_rows 7 (7, 7, 6), 1, 20, 21
for cr in (1, 7, 20, 21):
    fs = creekdb.ml.FeatureStore(conn, chunk_rows=cr)
    y = fs.tensor("N", "y"); x = fs.tensor("N", "x"); f = fs.tensor("N", "f")
    ok = y.tolist() == [i * 10 for i in range(20)] and x.tolist() == [[float(i), i + 0.5, -float(i)] for i in range(20)] and f.tolist() == [i / 4 for i in range(20)]
    print(f"chunk_rows={cr}: dtype {y.dtype} {x.dtype} {f.dtype}, shapes {tuple(y.shape)} {tuple(x.shape)}, equal to the table: {ok}")
fs = creekdb.ml.FeatureStore(conn, chunk_rows=7, cache=False)
idx = [19, 0, 7, 6, 13, 14, 0]
print("cache=False rows", idx, "->", fs.tensor("N", "y", idx).tolist())
attempt("cache=False empty index", lambda: (fs.tensor("N", "x", []).shape, fs.tensor("N", "x", []).dtype))
attempt("cache=True empty index", lambda: (creekdb.ml.FeatureStore(conn).tensor("N", "x", []).shape))
attempt("index out of range (cache=False)", lambda: fs.tensor("N", "y", [25]).tolist() if fs.tensor("N", "y", [25]) is not None else None)
attempt("bool mask index (cache=True)", lambda: creekdb.ml.FeatureStore(conn).tensor("N", "y", torch.tensor([False, False, True] + [False] * 17)).tolist())

# the cache after writes
cached = creekdb.ml.FeatureStore(conn)
before = cached.tensor("N", "y").clone()
conn.execute("MATCH (n:N {id: 3}) SET n.y = 12345")
print("after SET: cached store row 3:", int(cached.tensor("N", "y")[3]), " fresh store row 3:", int(creekdb.ml.FeatureStore(conn).tensor("N", "y")[3]), " table:", table_y()[3])
creekdb.ml.write_back(conn, "N", "y", torch.tensor([777]), index=[4])
print("after creekdb.ml.write_back: cached store row 4:", int(cached.tensor("N", "y")[4]), " table:", table_y()[4])
# PyG interface
if hasattr(cached, "put_tensor"):
    cached.put_tensor(torch.tensor([111, 222]), group_name="N", attr_name="y", index=torch.tensor([5, 6]))
    print("put_tensor(index=[5,6]): store", cached.get_tensor(group_name="N", attr_name="y", index=torch.tensor([5, 6])).tolist(), "table", table_y()[5], table_y()[6])
    y_before = table_y()
    attempt("put_tensor(index=slice(10, 12))", lambda: cached.put_tensor(torch.tensor([-1, -2]), group_name="N", attr_name="y", index=slice(10, 12)))
    y_after = table_y()
    print("rows changed by put_tensor(index=slice(10, 12)):", {k: (y_before[k], y_after[k]) for k in y_after if y_before[k] != y_after[k]})
    attempt("get_tensor(index=slice(10, 12))", lambda: cached.get_tensor(group_name="N", attr_name="y", index=slice(10, 12)).tolist())
    attempt("get_tensor(index=7)", lambda: cached.get_tensor(group_name="N", attr_name="y", index=7).tolist())
    attempt("get_tensor_size", lambda: cached.get_tensor_size(group_name="N", attr_name="x"))
    attempt("get_all_tensor_attrs", lambda: [(a.group_name, a.attr_name) for a in cached.get_all_tensor_attrs()])

# deleted rows (M3: zero), trailing deleted rows, all requested rows deleted
conn.execute("MATCH (n:N) WHERE n.id IN [2, 8, 18, 19] DETACH DELETE n")
fresh = creekdb.ml.FeatureStore(conn, chunk_rows=7)
y = fresh.tensor("N", "y")
print("after deleting 2, 8, 18, 19: rows", y.shape[0], " y[2], y[8]:", int(y[2]), int(y[8]), " num_rows:", fresh.num_rows("N"))
nc = creekdb.ml.FeatureStore(conn, chunk_rows=7, cache=False)
attempt("cache=False, rows [2, 8] (both deleted)", lambda: nc.tensor("N", "y", [2, 8]))
attempt("cache=False, rows [1, 2, 3]", lambda: nc.tensor("N", "y", [1, 2, 3]).tolist())
attempt("cache=False, rows [18, 19] (deleted tail)", lambda: nc.tensor("N", "y", [18, 19]))
print("stale cache after DELETE: cached row 2 =", int(cached.tensor("N", "y")[2]), "(deleted in the table)")
# NULLs
conn.execute("MATCH (n:N {id: 15}) SET n.f = NULL")
attempt("NULL in the last chunk", lambda: creekdb.ml.FeatureStore(conn, chunk_rows=7).tensor("N", "f").shape)
# rel table features
attempt("rel property", lambda: creekdb.ml.FeatureStore(conn, chunk_rows=16).tensor("E", "w").shape)
attempt("unknown table", lambda: creekdb.ml.FeatureStore(conn).tensor("Nope", "w"))
attempt("unknown property", lambda: creekdb.ml.FeatureStore(conn).tensor("N", "nope"))
attempt("string property", lambda: conn.execute("ALTER TABLE N ADD s STRING DEFAULT 'a'") and creekdb.ml.FeatureStore(conn).tensor("N", "s"))
# small autocommit writes right before reading (CPU delta, merged later)
conn.execute("CREATE (:N {id: 100, x: [1.0, 2.0, 3.0], y: 4242, f: 1.5})")
conn.execute("MATCH (n:N {id: 0}) SET n.y = 31337")
conn.execute("MATCH (n:N {id: 1}) DELETE n") if False else None
f2 = creekdb.ml.FeatureStore(conn, chunk_rows=7)
y2 = f2.tensor("N", "y")
print("right after CREATE + SET: rows", y2.shape[0], " last row:", int(y2[-1]), " row 0:", int(y2[0]))
print(conn.execute("CALL FEATURE_CHUNK('N', ['y'], start := 18, count := 100) RETURN offset, y").get_all())
attempt("FEATURE_CHUNK count overflow", lambda: conn.execute("CALL FEATURE_CHUNK('N', ['y'], start := 5, count := 9223372036854775807) RETURN offset, y").get_all()[:2])
attempt("FEATURE_CHUNK count 0", lambda: conn.execute("CALL FEATURE_CHUNK('N', ['y'], start := 5, count := 0) RETURN offset, y").get_all())
attempt("FEATURE_CHUNK start past the end", lambda: conn.execute("CALL FEATURE_CHUNK('N', ['y'], start := 500) RETURN offset, y").get_all())
attempt("FEATURE_CHUNK no properties", lambda: conn.execute("CALL FEATURE_CHUNK('N', [], start := 18) RETURN offset").get_all())
