"""AP-18: what an installed package must do, in a clean env, from a directory that is not the source
tree. Exits 0 and prints "smoke: ok". Optional libraries are used when they are there.

    python -I smoke_test.py
"""
import os
import sys
import tempfile

import creekdb

prefix = os.path.realpath(sys.prefix)
package = os.path.realpath(os.path.dirname(creekdb.__file__))
print("creekdb", creekdb.__version__, "from", package)
assert package.startswith(prefix), f"not the installed package: {package}"
# One libcreekdb file: not a versioned one and its link, which a wheel would hold as two copies.
libraries = sorted(name for name in os.listdir(package) if name.startswith("libcreekdb"))
assert libraries == ["libcreekdb.so"], f"the package holds {libraries}"

with tempfile.TemporaryDirectory() as directory:
    path = os.path.join(directory, "db")
    db = creekdb.Database(path, gpu_memory_limit=1 << 29)
    conn = creekdb.Connection(db)
    conn.execute("CREATE NODE TABLE P(id INT64 PRIMARY KEY, name STRING, age INT32)")
    conn.execute("CREATE REL TABLE K(FROM P TO P, w DOUBLE)")
    for i in range(6):
        conn.execute("CREATE (:P {id: $id, name: $name, age: $age})", {"id": i, "name": f"p{i}", "age": 20 + i})
    for a, b in [(0, 1), (1, 2), (3, 4)]:
        conn.execute("MATCH (a:P {id: $a}), (b:P {id: $b}) CREATE (a)-[:K {w: 1.5}]->(b)", {"a": a, "b": b})

    # On the GPU: a join, a path, an aggregate.
    assert conn.execute("MATCH (a:P)-[:K]->(b:P) RETURN a.name, b.name ORDER BY a.name").get_all() == [
        ["p0", "p1"],
        ["p1", "p2"],
        ["p3", "p4"],
    ]
    assert conn.execute("MATCH (a:P {id: 0})-[:K*1..3]->(b:P) RETURN count(*)").get_all() == [[2]]
    stmt = conn.prepare("MATCH (p:P) WHERE p.id = $id RETURN p.age")
    assert sorted(conn.execute_batch(stmt, [{"id": 1}, {"id": 2}]).get_all()) == [[0, 21], [1, 22]]
    # The JIT, which needs NVRTC.
    assert conn.execute("MATCH (p:P) RETURN sum(p.age * 2 + 1)").get_all() == [[2 * sum(range(20, 26)) + 6]]
    # An engine algorithm through libcugraph.
    conn.execute("CALL PROJECT_GRAPH('G', ['P'], ['K'])")
    groups = conn.execute("CALL wcc('G') RETURN node.id AS id, group_id ORDER BY id").get_all()
    assert groups[0][1] == groups[2][1] and groups[3][1] == groups[4][1] and groups[0][1] != groups[3][1]

    csr = conn.export_graph("G")
    assert csr.shares_storage and csr.num_edges == 3

    # Exceptions from other libraries reach Python: DuckDB's, through its own libstdc++.
    try:
        conn.execute("LOAD duckdb")
        conn.execute("ATTACH '/nonexistent/x.duckdb' AS d (dbtype duckdb)")
        raise AssertionError("attaching a missing DuckDB file did not fail")
    except RuntimeError as e:
        assert str(e), "no message"

    used = ["engine"]
    try:
        import pyarrow

        assert conn.execute("MATCH (p:P) RETURN p.id AS id ORDER BY id").to_arrow().column("id").to_pylist() == list(range(6))
        conn.execute("LOAD FROM $t RETURN *", {"t": pyarrow.table({"x": [1, 2]})})
        # And libcudf's.
        try:
            conn.register_arrow("clock", pyarrow.record_batch({"t": pyarrow.array([1], pyarrow.time32("s"))}))
            raise AssertionError("a type libcudf does not read did not fail")
        except (RuntimeError, ValueError) as e:
            assert "CUDF" in str(e) or "not supported" in str(e), str(e)
        used.append("pyarrow")
    except ImportError:
        pass
    try:
        import cudf
    except ImportError:
        cudf = None
    if cudf is not None:
        r = conn.execute("MATCH (p:P) RETURN p.id AS id, p.name AS name ORDER BY id")
        frame = r.to_cudf()
        assert frame["id"]._column.plc_column.data().ptr == r._device_buffers()[0]["data"], "to_cudf copied"
        assert frame["id"].to_arrow().to_pylist() == list(range(6))
        used.append("cudf")
        try:
            import cugraph

            assert csr.to_cugraph().number_of_edges() == 3
            conn.execute("CALL PROJECT_GRAPH('U', ['P'], ['K'], 'both')")
            components = cugraph.weakly_connected_components(conn.export_graph("U").to_cugraph())
            assert components["labels"].nunique() == 3  # {0,1,2}, {3,4}, {5}
            used.append("cugraph")
        except ImportError:
            pass
    try:
        import torch

        t = conn.execute("MATCH (p:P) RETURN p.age AS age ORDER BY p.id").to_torch("age")
        assert t.tolist() == list(range(20, 26)) and t.device.type == "cuda"
        used.append("torch")
    except ImportError:
        pass

    loaded = creekdb.check_single_libraries()
    assert "libcudf" in loaded and "libcugraph" in loaded
    for name, where in loaded.items():
        print(f"  {name}: {where}")
        if name in ("libcudf", "librmm", "libcugraph", "libkvikio"):
            assert os.path.realpath(where).startswith(prefix), f"{name} is not from this env: {where}"

    # The database is on disk: reopen it.
    conn.close()
    db.close()
    db = creekdb.Database(path, gpu_memory_limit=1 << 29)
    conn = creekdb.Connection(db)
    assert conn.execute("MATCH (p:P) RETURN count(*)").get_all() == [[6]]
    conn.close()
    db.close()

print("smoke used:", ", ".join(used))
print("smoke: ok")
