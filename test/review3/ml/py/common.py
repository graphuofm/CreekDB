import traceback
import pandas as pd
import torch
import creekdb, creekdb.ml

GPU_MEMORY = 1 << 30

def open_db(n=20, edges=None):
    db = creekdb.Database(gpu_memory_limit=GPU_MEMORY)
    conn = creekdb.Connection(db)
    conn.execute("CREATE NODE TABLE N(id INT64 PRIMARY KEY, x FLOAT[3], y INT64, f DOUBLE)")
    conn.execute("CREATE REL TABLE E(FROM N TO N, w DOUBLE)")
    nodes = pd.DataFrame({"id": list(range(n)), "x": [[float(i), i + 0.5, -float(i)] for i in range(n)],
                          "y": [i * 10 for i in range(n)], "f": [i / 4 for i in range(n)]})
    if edges is None:
        edges = [(i, (i + j) % n) for i in range(n) for j in (1, 2, 5)]
    e = pd.DataFrame({"src": [a for a, _ in edges], "dst": [b for _, b in edges], "w": [1.0 + (a % 3) for a, _ in edges]})
    conn.copy_from("N", nodes)
    conn.copy_from("E", e)
    conn.execute("CALL PROJECT_GRAPH('G', ['N'], ['E'])")
    return db, conn

def attempt(label, fn):
    try:
        out = fn()
        print(f"[{label}] ->", out)
        return out
    except BaseException as e:
        print(f"[{label}] raised {type(e).__name__}: {str(e)[:300]}")
        return None
