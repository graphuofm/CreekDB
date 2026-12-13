# CreekDB for Python

The Python binding of the CreekDB engine, module `creekdb`: `Database`, `Connection`, `QueryResult`, plus
data interop with cuDF, cuGraph, PyTorch, PyG, NetworkX, pandas, polars and PyArrow. The examples are in
`examples/python`, and `docs/api.md` describes the API.

```python
import creekdb

db = creekdb.Database(gpu_memory_limit=1 << 30)
conn = creekdb.Connection(db)
conn.execute("CREATE NODE TABLE Person(id INT64 PRIMARY KEY, age INT32, emb FLOAT[8])")
conn.execute("COPY Person FROM $df", {"df": frame})              # pandas, polars, PyArrow or cuDF

result = conn.execute("MATCH (p:Person) RETURN p.id AS id, p.age AS age, p.emb AS emb")
result.to_cudf()                     # no copy
result.to_torch("emb")               # no copy; a two-dimensional tensor
result.to_pandas()                   # to_polars(), to_arrow(): copied to the host

conn.execute("CALL PROJECT_GRAPH('G', ['Person'], ['Knows'])")
csr = conn.export_graph("G")         # the engine's own CSR, no copy
csr.to_torch(); csr.to_cugraph(); csr.to_pyg()

rels = conn.execute("MATCH (a:Person)-[k:Knows]->(b:Person) WHERE k.since > 2010 RETURN a, k, b")
rels.to_networkx(); rels.to_cugraph(); rels.to_pyg()
conn.subgraph(nodes="...RETURN id(p) AS id, p.emb AS x", edges="...RETURN id(a) AS src, id(b) AS dst").to_pyg()

import creekdb.ml                       # graph learning; imports torch, so not part of `import creekdb`
loader = creekdb.ml.NeighborLoader(conn, "G", seeds, fanouts=[10, 5], batch_size=512, x=("Person", "emb"))
for data in loader: ...              # torch_geometric Data per minibatch, sampled on the GPU, prefetched
creekdb.ml.write_back(conn, "Person", "score", scores)   # GPU tensor -> property, one transaction
```

## What is copied

Checked by comparing device addresses in `test/python/test_interop.py` and `test_graph_export.py`.

| From | To | Copy? |
|---|---|---|
| Result columns: numbers, strings, lists, structs, timestamps, decimals, NULL masks | cuDF | none |
| Result BOOL column | cuDF | converted on the GPU: an Arrow boolean is a bit, a cuDF one a byte |
| Result DATE column | cuDF | converted on the GPU: cuDF Python has no days resolution, it reads seconds |
| Result column: numbers, BOOL, DATE, TIMESTAMP, INTERNAL_ID, equal-length lists | torch, CuPy | none |
| Result | PyArrow, pandas, polars | one copy to the host |
| Projected graph CSR, no filter, direction FORWARD or BACKWARD | torch, CuPy, cuDF | none (`shares_storage`) |
| Projected graph with filters, several tables, or direction BOTH | same | computed once on the GPU, no host |
| cuDF frame | engine | one copy within device memory; `LOAD FROM` copies again per scan |
| Host frame | engine | one copy to the device |
| `edge_index` of PyG | — | a new tensor: two columns are not one 2 x E block of memory |
| Anything | pylibcugraph, cugraph | the arrays reach libcugraph without a copy, but libcugraph builds its own `graph_t` |

libcugraph 26.10's Python and C API reject 64-bit CSR input (`cugraph_sg_graph_create_from_csr`:
"Data type INT64 not allowed for edge type"), and the engine's CSR is 64-bit, so `to_cugraph` hands
over an edge list. `to_cugraph` needs cuGraph's Python package, which no extra installs (the engine does not
use cuGraph: `CALL wcc` and the other algorithms are its own kernels).

Memory: the engine's pool is what `rmm::mr::get_current_device_resource_ref()` gives in C++ once a database is
open, so libcugraph (when the user's cuGraph runs in the process) allocates there and `gpu_memory_limit` bounds it too. Python's cuDF allocates through
what `rmm.mr.get_current_device_resource()` holds in Python, which the engine does not change. Each buffer
frees itself through the resource that made it, so columns can move freely between the two.

An export holds the result's buffers: a frame or tensor stays valid after the result, the connection
and the database are closed, and the result stays readable after an export. Writing into a frame or
tensor writes into the result, not into the database.

Limit: `DeviceArray` has no size limit, but a cuDF column holds at most 2^31 - 1 rows, so a larger CSR goes to
torch and CuPy, not to `CsrGraph.to_cudf` or cuGraph's edge list path.

## One libcudf in the process

If the engine links one libcudf and Python's cuDF loads another copy, two RMM registries exist and
zero-copy breaks or the process misbehaves. So:

- Conda: env `creekdb-py` (`tools/python/environment.yml`) has RAPIDS Python packages on Python 3.12, and the engine is
  built against that env's libraries: `CREEKDB_ENV=creekdb-py scripts/build.sh creekdb_python`, in `build/creekdb-py`.
  Env `creekdb` stays as it is: Python 3.15, no RAPIDS Python packages, `import creekdb` works there without the
  interop.
- pip: the wheel holds no RAPIDS library. It depends on RAPIDS' wheels (`libcudf-cu12` and so on), the same
  ones `cudf-cu12` uses, and `import creekdb` asks them to load their libraries. It is compiled with env
  `creekdb-py`'s toolchain and headers, same RAPIDS version; the smoke test runs it on RAPIDS' wheels.
- `creekdb.check_single_libraries()` raises if any RAPIDS or CUDA library is mapped from two files.

Do not install the wheel into a conda env with conda's libcudf: use the conda package there.

## Tests

```
CREEKDB_ENV=creekdb-py scripts/build.sh creekdb_python
ctest --test-dir build/release -R '^python\.'     # any build directory; they use build/creekdb-py
```

`python.binding` needs no other package and runs in env `creekdb` too. The other tests skip (exit 77)
without env `creekdb-py` and `build/creekdb-py`.

## Packages

No package is published yet. These scripts build and test them locally; nothing here uploads anything.

```
tools/python/build_wheel.sh     # dist/creekdb-*-cp312-cp312-manylinux_2_34_x86_64.whl: CUDA 12, sm_70 to sm_90 + PTX
tools/python/smoke_test.sh wheel
conda/build.sh                  # conda/out/: conda package from conda/recipe
scripts/make_release.sh <dir>   # the release files: these two wheels, the creek tarball, SHA256SUMS (docs/install.md)
tools/python/smoke_test.sh conda
```

The wheel:

- `libcreekdb.so`, `_creekdb` and every plug-in (also those of the connectors wheel, and DuckDB and ICU inside it) share
  ONE C++ runtime: the build env's libstdc++, shipped in the creekdb wheel as `libstdc++-creekdb.so.6` (stripped, 3.8 MB);
  they pass std::string, std::function, shared_ptr and exceptions to each other. RAPIDS' libraries keep the
  system's libstdc++.so.6. The CUDA runtime is linked statically; libgcc_s is the system's, libcuda the
  driver's. Everything RAPIDS is a dependency, resolved through `import creekdb` loading it.
- Every graph algorithm and exact vector search are built in. CAGRA, the approximate index for vector tables above
  50,000 vectors, is an optional plug-in in the wheel (`libcreekdb_cuvs.so`) that loads cuVS on first use (without
  creekdb[vector] such tables are searched exactly); cuGraph is neither in the wheel nor a dependency of any extra.
  `pip install creekdb` brings only libcudf, RMM, kvikio, NVRTC and what they need: 11 wheels,
  0.90 GB download, 1.61 GB installed (measured 2026-12-07; the creekdb wheel is 53 MB / 170 MB of it). `creekdb[vector]` adds cuVS
  and the CUDA math libraries it needs (cuBLAS, cuSPARSE, cuSOLVER, NCCL); on 2026-12-07, with libcugraph still in,
  `creekdb[graph,vector,connectors]` was 20 wheels, 4.02 GB download (libcugraph 0.97 GB of it).
- NVRTC is NVIDIA's wheel (`nvidia-cuda-nvrtc-cu12`, through `cuda-toolkit[nvrtc]==12.*` as libcudf names it), a
  dependency of the creekdb wheel that `import creekdb` loads; libnvrtc opens `libnvrtc-builtins` next to itself. The
  expression JIT asks it for a cubin for the GPU (loads on any 12.x driver), and for PTX of the newest architecture
  it knows only when the GPU is newer than that.
- The connectors (LOAD duckdb, sqlite, postgres, httpfs, llm) are plug-ins in a second wheel, `creekdb_connectors`
  (`creekdb[connectors]`, also in `[all]`), with libcurl, DuckDB, libpq, SQLite and what they need inside under private
  names. The base wheel carries none of them; `import creekdb` finds the companion wheel's directory if it is installed.
- auditwheel says `manylinux_2_39`, judging symbol versions of libstdc++ by name, though the wheel brings that
  libstdc++ itself; `build_wheel.sh` sets `manylinux_2_34`, the
  real floor (glibc 2.34, GCC 7 libgcc_s).
- Python 3.12 only (`cp312`), and x86-64. `libcuda.so.1` comes from the driver.

The smoke test (`tools/python/smoke_test.py`) runs in the clean env from an empty directory: the engine alone first,
then with PyArrow, cuDF and cuGraph, comparing device addresses and checking that each library is mapped once.
`ctest -R python.package` reruns it when the env is there, and skips otherwise. The test envs are large and can be
deleted afterwards.
