# CreekDB on Google Colab (free T4 GPU)

The free Colab GPU is an NVIDIA T4 (architecture sm_75, 16 GB). CreekDB runs on sm_70 and newer
(`docs/platforms.md`), so the same steps work on Colab's paid L4, A100 and H100 runtimes.

The pip wheel is not published yet, so these cells cannot be run as they are. `<release-url>` below
stands for the GitHub release that will hold `creekdb-0.1.0-cp312-cp312-manylinux_2_34_x86_64.whl`;
until then, `tools/python/build_wheel.sh` builds that wheel on your own machine.

## What the wheel needs from Colab

| Wheel | Needs | Colab (checked 2025; run the first cell to see yours) |
|---|---|---|
| `cp312` | Python 3.12 exactly | Python 3.12 since August 2025 |
| `manylinux_2_34_x86_64` | glibc 2.34 or newer, x86-64 | Ubuntu 22.04, glibc 2.35 |
| CUDA runtime 12.6 and NVRTC 12.6, inside the wheel | an NVIDIA driver for CUDA 12 (version 525 or newer) | driver 550 (CUDA 12.4); CUDA 12.x minor version compatibility covers the difference |
| device code | sm_70 or newer | T4, sm_75: machine code for it is in the library |
| `libcudf-cu12==26.10.*` and the other RAPIDS 26.10 wheels | pip downloads them: 0.9 GB for the engine alone, more with the `graph` extra (libcugraph and the CUDA math libraries it needs) | Colab preinstalls an older `cudf-cu12`; see below |

The driver is older than the CUDA 12.6 the wheel was built with. That works for machine code (cubins), which is
everything in the library for sm_70 to sm_90. Fused expression kernels are compiled at run time by NVRTC as cubins
for the device, not PTX, for this reason.

The wheel depends on RAPIDS 26.10's libraries. Colab's own `cudf-cu12` is another version: importing it next to
`creekdb` would load a second libcudf (`creekdb.check_single_libraries()` reports it). To use cuDF and cuGraph from
Python as well, install the extra `creekdb[rapids]`, which upgrades them to 26.10 (restart the runtime when pip
asks). Nothing below needs it.

Graph algorithms such as `CALL wcc` run through a plug-in that needs libcugraph, which the extra `creekdb[graph]`
installs. Without it the rest of the engine works, and such a call fails with a message that names the extra.

## Cells

First choose **Runtime → Change runtime type → T4 GPU**. Then:

```python
!nvidia-smi --query-gpu=name,compute_cap,driver_version,memory.total --format=csv
!python --version
```

```python
!pip install "creekdb[graph] @ <release-url>/creekdb-0.1.0-cp312-cp312-manylinux_2_34_x86_64.whl" --extra-index-url=https://pypi.nvidia.com
# with cuDF / cuGraph interop in Python as well (to_cudf, to_cugraph):
# !pip install "creekdb[graph,rapids] @ <release-url>/creekdb-0.1.0-cp312-cp312-manylinux_2_34_x86_64.whl" --extra-index-url=https://pypi.nvidia.com
```

### A small graph

`Database()` is in memory. `gpu_memory_limit` caps what the engine takes from the GPU (here 4 GiB of the T4's 16).
`Knows` has a valid time: `[vf, vt)` is when the friendship held, and a NULL `vt` means it still does.

```python
import creekdb

db = creekdb.Database(gpu_memory_limit=4 << 30)
conn = creekdb.Connection(db)
conn.execute("CREATE NODE TABLE Person(name STRING PRIMARY KEY, age INT64)")
conn.execute("CREATE REL TABLE Knows(FROM Person TO Person, vf INT64, vt INT64, VALID TIME (vf, vt))")
conn.execute("""
    CREATE (:Person {name: 'Alice', age: 30}), (:Person {name: 'Bob', age: 25}),
           (:Person {name: 'Carol', age: 35}), (:Person {name: 'Dan', age: 41}),
           (:Person {name: 'Erin', age: 29}), (:Person {name: 'Frank', age: 52})
""")
for a, b, vf, vt in [("Alice", "Bob", 1, 6), ("Alice", "Carol", 4, None), ("Bob", "Dan", 3, 8),
                     ("Carol", "Dan", 5, None), ("Carol", "Erin", 2, 4), ("Frank", "Frank", 0, None)]:
    conn.execute("MATCH (a:Person {name: $a}), (b:Person {name: $b}) CREATE (a)-[:Knows {vf: $vf, vt: $vt}]->(b)",
                 {"a": a, "b": b, "vf": vf, "vt": vt})
```

### Two hops

```python
conn.execute("""
    MATCH (a:Person {name: 'Alice'})-[:Knows]->(m:Person)-[:Knows]->(f:Person)
    RETURN m.name AS via, f.name AS friend_of_friend, f.age AS age ORDER BY via, friend_of_friend
""").get_all()
# [['Bob', 'Dan', 41], ['Carol', 'Dan', 41], ['Carol', 'Erin', 29]]
```

### A cuGraph algorithm

`PROJECT_GRAPH` names a graph over tables; `CALL wcc` runs cuGraph's weakly connected components inside the
engine, on the engine's CSR in GPU memory.

```python
conn.execute("CALL PROJECT_GRAPH('Social', ['Person'], ['Knows'])")
conn.execute("CALL wcc('Social') RETURN node.name AS name, group_id ORDER BY name").get_all()
# [['Alice', 0], ['Bob', 0], ['Carol', 0], ['Dan', 0], ['Erin', 0], ['Frank', 5]]: Frank is alone
```

### A time window

`DURING VALID TIME PERIOD(a, b)` keeps what was valid at some point in `[a, b)`; `AT VALID TIME t` is the graph
as of one moment.

```python
conn.execute("""
    MATCH (a:Person {name: 'Alice'})-[:Knows]->(m:Person)-[:Knows]->(f:Person)
    DURING VALID TIME PERIOD(6, 9)
    RETURN m.name AS via, f.name AS friend_of_friend ORDER BY via, friend_of_friend
""").get_all()
# [['Carol', 'Dan']]: Alice-Bob ended at 6 and Carol-Erin at 4

conn.execute("""
    MATCH (a:Person {name: 'Alice'})-[:Knows]->(m:Person)-[:Knows]->(f:Person)
    AT VALID TIME 3
    RETURN m.name AS via, f.name AS friend_of_friend
""").get_all()
# [['Bob', 'Dan']]
```

Results also convert to pandas (`.to_pandas()`, copied to the host) and, with `creekdb[rapids]`, to cuDF without a
copy (`.to_cudf()`). More: `examples/python` (cuGraph, temporal paths, GNN sampling, GraphRAG), `docs/api.md`,
`docs/temporal.md`.

```python
conn.close()
db.close()
```

## Not tested on a real T4

The T4 path was checked on an RTX A5000 by building the library as PTX for compute_70 only, which forces every
CreekDB kernel through the oldest code path, and running the GPU test suites. The cells above, from
`import creekdb` on, ran against that build (2026-12-06, 1 GiB limit) and printed the results shown. The wheel
itself has not been installed on Colab: the tags, Python and driver above are read from Colab's release notes and
user reports, not from a Colab session. On a T4, expect less speed than on newer GPUs (no bfloat16 hardware, slow
FP64, 64 KiB shared memory per SM) and keep the graph within its 16 GB.
