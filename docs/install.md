# Installing the prebuilt release

The release at `<release-url>` has everything needed to run CreekDB without a compiler:

| File | What it is |
|---|---|
| `creek-0.1.0-linux-x86_64.tar.gz` | creek for PostgreSQL 18: the extension, the engine `libcreekdb` and its plug-ins, `try.sh`, `cookbook.sql`, and `environment.yml` for the libraries they need |
| `creekdb-0.1.0-cp312-cp312-manylinux_2_34_x86_64.whl` | the engine for Python 3.12 |
| `creekdb_connectors-0.1.0-cp312-cp312-manylinux_2_34_x86_64.whl` | optional: the engine's connectors (`LOAD duckdb`, `sqlite`, `postgres`, `httpfs`, `llm`) |
| `SHA256SUMS` | checksums of the files above |

All of them need Linux on x86-64 and an NVIDIA GPU of architecture sm_70 (Volta) or newer with a driver
for CUDA 12 (version 525 or newer): V100, T4, A10, A100, L4, H100 and newer. The code is built for
sm_70, 75, 80, 86, 89 and 90, plus PTX that newer GPUs compile when the library loads.
[`platforms.md`](platforms.md) has the details. To check the machine:

```bash
nvidia-smi --query-gpu=name,compute_cap,driver_version --format=csv
```

## creek: try it

You need conda; [miniforge](https://github.com/conda-forge/miniforge) is the smallest way to get it.
The environment holds only libraries and programs: RAPIDS 26.10 (libcudf, RMM, cuGraph), the CUDA
12.6 runtime and NVRTC, and PostgreSQL 18: about 2.5 GB to download, 6 GB on disk.

```bash
curl -LO <release-url>/creek-0.1.0-linux-x86_64.tar.gz
tar -xzf creek-0.1.0-linux-x86_64.tar.gz
cd creek-0.1.0-linux-x86_64
conda env create -f environment.yml          # an environment named "creek"
conda activate creek
./try.sh
```

`try.sh` starts a private PostgreSQL server with creek loaded and a sample graph of 2,000 persons and
20,000 relationships, prints a few queries to paste, and opens `psql`. The server listens only on a
unix socket in a temporary directory. When you quit `psql`, it stops and its files are removed.

To run the statements of the cookbook instead, one for each kind of question creek answers:

```bash
./try.sh < cookbook.sql
```

Each statement prints its rows. `CREEK_GPU_MB=2048 ./try.sh` lets the creek worker use 2 GiB of GPU
memory instead of 1 GiB.

To check the download first: `sha256sum -c SHA256SUMS --ignore-missing` in the directory that holds
the tarball and `SHA256SUMS`.

## creek: on your own tables

The PostgreSQL 18 of the `creek` environment can load creek from the unpacked directory. Create a
database cluster with that environment's `initdb` (or use an existing one of PostgreSQL 18 from the
same environment) and add these lines to its `postgresql.conf`, with the path where you unpacked the
tarball:

```
shared_preload_libraries = 'creek'
dynamic_library_path = '/path/to/creek-0.1.0-linux-x86_64/pg/lib:$libdir'
extension_control_path = '/path/to/creek-0.1.0-linux-x86_64/pg/share:$system'
```

Start the server from the activated environment (`pg_ctl -D <data directory> start`), then follow
"Use it on your tables" in the [README](../README.md): `CREATE EXTENSION creek`, map your tables,
`creek.refresh`, `creek.cypher`.

creek.so finds the engine in the `lib` directory next to it, and the engine finds RAPIDS and CUDA in
the environment's `lib` directory through the server program's own search path. A PostgreSQL 18 that
is not from the conda environment (a distribution package, say) does not know that directory; such a
server needs `LD_LIBRARY_PATH` set to the environment's `lib` in its own environment, which we have
not tested.

## The engine from Python

The wheel needs Python 3.12. It brings no RAPIDS library itself: pip installs RAPIDS' own wheels
(`libcudf-cu12` and the rest, about 0.9 GB), the same ones `cudf-cu12` uses. Use a virtual environment
or a conda environment without conda's libcudf.

```bash
pip install --extra-index-url=https://pypi.nvidia.com \
    "<release-url>/creekdb-0.1.0-cp312-cp312-manylinux_2_34_x86_64.whl"
```

```python
import creekdb
db = creekdb.Database(gpu_memory_limit=1 << 30)
conn = creekdb.Connection(db)
print(conn.execute("RETURN 1 + 1 AS two").get_all())
```

Extras, named after the wheel's URL:

| Extra | Brings | Needed for |
|---|---|---|
| `graph` | libcugraph | `CALL wcc`, `scc` and the other cuGraph algorithms (PageRank, Louvain, k-core work without it) |
| `vector` | libcuvs | vector indexes |
| `rapids` | cudf-cu12, cugraph-cu12 | `to_cudf()`, `to_cugraph()` in Python |
| `frames` | pandas, polars, pyarrow | loading and returning data frames |

```bash
pip install --extra-index-url=https://pypi.nvidia.com \
    "creekdb[graph,vector] @ <release-url>/creekdb-0.1.0-cp312-cp312-manylinux_2_34_x86_64.whl"
```

The connectors are a second wheel. `creekdb[connectors]` looks for it on an index, where it is not, so
install it from its URL:

```bash
pip install "<release-url>/creekdb_connectors-0.1.0-cp312-cp312-manylinux_2_34_x86_64.whl"
```

[`tools/python/README.md`](../tools/python/README.md) describes the Python API, and
[`examples/colab/`](../examples/colab/README.md) runs it on a free Colab T4.

## Docker

[`docker/`](../docker/README.md) has a Dockerfile that builds an image from the creek tarball whose
default command is `try.sh`.

## Building it yourself

The README's "Try it" section and [`getting-started.md`](getting-started.md) build from source.
`scripts/make_release.sh <outdir>` makes the files above.
