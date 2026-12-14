# Installing the prebuilt release

The release at `<release-url>` has everything needed to run CreekDB without a compiler:

| File | What it is |
|---|---|
| `creek-0.1.0-linux-x86_64.tar.gz` | creek for PostgreSQL 14 to 18: the extension (a `creek.so` for each version), the engine `libcreekdb` and its plug-ins, `try.sh`, `install.sh`, `cookbook.sql`, and `environment.yml` for the libraries they need |
| `creek-0.1.0-linux-x86_64-static.tar.gz` | the same for PostgreSQL 14 to 18 without conda: an engine with libcudf, the CUDA runtime and NVRTC inside, plus the `creekdb` shell; see "Self-contained" below |
| `creekdb-0.1.0-cp312-cp312-manylinux_2_34_x86_64.whl` | the engine for Python 3.12 |
| `creekdb_connectors-0.1.0-cp312-cp312-manylinux_2_34_x86_64.whl` | optional: the engine's connectors (`LOAD duckdb`, `sqlite`, `postgres`, `httpfs`, `llm`) |
| `SHA256SUMS` | checksums of the files above |

All of them need Linux on x86-64 and an NVIDIA GPU of architecture sm_70 (Volta) or newer with a driver
for CUDA 12 (version 525 or newer): V100, T4, A10, A100, L4, H100 and newer. The code is built for
sm_70, 75, 80, 86, 89 and 90, plus PTX that newer GPUs compile when the library loads (the self-contained
tarball: sm_70 to sm_120, see below).
[`platforms.md`](platforms.md) has the details. To check the machine:

```bash
nvidia-smi --query-gpu=name,compute_cap,driver_version --format=csv
```

## Self-contained: no conda

`creek-0.1.0-linux-x86_64-static.tar.gz` (638 MB to download, 1.03 GB unpacked; 520 MB and 860 MB built with `--prune`, below) needs nothing but
the NVIDIA driver (CUDA 12, version 525 or newer), glibc 2.34 or newer (Ubuntu 22.04, Debian 12, RHEL 9
and newer; not RHEL 8) and `libgcc_s.so.1`, which every Linux system has. `lib/libcreekdb.so` holds
libcudf, RMM, kvikio, nvCOMP, the CUDA runtime, NVRTC and its own libstdc++. It exports only CreekDB's
own symbols (the C API and `creekdb::`), none of theirs, so it also loads into a PostgreSQL that has the
system's older libstdc++ and OpenSSL loaded: no `LD_LIBRARY_PATH`, no `--rapids`. It has machine code
for sm_70, 75, 80, 86, 90, 100 and 120 (Volta to Blackwell) and PTX of compute_120; see
[`platforms.md`](platforms.md). The one thing missing is CAGRA, the approximate vector index for large
tables, which needs cuVS: vector indexes are exact at every size here, and the engine opens no cuVS
plug-in even if one is in its directory (`install.sh` removes those an earlier install left). The
shell `bin/creekdb` has no line editing or history (libedit is not part of the system).

```bash
curl -LO <release-url>/creek-0.1.0-linux-x86_64-static.tar.gz
tar -xzf creek-0.1.0-linux-x86_64-static.tar.gz
cd creek-0.1.0-linux-x86_64-static
bin/creekdb                                  # the shell: an in-memory database
./try.sh < cookbook.sql                      # with a PostgreSQL 18 on PATH (or PGBIN=its bin directory)
sudo ./install.sh --pg-bin /usr/lib/postgresql/16/bin   # into a server you have, PostgreSQL 14 to 18
```

`try.sh` and `install.sh` work as described below, without the conda environment.

## creek: try it

You need conda; [miniforge](https://github.com/conda-forge/miniforge) is the smallest way to get it.
The environment holds only libraries and programs: RAPIDS 26.10 (libcudf, RMM), the CUDA 12.6 runtime
and NVRTC, and PostgreSQL 18: under 2.5 GB to download, 6 GB on disk.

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

## creek: into the PostgreSQL you already have

creek works with PostgreSQL 14, 15, 16, 17 and 18: a distribution's package (`apt install postgresql`),
the PGDG packages (apt.postgresql.org, yum.postgresql.org), a conda env, or your own build. You still
need the conda environment above, for the RAPIDS and CUDA libraries the engine uses (its PostgreSQL 18
then goes unused). For a system server, create it where the server's account can read it and only
root can change it, since the server loads its libraries. `sudo conda env create` alone is not enough:
conda hard-links the files from your own package cache, so they stay yours. Give root its own cache
and copies (or use a miniforge that root installed):

```bash
sudo env CONDA_PKGS_DIRS=/opt/creek-pkgs CONDA_ALWAYS_COPY=true "$(command -v conda)" env create -p /opt/creek-env -f environment.yml
sudo ./install.sh --pg-bin /usr/lib/postgresql/16/bin --rapids /opt/creek-env/lib
```

For a server of your own (an `initdb` cluster of a PostgreSQL you built, say), no root is needed:

```bash
conda activate creek                          # the env of environment.yml: install.sh links its lib
./install.sh --pg-bin /path/to/postgresql/bin
```

`install.sh` copies creek into the server's own directories. Name the server with `--pg-bin` (or
`--pg-config`): without it, `install.sh` takes the `postgres` on PATH, but when that is a conda env's
(the activated `creek` env's PostgreSQL 18, say) and `/usr/lib/postgresql/*/bin` (Debian, Ubuntu) or
`/usr/pgsql-*/bin` (Red Hat family) exist, it stops and lists them. It puts, for that server's version:

| Where | What |
|---|---|
| `<pkglibdir>/creek.so` | the extension, built for that major version |
| `<pkglibdir>/creekdb/` | the engine `libcreekdb` and its plug-ins; creek.so looks there by itself |
| `<pkglibdir>/creekdb/rapids` | a link to the conda env's `lib` (RAPIDS, CUDA runtime), where the engine looks for them; not made when the server is that env's own |
| `<sharedir>/extension/creek.control`, `creek--0.1.sql` | the extension's SQL |

`<pkglibdir>` and `<sharedir>` are what the server's `pg_config` says (without `pg_config`,
`install.sh` knows the usual layouts). No setting has to name a path. Files are replaced by renaming
new copies over them, so installing a new version under a running server does not disturb the
processes running. Restart the server afterwards: the server keeps the creek.so it loaded when it
started, but the creek worker loads the engine when it starts, so a worker that restarts (after a
crash, say) would already load the new engine under the old creek.so. A system server's directories belong to root: run
`install.sh` with `sudo`, and give `--rapids`, as `sudo` drops `CONDA_PREFIX`. Run as root, it checks
that the server's account (`postgres`, or `--pg-user`) can reach the RAPIDS directory (a home directory
of mode 0750 stops it) and warns when someone other than root can change it. The conda env must stay
where it is: the server loads the libraries from it.

Then add to the cluster's `postgresql.conf` (or `ALTER SYSTEM SET shared_preload_libraries = 'creek'`),
restart the server, and run `CREATE EXTENSION creek;` in the database named by `creek.database`
(default `postgres`):

```
shared_preload_libraries = 'creek'    # keep any libraries already listed, comma-separated
```

Then follow "Use it on your tables" in the [README](../README.md): map your tables, `creek.refresh`,
`creek.cypher`. `./install.sh --uninstall` (same `--pg-bin`) removes the files again.

**A server not from conda.** The engine and RAPIDS need newer system libraries than distributions
ship: the C++ library of GCC 13 and OpenSSL 3.2. A distribution's server loads its own, older copies
when it starts (through ICU and its SSL support), and the creek worker then cannot load the engine:
`creek.refresh` fails with `GLIBCXX_3.4.32 not found` or `OPENSSL_3.2.0 not found`. Such a server must
run with the conda env's `lib` first on `LD_LIBRARY_PATH`; it then starts with the env's newer copies,
which serve the rest of the server as well. `install.sh` prints the line for your server. On Debian
and Ubuntu it goes into `/etc/postgresql/<version>/<cluster>/environment`:

```
LD_LIBRARY_PATH = '/path/to/conda/envs/creek/lib'
```

Elsewhere, an `Environment=LD_LIBRARY_PATH=...` line in the server's systemd unit (`systemctl edit`),
or `LD_LIBRARY_PATH=... pg_ctl -D <data directory> start`. A server from a conda env needs nothing.

`try.sh` works with these servers too, without `install.sh` and without root:
`PGBIN=/usr/lib/postgresql/16/bin ./try.sh` starts a private cluster of that installation from the
unpacked tree (and sets `LD_LIBRARY_PATH` for it). PostgreSQL 14 to 17 read extension files only from
their own share directory, so `try.sh` runs them from a copy of their layout in its temporary directory
that holds creek's files; nothing is written into the installation. A PostgreSQL 14 to 17 from conda
cannot run from such a copy (its paths are fixed when conda installs it): there `try.sh` needs creek
installed into it first.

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

```output
[[2]]
```

Every graph algorithm (PageRank, WCC, SCC, Louvain, Leiden, k-core, `NODE2VEC`, ...) and exact vector search
(`CREATE_VECTOR_INDEX`, `QUERY_VECTOR_INDEX`, at any size) are built in and need no extra. Extras, named after the
wheel's URL:

| Extra | Brings | Needed for |
|---|---|---|
| `vector` (optional) | libcuvs | CAGRA, an approximate index used instead of exact search for tables above 50,000 vectors; without it those are searched exactly |
| `rapids` | cudf-cu12 | `to_cudf()` in Python |
| `frames` | pandas, polars, pyarrow | loading and returning data frames |

```bash
pip install --extra-index-url=https://pypi.nvidia.com \
    "creekdb[vector] @ <release-url>/creekdb-0.1.0-cp312-cp312-manylinux_2_34_x86_64.whl"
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
`scripts/make_release.sh <outdir>` makes the files above; `scripts/make_release.sh --static <outdir>` the
self-contained tarball. That one needs the conda env of `conda/creekdb-static.yml` (CUDA 12.9 with static
runtime, NVRTC and nvJitLink; no RAPIDS) and first builds libcudf 26.10.02 and its dependencies from
source as static libraries with `scripts/build_static_deps.sh` (into `~/creekdb-static-deps`: 1.5 GB
installed plus a 3 GB build tree; 2 h 40 min with 6 jobs on a shared 32-core machine).
`--static --prune 70,80,90,100,120,ptx120` keeps only that device code (one machine code per major
version), by `nvprune` and a second link, without building anything again. A development
build against them: `CREEKDB_STATIC_DEPS=$(scripts/build_static_deps.sh --prefix) scripts/build.sh`
(build directory `build/static`).
