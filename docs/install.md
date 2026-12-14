# Installing the prebuilt release

The release at https://github.com/graphuofm/CreekDB/releases/tag/v0.1.0 has everything needed to run
CreekDB without a compiler:

| File | What it is |
|---|---|
| `creek-0.1.0-linux-x86_64-static.tar.gz` | **Recommended.** creek for PostgreSQL 14 to 18, self-contained: needs only the NVIDIA driver, glibc 2.34 or newer and your PostgreSQL. An engine with libcudf, the CUDA runtime and NVRTC inside, `try.sh`, `install.sh`, `cookbook.sql` and the `creekdb` shell; see "Self-contained" below |
| `creek-0.1.0-linux-x86_64.tar.gz` | the same with conda (`environment.yml` for the RAPIDS libraries): for CAGRA, the approximate vector index for large tables (it needs cuVS), or for a Linux with glibc older than 2.34 (RHEL 8) |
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

## Self-contained: no conda (recommended)

`creek-0.1.0-linux-x86_64-static.tar.gz` (about 520 MB to download, 860 MB unpacked) needs nothing but
the NVIDIA driver (CUDA 12, version 525 or newer), glibc 2.34 or newer (Ubuntu 22.04, Debian 12, RHEL 9
and newer; not RHEL 8) and `libgcc_s.so.1`, which every Linux system has. `lib/libcreekdb.so` holds
libcudf, RMM, kvikio, nvCOMP, the CUDA runtime, NVRTC and its own libstdc++. It exports only CreekDB's
own symbols (the C API and `creekdb::`), none of theirs, so it also loads into a PostgreSQL that has the
system's older libstdc++ and OpenSSL loaded: no `LD_LIBRARY_PATH`, no `--rapids`. It has machine code
for sm_70, 80, 90, 100 and 120, one per major version (Volta to Blackwell; a T4 runs the sm_70 code,
an A10 or L4 the sm_80 code), and PTX of compute_120; see [`platforms.md`](platforms.md). The tarball
with every architecture's own code (638 MB, 1.03 GB unpacked) is not published:
`scripts/make_release.sh --static` without `--prune` makes it. The one thing missing is CAGRA, the approximate vector index for large
tables, which needs cuVS: vector indexes are exact at every size here, and the engine opens no cuVS
plug-in even if one is in its directory (`install.sh` removes those an earlier install left). The
shell `bin/creekdb` has no line editing or history (libedit is not part of the system).

```bash
curl -LO https://github.com/graphuofm/CreekDB/releases/download/v0.1.0/creek-0.1.0-linux-x86_64-static.tar.gz
tar -xzf creek-0.1.0-linux-x86_64-static.tar.gz
cd creek-0.1.0-linux-x86_64-static
./try.sh                                     # a private server with a sample graph, then psql
sudo ./install.sh                            # into the PostgreSQL 14 to 18 you have
bin/creekdb                                  # the shell: an in-memory database
```

`try.sh` and `install.sh` work as described below, without the conda environment. Neither needs
PostgreSQL on PATH. `try.sh` takes `initdb` on PATH if it is PostgreSQL 14 to 18, else the newest
PostgreSQL 14 to 18 in `/usr/lib/postgresql/<N>/bin` (Debian, Ubuntu packages) or `/usr/pgsql-<N>/bin`
(PGDG packages), and says which (`PGBIN=<bin directory>` picks another). `install.sh` looks at all
of them, the `postgres` on PATH included and of any version: it takes the only one, else the only one
running, and refuses when that one is not 14 to 18; when it cannot tell, it lists them and asks for
`--pg-bin`. When there is none, both print the command that installs one, and stop. "Troubleshooting"
below has the messages.

## creek: try it

You need conda; [miniforge](https://github.com/conda-forge/miniforge) is the smallest way to get it.
The environment holds only libraries and programs: RAPIDS 26.10 (libcudf, RMM), the CUDA 12.6 runtime
and NVRTC, and PostgreSQL 18: under 2.5 GB to download, 6 GB on disk.

```bash
curl -LO https://github.com/graphuofm/CreekDB/releases/download/v0.1.0/creek-0.1.0-linux-x86_64.tar.gz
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
`--pg-config`), or let `install.sh` choose as above; when the `postgres` on PATH is a conda env's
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

## Troubleshooting

The messages a first run most often ends with, and what to do. `try.sh` looks at the driver and the
GPU before it sets up a server; the engine checks them again when it starts (`creek.refresh`, the
`creekdb` shell, Python), with its own wording.

**No NVIDIA driver, or one too old.** `try.sh` and `install.sh` only warn, and go on: CUDA's
forward-compatibility package can make an older driver work, and a machine can have the driver's
library without `nvidia-smi`. If the driver really is missing or too old, the engine stops at the
first `creek.refresh`:

```text
try.sh: warning: no NVIDIA driver found (no nvidia-smi, no /proc/driver/nvidia/version, no libcuda.so.1). creek runs on an NVIDIA GPU (sm_70 or newer) with the NVIDIA driver 525 or newer; ...
try.sh: warning: the NVIDIA driver is 470.82.01, older than the 525 creek needs (CUDA 12); unless CUDA's forward-compatibility package is installed, update the driver.
ERROR:  creek: No usable NVIDIA GPU. CreekDB runs on the GPU and has no CPU mode: ... The NVIDIA driver is missing or too old: CreekDB needs driver 525 or newer (CUDA 12). ...
```

Install or update the driver your distribution packages (on Ubuntu, `sudo ubuntu-drivers install`
is one way), reboot, and check that `nvidia-smi` shows a driver version of 525 or newer. In a
container, the host's driver must be passed in (`docker run --gpus all`, the NVIDIA Container Toolkit).

**A GPU older than Volta (sm_70).** Here `try.sh` stops (when every GPU `nvidia-smi` lists is older;
`install.sh` warns):

```text
try.sh: the GPU is of architecture sm_61 (Tesla P40); creek needs sm_70 (Volta) or newer, as RAPIDS does.
ERROR:  creek: GPU 0 (Tesla P40) has architecture sm_61, but CreekDB needs Volta (sm_70) or newer; RAPIDS does not support Pascal or older GPUs.
```

There is no way around this one: libcudf runs on sm_70 and newer only. `nvidia-smi
--query-gpu=name,compute_cap --format=csv` shows what the machine has (7.0 or more is needed).

**PostgreSQL not found.**

```text
try.sh: no PostgreSQL 14 to 18 found (on PATH, in /usr/lib/postgresql/*/bin or /usr/pgsql-*/bin).
Install one, then run me again:
  Debian, Ubuntu:              sudo apt install postgresql
  RHEL, Rocky, Alma 9 (PGDG):  sudo dnf install -y https://download.postgresql.org/pub/repos/yum/reporpms/EL-$(rpm -E %rhel)-x86_64/pgdg-redhat-repo-latest.noarch.rpm && sudo dnf -qy module disable postgresql && sudo dnf install -y postgresql17-server
```

Run the line for your system (it installs a PostgreSQL server package, nothing of creek's), or, for a
PostgreSQL elsewhere, name its bin directory: `PGBIN=/path/to/bin ./try.sh`,
`sudo ./install.sh --pg-bin /path/to/bin`.

**Several PostgreSQL installations.** `install.sh` takes the only one installed, else the only one
running (`pg_lsclusters` on Debian and Ubuntu; elsewhere a `postgres -D ...` process of the account
`postgres`, or of `--pg-user`). When it cannot tell, it installs nothing and lists them:

```text
install.sh: several PostgreSQL installations and none of them running; name the one to install into:
  --pg-bin /usr/lib/postgresql/15/bin    PostgreSQL 15, not running
  --pg-bin /usr/lib/postgresql/17/bin    PostgreSQL 17, not running
```

Run it again with the `--pg-bin` of your server. `./install.sh --uninstall` without `--pg-bin` removes
creek only from the one server that has it, and asks when several have.

**A PostgreSQL of another version.** creek is built for PostgreSQL 14 to 18. On RHEL 9 the
distribution's own server (`dnf install postgresql-server`, in `/usr/bin`) is 13; both scripts pass it
over for a PGDG server in `/usr/pgsql-<N>/bin` and say so:

```text
try.sh: the PostgreSQL on PATH (/usr/bin) is postgres (PostgreSQL) 13.20; creek needs 14 to 18, so looking in /usr/lib/postgresql/*/bin and /usr/pgsql-*/bin
try.sh: found PostgreSQL 17 in /usr/pgsql-17/bin (the newest installed; PGBIN=<bin directory> picks another)
```

If the server that is running is the 13, `install.sh` does not install into an idle one beside it:

```text
install.sh: the postgres on PATH (/usr/bin/postgres) is PostgreSQL 13; creek needs 14 to 18, so looking in /usr/lib/postgresql/*/bin and /usr/pgsql-*/bin too
install.sh: the PostgreSQL running is 13 (/usr/bin); creek needs 14 to 18, so it is not installed there.
Name another server with --pg-bin:
  --pg-bin /usr/bin    PostgreSQL 13, running
  --pg-bin /usr/pgsql-17/bin    PostgreSQL 17, not running
```

Install PGDG's PostgreSQL 14 to 18 (the dnf line above), move your data to it, and install creek there
with `--pg-bin`. Named directly, an unsupported server gives
`install.sh: /usr/bin/postgres is postgres (PostgreSQL) 13.20; this release has creek for PostgreSQL 14 15 16 17 18`.
A server whose layout `install.sh` does not know, and without `pg_config` beside it, gives
`install.sh: cannot tell where /path/bin/postgres keeps its libraries and share files; give --pg-config`:
install the server's development package (it has `pg_config`: `postgresql17-devel` from PGDG,
`postgresql-server-dev-17` on Debian and Ubuntu) and give its path with `--pg-config`.

**`shared_preload_libraries` not set.** `CREATE EXTENSION creek` works, but the first call fails:

```text
ERROR:  creek: the creek worker is not running
HINT:  Add creek to shared_preload_libraries in postgresql.conf (shared_preload_libraries = 'creek', keeping any libraries listed there) and restart the server.
```

creek's worker starts with the server only when creek is preloaded. Add the line to the cluster's
`postgresql.conf` (`SHOW config_file;` in psql says where it is: `/etc/postgresql/<N>/main/` on
Debian and Ubuntu, `/var/lib/pgsql/<N>/data/` with PGDG), or `ALTER SYSTEM SET
shared_preload_libraries = 'creek';` when nothing else is preloaded. Then restart the server:
`sudo systemctl restart postgresql` on Debian and Ubuntu, `sudo systemctl restart postgresql-<N>`
(`postgresql-17`, say) with PGDG. `SHOW shared_preload_libraries;` checks it.

**Out of memory.** The creek worker uses at most `creek.gpu_memory_mb` of GPU memory (default 1024)
and spills to at most `creek.host_memory_mb` of pinned host memory (default 2048) beyond it. When
those limits ran out, the message says so and names them:

```text
ERROR:  creek: Out of memory: an allocation of 4 MiB does not fit. The device limit of 256 MiB is full and host memory holds 2046 MiB of its limit of 2048 MiB. creek's limits are creek.gpu_memory_mb = 256 MiB of GPU memory and creek.host_memory_mb = 2048 MiB of host memory: if the GPU has that much more free (nvidia-smi), raise them in postgresql.conf and restart the server; or make the query's intermediate results smaller.
```

Raise them in `postgresql.conf` (`creek.gpu_memory_mb = 4096`, say) and restart, if the GPU has the
room: `nvidia-smi` shows its free memory and the other processes using it. With `try.sh`:
`CREEK_GPU_MB=4096 ./try.sh`. When the system refused more pinned host memory, the message ends
`... and the system refused more: free host memory, or map smaller tables)`; when the GPU itself was
full before creek's limit, `... if other processes fill the GPU, nvidia-smi lists them)`. Raising the
limits does not help there.

Anything else: https://github.com/graphuofm/CreekDB/issues, with the message, `nvidia-smi`'s output
and `postgres --version`.

## The engine from Python

The wheel needs Python 3.12. It brings no RAPIDS library itself: pip installs RAPIDS' own wheels
(`libcudf-cu12` and the rest, about 0.9 GB), the same ones `cudf-cu12` uses. Use a virtual environment
or a conda environment without conda's libcudf.

```bash
pip install --extra-index-url=https://pypi.nvidia.com \
    "https://github.com/graphuofm/CreekDB/releases/download/v0.1.0/creekdb-0.1.0-cp312-cp312-manylinux_2_34_x86_64.whl"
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
    "creekdb[vector] @ https://github.com/graphuofm/CreekDB/releases/download/v0.1.0/creekdb-0.1.0-cp312-cp312-manylinux_2_34_x86_64.whl"
```

The connectors are a second wheel. `creekdb[connectors]` looks for it on an index, where it is not, so
install it from its URL:

```bash
pip install "https://github.com/graphuofm/CreekDB/releases/download/v0.1.0/creekdb_connectors-0.1.0-cp312-cp312-manylinux_2_34_x86_64.whl"
```

[`tools/python/README.md`](../tools/python/README.md) describes the Python API, and
[`examples/colab/`](../examples/colab/README.md) runs it on a free Colab T4.

## Docker

[`docker/`](../docker/README.md) has a Dockerfile that builds an image from the creek tarball whose
default command is `try.sh`.

## Building it yourself

The README's "Build from source" section and [`getting-started.md`](getting-started.md) build from source.
`scripts/make_release.sh <outdir>` makes the files above; `scripts/make_release.sh --static <outdir>` the
self-contained tarball. That one needs the conda env of `conda/creekdb-static.yml` (CUDA 12.9 with static
runtime, NVRTC and nvJitLink; no RAPIDS) and first builds libcudf 26.10.02 and its dependencies from
source as static libraries with `scripts/build_static_deps.sh` (into `~/creekdb-static-deps`: 1.5 GB
installed plus a 3 GB build tree; 2 h 40 min with 6 jobs on a shared 32-core machine).
`--static --prune 70,80,90,100,120,ptx120` keeps only that device code (one machine code per major
version), by `nvprune` and a second link, without building anything again. A development
build against them: `CREEKDB_STATIC_DEPS=$(scripts/build_static_deps.sh --prefix) scripts/build.sh`
(build directory `build/static`).
