# Getting started

The CreekDB engine is an embedded graph database that runs its queries on an NVIDIA GPU. You use it
with Cypher, from a shell or from C++, C or Python. This page goes from a build to a first query. The
PostgreSQL extension, creek, is covered in the [README](../README.md).

Every example with output runs in the test suite (`ctest -R '^Docs\.getting_started'`).

## Requirements

- Linux on x86-64 with an NVIDIA GPU of architecture `sm_70` (Volta) or newer and an NVIDIA driver that
  supports CUDA 12 ([platforms.md](platforms.md)). There is no CPU mode.
- A conda environment named `creekdb`; `conda env create -f conda/environment.yml` creates it. The
  scripts look for it in `$CREEKDB_CONDA_ROOT/envs/creekdb`, and `CREEKDB_CONDA_ROOT` defaults to
  `~/miniforge3`. Its main packages, at the versions the project is built with:

| Package | Version |
|---|---|
| `cuda-nvcc`, `cuda-nvrtc-dev`, `cuda-version` | 12.6 |
| `libcudf`, `librmm` | 26.10 |
| `libkvikio` | 26.10 |
| `libcuvs` (optional: the cuVS plug-in, CAGRA for very large vector indexes; `-DCREEKDB_BUILD_CUVS=OFF` leaves it out) | 26.10 |
| `gcc_linux-64`, `gxx_linux-64` | 13.4 |
| `cmake`, `ninja`, `ccache`, `gtest` | 4.4, 1.13, 4.14, 1.18 |
| `libcurl`, `libsqlite`, `libduckdb-devel`, `libpq` | 8.23, 3.54, 1.2, 16 |
| `libedit` (optional: line editing in the shell) | 3.1 |
| `python`, `nanobind` (optional: the Python binding) | 3.15, 3.1 |

## Build

```bash
scripts/build.sh                    # everything: the library, the tools and the tests
JOBS=6 scripts/build.sh creekdb_shell  # or one target, here the shell
```

The script needs no activated environment. By default it compiles GPU code for `sm_86` only (RTX 30
series, RTX A4000 to A6000, A10), which is the fastest build and runs on that architecture and newer
ones. For another GPU, name its architecture, as in `CUDA_ARCH=75 scripts/build.sh` for a T4;
`CUDA_ARCH=release` builds for everything from `sm_70` on and takes several times as long. The build
goes to `build/release`, and the shell is `build/release/tools/shell/creekdb`. The examples below
assume that directory is on your `PATH`.

## Use the shell

### Open a database and load data

A database is a directory. `creekdb mydb` opens it, creating it if needed; with no path, the database
is in memory and is gone when the shell exits. By default a database may use 80% of the GPU memory
that is free when it opens, less 256 MiB; `--gpu-memory` sets another limit
([configuration.md](configuration.md) says what the limit covers).

This example writes two CSV files and a script, then runs the script. A relationship table's file
starts with the keys of the FROM and TO nodes.

```shell
cat > people.csv <<'CSV'
name,age
Alice,30
Bob,25
Carol,35
CSV
cat > knows.csv <<'CSV'
from,to,since
Alice,Bob,2020
Bob,Carol,2021
CSV
cat > load.cypher <<'CYPHER'
CREATE NODE TABLE Person(name STRING PRIMARY KEY, age INT64);
CREATE REL TABLE Knows(FROM Person TO Person, since INT64);
COPY Person FROM 'people.csv' (HEADER=true);
COPY Knows FROM 'knows.csv' (HEADER=true);
CYPHER
creekdb --gpu-memory 1GiB --mode csv mydb < load.cypher
```

```output
result
Table Person has been created.
result
Table Knows has been created.
result
3 tuples have been copied to the Person table.
result
2 tuples have been copied to the Knows table.
```

### Run a query

The data stays in the directory, so a new process can read it. The default output is a table with
column names and types:

```shell
creekdb --gpu-memory 1GiB mydb -c "MATCH (a:Person)-[k:Knows]->(b) RETURN a.name, b.name, k.since ORDER BY k.since"
```

```output
┌────────┬────────┬─────────┐
│ a.name │ b.name │ k.since │
│ STRING │ STRING │ INT64   │
├────────┼────────┼─────────┤
│ Alice  │ Bob    │    2020 │
│ Bob    │ Carol  │    2021 │
└────────┴────────┴─────────┘
(2 rows, 3 columns)
```

`--mode` selects `box` (the default), `csv`, `tsv`, `json`, `jsonl` or `markdown`:

```shell
creekdb --gpu-memory 1GiB mydb --mode json -c "MATCH (p:Person) WHERE p.age > 26 RETURN p.name ORDER BY p.name"
```

```output
[
  {"p.name": "Alice"},
  {"p.name": "Carol"}
]
```

### Interactive sessions and options

Run `creekdb mydb` with no script for an interactive session with history and multi-line statements.
Statements end with `;`. These commands work there and in scripts: `:help`, `:quit`, `:mode`,
`:max_rows`, `:max_width`, `:timer`, `:read <file>`, `:schema [table]`. Ctrl-C interrupts a running
query.

```shell
creekdb --gpu-memory 1GiB mydb <<'SCRIPT'
:mode csv
:schema Person
MATCH (p:Person) RETURN count(*) AS people;
SCRIPT
```

```output
NODE TABLE Person (name STRING PRIMARY KEY, age INT64)
people
3
```

Other options include `-f <file>` (run a script), `--read-only`, `--gpu-device <n>`, `--host-memory
<size>`, `--max-rows <n>`, `--timer`, `--history <file>`, `--log-level <level>` and
`--upgrade-storage`. `creekdb --help` lists them all, and [configuration.md](configuration.md)
explains every setting. The exit status is 1 if a statement failed.

## Use it from C++

Install the library, the headers and the CMake package to a directory of your choice. The targets
`creekdb` and `creekdb_shell` must be built, and `$HOME/creekdb` is only an example:

```bash
export PATH=$HOME/miniforge3/envs/creekdb/bin:$PATH
cmake --install build/release --prefix $HOME/creekdb
```

The installed `bin/creekdb` and `lib/libcreekdb.so` look for libraries next to themselves and in `../lib`
only, not in the environment they were built in. To run the installed shell, put libcudf and the
other RAPIDS and CUDA libraries on the loader's path, for example
`LD_LIBRARY_PATH=$HOME/miniforge3/envs/creekdb/lib $HOME/creekdb/bin/creekdb`, or configure the build with
`-DCREEKDB_INSTALL_RPATH_EXTRA=<directory>` for an installation that only you use.

Your project then finds the package and links `creekdb::creekdb`:

```cmake
cmake_minimum_required(VERSION 3.26)
project(app LANGUAGES CXX)
find_package(creekdb REQUIRED)
add_executable(app app.cpp)
target_link_libraries(app PRIVATE creekdb::creekdb)
```

Configure it with the same compiler as the engine, and with both the install directory and the conda
environment on the prefix path:

```bash
ENV=$HOME/miniforge3/envs/creekdb
cmake -S . -B out -G Ninja -DCMAKE_PREFIX_PATH="$HOME/creekdb;$ENV" -DCMAKE_CXX_COMPILER=$ENV/bin/x86_64-conda-linux-gnu-g++
cmake --build out
```

This is `app.cpp`:

```cpp
#include <iostream>

#include "creekdb/creekdb.h"

int main() {
    creekdb::SystemConfig config;
    config.gpuMemoryLimit = 1ull << 30; // 1 GiB; by default 80% of what is free
    creekdb::Database database("", config); // "" or ":memory:" is in memory; otherwise a directory
    creekdb::Connection connection(&database);

    connection.query("CREATE NODE TABLE Person(name STRING PRIMARY KEY, age INT64)");
    connection.query("CREATE (:Person {name: 'Alice', age: 30}), (:Person {name: 'Bob', age: 25})");

    // Errors come back in the result; query() does not throw for a failed statement.
    auto result = connection.query("MATCH (p:Person) RETURN p.name, p.age ORDER BY p.age");
    if (!result->isSuccess()) {
        std::cerr << result->getErrorMessage() << "\n";
        return 1;
    }
    for (uint64_t row = 0; row < result->getNumRows(); row++) {
        std::cout << result->getValue(row, 0).toString() << " is "
                  << result->getValue(row, 1).get<int64_t>() << "\n";
    }

    // A prepared statement takes parameters.
    auto statement = connection.prepare("MATCH (p:Person {name: $name}) RETURN p.age");
    auto bob = connection.execute(statement.get(), {{"name", creekdb::Value("Bob")}});
    std::cout << "Bob: " << bob->toString() << "\n";
}
```

```output
Bob is 25
Alice is 30
Bob: 25
```

## Next

- [cypher.md](cypher.md): the language, clause by clause, with known gaps and differences from
  Kuzu and LadybugDB.
- [temporal.md](temporal.md): valid time, transaction time, temporal paths and batches.
- [api.md](api.md): the C++, C and Python APIs.
- [configuration.md](configuration.md): every setting, option and environment variable.
- [platforms.md](platforms.md) and [versioning.md](versioning.md): what runs where, and the version policy.
