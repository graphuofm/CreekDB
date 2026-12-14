# CreekDB

Graph queries on an NVIDIA GPU, over the tables you already have in PostgreSQL.

CreekDB is developed by **Jiacheng Ding** and **Xiaofei Zhang**.

```sql
SELECT * FROM creek.cypher('g',
  $$ MATCH (a:Person)-[:KNOWS*1..2]->(b) WHERE a.id = $id RETURN count(DISTINCT b) AS n $$,
  '{"id": 42}');
```

CreekDB has two parts:

- **creek**, an extension for PostgreSQL 14 to 18. You say which tables are nodes and which are relationships,
  and ask Cypher questions from SQL. A background worker keeps a copy of the graph on the GPU and
  answers there.
- **the engine** (`libcreekdb`), which also works on its own as an embedded graph database: Cypher,
  temporal graphs, vector search and graph algorithms, from a shell, C++, C or Python.

Version 0.1.0. The prebuilt download below needs only the NVIDIA driver and your own PostgreSQL.

## Try it

You need Linux on x86-64 with glibc 2.34 or newer (Ubuntu 22.04, Debian 12, RHEL 9 and newer), an
NVIDIA GPU of architecture sm_70 (Volta) or newer with the NVIDIA driver 525 or newer, and PostgreSQL
14 to 18 (`sudo apt install postgresql` on Debian and Ubuntu). V100, T4, A10, A100, L4, H100 and
newer all qualify; [`docs/platforms.md`](docs/platforms.md) has the details. No conda, no CUDA toolkit.

```bash
curl -LO https://github.com/graphuofm/CreekDB/releases/download/v0.1.0/creek-0.1.0-linux-x86_64-static.tar.gz
tar -xzf creek-0.1.0-linux-x86_64-static.tar.gz      # about 520 MB to download, 860 MB unpacked
cd creek-0.1.0-linux-x86_64-static
./try.sh
```

`./try.sh` starts a private PostgreSQL server with creek loaded and a small sample graph, prints a
few queries to paste, and opens `psql`. Nothing is installed. When you quit, the server stops and
its files are removed. It finds PostgreSQL by itself: on PATH, or the newest in
`/usr/lib/postgresql/<N>/bin` (Debian, Ubuntu) or `/usr/pgsql-<N>/bin` (PGDG); `PGBIN=<bin directory>`
picks another.

To use it on your own server:

```bash
sudo ./install.sh          # finds the server (the one running, if there are several), copies creek in
```

then add `shared_preload_libraries = 'creek'` to its `postgresql.conf` and restart it. `install.sh`
prints these lines. [`docs/install.md`](docs/install.md) has the details, the other downloads, and a
[troubleshooting list](docs/install.md#troubleshooting). Problems and questions:
[GitHub issues](https://github.com/graphuofm/CreekDB/issues).

### Build from source

You need conda ([miniforge](https://github.com/conda-forge/miniforge)) besides the GPU and driver.

```bash
conda env create -f conda/environment.yml            # compilers, CUDA and RAPIDS, as environment "creekdb"
conda create -n creekdb-pg -c conda-forge postgresql=18   # PostgreSQL 18
CUDA_ARCH=release scripts/build.sh creek             # the extension and the engine
pg/try.sh
```

To load that build into a PostgreSQL 18 server, add to its `postgresql.conf`, with the path of your
checkout, and restart it:

```
shared_preload_libraries = 'creek'
dynamic_library_path = '/path/to/CreekDB/build/release/pg/lib:$libdir'
extension_control_path = '/path/to/CreekDB/build/release/pg/share:$system'
```

For 14 to 17, point the build at that server (`cmake -B build/release -DCREEKDB_PG_CONFIG=<its pg_config>`,
then `scripts/build.sh creek`), leave out `extension_control_path` (new in 18) and copy
`build/release/pg/share/extension/creek.*` into the server's `$(pg_config --sharedir)/extension`.

## Use it on your tables

With creek installed and preloaded (above), in the database named by `creek.database` (default `postgres`):

```sql
CREATE EXTENSION creek;

SELECT creek.create_graph('g');
SELECT creek.add_node_table('g', 'Person', 'public.person', 'id');
SELECT creek.add_rel_table('g', 'KNOWS', 'public.knows', 'src', 'dst', 'Person', 'Person',
                           valid_from => 'since', valid_to => 'until');   -- optional: when a row holds
SELECT creek.refresh('g');      -- copies the mapped tables to the GPU

SELECT * FROM creek.cypher('g',
  $$ CALL page_rank('g') RETURN node.id, rank ORDER BY rank DESC LIMIT 10 $$);
```

- Each result row is one `jsonb` value.
- Put values in the third argument, as above, not into the query text. Calls that share a graph, a
  query text and parameter types are answered together in one GPU batch.
- creek answers from the copy made by `creek.refresh`. Later changes to the tables show up after the
  next refresh.
- `creek.cypher` only reads. Change your data with ordinary SQL.
- A role can query a graph only if it may `SELECT` every table the graph maps. Tables with row-level
  security are refused.
- `creek.gpu_memory_mb` (default 1024) is the GPU memory the worker may use.

## What you can ask

All of this runs on the GPU. [`pg/cookbook.sql`](pg/cookbook.sql) has a working query for every
line, on the sample graph: `pg/try.sh < pg/cookbook.sql` runs them all.

| Question | How it is written |
|---|---|
| Who is within three steps of X? | `MATCH (a)-[:KNOWS*1..3]->(b)` |
| What is the shortest path from X to Y, and how many are there? | `-[:KNOWS* SHORTEST 1..10]->`, `ALL SHORTEST` |
| Can X reach Y at all? | `EXISTS { MATCH (a)-[:KNOWS*1..4]->(b) }` |
| Who shares the most neighbours with X? | two hops and `count(DISTINCT x)`: recommendations, duplicate accounts |
| Which rings pass through these accounts? | a pattern that returns to its start: fraud rings, feedback loops |
| The same question for a thousand starting points | a list parameter, `WHERE a.id IN $ids`, or many calls at once |
| Who matters most? | `CALL page_rank('g')` |
| Which groups belong together? | `CALL louvain('g')`, `wcc`, `scc`, `k_core_decomposition` |
| Top ten, rank within a group, running totals | `ORDER BY ... LIMIT`, window functions such as `rank() OVER (...)` |
| Only relationships since a date, or above a weight | conditions on relationship properties in `WHERE` |
| What did the graph look like on a day? | `MATCH ... AT VALID TIME date($day)`; `current_date()` for today |
| How did a number change over time? | `SEQUENCED DURING PERIOD(date($from), date($to)) MATCH ...`: one row per period |
| What changed between two days? | `CALL TEMPORAL_DIFF([], ['KNOWS'], date($a), date($b))` |
| Following links in time order, whom can X reach, and when? | `CALL T_REACH('g', seeds := [{v: $id, t0: date($from)}])` |
| How did the graph's shape evolve? | `CALL T_EVOLUTION('g', [dates])`, `T_SNAPSHOT_WCC`, `T_SNAPSHOT_PAGERANK` |

A graph result is a set of rows, so SQL takes over from there. This joins the five highest PageRank
scores back to the table they came from:

```sql
SELECT p.name, p.age, (r ->> 'rank')::float8 AS rank
FROM creek.cypher('g',
       $$ CALL page_rank('g') RETURN node.id AS id, rank ORDER BY rank DESC LIMIT 5 $$) AS r
JOIN person AS p ON p.id = (r ->> 'id')::bigint;
```

**Time.** Map a table with `valid_from` (and `valid_to`, if rows end) and every row carries the
period in which it holds; the columns can be timestamps, dates or integers, one kind per graph. A
NULL or `'infinity'` end means "still holds". `AT VALID TIME t` answers on the graph as it was at
`t`: a relationship counts when it and both its end nodes hold then. A query without a time clause
sees every row. For paths in time order (`T_REACH`, `T_EARLIEST`, `TEMPORAL` patterns) a
relationship happens at its `valid_from`.

The language is the engine's full read side, not a subset: variable-length and quantified path
patterns, subqueries, `UNION`, aggregates, window functions, lists, structs and maps, and about 300
functions. [`docs/cypher.md`](docs/cypher.md) describes it.

## When it helps and when it does not

It helps with:

- queries that walk several hops: neighbourhoods two or three steps out, reachability, shortest paths;
- graph algorithms such as PageRank over data that lives in PostgreSQL, without moving it to another
  database;
- many clients sending the same query with different values, as AI agents tend to do.

It does not help with:

- single-row lookups, inserts and updates. PostgreSQL alone is faster at those;
- small graphs, or starting points with only a few neighbours;
- machines without an NVIDIA GPU. There is no CPU mode.

Measured on one PostgreSQL 18 server (Intel i9-13900K, NVIDIA RTX A5000, creek limited to 1 GiB of
GPU memory), on a generated social graph of 100,000 persons and 1,000,000 edges. Times are medians
in milliseconds. "AGE" is Apache AGE 1.8.0, which runs Cypher on the CPU. All three systems returned
the same rows.

| Query, starting from a well-connected person | creek | plain SQL | AGE |
|---|---|---|---|
| direct friends (435 rows) | 0.57 | 0.36 | 0.67 |
| everyone within 2 hops | 5.6 | 66 | 2,695 |
| everyone within 3 hops | 37 | 442 | over 60 s |
| friends of friends aged 30 to 39, top 10 | 2.3 | 224 | 1,634 |
| shortest path to a person 7 hops away | 1.2 | 3,667 | 89 |
| PageRank, top 10 | 3.1 | — | — |
| 1,000 two-hop queries from 16 sessions (queries per second) | 2,333 | 1,137 | 31 |

With ten times the data (1,000,000 persons, 10,000,000 edges, creek limited to 2 GiB) the gaps
widen. Copying the tables to the GPU took 0.9 s.

| Query, starting from a well-connected person | creek | plain SQL | AGE |
|---|---|---|---|
| everyone within 2 hops | 29 | 640 | 12,558 |
| everyone within 3 hops | 302 | 6,543 | over 60 s |
| friends of friends aged 30 to 39, top 10 | 4.7 | 1,736 | 10,366 |
| shortest path to a person 7 hops away | 2.7 | over 60 s | 1,399 |
| PageRank, top 10 | 30 | — | — |
| 1,000 two-hop queries from 16 sessions (queries per second) | 504 | 133 | 7.7 |

Where there is almost nothing to compute, plain SQL wins: the direct friends of a person who has
one or two take plain SQL under 0.1 ms and creek 0.3 ms, because the trip to the GPU worker costs
more than it saves. The
queries, every result and the method are in [`benchmark/pg/`](benchmark/pg/README.md) and
the result directories [`1m_20261207`](benchmark/pg/results/1m_20261207/summary.md) and
[`10m_20261208`](benchmark/pg/results/10m_20261208/summary.md).

## Known limits of 0.1.0

- One GPU worker serves one database of the server (`creek.database`). A refresh or a long query
  holds up the requests behind it.
- A crash inside the worker makes PostgreSQL restart all sessions, as a crash of any server process
  does. Try CreekDB on a server where that is acceptable.
- After the server or the worker restarts, graphs have to be refreshed again.
- Privileges are per table: a table with column privileges or row-level security cannot be mapped.
- Cancelling a statement does not stop its query in the worker; `creek.query_timeout_ms` (default
  60 s) bounds it.
- Time is valid time only: the columns you name. There is no history of the tables themselves; the
  copy is the tables at the last refresh. Every row of a table mapped with `valid_from` needs a
  value there, and times in results are UTC.

## The engine on its own

Without PostgreSQL, the engine is an embedded graph database: a library with a shell and bindings
for C++, C and Python, storing its data in a directory. Besides everything above, it runs on the GPU:

- **vector, full-text and hybrid search**, with indexes that follow later writes, in the same query
  as graph patterns;
- **transaction time** next to valid time: the history of the data itself, `AS OF SYSTEM TIME`;
- **more graph analytics**: node embeddings (FastRP, node2vec) and neighbour sampling for graph
  neural networks;
- **transactions** with a write-ahead log, and loading from CSV, Parquet, JSON and NumPy files.

creek exposes the read-only graph and valid-time parts today. Vector search is next.

```bash
scripts/build.sh creekdb_shell
build/release/tools/shell/creekdb mydb
```

[`docs/getting-started.md`](docs/getting-started.md) goes from there to a first query,
[`docs/temporal.md`](docs/temporal.md) covers time, and [`examples/colab/`](examples/colab/) has the
steps for a free Colab T4 (they wait for the first published wheel).

## Reporting problems

Open an [issue](https://github.com/graphuofm/CreekDB/issues): there are forms for a wrong result, a
crash, and a query that is slower than it should be. What helps most is the smallest tables and
query that show the problem, and what you expected instead. Questions and ideas go to
[Discussions](https://github.com/graphuofm/CreekDB/discussions).

## Documentation

| | |
|---|---|
| [`docs/getting-started.md`](docs/getting-started.md) | the engine: build, shell, first queries |
| [`docs/cypher.md`](docs/cypher.md) | the Cypher the engine understands |
| [`docs/temporal.md`](docs/temporal.md) | temporal graphs: valid time, queries as of a point in time |
| [`docs/api.md`](docs/api.md) | the C++, C and Python APIs and the other bindings |
| [`docs/configuration.md`](docs/configuration.md) | memory limits and other settings |
| [`docs/platforms.md`](docs/platforms.md) | supported GPUs, drivers and systems |
| [`SECURITY.md`](SECURITY.md) | the threat model |
| [`CHANGELOG.md`](CHANGELOG.md) | changes by version |

## Authors and citation

CreekDB is developed by Jiacheng Ding and Xiaofei Zhang. If you use it in your work, please cite it
(GitHub's "Cite this repository" button gives the same entry from [`CITATION.cff`](CITATION.cff)):

```bibtex
@software{creekdb,
  author  = {Ding, Jiacheng and Zhang, Xiaofei},
  title   = {{CreekDB}: GPU graph queries over PostgreSQL tables},
  year    = {2026},
  version = {0.1.0},
  url     = {https://github.com/graphuofm/CreekDB},
  license = {Apache-2.0}
}
```

## License

Apache License 2.0; see [`LICENSE`](LICENSE). Third-party notices are in [`NOTICE`](NOTICE).
