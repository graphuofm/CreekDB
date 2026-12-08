# CreekDB for agents

This page is for an AI agent that was asked to install or use CreekDB. It gives the commands and the
rules that matter; `README.md` has the same for people.

## Is this machine suitable?

```bash
nvidia-smi --query-gpu=name,compute_cap,driver_version,memory.total --format=csv
```

CreekDB needs an NVIDIA GPU with compute capability 7.0 or higher and a driver for CUDA 12 (525 or
newer), on Linux x86-64. If the command fails or shows no GPU, stop: there is no CPU mode.

## Install and check

```bash
conda env create -f conda/environment.yml
conda create -y -n creekdb-pg -c conda-forge postgresql=18
CUDA_ARCH=release scripts/build.sh creek     # long: it compiles GPU code for six architectures
```

For one GPU only, the build is several times shorter with its architecture, for example
`CUDA_ARCH=75 scripts/build.sh creek` on a T4 (compute capability 7.5).

`pg/try.sh` then starts a private server with a sample graph and opens `psql`. To check the build
without a terminal, run it with input from a pipe:

```bash
echo "SELECT * FROM creek.cypher('g', \$\$ MATCH (a:Person) RETURN count(*) AS n \$\$);" | pg/try.sh
```

The expected answer is one row, `{"n": 2000}`.

## The whole interface

| Call | What it does |
|---|---|
| `creek.create_graph(graph)` | creates an empty graph; the caller owns it |
| `creek.add_node_table(graph, label, table, key_column [, valid_from, valid_to])` | maps a table as nodes; the optional columns give each row's valid time |
| `creek.add_rel_table(graph, label, table, src_column, dst_column, src_label, dst_label [, valid_from, valid_to])` | maps a table as relationships between two node labels; `valid_from` is also the moment the relationship happens for paths in time order |
| `creek.refresh(graph)` | copies the mapped tables to the GPU; returns row counts and times as `jsonb` |
| `creek.cypher(graph, query, params)` | runs a read-only Cypher query; one `jsonb` per result row |
| `creek.drop_graph(graph)` | removes the graph and frees its GPU memory |
| `creek.worker_status()` | the worker's version, memory limit and loaded graphs, as `jsonb` |

## What it is good for

Use creek when the question is about connections, and let it do the whole question in one call:

| Task | Query shape |
|---|---|
| neighbourhood of a node, any depth | `MATCH (a)-[:R*1..3]->(b) WHERE a.id = $id` |
| shortest path, all shortest paths | `MATCH p = (a)-[:R* SHORTEST 1..10]->(b)`, `ALL SHORTEST` |
| reachability | `RETURN EXISTS { MATCH (a)-[:R*1..4]->(b) }` |
| shared neighbours, recommendations, likely duplicates | `(a)-[:R]->(x)<-[:R]-(b)` with `count(DISTINCT x)` |
| cycles and rings | a pattern that returns to its start |
| one question for many starting points | `WHERE a.id IN $ids` with a list parameter |
| importance | `CALL page_rank('<graph>') RETURN node, rank` |
| communities and components | `CALL louvain(...)` (`louvain_id`), `wcc`, `scc` (`group_id`), `k_core_decomposition` (`k_degree`) |
| rankings and top-n | `ORDER BY ... LIMIT`, `rank() OVER (...)` |
| the graph at a time | `MATCH ... AT VALID TIME timestamp($t)` (or `date($d)`, an integer, `current_timestamp()`) |
| the graph at several times, one call | `UNWIND [x IN $ts \| timestamp(x)] AS t MATCH ... AT VALID TIME t RETURN t, ...` |
| a value as periods over time | `SEQUENCED DURING PERIOD(a, b) MATCH ... RETURN count(*)` (column `_valid`) |
| what changed between two times | `CALL TEMPORAL_DIFF([node labels], [rel labels], t1, t2)` (`_diff`: 1 new, -1 gone, 0 same) |
| reachability in time order, earliest arrival | `CALL T_REACH('<graph>', seeds := [{v: $id, t0: timestamp($t)}]) RETURN node, arrival, hops` |
| shape or communities over time | `CALL T_EVOLUTION('<graph>', [times])`, `T_SNAPSHOT_WCC`, `T_SNAPSHOT_PAGERANK`, `T_COMMUNITY_EVOLUTION` |

`pg/cookbook.sql` holds a tested statement for each row; read it before you write your own. The
result of `creek.cypher` is a set of rows, so join it with tables in the same SQL statement, as the
cookbook's statement 13 does.

## Rules that save you trouble

- **Pass values as parameters.** Write `$name` in the query and give the values as a JSON object in
  the third argument: `creek.cypher('g', 'MATCH (a:Person) WHERE a.id = $id RETURN a.name', '{"id": 42}')`.
  Calls with the same graph, query text and parameter types run together as one GPU batch, so keeping
  the text fixed makes concurrent calls several times faster. It also avoids quoting mistakes.
- **Refresh after writes.** creek reads a copy. After you change the tables with SQL, call
  `creek.refresh(graph)` before you query the new state.
- **Writes go through SQL.** `creek.cypher` refuses anything that changes data.
- **Check that it is worth it.** Lookups of single rows and one-hop queries are as fast or faster in
  plain SQL. Use creek for two hops and more, shortest paths and graph algorithms.
- **Errors start with `creek:`.** If the message says the worker restarted or lost its GPU, call
  `creek.refresh(graph)` and run the statement again. Any other error is about the query or the
  mapping, and repeating it will not help.
- **Time.** `creek.refresh(graph) -> 'time'` says which labels have valid time and whether the
  temporal projection `'<graph>'` exists; if `temporal_graph` is null, call `T_*` with a rel label
  instead of the graph name. No time clause means every row, ended or not: ask for now with
  `AT VALID TIME current_timestamp()`. Pass times as strings wrapped in `timestamp($t)` or
  `date($d)`; results are UTC. A JSON list of seeds (`seeds := $seeds`) works only when time is an
  integer; otherwise write the seed inline as in the table. When the graph has several node tables,
  add `label: 'Person'` to a seed.
- **Engine documentation.** The Cypher dialect is in `docs/cypher.md`; `EXPLAIN` in front of a query
  returns its plan.

## Reporting a problem

Open an issue at https://github.com/graphuofm/CreekDB/issues with the form that fits: wrong result,
crash, or slower than expected. Include the smallest tables and query that show the problem, what
came back, and the output of:

```bash
psql -c "SELECT version(), creek.worker_status()"
nvidia-smi --query-gpu=name,driver_version,memory.total --format=csv
```

A wrong result is the most valuable report: say what the right answer is and how you know, for
example the rows the same question gives in plain SQL.
