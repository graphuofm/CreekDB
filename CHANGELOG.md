# Changelog

Versions follow the policy in `docs/versioning.md`. Each release lists what changed for users, with the storage format and
ABI noted when they change.

## Unreleased

Storage format 5, library version still 0.1.0.

### Added
- creek, a PostgreSQL 18 extension (`README.md`): it maps tables as the nodes and relationships of a graph and answers
  read-only Cypher from SQL, `creek.cypher(graph, query, params)`, on a GPU worker.
- Restricted connections (`Connection::setRestricted`, `creekdb_connection_set_restricted`): only read-only queries, with
  no file or network access; see `SECURITY.md`.
- Secondary indexes and constraints (`docs/cypher.md`): `CREATE INDEX name FOR (n:T) ON (n.a, n.b)`, also on rel properties;
  the planner looks up equality and range predicates in them. `CREATE CONSTRAINT ... REQUIRE n.p IS UNIQUE`, `IS NOT NULL`,
  `REQUIRE CHECK (expression)`, and `NOT NULL`, `UNIQUE`, `CHECK (...)` in `CREATE NODE TABLE` / `CREATE REL TABLE`; checked at
  the end of each statement that writes. `DROP INDEX`, `DROP CONSTRAINT`, `CALL SHOW_CONSTRAINTS()`.
- Language (`docs/cypher.md`): quantified path patterns `((a)-[r:R]->(b) WHERE c){1,3}`, `CALL { ... }` subqueries with read and write bodies,
  `CALL (a) { ... }` imports and `IN TRANSACTIONS OF n ROWS`, `FOREACH`, label expressions `:A&B`, `:!A`, `:%`, `NULLS FIRST` and `NULLS LAST`,
  `INTERSECT` and `EXCEPT` with their `ALL` forms, composite primary keys `PRIMARY KEY(a, b)`, named windows `WINDOW w AS (...)` and `GROUPS` frames.
- A query no longer fails when device memory runs out: what does not fit after eviction stays in pinned host memory, where
  the GPU works on it in place, slower and with the same answers. It fails only past `hostMemoryLimit` too, and the error
  names both limits. Results over 2^31 - 1 rows say so.
- Window functions: `f(...) OVER (PARTITION BY ... ORDER BY ... frame)` in `RETURN`, `WITH` and their `ORDER BY`, with
  `ROWS` and `RANGE` frames (`INTERVAL` over time keys), over batches, temporal queries and aggregates. See `docs/cypher.md`.
- Subqueries and CTEs: `VALUE { query }`, `COLLECT { query }`, `x IN COLLECT { query }`, and `WITH name AS { query }`
  read with `LOAD FROM name`. See `docs/cypher.md`.
- `install()` rules and a CMake package: `find_package(creekdb)` gives `creekdb::creekdb`. libcreekdb has a soname and a version.
- Async calls (`Connection::queryAsync`, `executeAsync`, `executeBatchAsync`) and `ConnectionPool`, in C++ and C.
- `Connection::setProgressHandler`, `creekdb_connection_set_progress_callback`: progress while a statement runs, and
  cancelling from the callback.
- `QueryResult::releaseArrowDevice` and `Connection::registerArrowDevice`: the Arrow C device interface in C++ too.
- `QueryResult::getBatchErrors`, `creekdb_query_result_get_batch_error`: which parameter sets of a batch failed.
- `creekdb/diagnostics.h`: log levels (`CREEKDB_LOG_LEVEL`, `CALL log_level`), a log sink, and the issue ledger for users
  (`CALL SHOW_ISSUES()`, `recentIssues`, `setIssueHandler`, `setIssueLedgerPath`).
- `libraryVersion`, `storageVersion`, `minStorageVersion`; `CALL FILE_INFO()` also says which library versions created
  and last wrote a database.

### Changed
- Storage format 5: the catalog holds constraints and the manifest the sorted indexes on pages. Databases of formats 1 to 4
  are read as they are when opened read-only and upgraded without rewriting anything.
- `SUM` and `AVG` over `FLOAT` and `DOUBLE` are the correctly rounded sums: last digits differ from earlier versions, and no
  longer depend on row order or memory. `[1e16, 1.0, -1e16]` sums to 1.
- `gpuMemoryLimit` of a later `Database` in a process now takes effect, for the whole process; it used to be ignored.
- The default `gpuMemoryLimit` is 80% of the free device memory less 256 MiB, for the CUDA context and kernel modules,
  which sit outside the limit. `docs/configuration.md` says what the limit covers and how far over it a process goes.
- A process gives device memory it holds but does not use back to the driver a second after its last statement
  (`CREEKDB_GPU_IDLE_TRIM_MS`), and at once when a database closes. It used to keep up to its limit until it ended.
- `query_memory_quota` counts what the statement itself holds: a topology, an index or stored rows it builds for the
  database are not charged to it, so a statement behaves the same whether or not it is the first to need them.
- Opening a database without a usable NVIDIA GPU fails with a message that says so. libcreekdb no longer needs the NVIDIA
  driver to load: `libcuda.so.1` is loaded at run time.
- Storage format 3: the checksum of a WAL record also covers its commit time, so damage there is found instead of
  a commit being skipped. Logs of format 2 stay readable; a database of format 2 is upgraded like one of format 1.
- Storage format 2: the header records library versions. A database of format 1 is read as it is when opened read-only.
  Opening it for writing fails unless the option `upgradeStorage` (`upgrade_storage` in C and Python, `--upgrade-storage`
  in the shell) asks for the upgrade, which cannot be undone. A database of a newer format is refused.
- `interrupt()` now also reaches a statement queued on the connection, and the later statements of a multi-statement
  query.

### Fixed
- The items of one `SET` apply in order: `SET n.v = n.v + 1, n.v = n.v * 2` used to keep only the second, and
  `SET n.a = n.b, n.b = n.a` swapped the two; now both end with the old `n.b`, as in Kuzu.
- `MERGE` over several rows with the same new key: `ON MATCH SET n.c = n.c + 1` on the rows after the first read the
  node as it was before `ON CREATE SET` and wrote NULL. It now reads what `ON CREATE SET` wrote.
- GPU memory: a topology no longer moves between host and device memory under a reader; small blocks of host-overflow
  memory freed by another thread are no longer reused under a running kernel; an interval join of more than 2^31 - 1 pairs is an error instead of a wrapped size; a CUDA failure while a
  statement waits to start no longer ends in "Resource deadlock avoided" with later statements waiting for good; after
  a lost GPU context every wait to start and every read of a result ends at once with that reason; `CHECKPOINT` and
  statements whose allocation fails inside libcudf run again alone like other statements out of memory; the thread that
  watches GPU error events no longer spins when NVML fails. Engine threads are named (`creek-merge`, `creek-morsel-N`, ...).
- `CASE` evaluates each branch only on the rows that take it: an error or a `nextval` in a branch no longer reaches
  other rows.
- `avg` of integers and decimals divides the exact sum: `INT64` max and min average to -0.5, not 0.
- `MATCH (a:P) MATCH (a:Q)`: the second label is a condition, so different labels give no rows. They gave the rows of both.
- `T_NEGATIVE_SAMPLES` kinds `RANDOM` and `HISTORICAL` follow TGB's protocol: a range of destinations (`first_dst`,
  `last_dst`, by default that of the data), distinct draws, positives of the instant left out. `INDUCTIVE` draws the
  same way. Answers change. `TGB_RND` and `TGB_HIST_RND` are other names for the first two.
- `WITH collect(x) AS l MATCH ... WHERE list_contains(l, y)` no longer copies the list to every row of the joins, and
  `list_contains` over a constant list searches one set; large cases failed at cuDF's limit of 2^31 list elements.
- A statement that only mentions `nextval` or a macro calling it, in a string or as a property, is a read.
- `AS OF SYSTEM TIME` over a damaged log is an error; it could answer from an older state.
- Row version arrays count against the device cache's limit (`rowVersionBytes` in the buffer manager's statistics).
- A table too big for what holds it in one column (primary key index, adjacency lists, graph masks) gets an error that
  says so; sizes of graph masks could wrap around.

## 0.1.0

First version: storage format 1, not released.
