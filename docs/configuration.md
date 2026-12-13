# Configuring CreekDB

All the ways to configure the engine, in one place. There are four:

| What | Where it applies | How |
|---|---|---|
| `SystemConfig` | one database, fixed when it opens | C++ `creekdb::SystemConfig`, C `creekdb_system_config`, shell options, Python `Database(...)` |
| Settings | one connection, unless noted | `CALL name = value` in Cypher; read with `CALL current_setting('name') RETURN *` |
| Process functions | the whole process | `creekdb/diagnostics.h`, `creekdb_set_*` in C |
| Environment variables | the whole process, read when first needed | the environment of the process |

When two of them set the same thing, the one applied later wins: `SystemConfig::checkpointThreshold` gives the
`checkpoint_threshold` setting its first value, and `CALL checkpoint_threshold = ...` changes it from then on. A
`setLogLevel` call or `CALL log_level` replaces what `CREEKDB_LOG_LEVEL` said.

Names are case-insensitive in `CALL`. Unknown names and values of the wrong type are errors.

## SystemConfig: per database, when it opens

Some fields act on the process rather than the database: the first database opened in a process picks the GPU, and later
ones share it. The device memory limit is the process's too: a later database that names a limit changes it for every
database in the process; one that leaves it at 0 keeps it.

When device memory runs out, cached column chunks are evicted, and what still does not fit stays in pinned host memory, where
the GPU reads and writes it in place: the same kernels and the same answers, slower. Only when `hostMemoryLimit` is
reached too does a statement fail, with an error that names both limits.

| C++ field | C field | Shell option | Default | Meaning |
|---|---|---|---|---|
| `gpuMemoryLimit` | `gpu_memory_limit` | `--gpu-memory <size>` | 80% of what is free, less 256 MiB | device bytes the engine may allocate; see "What the device memory limit covers" below |
| `hostMemoryLimit` | `host_memory_limit` | `--host-memory <size>` | 25% of physical memory | host bytes for cached segments, staging and what does not fit in device memory; cached copies make room for the rest. The only bound on pinned host memory: `ulimit -l` does not apply |
| `readOnly` | `read_only` | `--read-only` | false | no writes; several processes can open the database; nothing on disk changes |
| `gpuDevice` | `gpu_device` | `--gpu-device <n>` | 0 | CUDA device ordinal |
| `gpuDirectStorage` | `gpu_direct_storage` | | false | no effect on reads at present (cuFile is not used; raw files go through pinned host buffers); counts the bytes in BM_INFO |
| `gpuCacheLimit` | `gpu_cache_limit` | | half of `gpuMemoryLimit` | device bytes for cached column chunks |
| `segmentSizeLog2` | `segment_size_log2` | | 20 | log2 of rows per segment; only for a new database |
| `maxNumThreads` | `max_num_threads` | | hardware threads | host worker threads; upper bound of `threads` |
| `enableCompression` | `enable_compression` | | true | ZSTD for cached chunks and data segments |
| `maxDBSize` | `max_db_size` | | no limit | bytes on disk a checkpoint may reach |
| `autoCheckpoint` | `auto_checkpoint` | | true | checkpoint after a commit once the WAL has passed the threshold, on a background thread (the commit does not wait); its failures show only in the log (and a manual `CHECKPOINT` reports its own), and retries back off |
| `checkpointThreshold` | `checkpoint_threshold` | | 64 MiB | WAL bytes before that |
| `forceCheckpointOnClose` | `force_checkpoint_on_close` | | true | checkpoint when the database closes |
| `throwOnWalReplayFailure` | `throw_on_wal_replay_failure` | | true | a corrupt WAL record fails the open; otherwise replay stops there |
| `enableChecksums` | `enable_checksums` | | true | write and check WAL checksums |
| `threadQos` | `thread_qos` | | 0 | macOS QoS class of host threads. It has no effect: CreekDB runs on Linux only |
| `upgradeStorage` | `upgrade_storage` | `--upgrade-storage` | false | open a database of an older storage format for writing by upgrading it in place, which cannot be undone; without it such a database opens only read-only. See [versioning.md](versioning.md) |

### What the device memory limit covers

`gpuMemoryLimit` bounds the bytes the engine has allocated on the device at any moment: cached column chunks, topologies
and indexes, intermediate results, results not yet released, and what cuDF and cuVS allocate while they work for
it. That figure never passes the limit. The process as `nvidia-smi` shows it holds more, because three things sit outside
it (measured on an RTX A5000 with CUDA 12.6):

| Outside the limit | Size |
|---|---|
| the CUDA context | 202 MiB, from the first database the process opens until the process ends |
| kernel modules, loaded on first use | 6 to 48 MiB (cuVS the most); 200 JIT-compiled expression shapes add 24 MiB |
| pool slack: the driver hands the pool device memory in blocks of 32 MiB, and the pool keeps freed blocks for the next allocation | 32 to 160 MiB (16%) at a limit of 1 GiB; a quarter of the limit at 512 MiB, half at 256 and 128 MiB, up to the limit itself at 64 and 32 MiB |

So a process peaks at about the limit plus 250 MiB plus a sixth of the limit: with a limit of 1 GiB, 1202 to 1434 MiB
over scans, joins that spill, recursive extends, graph algorithms and a cuVS index build. Fragmentation can add to the
slack: when many small blocks stay in use while the large ones between them are freed, the pool cannot give those blocks
back and takes new ones (the worst case measured: 1898 MiB at a limit of 1 GiB). On a card shared with other work, set the
limit that much below what the process may take.

The default limit leaves this room: 80% of the device memory that is free when the first database opens, less 256 MiB
for the context and the modules.

What the pool holds beyond what is in use goes back to the driver once no statement has run for a second
(`CREEKDB_GPU_IDLE_TRIM_MS`), and at once when a database closes. With a limit of 1 GiB and the scans above: 1256 MiB when
the last statement ends, 872 MiB a second later (518 MiB of cached chunks in use), 232 MiB with the database closed.
The context and the modules stay until the process ends.

What does not fit the device goes to pinned host memory, and `hostMemoryLimit` is what bounds it. `ulimit -l` (the
locked-memory limit of the process) does not: CUDA pins through the driver, which does not count against it. With
`ulimit -l 65536` (64 MiB) a statement pinned 381 MiB. To keep a process from pinning host memory, set `hostMemoryLimit`.

The other options of the shell (`creekdb --help`):

| Option | Meaning |
|---|---|
| `--command <text>`, `-c` | run these statements and exit; may repeat |
| `--file <path>`, `-f` | run the statements of a file and exit; may repeat |
| `--mode <mode>`, `-m` | output: `box` (default), `csv`, `tsv`, `json`, `jsonl`, `markdown` |
| `--max-rows <n>` | rows printed per result, 0 = all; 40 when interactive, all otherwise |
| `--timer`, `--no-timer` | show compile and execution times; on when interactive |
| `--safe-csv` | csv and tsv: a cell a spreadsheet would run as a formula (it starts with `=`, `+`, `-`, `@`, tab or carriage return and is not a number) gets a leading `'` |
| `--history <file>` | history file; `~/.creekdb_history`, empty for none. Statements that mention a password, secret, token or key, or a URL with `user:password@`, are not recorded |
| `--log-level <level>` | as `CREEKDB_LOG_LEVEL` |
| `--version`, `-v`; `--help`, `-h` | print and exit |

## Settings: per connection

Most settings belong to the session: they hold for the connection that set them. A few act on the
database or the process, and are kept once per database, so every connection reads the value that is in
force: `threads`, `checkpoint_threshold`, `auto_checkpoint`, `force_checkpoint_on_close`, `spill_to_disk`, `spill_max_bytes`,
`delta_merge_interval_ms`, `delta_max_unmerged_rows`, `cpu_write_index_rows`, `idle_in_transaction_timeout`, `gpu_memory_limit`,
`gpu_max_concurrent_queries` and `log_level` (the last two for the whole process). A connection leased from
a `ConnectionPool` cannot change these: what a lease sets must be gone when it is returned. Set them on a
connection of the program's own.

### Engine

| Setting | Type | Default | Meaning |
|---|---|---|---|
| `threads` | INT64 | hardware threads | host worker threads, i.e. the file I/O pool (row work is on the GPU); for the whole process |
| `timeout` | INT64 | 0 | query timeout in milliseconds, from when the statement is submitted (waiting to start included); 0 = none |
| `var_length_extend_max_depth` | INT64 | 30 | upper bound of variable-length relationships without one |
| `enable_semi_mask` | BOOL | true | semi-mask optimization |
| `enable_zone_map` | BOOL | true | zone-map pruning of scans |
| `home_directory` | STRING | empty | `~` in file paths |
| `file_search_path` | STRING | empty | directories searched for relative paths |
| `progress_bar` | BOOL | false | progress bar of the shell, and `Connection::setProgressCallback` |
| `checkpoint_threshold` | INT64 | from `SystemConfig` | WAL bytes before an automatic checkpoint; for the database |
| `auto_checkpoint` | BOOL | from `SystemConfig` | checkpoint automatically; for the database |
| `force_checkpoint_on_close` | BOOL | from `SystemConfig` | checkpoint when the database closes; for the database |
| `warning_limit` | INT64 | 8192 | rows kept in the warning table per COPY |
| `spill_to_disk` | BOOL | true | spill to disk during COPY; for the database |
| `spill_max_bytes` | INT64 | 68719476736 (64 GiB) | bytes the database may hold in spill files on disk; past it a chunk with no other copy stays where it is (copies that are in a file still leave the host tier), and loading a chunk fails with "Spill limit reached" when the device cache cannot make room otherwise; 0 = no limit; for the database. A database without a directory of its own (in memory, read-only) spills to a new 0700 directory `creekdb-spill-<pid>-XXXXXX` under `TMPDIR` (else `/tmp`); the first spill of a process removes such directories of this user whose process is gone, whose flock is free and that were not changed for an hour |
| `recursive_pattern_semantic` | STRING | WALK | default path semantics: WALK, TRAIL or ACYCLIC |
| `recursive_pattern_factor` | INT64 | 100 | cost factor of recursive patterns |
| `sparse_frontier_threshold` | INT64 | 1000 | sparse / dense frontier switch |
| `enable_plan_optimizer` | BOOL | true | plan optimizer |
| `enable_internal_catalog` | BOOL | false | SHOW_SEQUENCES also lists the internal sequences of SERIAL columns |
| `disable_map_key_check` | BOOL | true | skip MAP key uniqueness checks |
| `debug_enable_multi_writes` | BOOL | false | write statements wait for the active writer instead of failing |
| `write_wait_timeout` | INT64 | 5000 | milliseconds a write outside an explicit transaction, or BEGIN TRANSACTION, waits for the active writer, and an auto-commit write runs again after a write conflict, before it fails; the statement's timeout also counts; 0 = fail at once |
| `idle_in_transaction_timeout` | INT64 | 60000 | an explicit write transaction that runs no statement for this many milliseconds is rolled back, releasing the writer, and its next statement fails; 0 = never; for the database |
| `cpu_write_threshold` | INT64 | 64 | auto-commit write statements found by primary key that touch fewer rows than this run on the CPU against the host delta, many at once; 0 = every write on the GPU |
| `delta_merge_interval_ms` | INT64 | 5 | how often the database folds CPU writes into the GPU columns (milliseconds); 0 = only when a GPU query, GPU write or checkpoint needs it |
| `delta_max_unmerged_rows` | INT64 | 1048576 | rows CPU writes may hold in host memory before they are folded into the GPU columns; at the limit a small write merges first, or runs on the GPU when that fails; for the database |
| `cpu_write_index_rows` | INT64 | 33554432 | node tables with more rows than this get no host key index (about 150 bytes a row): their small writes run on the GPU; for the database |
| `log_level` | STRING | warn | trace, debug, info, warn, error, off; for the whole process |

### GPU

| Setting | Type | Default | Meaning |
|---|---|---|---|
| `gpu_devices` | STRING | `gpuDevice` | GPUs, comma-separated, the database's own first; scan pipelines also run on the others; a device may repeat |
| `gpu_memory_limit` | INT64 | 0 | device bytes for the segment cache, and for each blocking operator before it spills to host memory; 0 = half of the database's device memory for the cache, a quarter of what is neither in use nor cached for an operator (cached chunks are evicted to make room), shared among the running statements |
| `device_placement` | STRING | AUTO | AUTO or GPU: every operator runs on the GPU |
| `gpu_batch_window_ms` | INT64 | 0 | cross-query batching window |
| `gpu_max_batch` | INT64 | 65536 | largest cross-query batch |
| `gpu_jit` | BOOL | true | fused expression kernels |
| `gpu_jit_threshold` | INT64 | 2^31 | row-operators an expression shape processes before it is compiled; 0 = at first use |
| `enable_wcoj` | BOOL | true | intersect adjacency lists for cyclic patterns |
| `gpu_streams` | INT64 | 1 | CUDA streams a query's scan pipelines run on, one morsel at a time |
| `gpu_max_concurrent_queries` | INT64 | 16 | queries of this process running at once; the others wait |
| `enable_factorization` | BOOL | true | keep intermediate results unexpanded |
| `gpu_deterministic` | BOOL | false | bit-identical results across runs |

### Operations

| Setting | Type | Default | Meaning |
|---|---|---|---|
| `query_history_size` | INT64 | 1024 | statements of the database kept in memory for `CALL QUERY_HISTORY()` (`CALL CLEAR_QUERY_HISTORY()` empties it); 0 = none; for the database |
| `slow_query_threshold_ms` | INT64 | -1 | statements taking at least this many milliseconds are slow: marked in `QUERY_HISTORY` and written to `slow_query_log`; -1 = none, 0 = every statement |
| `slow_query_log` | STRING | empty | JSON Lines file of slow statements: a query shape once per power of two of its time (ids in `<file>.seen`), fields clipped to 2 KB, moved to `<file>.1` at `CREEKDB_SLOW_QUERY_LOG_MAX_MB`; empty = none |
| `query_memory_quota` | INT64 | 0 | device bytes one statement may hold, its result included; it starts when the quotas of the running statements and its own fit the device limit (waiting counts toward `timeout`), and fails with an error when it needs more; cached column chunks it loads are not counted; at most the device limit; 0 = none |
| `query_priority` | STRING | NORMAL | LOW, NORMAL or HIGH: a statement waiting to start (device memory, `query_memory_quota`, `gpu_max_concurrent_queries`) does not start while one of higher priority waits |
| `plan_cache_size` | INT64 | 256 | read-only statements of the database whose bound statement and plan are kept for their next execution (same text, parameter types and settings), until the catalog or any table's rows change; `CALL SHOW_PLAN_CACHE()` lists them, `CALL CLEAR_PLAN_CACHE()` empties it; 0 = none |

### Time

| Setting | Type | Default | Meaning |
|---|---|---|---|
| `valid_time` | STRING | empty | session valid-time snapshot; empty = now |
| `timezone` | STRING | UTC | session time zone |
| `history_retention` | STRING | empty | default history retention; for the database |

## Process functions

C++ in `creekdb/diagnostics.h`, C in `creekdb/creekdb_c.h`:

| C++ | C | Meaning |
|---|---|---|
| `setLogLevel`, `getLogLevel` | `creekdb_set_log_level`, `creekdb_get_log_level` | what is logged |
| `setLogSink` | `creekdb_set_log_callback` | where logs go instead of stderr |
| `setIssueLedgerPath` | `creekdb_set_issue_ledger_path` | a file to append issues to |
| `setIssueHandler`, `recentIssues`, `clearRecentIssues` | through Cypher: `CALL SHOW_ISSUES()`, `CALL CLEAR_ISSUES()` | issues as they are found, the latest 1024 |

The warning table is per connection: `CALL SHOW_WARNINGS() RETURN *` lists what `IGNORE_ERRORS` skipped, and
`CALL CLEAR_WARNINGS()` empties it.

## Environment variables

For users:

| Variable | Meaning |
|---|---|
| `CREEKDB_LOG_LEVEL` | trace, debug, info, warn (default), error, off |
| `CREEKDB_ISSUE_LEDGER` | append issues to this file as JSON lines (`setIssueLedgerPath` takes precedence) |
| `CREEKDB_LEDGER_DATA` | dataset tag in the issues' `data`, e.g. `tinysnb` |
| `CREEKDB_LEDGER_SOURCE` | which test or tool an issue in the file came from |
| `CREEKDB_LEDGER_MAX_MB` | stop appending to the ledger file once it reaches this size; 256 otherwise |
| `CREEKDB_SLOW_QUERY_LOG_MAX_MB` | size at which the slow-query log moves to `<file>.1`, replacing the older one; 16 otherwise, 0 = no file |
| `CREEKDB_GPU_IDLE_TRIM_MS` | milliseconds without a running statement after which device memory the process holds but does not use goes back to the driver; 1000 otherwise, 0 = never (the process then keeps up to its limit) |
| `CUDA_DEVICE_MAX_CONNECTIONS` | hardware queues per CUDA context. The shell sets it to 2 unless it is set already, to start faster; the library keeps the driver's default. Set it higher to run many shell queries at once |
| `CUDA_MODULE_LOADING` | the usual CUDA meaning. CreekDB does not set it: CUDA 12.2 and later load GPU code lazily (`LAZY`) by default, which keeps a process at a few hundred MB of host and device memory. With an older CUDA, or if it is set to `EAGER`, every kernel of libcudf is loaded at start (measured: 5.3 GB host and 1.4 GB device memory instead of 0.7 GB and 0.26 GB); set `CUDA_MODULE_LOADING=LAZY` before the process starts in that case |
| `CREEKDB_PLUGIN_PATH` | directories (`:` separated) to look for the plug-ins in: `libcreekdb_cugraph.so` (cuGraph; no query loads it, all graph algorithms are built in, only the comparison tests use it), `libcreekdb_cuvs.so` (optional: CAGRA for vector indexes above 50,000 vectors; exact vector search is built in), `libcreekdb_duckdb.so`, `_sqlite`, `_postgres`, `_httpfs`, `_llm` (connectors). Only absolute directories count. Otherwise the directory of libcreekdb, and in Python also that of the `creekdb_connectors` package installed next to `creekdb`; the working directory is never searched. A missing plug-in, or a missing library it needs, makes the statement that needs it fail with the package to install |
| `CUDA_VISIBLE_DEVICES` | the usual CUDA meaning; mentioned in the error when it leaves no GPU |
| `HOME` | home of `~/.creekdb_history`, the extension directory and the httpfs cache |
| `CREEKDB_EXTENSION_DIR` | where extensions are installed; `~/.creekdb/extension/<version>/<platform>` otherwise |
| `CREEKDB_EXTENSION_REPOSITORY` | where `INSTALL` downloads extensions from: an `https://` URL or a local directory (`http://` only for `127.0.0.1` / `localhost`) |
| `CREEKDB_HTTPFS_CACHE_DIR` | cache of the `httpfs` extension; `~/.creekdb/httpfs_cache` otherwise |
| `CREEKDB_HTTPFS_CACHE_MAX_MB` | size of that cache; past it the least recently used files go (those used in the last ten minutes stay); 4096 otherwise, 0 = no limit |
| `CREEKDB_HTTPFS_TIMEOUT_S` | after this many seconds an `httpfs` transfer is given up; 3600 otherwise (a transfer that sends nothing for 60 s is given up anyway) |
| `KVIKIO_COMPAT_MODE` | cuFile or not for Parquet files (read by kvikio, see `gpuDirectStorage`) |

Credentials and endpoints of extensions, read when the extension needs them:

| Extension | Variables |
|---|---|
| `httpfs`, S3 | `S3_ACCESS_KEY_ID`, `S3_SECRET_ACCESS_KEY`, `S3_SESSION_TOKEN`, `S3_REGION`, `S3_ENDPOINT`, `S3_URL_STYLE` |
| `httpfs`, Google Cloud Storage | `GCS_ACCESS_KEY_ID`, `GCS_SECRET_ACCESS_KEY`, `GCS_ENDPOINT` |
| `llm` | `OPENAI_API_KEY`, `VOYAGE_API_KEY`, `GOOGLE_GEMINI_API_KEY`, `GOOGLE_VERTEX_ACCESS_KEY`, `GOOGLE_CLOUD_PROJECT_ID`, `AWS_ACCESS_KEY`, `AWS_SECRET_ACCESS_KEY`, `AWS_SESSION_TOKEN`, `CREEKDB_EMBEDDING_ENDPOINT` |

For testing the engine, not for use in production:

| Variable | Meaning |
|---|---|
| `CREEKDB_FORCE_JIT` | compile every expression shape at first use |
| `CREEKDB_TEST_GPU_MEMORY` | device memory of a test process through the test tools, in bytes; 1 GiB otherwise, at most 2 GiB |
| `CREEKDB_DIRECT_HOST_ACCESS` | force the decision whether the GPU reads host memory directly |
| `CREEKDB_STORAGE_CRASH_AT`, `CREEKDB_STORAGE_CRASH_SKIP` | end the process at a named point of a commit or checkpoint; only in builds with `CREEKDB_CRASH_INJECTION` (not in packaged builds) |
| `GG_RECURSIVE_PIECE` | size of the pieces recursive extends work in |
| `GG_RECURSIVE_DENSE` | `0`: hash tables instead of dense frontiers |
| `GG_RECURSIVE_LAZY_MASKS` | `0`: a recursive extend evaluates its node and relationship filters once over the whole table, `1`: per hop on the reached ids only; otherwise per hop for large tables |
| `GG_RECURSIVE_PATH_BUDGET` | number of paths a recursive extend keeps at once, instead of the memory limit / 256 |
