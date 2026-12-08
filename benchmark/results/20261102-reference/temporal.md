# Benchmark temporal

Dataset: `generated persons=1000000 degree=10 skew=0.8 seed=42` (<workspace>/wt/testing/build/release/bench_cache/gen_p1000000_d10_s0.8_seed42). Query file: `<workspace>/wt/testing/benchmark/queries/temporal.bench`.

## Environment

- GPU: NVIDIA RTX A5000, 24564 MiB, 560.35.05
- GPU memory in use by all processes at start: 10927 MiB, 100 % (shared GPU)
- CUDA: toolkit 12.6.85 (build), driver supports 12.6
- CPU: 13th Gen Intel(R) Core(TM) i9-13900K, 32 logical cores
- Memory: 65516016 kB
- Load average at start: 9.70 9.72 7.33 (other agents share this machine)
- Code: b733c27 (with local changes) (<workspace>/wt/testing)
- Reference: Kuzu 0.11.3 shell, all cores, default buffer pool
- Ours: not measured (built without -DCREEKDB_ENGINE_TESTS=ON: Database/Connection not implemented yet)
- Protocol: 3 warm-up + 10 measured runs per query (batches: 1 + 3); median, p5, p95 in ms; answers verified against the reference before timing

## Load

| statement | reference compile+execute ms |
|---|---|
| `CREATE NODE TABLE Person(id INT64, firstName STRING, lastName STRING, gender STRING, birthday DATE, creationDate TIMESTAMP, age INT64, score DOUBLE, PRIMARY KEY(id))` | 11.9 |
| `CREATE NODE TABLE City(id INT64, name STRING, country STRING, population INT64, PRIMARY KEY(id))` | 10.6 |
| `CREATE NODE TABLE Post(id INT64, creationDate TIMESTAMP, length INT64, language STRING, PRIMARY KEY(id))` | 11.0 |
| `CREATE REL TABLE Knows(FROM Person TO Person, since TIMESTAMP, weight DOUBLE)` | 8.8 |
| `CREATE REL TABLE LivesIn(FROM Person TO City, MANY_ONE)` | 8.5 |
| `CREATE REL TABLE HasCreator(FROM Post TO Person, MANY_ONE)` | 8.3 |
| `CREATE REL TABLE Likes(FROM Person TO Post, creationDate TIMESTAMP)` | 8.4 |
| `CREATE REL TABLE Transfer(FROM Person TO Person, amount DOUBLE, ts TIMESTAMP)` | 8.6 |
| `COPY Person FROM "<workspace>/wt/testing/build/release/bench_cache/gen_p1000000_d10_s0.8_seed42/person.csv" (HEADER=true)` | 466.3 |
| `COPY City FROM "<workspace>/wt/testing/build/release/bench_cache/gen_p1000000_d10_s0.8_seed42/city.csv" (HEADER=true)` | 71.6 |
| `COPY Post FROM "<workspace>/wt/testing/build/release/bench_cache/gen_p1000000_d10_s0.8_seed42/post.csv" (HEADER=true)` | 448.7 |
| `COPY Knows FROM "<workspace>/wt/testing/build/release/bench_cache/gen_p1000000_d10_s0.8_seed42/knows.csv" (HEADER=true)` | 1423.7 |
| `COPY LivesIn FROM "<workspace>/wt/testing/build/release/bench_cache/gen_p1000000_d10_s0.8_seed42/lives_in.csv" (HEADER=true)` | 139.1 |
| `COPY HasCreator FROM "<workspace>/wt/testing/build/release/bench_cache/gen_p1000000_d10_s0.8_seed42/has_creator.csv" (HEADER=true)` | 223.5 |
| `COPY Likes FROM "<workspace>/wt/testing/build/release/bench_cache/gen_p1000000_d10_s0.8_seed42/likes.csv" (HEADER=true)` | 612.3 |
| `COPY Transfer FROM "<workspace>/wt/testing/build/release/bench_cache/gen_p1000000_d10_s0.8_seed42/transfer.csv" (HEADER=true)` | 586.2 |

Reference load wall time (one shell process, schema + all COPY): 4.2 s, peak RSS 1582 MiB.

| table | rows |
|---|---|
| Transfer | 4000000 |
| LivesIn | 1000000 |
| Knows | 10000000 |
| HasCreator | 2000000 |
| Post | 2000000 |
| Likes | 5000000 |
| City | 1010 |
| Person | 1000000 |

Reference database file: 800 MiB.


## Queries (ms; warm = median [p5, p95] of compile + execute)

| query | rows | verdict | reference cold | reference warm | ours cold | ours warm | ours wall | speedup |
|---|---|---|---|---|---|---|---|---|
| window_count | 1 | reference only | 28.15 | 15.96 [15.22, 19.11] | n/a | n/a [n/a, n/a] | n/a | n/a |
| window_group_by_day | 59 | reference only | 32.17 | 18.80 [18.00, 19.93] | n/a | n/a [n/a, n/a] | n/a | n/a |
| time_respecting_2hop | 1 | reference only | 10.29 | 1.88 [1.38, 2.29] | n/a | n/a [n/a, n/a] | n/a | n/a |
| time_respecting_3hop | 1 | reference only | 13.23 | 3.15 [2.56, 3.61] | n/a | n/a [n/a, n/a] | n/a | n/a |
| cycle_back_to_source | 1 | reference only | 411.46 | 407.06 [363.26, 471.54] | n/a | n/a [n/a, n/a] | n/a | n/a |
| snapshot_sequence_12 | 12 | reference only | 1442.72 | 1395.03 [1371.71, 1420.21] | n/a | n/a [n/a, n/a] | n/a | n/a |

## Batches (ms for the whole batch, median; QPS = parameter sets per second)

| batch | n | verdict | reference n singles | reference QPS | ours executeBatch | ours QPS | ours n singles | ours singles QPS | speedup |
|---|---|---|---|---|---|---|---|---|---|
| time_respecting_2hop_batch | 1 | reference only | 2.49 | 402 | n/a | n/a | n/a | n/a | n/a |
| time_respecting_2hop_batch | 16 | reference only | 23.95 | 668 | n/a | n/a | n/a | n/a | n/a |
| time_respecting_2hop_batch | 256 | reference only | 480.75 | 533 | n/a | n/a | n/a | n/a | n/a |
| time_respecting_2hop_batch | 1024 | reference only | 1492.24 | 686 | n/a | n/a | n/a | n/a | n/a |
| snapshot_point_batch | 1 | reference only | 8.62 | 116 | n/a | n/a | n/a | n/a | n/a |
| snapshot_point_batch | 16 | reference only | 154.48 | 104 | n/a | n/a | n/a | n/a | n/a |
| snapshot_point_batch | 256 | reference only | 2768.12 | 92 | n/a | n/a | n/a | n/a | n/a |

Load average at end: 9.70 9.72 7.33.
