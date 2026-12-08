# Benchmark social

Dataset: `generated persons=1000000 degree=10 skew=0.8 seed=42` (<workspace>/wt/testing/build/release/bench_cache/gen_p1000000_d10_s0.8_seed42). Query file: `<workspace>/wt/testing/benchmark/queries/social.bench`.

## Environment

- GPU: NVIDIA RTX A5000, 24564 MiB, 560.35.05
- GPU memory in use by all processes at start: 12318 MiB, 2 % (shared GPU)
- CUDA: toolkit 12.6.85 (build), driver supports 12.6
- CPU: 13th Gen Intel(R) Core(TM) i9-13900K, 32 logical cores
- Memory: 65516016 kB
- Load average at start: 10.99 9.40 9.55 (other agents share this machine)
- Code: 6cf34a3 (with local changes) (<workspace>/wt/testing)
- Reference: Kuzu 0.11.3 shell, all cores, default buffer pool
- Ours: device memory limit 6144 MiB, database on disk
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

| statement | ours wall ms |
|---|---|
| `CREATE NODE TABLE Person(id INT64, firstName STRING, lastName STRING, gender STRING, birthday DATE, creationDate TIMESTAMP, age INT64, score DOUBLE, PRIMARY KEY(id))` | 17.7 |
| `CREATE NODE TABLE City(id INT64, name STRING, country STRING, population INT64, PRIMARY KEY(id))` | 9.3 |
| `CREATE NODE TABLE Post(id INT64, creationDate TIMESTAMP, length INT64, language STRING, PRIMARY KEY(id))` | 9.0 |
| `CREATE REL TABLE Knows(FROM Person TO Person, since TIMESTAMP, weight DOUBLE)` | 9.0 |
| `CREATE REL TABLE LivesIn(FROM Person TO City, MANY_ONE)` | 9.1 |
| `CREATE REL TABLE HasCreator(FROM Post TO Person, MANY_ONE)` | 9.4 |
| `CREATE REL TABLE Likes(FROM Person TO Post, creationDate TIMESTAMP)` | 9.1 |
| `CREATE REL TABLE Transfer(FROM Person TO Person, amount DOUBLE, ts TIMESTAMP)` | 9.1 |
| `COPY Person FROM "<workspace>/wt/testing/build/release/bench_cache/gen_p1000000_d10_s0.8_seed42/person.csv" (HEADER=true)` | 318.5 |
| `COPY City FROM "<workspace>/wt/testing/build/release/bench_cache/gen_p1000000_d10_s0.8_seed42/city.csv" (HEADER=true)` | 11.4 |
| `COPY Post FROM "<workspace>/wt/testing/build/release/bench_cache/gen_p1000000_d10_s0.8_seed42/post.csv" (HEADER=true)` | 603.3 |
| `COPY Knows FROM "<workspace>/wt/testing/build/release/bench_cache/gen_p1000000_d10_s0.8_seed42/knows.csv" (HEADER=true)` | 1614.2 |
| `COPY LivesIn FROM "<workspace>/wt/testing/build/release/bench_cache/gen_p1000000_d10_s0.8_seed42/lives_in.csv" (HEADER=true)` | 108.8 |
| `COPY HasCreator FROM "<workspace>/wt/testing/build/release/bench_cache/gen_p1000000_d10_s0.8_seed42/has_creator.csv" (HEADER=true)` | 143.0 |
| `COPY Likes FROM "<workspace>/wt/testing/build/release/bench_cache/gen_p1000000_d10_s0.8_seed42/likes.csv" (HEADER=true)` | 1005.8 |
| `COPY Transfer FROM "<workspace>/wt/testing/build/release/bench_cache/gen_p1000000_d10_s0.8_seed42/transfer.csv" (HEADER=true)` | 880.5 |

Ours: load total 4.8 s.

## Queries (ms; warm = median [p5, p95] of compile + execute)

| query | rows | verdict | reference cold | reference warm | ours cold | ours warm | ours wall | speedup | GPU before / after (util, used, processes) |
|---|---|---|---|---|---|---|---|---|---|
| point_lookup | 1 | verified | 4.75 | 0.25 [0.21, 0.33] | 179.94 | 18.30 [17.39, 19.54] | 20.91 | 0.01x | 97% 13671MiB 12p / 99% 13693MiB 12p |
| one_hop | 9 | verified | 5.14 | 1.36 [1.13, 1.50] | 897.44 | 24.42 [23.45, 25.59] | 26.19 | 0.06x | 99% 13693MiB 12p / 99% 13693MiB 12p |
| one_hop_in | 1 | verified | 7.88 | 0.91 [0.77, 0.96] | 927.76 | 28.31 [27.30, 29.28] | 28.36 | 0.03x | 99% 13693MiB 12p / 99% 13695MiB 12p |
| two_hop_distinct | 1 | verified | 22.44 | 6.51 [6.15, 6.90] | 883.40 | 35.30 [30.00, 37.23] | 35.38 | 0.18x | 99% 13938MiB 13p / 99% 13952MiB 13p |
| three_hop_count | 1 | verified | 20.24 | 6.50 [6.27, 7.18] | 873.50 | 30.33 [28.59, 31.24] | 30.36 | 0.21x | 99% 13952MiB 13p / 99% 13952MiB 13p |
| scan_filter_count | 1 | verified | 10.21 | 1.06 [1.00, 1.12] | 82.81 | 19.91 [19.64, 20.57] | 19.98 | 0.05x | 99% 13952MiB 13p / 99% 13952MiB 13p |
| scan_group_by | 32 | verified | 40.50 | 17.16 [16.79, 18.23] | 240.04 | 92.50 [89.69, 93.37] | 93.50 | 0.19x | 99% 13952MiB 13p / 100% 13954MiB 13p |
| join_group_city | 8 | verified | 51.78 | 43.36 [40.49, 44.86] | 173.08 | 62.70 [59.09, 66.58] | 63.62 | 0.69x | 99% 13954MiB 13p / 99% 13954MiB 13p |
| edge_scan_aggregate | 4 | verified | 291.13 | 263.37 [240.54, 296.33] | 2163.24 | 986.87 [849.36, 1194.18] | 987.60 | 0.27x | 99% 13954MiB 13p / 100% 14275MiB 14p |
| top_k | 10 | verified | 6.60 | 2.06 [1.96, 2.13] | 79.29 | 12.03 [11.76, 12.38] | 13.94 | 0.17x | 99% 14275MiB 14p / 99% 14275MiB 14p |
| in_degree_top | 10 | verified | 53.59 | 42.27 [40.78, 43.06] | 815.47 | 84.09 [80.64, 92.09] | 84.16 | 0.50x | 99% 14036MiB 13p / 99% 14295MiB 14p |
| likes_creators | 7 | verified | 14.30 | 3.24 [2.97, 3.54] | 566.10 | 27.02 [26.62, 29.96] | 27.83 | 0.12x | 99% 14299MiB 14p / 99% 14303MiB 14p |
| friends_posts_by_language | 8 | verified | 23.31 | 14.61 [13.87, 16.81] | 926.79 | 36.58 [33.35, 37.35] | 36.64 | 0.40x | 99% 13744MiB 13p / 99% 13731MiB 11p |
| var_length_1_3 | 1 | verified | 8.09 | 1.40 [1.21, 1.55] | 656.67 | 25.44 [22.32, 28.70] | 25.47 | 0.06x | 99% 13723MiB 12p / 99% 13613MiB 11p |
| shortest_path | 1 | verified | 62.71 | 46.78 [44.15, 52.54] | 696.39 | 26.72 [23.95, 31.57] | 26.79 | 1.75x | 99% 13879MiB 12p / 99% 13319MiB 11p |
| triangles_sample | 1 | verified | 461.79 | 404.45 [380.77, 487.63] | 1988.78 | 174.26 [116.33, 264.01] | 174.32 | 2.32x | 100% 14508MiB 13p / 100% 13771MiB 11p |

## Batches (ms for the whole batch, median; QPS = parameter sets per second)

| batch | n | verdict | reference n singles | reference QPS | ours executeBatch | ours QPS | ours n singles | ours singles QPS | speedup | GPU before / after |
|---|---|---|---|---|---|---|---|---|---|---|
| point_lookup_batch | 1 | verified | 0.23 | 4348 | 13.59 | 74 | 11.40 | 88 | 0.02x | 99% 13276MiB 12p / 98% 13493MiB 11p |
| point_lookup_batch | 10 | verified | 2.07 | 4831 | 11.88 | 842 | 129.94 | 77 | 0.17x | 99% 13509MiB 12p / 99% 13737MiB 12p |
| point_lookup_batch | 100 | verified | 20.35 | 4914 | 8.64 | 11573 | 1444.46 | 69 | 2.36x | 99% 13253MiB 11p / 99% 13745MiB 13p |
| point_lookup_batch | 1000 | verified | 326.97 | 3058 | 7.97 | 125545 | 7012.67 | 143 | 41.05x | 99% 13610MiB 12p / 99% 12823MiB 10p |
| point_lookup_batch | 10000 | verified | 1642.30 | 6089 | 5.09 | 1964847 | 20239.66 | 494 | 322.69x | 37% 12642MiB 11p / 95% 12095MiB 5p |
| one_hop_batch | 1 | verified | 1.70 | 588 | 3.24 | 308 | 3.37 | 297 | 0.52x | 37% 12095MiB 5p / 24% 12095MiB 5p |
| one_hop_batch | 10 | verified | 16.57 | 604 | 3.28 | 3050 | 34.53 | 290 | 5.05x | 28% 12095MiB 5p / 50% 12095MiB 5p |
| one_hop_batch | 100 | verified | 182.90 | 547 | 3.09 | 32386 | 292.02 | 342 | 59.23x | 20% 12097MiB 5p / 87% 12097MiB 5p |
| one_hop_batch | 1000 | verified | 1277.80 | 783 | 21.81 | 45845 | 36464.28 | 27 | 58.58x | 99% 13791MiB 12p / 99% 16084MiB 20p |
| one_hop_batch | 10000 | verified | 9826.93 | 1018 | 24.94 | 401036 | 11638.49 | 859 | 394.10x | 59% 12792MiB 16p / 7% 12168MiB 16p |
| two_hop_count_batch | 1 | verified | 2.20 | 455 | 0.73 | 1363 | 0.40 | 2481 | 3.00x | 7% 12656MiB 14p / 8% 13277MiB 12p |
| two_hop_count_batch | 10 | verified | 16.66 | 600 | 1.07 | 9338 | 3.92 | 2551 | 15.56x | 30% 12577MiB 15p / 10% 12571MiB 16p |
| two_hop_count_batch | 100 | verified | 155.84 | 642 | 0.71 | 140741 | 39.83 | 2511 | 219.33x | 12% 12517MiB 15p / 8% 12415MiB 13p |
| two_hop_count_batch | 1000 | verified | 1553.36 | 644 | 0.97 | 1026001 | 494.65 | 2022 | 1593.75x | 11% 12154MiB 13p / 7% 12379MiB 12p |
| two_hop_count_batch | 10000 | verified | 20577.12 | 486 | 36.15 | 276588 | 7419.79 | 1348 | 569.14x | 99% 13885MiB 12p / 40% 12063MiB 7p |

Load average at end: 17.74 16.46 13.02.
