# Benchmark ldbc-sf100

Dataset: `kuzu-benchmark:ldbc-1` (<workspace>/ladybug/dataset/ldbc-1/csv). Query file: `<workspace>/ladybug/benchmark/queries/ldbc-sf100`.

## Environment

- GPU: NVIDIA RTX A5000, 24564 MiB, 560.35.05
- GPU memory in use by all processes at start: 10429 MiB, 100 % (shared GPU)
- CUDA: toolkit 12.6.85 (build), driver supports 12.6
- CPU: 13th Gen Intel(R) Core(TM) i9-13900K, 32 logical cores
- Memory: 65516016 kB
- Load average at start: 7.85 9.83 8.14 (other agents share this machine)
- Code: 8f5ef8b (with local changes) (<workspace>/wt/testing)
- Reference: Kuzu 0.11.3 shell, all cores, default buffer pool
- Ours: not measured (built without -DCREEKDB_ENGINE_TESTS=ON: Database/Connection not implemented yet)
- Protocol: 3 warm-up + 10 measured runs per query (batches: 1 + 3); median, p5, p95 in ms; answers verified against the reference before timing

## Load

| statement | reference compile+execute ms |
|---|---|
| `create node table Person (ID INT64,firstName STRING,lastName STRING,gender STRING,birthday DATE,creationDate TIMESTAMP,locationIP STRING,browserUsed STRING, PRIMARY KEY(ID))` | 8.9 |
| `copy Person from "<workspace>/ladybug/dataset/ldbc-1/csv/person_0_0.csv" (HEADER=true, DELIM="|")` | 95.4 |
| `create node table Forum (ID INT64,title STRING,creationDate TIMESTAMP, PRIMARY KEY(ID))` | 8.4 |
| `copy Forum from "<workspace>/ladybug/dataset/ldbc-1/csv/forum_0_0.csv" (HEADER=true, DELIM="|")` | 149.5 |
| `create node table Post (ID INT64,imageFile STRING,creationDate TIMESTAMP,locationIP STRING,browserUsed STRING,language STRING,content STRING,length INT64, PRIMARY KEY(ID))` | 7.5 |
| `copy Post from "<workspace>/ladybug/dataset/ldbc-1/csv/post_0_0.csv" (HEADER=true, DELIM="|")` | 769.1 |
| `create node table Comment (ID INT64,creationDate TIMESTAMP,locationIP STRING,browserUsed STRING,content STRING,length INT64, PRIMARY KEY(ID))` | 7.4 |
| `copy Comment from "<workspace>/ladybug/dataset/ldbc-1/csv/comment_0_0.csv" (HEADER=true, DELIM="|")` | 1206.2 |
| `create node table Tag (ID INT64,name STRING,url STRING, PRIMARY KEY(ID))` | 7.3 |
| `copy Tag from "<workspace>/ladybug/dataset/ldbc-1/csv/tag_0_0.csv" (HEADER=true, DELIM="|")` | 73.2 |
| `create node table Tagclass (ID INT64,name STRING,url STRING, PRIMARY KEY(ID))` | 7.1 |
| `copy Tagclass from "<workspace>/ladybug/dataset/ldbc-1/csv/tagclass_0_0.csv" (HEADER=true, DELIM="|")` | 48.3 |
| `create node table Place (ID INT64,name STRING,url STRING,type STRING, PRIMARY KEY(ID))` | 6.9 |
| `copy Place from "<workspace>/ladybug/dataset/ldbc-1/csv/place_0_0.csv" (HEADER=true, DELIM="|")` | 57.4 |
| `create node table Organisation (ID INT64,type STRING,name STRING,url STRING, PRIMARY KEY(ID))` | 7.4 |
| `copy Organisation from "<workspace>/ladybug/dataset/ldbc-1/csv/organisation_0_0.csv" (HEADER=true, DELIM="|")` | 69.7 |
| `create rel table containerOf (FROM Forum TO Post,ONE_MANY)` | 6.6 |
| `copy containerOf from "<workspace>/ladybug/dataset/ldbc-1/csv/forum_containerOf_post_0_0.csv" (HEADER=true, DELIM="|")` | 149.8 |
| `create rel table comment_hasCreator (FROM Comment TO Person, MANY_ONE)` | 6.5 |
| `copy comment_hasCreator from "<workspace>/ladybug/dataset/ldbc-1/csv/comment_hasCreator_person_0_0.csv" (HEADER=true, DELIM="|")` | 261.1 |
| `create rel table post_hasCreator (FROM Post TO Person,MANY_ONE)` | 6.7 |
| `copy post_hasCreator from "<workspace>/ladybug/dataset/ldbc-1/csv/post_hasCreator_person_0_0.csv" (HEADER=true, DELIM="|")` | 139.4 |
| `create rel table hasInterest (FROM Person TO Tag, MANY_MANY)` | 6.5 |
| `copy hasInterest from "<workspace>/ladybug/dataset/ldbc-1/csv/person_hasInterest_tag_0_0.csv" (HEADER=true, DELIM="|")` | 65.9 |
| `create rel table hasMember (FROM Forum TO Person,joinDate TIMESTAMP,MANY_MANY)` | 6.5 |
| `copy hasMember from "<workspace>/ladybug/dataset/ldbc-1/csv/forum_hasMember_person_0_0.csv" (HEADER=true, DELIM="|")` | 328.1 |
| `create rel table hasModerator (FROM Forum TO Person,MANY_ONE)` | 6.5 |
| `copy hasModerator from "<workspace>/ladybug/dataset/ldbc-1/csv/forum_hasModerator_person_0_0.csv" (HEADER=true, DELIM="|")` | 54.6 |
| `create rel table comment_hasTag (FROM Comment TO Tag,MANY_MANY)` | 6.6 |
| `copy comment_hasTag from "<workspace>/ladybug/dataset/ldbc-1/csv/comment_hasTag_tag_0_0.csv" (HEADER=true, DELIM="|")` | 347.1 |
| `create rel table forum_hasTag (FROM Forum TO Tag,MANY_MANY)` | 6.7 |
| `copy forum_hasTag from "<workspace>/ladybug/dataset/ldbc-1/csv/forum_hasTag_tag_0_0.csv" (HEADER=true, DELIM="|")` | 83.9 |
| `create rel table post_hasTag (FROM Post TO Tag,MANY_MANY)` | 6.6 |
| `copy post_hasTag from "<workspace>/ladybug/dataset/ldbc-1/csv/post_hasTag_tag_0_0.csv" (HEADER=true, DELIM="|")` | 106.7 |
| `create rel table hasType (FROM Tag TO Tagclass,MANY_ONE)` | 6.4 |
| `copy hasType from "<workspace>/ladybug/dataset/ldbc-1/csv/tag_hasType_tagclass_0_0.csv" (HEADER=true, DELIM="|")` | 50.6 |
| `create rel table comment_isLocatedIn (FROM Comment TO Place,MANY_ONE)` | 6.6 |
| `copy comment_isLocatedIn from "<workspace>/ladybug/dataset/ldbc-1/csv/comment_isLocatedIn_place_0_0.csv" (HEADER=true, DELIM="|")` | 226.1 |
| `create rel table organisation_isLocatedIn (FROM Organisation TO Place,MANY_ONE)` | 6.4 |
| `copy organisation_isLocatedIn from "<workspace>/ladybug/dataset/ldbc-1/csv/organisation_isLocatedIn_place_0_0.csv" (HEADER=true, DELIM="|")` | 53.4 |
| `create rel table person_isLocatedIn (FROM Person TO Place,MANY_ONE)` | 6.6 |
| `copy person_isLocatedIn from "<workspace>/ladybug/dataset/ldbc-1/csv/person_isLocatedIn_place_0_0.csv" (HEADER=true, DELIM="|")` | 50.1 |
| `create rel table post_isLocatedIn (FROM Post TO Place,MANY_ONE)` | 6.4 |
| `copy post_isLocatedIn from "<workspace>/ladybug/dataset/ldbc-1/csv/post_isLocatedIn_place_0_0.csv" (HEADER=true, DELIM="|")` | 141.0 |
| `create rel table isPartOf (FROM Place TO Place,MANY_ONE)` | 6.4 |
| `copy isPartOf from "<workspace>/ladybug/dataset/ldbc-1/csv/place_isPartOf_place_0_0.csv" (HEADER=true, DELIM="|")` | 49.0 |
| `create rel table isSubclassOf (FROM Tagclass TO Tagclass,MANY_ONE)` | 6.4 |
| `copy isSubclassOf from "<workspace>/ladybug/dataset/ldbc-1/csv/tagclass_isSubclassOf_tagclass_0_0.csv" (HEADER=true, DELIM="|")` | 46.4 |
| `create rel table knows (FROM Person TO Person,creationDate TIMESTAMP,MANY_MANY)` | 6.6 |
| `copy knows from "<workspace>/ladybug/dataset/ldbc-1/csv/person_knows_person_0_0.csv" (HEADER=true, DELIM="|")` | 72.9 |
| `create rel table likes_comment (FROM Person TO Comment,creationDate TIMESTAMP,MANY_MANY)` | 6.5 |
| `copy likes_comment from "<workspace>/ladybug/dataset/ldbc-1/csv/person_likes_comment_0_0.csv" (HEADER=true, DELIM="|")` | 259.6 |
| `create rel table likes_post (FROM Person TO Post,creationDate TIMESTAMP,MANY_MANY)` | 6.5 |
| `copy likes_post from "<workspace>/ladybug/dataset/ldbc-1/csv/person_likes_post_0_0.csv" (HEADER=true, DELIM="|")` | 159.5 |
| `create rel table replyOf_comment (FROM Comment TO Comment,MANY_ONE)` | 6.4 |
| `copy replyOf_comment from "<workspace>/ladybug/dataset/ldbc-1/csv/comment_replyOf_comment_0_0.csv" (HEADER=true, DELIM="|")` | 159.7 |
| `create rel table replyOf_post (FROM Comment TO Post,MANY_ONE)` | 6.6 |
| `copy replyOf_post from "<workspace>/ladybug/dataset/ldbc-1/csv/comment_replyOf_post_0_0.csv" (HEADER=true, DELIM="|")` | 145.9 |
| `create rel table studyAt (FROM Person TO Organisation,classYear INT64,MANY_MANY)` | 6.5 |
| `copy studyAt from "<workspace>/ladybug/dataset/ldbc-1/csv/person_studyAt_organisation_0_0.csv" (HEADER=true, DELIM="|")` | 46.3 |
| `create rel table workAt (FROM Person TO Organisation,workFrom INT64,MANY_MANY)` | 6.5 |
| `copy workAt from "<workspace>/ladybug/dataset/ldbc-1/csv/person_workAt_organisation_0_0.csv" (HEADER=true, DELIM="|")` | 47.4 |

Reference load wall time (one shell process, schema + all COPY): 5.9 s, peak RSS 974 MiB.

| table | rows |
|---|---|
| likes_comment | 1438418 |
| replyOf_comment | 1040749 |
| hasInterest | 229166 |
| post_hasCreator | 1003605 |
| replyOf_post | 1011420 |
| Tagclass | 71 |
| Tag | 16080 |
| post_hasTag | 713258 |
| knows | 180623 |
| Comment | 2052169 |
| comment_hasTag | 2698393 |
| Organisation | 7955 |
| comment_hasCreator | 2052169 |
| person_isLocatedIn | 9892 |
| Place | 1460 |
| isSubclassOf | 70 |
| likes_post | 751677 |
| workAt | 21654 |
| containerOf | 1003605 |
| Post | 1003605 |
| Forum | 90492 |
| hasMember | 1611869 |
| hasType | 16080 |
| Person | 9892 |
| hasModerator | 90492 |
| forum_hasTag | 309766 |
| comment_isLocatedIn | 2052169 |
| studyAt | 7949 |
| organisation_isLocatedIn | 7955 |
| isPartOf | 1454 |
| post_isLocatedIn | 1003605 |

Reference database file: 632 MiB.


## Queries (ms; warm = median [p5, p95] of compile + execute)

| query | rows | verdict | reference cold | reference warm | ours cold | ours warm | ours wall | speedup |
|---|---|---|---|---|---|---|---|---|
| aggregation/q24 | 1 | reference only | 12.94 | 4.91 [4.46, 5.86] | n/a | n/a [n/a, n/a] | n/a | n/a |
| aggregation/q28 | 5 | reference only | 58.98 | 48.84 [48.12, 52.13] | n/a | n/a [n/a, n/a] | n/a | n/a |
| filter/q14 | 1 | reference only | 7.54 | 0.73 [0.65, 0.91] | n/a | n/a [n/a, n/a] | n/a | n/a |
| filter/q15 | 1 | reference only | 5.16 | 0.78 [0.72, 1.25] | n/a | n/a [n/a, n/a] | n/a | n/a |
| filter/q16 | 1 | reference only | 7.33 | 1.86 [1.71, 2.97] | n/a | n/a [n/a, n/a] | n/a | n/a |
| filter/q17 | 1 | reference only | 7.76 | 1.57 [1.47, 1.66] | n/a | n/a [n/a, n/a] | n/a | n/a |
| filter/q18 | 1 | reference only | 14.74 | 8.05 [7.63, 8.50] | n/a | n/a [n/a, n/a] | n/a | n/a |
| filter/zonemap-node-lhs-cast | 0 | reference only | 3.95 | 0.41 [0.39, 0.65] | n/a | n/a [n/a, n/a] | n/a | n/a |
| filter/zonemap-node-null | 0 | reference only | 3.70 | 0.37 [0.34, 0.51] | n/a | n/a [n/a, n/a] | n/a | n/a |
| filter/zonemap-node | 0 | reference only | 4.49 | 0.40 [0.36, 0.66] | n/a | n/a [n/a, n/a] | n/a | n/a |
| filter/zonemap-rel | 0 | reference only | 37.21 | 23.93 [23.67, 24.60] | n/a | n/a [n/a, n/a] | n/a | n/a |
| fixed_size_expr_evaluator/q07 | 1 | reference only | 8.17 | 2.88 [2.78, 3.08] | n/a | n/a [n/a, n/a] | n/a | n/a |
| fixed_size_expr_evaluator/q08 | 1 | reference only | 9.07 | 4.22 [3.88, 4.46] | n/a | n/a [n/a, n/a] | n/a | n/a |
| fixed_size_expr_evaluator/q09 | 1 | reference only | 8.15 | 4.00 [3.59, 4.35] | n/a | n/a [n/a, n/a] | n/a | n/a |
| fixed_size_expr_evaluator/q10 | 1 | reference only | 5.23 | 1.32 [1.22, 1.39] | n/a | n/a [n/a, n/a] | n/a | n/a |
| fixed_size_expr_evaluator/q11 | 1 | reference only | 5.42 | 1.21 [1.11, 1.29] | n/a | n/a [n/a, n/a] | n/a | n/a |
| fixed_size_expr_evaluator/q12 | 1 | reference only | 4.97 | 0.96 [0.91, 1.10] | n/a | n/a [n/a, n/a] | n/a | n/a |
| fixed_size_expr_evaluator/q13 | 1 | reference only | 11.91 | 6.03 [5.92, 6.20] | n/a | n/a [n/a, n/a] | n/a | n/a |
| fixed_size_seq_scan/q23 | 1 | reference only | 4.57 | 0.54 [0.48, 0.72] | n/a | n/a [n/a, n/a] | n/a | n/a |
| join/q29 | 1 | reference only | 8.47 | 4.05 [3.70, 5.80] | n/a | n/a [n/a, n/a] | n/a | n/a |
| join/q30 | 1 | reference only | 14.21 | 7.89 [7.60, 11.02] | n/a | n/a [n/a, n/a] | n/a | n/a |
| join/q31 | 1 | reference only | 5.88 | 0.97 [0.82, 1.17] | n/a | n/a [n/a, n/a] | n/a | n/a |
| join/selective-join | 1 | reference only | 7.67 | 2.21 [1.97, 4.38] | n/a | n/a [n/a, n/a] | n/a | n/a |
| ldbc_snb_ic/q35 | 0 | reference only | 10.41 | 1.39 [1.30, 1.46] | n/a | n/a [n/a, n/a] | n/a | n/a |
| ldbc_snb_ic/q36 | 0 | reference only | 14.67 | 4.65 [4.30, 6.39] | n/a | n/a [n/a, n/a] | n/a | n/a |
| ldbc_snb_is/q32 | 1 | reference only | 4.79 | 0.60 [0.54, 0.64] | n/a | n/a [n/a, n/a] | n/a | n/a |
| ldbc_snb_is/q33 | 5 | reference only | 5.44 | 1.54 [1.44, 1.76] | n/a | n/a [n/a, n/a] | n/a | n/a |
| ldbc_snb_is/q34 | 1 | reference only | 4.59 | 1.05 [1.00, 1.29] | n/a | n/a [n/a, n/a] | n/a | n/a |
| limit/limit-push-down-distinct | 0 | reference only | 9.11 | 2.22 [1.80, 2.65] | n/a | n/a [n/a, n/a] | n/a | n/a |
| multi-rel/multi-rel-large-scan | 1 | reference only | 31.92 | 19.41 [18.79, 21.42] | n/a | n/a [n/a, n/a] | n/a | n/a |
| multi-rel/multi-rel-lookup | 1 | reference only | 5.40 | 0.64 [0.58, 0.87] | n/a | n/a [n/a, n/a] | n/a | n/a |
| multi-rel/multi-rel-small-scan | 1 | reference only | 9.04 | 2.04 [1.92, 2.64] | n/a | n/a [n/a, n/a] | n/a | n/a |
| order_by/q25 | 5 | reference only | 3.89 | 0.96 [0.91, 1.50] | n/a | n/a [n/a, n/a] | n/a | n/a |
| order_by/q26 | 5 | reference only | 7.81 | 2.95 [2.59, 3.05] | n/a | n/a [n/a, n/a] | n/a | n/a |
| order_by/q27 | 5 | reference only | 10.01 | 6.93 [6.71, 7.11] | n/a | n/a [n/a, n/a] | n/a | n/a |
| recursive_join/bidirection | 1 | reference only | 11.29 | 3.66 [3.51, 3.96] | n/a | n/a [n/a, n/a] | n/a | n/a |
| recursive_join/dense_edge | 1 | reference only | 62.36 | 67.16 [59.09, 81.12] | n/a | n/a [n/a, n/a] | n/a | n/a |
| recursive_join/path_probe | 1 | reference only | 190.01 | 156.19 [153.30, 168.69] | n/a | n/a [n/a, n/a] | n/a | n/a |
| recursive_join/sparse_edge | 0 | reference only | 14.25 | 1.39 [1.29, 1.52] | n/a | n/a [n/a, n/a] | n/a | n/a |
| recursive_join/trail | 1 | reference only | 84.02 | 63.41 [55.88, 68.94] | n/a | n/a [n/a, n/a] | n/a | n/a |
| scan_after_filter/q01 | 1 | reference only | 8.70 | 0.92 [0.88, 0.96] | n/a | n/a [n/a, n/a] | n/a | n/a |
| scan_after_filter/q02 | 1 | reference only | 10.83 | 0.88 [0.85, 0.99] | n/a | n/a [n/a, n/a] | n/a | n/a |
| shortest_path_ldbc100/q37 | 1 | reference only | 11.59 | 2.40 [2.25, 2.73] | n/a | n/a [n/a, n/a] | n/a | n/a |
| shortest_path_ldbc100/q38 | 1 | reference only | 28.72 | 22.79 [19.94, 30.42] | n/a | n/a [n/a, n/a] | n/a | n/a |
| shortest_path_ldbc100/q39 | 0 | reference only | 10.20 | 0.97 [0.84, 1.12] | n/a | n/a [n/a, n/a] | n/a | n/a |
| shortest_path_ldbc100/q40 | 1 | reference only | 32.85 | 20.75 [19.62, 22.24] | n/a | n/a [n/a, n/a] | n/a | n/a |
| var_size_expr_evaluator/q03 | 1 | reference only | 13.34 | 8.06 [7.99, 8.41] | n/a | n/a [n/a, n/a] | n/a | n/a |
| var_size_expr_evaluator/q04 | 1 | reference only | 14.15 | 8.48 [8.41, 8.92] | n/a | n/a [n/a, n/a] | n/a | n/a |
| var_size_expr_evaluator/q05 | 1 | reference only | 14.88 | 11.16 [11.00, 11.80] | n/a | n/a [n/a, n/a] | n/a | n/a |
| var_size_expr_evaluator/q06 | 1 | reference only | 12.41 | 5.64 [5.50, 5.71] | n/a | n/a [n/a, n/a] | n/a | n/a |
| var_size_seq_scan/q19 | 1 | reference only | 10.87 | 5.43 [5.33, 5.58] | n/a | n/a [n/a, n/a] | n/a | n/a |
| var_size_seq_scan/q20 | 1 | reference only | 15.61 | 11.08 [10.14, 11.39] | n/a | n/a [n/a, n/a] | n/a | n/a |
| var_size_seq_scan/q21 | 1 | reference only | 27.87 | 10.04 [9.88, 10.39] | n/a | n/a [n/a, n/a] | n/a | n/a |
| var_size_seq_scan/q22 | 1 | reference only | 4.79 | 1.29 [1.26, 1.34] | n/a | n/a [n/a, n/a] | n/a | n/a |

Load average at end: 9.05 9.97 8.22.
