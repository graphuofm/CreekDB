# Benchmark ldbc-sf100

Dataset: `kuzu-benchmark:ldbc-1` (<workspace>/ladybug/dataset/ldbc-1/csv). Query file: `<workspace>/ladybug/benchmark/queries/ldbc-sf100`.

## Environment

- GPU: NVIDIA RTX A5000, 24564 MiB, 560.35.05
- GPU memory in use by all processes at start: 10684 MiB, 63 % (shared GPU)
- CUDA: toolkit 12.6.85 (build), driver supports 12.6
- CPU: 13th Gen Intel(R) Core(TM) i9-13900K, 32 logical cores
- Memory: 65516016 kB
- Load average at start: 6.49 7.41 9.13 (other agents share this machine)
- Code: a438c62 (with local changes) (<workspace>/wt/testing)
- Reference: Kuzu 0.11.3 shell, all cores, default buffer pool
- Ours: device memory limit 6144 MiB, database on disk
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

| statement | ours wall ms |
|---|---|
| `create node table Person (ID INT64,firstName STRING,lastName STRING,gender STRING,birthday DATE,creationDate TIMESTAMP,locationIP STRING,browserUsed STRING, PRIMARY KEY(ID))` | 22.3 |
| `copy Person from "<workspace>/ladybug/dataset/ldbc-1/csv/person_0_0.csv" (HEADER=true, DELIM="|")` | 56.2 |
| `create node table Forum (ID INT64,title STRING,creationDate TIMESTAMP, PRIMARY KEY(ID))` | 9.6 |
| `copy Forum from "<workspace>/ladybug/dataset/ldbc-1/csv/forum_0_0.csv" (HEADER=true, DELIM="|")` | 25.4 |
| `create node table Post (ID INT64,imageFile STRING,creationDate TIMESTAMP,locationIP STRING,browserUsed STRING,language STRING,content STRING,length INT64, PRIMARY KEY(ID))` | 9.0 |
| `copy Post from "<workspace>/ladybug/dataset/ldbc-1/csv/post_0_0.csv" (HEADER=true, DELIM="|")` | 769.9 |
| `create node table Comment (ID INT64,creationDate TIMESTAMP,locationIP STRING,browserUsed STRING,content STRING,length INT64, PRIMARY KEY(ID))` | 9.0 |
| `copy Comment from "<workspace>/ladybug/dataset/ldbc-1/csv/comment_0_0.csv" (HEADER=true, DELIM="|")` | 1085.9 |
| `create node table Tag (ID INT64,name STRING,url STRING, PRIMARY KEY(ID))` | 9.4 |
| `copy Tag from "<workspace>/ladybug/dataset/ldbc-1/csv/tag_0_0.csv" (HEADER=true, DELIM="|")` | 14.3 |
| `create node table Tagclass (ID INT64,name STRING,url STRING, PRIMARY KEY(ID))` | 9.3 |
| `copy Tagclass from "<workspace>/ladybug/dataset/ldbc-1/csv/tagclass_0_0.csv" (HEADER=true, DELIM="|")` | 10.6 |
| `create node table Place (ID INT64,name STRING,url STRING,type STRING, PRIMARY KEY(ID))` | 9.6 |
| `copy Place from "<workspace>/ladybug/dataset/ldbc-1/csv/place_0_0.csv" (HEADER=true, DELIM="|")` | 10.8 |
| `create node table Organisation (ID INT64,type STRING,name STRING,url STRING, PRIMARY KEY(ID))` | 9.6 |
| `copy Organisation from "<workspace>/ladybug/dataset/ldbc-1/csv/organisation_0_0.csv" (HEADER=true, DELIM="|")` | 13.0 |
| `create rel table containerOf (FROM Forum TO Post,ONE_MANY)` | 9.4 |
| `copy containerOf from "<workspace>/ladybug/dataset/ldbc-1/csv/forum_containerOf_post_0_0.csv" (HEADER=true, DELIM="|")` | 95.6 |
| `create rel table comment_hasCreator (FROM Comment TO Person, MANY_ONE)` | 9.9 |
| `copy comment_hasCreator from "<workspace>/ladybug/dataset/ldbc-1/csv/comment_hasCreator_person_0_0.csv" (HEADER=true, DELIM="|")` | 151.5 |
| `create rel table post_hasCreator (FROM Post TO Person,MANY_ONE)` | 9.7 |
| `copy post_hasCreator from "<workspace>/ladybug/dataset/ldbc-1/csv/post_hasCreator_person_0_0.csv" (HEADER=true, DELIM="|")` | 482.3 |
| `create rel table hasInterest (FROM Person TO Tag, MANY_MANY)` | 9.5 |
| `copy hasInterest from "<workspace>/ladybug/dataset/ldbc-1/csv/person_hasInterest_tag_0_0.csv" (HEADER=true, DELIM="|")` | 21.1 |
| `create rel table hasMember (FROM Forum TO Person,joinDate TIMESTAMP,MANY_MANY)` | 9.4 |
| `copy hasMember from "<workspace>/ladybug/dataset/ldbc-1/csv/forum_hasMember_person_0_0.csv" (HEADER=true, DELIM="|")` | 192.8 |
| `create rel table hasModerator (FROM Forum TO Person,MANY_ONE)` | 9.8 |
| `copy hasModerator from "<workspace>/ladybug/dataset/ldbc-1/csv/forum_hasModerator_person_0_0.csv" (HEADER=true, DELIM="|")` | 15.4 |
| `create rel table comment_hasTag (FROM Comment TO Tag,MANY_MANY)` | 9.9 |
| `copy comment_hasTag from "<workspace>/ladybug/dataset/ldbc-1/csv/comment_hasTag_tag_0_0.csv" (HEADER=true, DELIM="|")` | 531.2 |
| `create rel table forum_hasTag (FROM Forum TO Tag,MANY_MANY)` | 8.4 |
| `copy forum_hasTag from "<workspace>/ladybug/dataset/ldbc-1/csv/forum_hasTag_tag_0_0.csv" (HEADER=true, DELIM="|")` | 24.5 |
| `create rel table post_hasTag (FROM Post TO Tag,MANY_MANY)` | 8.4 |
| `copy post_hasTag from "<workspace>/ladybug/dataset/ldbc-1/csv/post_hasTag_tag_0_0.csv" (HEADER=true, DELIM="|")` | 43.9 |
| `create rel table hasType (FROM Tag TO Tagclass,MANY_ONE)` | 6.3 |
| `copy hasType from "<workspace>/ladybug/dataset/ldbc-1/csv/tag_hasType_tagclass_0_0.csv" (HEADER=true, DELIM="|")` | 8.3 |
| `create rel table comment_isLocatedIn (FROM Comment TO Place,MANY_ONE)` | 6.3 |
| `copy comment_isLocatedIn from "<workspace>/ladybug/dataset/ldbc-1/csv/comment_isLocatedIn_place_0_0.csv" (HEADER=true, DELIM="|")` | 126.9 |
| `create rel table organisation_isLocatedIn (FROM Organisation TO Place,MANY_ONE)` | 6.9 |
| `copy organisation_isLocatedIn from "<workspace>/ladybug/dataset/ldbc-1/csv/organisation_isLocatedIn_place_0_0.csv" (HEADER=true, DELIM="|")` | 8.4 |
| `create rel table person_isLocatedIn (FROM Person TO Place,MANY_ONE)` | 7.0 |
| `copy person_isLocatedIn from "<workspace>/ladybug/dataset/ldbc-1/csv/person_isLocatedIn_place_0_0.csv" (HEADER=true, DELIM="|")` | 8.4 |
| `create rel table post_isLocatedIn (FROM Post TO Place,MANY_ONE)` | 7.1 |
| `copy post_isLocatedIn from "<workspace>/ladybug/dataset/ldbc-1/csv/post_isLocatedIn_place_0_0.csv" (HEADER=true, DELIM="|")` | 57.4 |
| `create rel table isPartOf (FROM Place TO Place,MANY_ONE)` | 6.8 |
| `copy isPartOf from "<workspace>/ladybug/dataset/ldbc-1/csv/place_isPartOf_place_0_0.csv" (HEADER=true, DELIM="|")` | 8.6 |
| `create rel table isSubclassOf (FROM Tagclass TO Tagclass,MANY_ONE)` | 7.3 |
| `copy isSubclassOf from "<workspace>/ladybug/dataset/ldbc-1/csv/tagclass_isSubclassOf_tagclass_0_0.csv" (HEADER=true, DELIM="|")` | 8.6 |
| `create rel table knows (FROM Person TO Person,creationDate TIMESTAMP,MANY_MANY)` | 7.3 |
| `copy knows from "<workspace>/ladybug/dataset/ldbc-1/csv/person_knows_person_0_0.csv" (HEADER=true, DELIM="|")` | 419.2 |
| `create rel table likes_comment (FROM Person TO Comment,creationDate TIMESTAMP,MANY_MANY)` | 7.4 |
| `copy likes_comment from "<workspace>/ladybug/dataset/ldbc-1/csv/person_likes_comment_0_0.csv" (HEADER=true, DELIM="|")` | 152.1 |
| `create rel table likes_post (FROM Person TO Post,creationDate TIMESTAMP,MANY_MANY)` | 11.8 |
| `copy likes_post from "<workspace>/ladybug/dataset/ldbc-1/csv/person_likes_post_0_0.csv" (HEADER=true, DELIM="|")` | 71.0 |
| `create rel table replyOf_comment (FROM Comment TO Comment,MANY_ONE)` | 7.2 |
| `copy replyOf_comment from "<workspace>/ladybug/dataset/ldbc-1/csv/comment_replyOf_comment_0_0.csv" (HEADER=true, DELIM="|")` | 354.9 |
| `create rel table replyOf_post (FROM Comment TO Post,MANY_ONE)` | 7.0 |
| `copy replyOf_post from "<workspace>/ladybug/dataset/ldbc-1/csv/comment_replyOf_post_0_0.csv" (HEADER=true, DELIM="|")` | 56.0 |
| `create rel table studyAt (FROM Person TO Organisation,classYear INT64,MANY_MANY)` | 7.2 |
| `copy studyAt from "<workspace>/ladybug/dataset/ldbc-1/csv/person_studyAt_organisation_0_0.csv" (HEADER=true, DELIM="|")` | 8.5 |
| `create rel table workAt (FROM Person TO Organisation,workFrom INT64,MANY_MANY)` | 6.9 |
| `copy workAt from "<workspace>/ladybug/dataset/ldbc-1/csv/person_workAt_organisation_0_0.csv" (HEADER=true, DELIM="|")` | 9.4 |

Ours: load total 5.1 s.

## Queries (ms; warm = median [p5, p95] of compile + execute)

| query | rows | verdict | reference cold | reference warm | ours cold | ours warm | ours wall | speedup | GPU before / after (util, used, processes) |
|---|---|---|---|---|---|---|---|---|---|
| aggregation/q24 | 1 | verified | 13.58 | 3.65 [3.59, 3.82] | 57.21 | 1.14 [1.12, 1.31] | 1.18 | 3.20x | 0% 10684MiB 4p / 38% 10708MiB 4p |
| aggregation/q28 | 5 | verified | 51.47 | 37.59 [37.17, 38.38] | 36.01 | 4.74 [4.72, 4.87] | 4.76 | 7.93x | 0% 10708MiB 4p / 20% 10712MiB 4p |
| filter/q14 | 1 | verified | 6.07 | 0.55 [0.51, 0.59] | 7.01 | 0.77 [0.75, 0.79] | 0.78 | 0.71x | 22% 10712MiB 4p / 22% 10712MiB 4p |
| filter/q15 | 1 | verified | 6.38 | 0.57 [0.52, 0.64] | 7.32 | 1.16 [1.15, 1.17] | 1.17 | 0.49x | 0% 10712MiB 4p / 0% 10712MiB 4p |
| filter/q16 | 1 | verified | 6.55 | 1.58 [1.52, 1.77] | 7.20 | 1.03 [1.01, 1.05] | 1.05 | 1.54x | 9% 10712MiB 4p / 2% 10712MiB 4p |
| filter/q17 | 1 | verified | 8.09 | 1.33 [1.28, 1.41] | 26.83 | 1.12 [1.11, 1.13] | 1.13 | 1.19x | 6% 10712MiB 4p / 6% 10712MiB 4p |
| filter/q18 | 1 | verified | 13.41 | 7.09 [6.95, 7.13] | 11.89 | 1.59 [1.58, 1.61] | 1.61 | 4.45x | 0% 10712MiB 4p / 0% 10714MiB 4p |
| filter/zonemap-node-lhs-cast | 0 | ours fails: Binder error: Integer literal 73786976294838206464 is out of the INT64 range. | 4.34 | 0.36 [0.35, 0.78] | n/a | n/a [n/a, n/a] | n/a | n/a | 0% 10714MiB 4p / 0% 10714MiB 4p |
| filter/zonemap-node-null | 0 | verified | 3.36 | 0.35 [0.32, 0.89] | 161.46 | 0.98 [0.95, 0.99] | 0.98 | 0.36x | 0% 10714MiB 4p / 25% 10714MiB 4p |
| filter/zonemap-node | 0 | verified | 3.52 | 0.36 [0.34, 0.84] | 152.55 | 0.96 [0.95, 0.99] | 0.97 | 0.37x | 0% 10714MiB 4p / 76% 10714MiB 4p |
| filter/zonemap-rel | 0 | verified | 39.17 | 23.45 [23.25, 24.32] | 252.17 | 11.13 [11.08, 11.21] | 11.15 | 2.11x | 0% 10714MiB 4p / 82% 10714MiB 4p |
| fixed_size_expr_evaluator/q07 | 1 | verified | 7.52 | 2.83 [2.81, 3.14] | 7.93 | 1.38 [1.36, 1.41] | 1.39 | 2.05x | 33% 10714MiB 4p / 0% 10714MiB 4p |
| fixed_size_expr_evaluator/q08 | 1 | verified | 9.58 | 4.05 [3.51, 4.42] | 8.00 | 1.58 [1.57, 1.60] | 1.59 | 2.57x | 10% 10714MiB 4p / 6% 10714MiB 4p |
| fixed_size_expr_evaluator/q09 | 1 | verified | 9.60 | 4.13 [3.80, 4.67] | 7.95 | 1.58 [1.56, 1.61] | 1.59 | 2.61x | 5% 10714MiB 4p / 10% 10714MiB 4p |
| fixed_size_expr_evaluator/q10 | 1 | verified | 6.13 | 1.29 [1.19, 1.32] | 7.67 | 1.16 [1.15, 1.19] | 1.17 | 1.11x | 0% 10714MiB 4p / 0% 10714MiB 4p |
| fixed_size_expr_evaluator/q11 | 1 | verified | 6.92 | 1.17 [1.06, 1.28] | 7.35 | 1.17 [1.15, 1.22] | 1.19 | 1.00x | 0% 10714MiB 4p / 0% 10714MiB 4p |
| fixed_size_expr_evaluator/q12 | 1 | verified | 6.51 | 0.96 [0.90, 1.01] | 7.57 | 1.08 [1.08, 1.17] | 1.10 | 0.89x | 9% 10714MiB 4p / 9% 10728MiB 5p |
| fixed_size_expr_evaluator/q13 | 1 | verified | 12.62 | 5.87 [5.76, 5.97] | 8.34 | 1.73 [1.71, 1.77] | 1.74 | 3.40x | 18% 11041MiB 5p / 18% 10714MiB 4p |
| fixed_size_seq_scan/q23 | 1 | verified | 5.17 | 0.45 [0.41, 0.50] | 7.01 | 1.00 [1.00, 1.01] | 1.01 | 0.45x | 16% 10714MiB 4p / 16% 10714MiB 4p |
| join/q29 | 1 | verified | 9.09 | 3.56 [3.44, 3.68] | 12.29 | 0.38 [0.37, 0.39] | 0.40 | 9.39x | 0% 10714MiB 4p / 0% 10714MiB 4p |
| join/q30 | 1 | verified | 14.62 | 7.42 [7.25, 7.68] | 19.85 | 7.60 [7.55, 7.65] | 7.63 | 0.98x | 0% 10714MiB 4p / 36% 10714MiB 4p |
| join/q31 | 1 | verified | 6.77 | 0.79 [0.68, 0.89] | 17.67 | 0.44 [0.43, 0.46] | 0.46 | 1.79x | 16% 10714MiB 4p / 16% 10714MiB 4p |
| join/selective-join | 1 | verified | 6.95 | 1.92 [1.88, 2.00] | 17.46 | 0.59 [0.58, 0.63] | 0.62 | 3.25x | 0% 10714MiB 4p / 0% 10714MiB 4p |
| ldbc_snb_ic/q35 | 0 | verified | 10.74 | 1.36 [1.31, 1.50] | 64.01 | 0.24 [0.23, 0.25] | 0.25 | 5.68x | 0% 10714MiB 4p / 0% 10714MiB 4p |
| ldbc_snb_ic/q36 | 0 | verified | 17.49 | 4.17 [3.91, 4.71] | 27.96 | 0.17 [0.17, 0.18] | 0.18 | 24.53x | 0% 10714MiB 4p / 0% 10714MiB 4p |
| ldbc_snb_is/q32 | 1 | verified | 5.03 | 0.63 [0.54, 0.66] | 36.07 | 0.73 [0.72, 0.77] | 1.00 | 0.86x | 12% 10714MiB 4p / 0% 10714MiB 4p |
| ldbc_snb_is/q33 | 5 | verified | 4.83 | 1.41 [1.40, 1.46] | 34.63 | 2.13 [2.06, 2.69] | 2.27 | 0.66x | 17% 10714MiB 4p / 12% 10716MiB 4p |
| ldbc_snb_is/q34 | 1 | verified | 6.18 | 1.05 [0.96, 1.39] | 63.44 | 0.46 [0.45, 0.49] | 0.56 | 2.28x | 6% 10716MiB 4p / 28% 10716MiB 4p |
| limit/limit-push-down-distinct | 0 | verified | 7.37 | 1.95 [1.68, 2.39] | 208.67 | 9.10 [9.07, 9.11] | 9.11 | 0.21x | 1% 10716MiB 4p / 92% 10716MiB 4p |
| multi-rel/multi-rel-large-scan | 1 | verified | 47.26 | 19.52 [18.92, 22.65] | 193.83 | 3.59 [3.58, 3.64] | 3.61 | 5.44x | 0% 10716MiB 4p / 43% 10716MiB 4p |
| multi-rel/multi-rel-lookup | 1 | verified | 9.96 | 0.70 [0.61, 1.03] | 193.00 | 0.53 [0.52, 0.55] | 0.54 | 1.32x | 0% 10716MiB 4p / 64% 10716MiB 4p |
| multi-rel/multi-rel-small-scan | 1 | verified | 9.53 | 2.03 [1.95, 2.16] | 191.82 | 0.49 [0.48, 0.51] | 0.51 | 4.18x | 25% 10716MiB 4p / 82% 10716MiB 4p |
| order_by/q25 | 5 | verified | 4.46 | 0.98 [0.93, 1.02] | 6.79 | 0.98 [0.98, 0.98] | 0.99 | 1.00x | 0% 10716MiB 4p / 0% 10716MiB 4p |
| order_by/q26 | 5 | verified | 6.94 | 2.46 [2.31, 2.62] | 39.09 | 12.62 [12.60, 12.64] | 12.64 | 0.19x | 0% 10716MiB 4p / 80% 10716MiB 4p |
| order_by/q27 | 5 | verified | 9.98 | 6.51 [6.34, 6.65] | 28.90 | 20.17 [20.00, 20.46] | 20.19 | 0.32x | 0% 10716MiB 4p / 77% 10716MiB 4p |
| recursive_join/bidirection | 1 | verified | 12.91 | 3.24 [3.02, 3.42] | 20.63 | 1.51 [1.49, 1.55] | 1.53 | 2.15x | 0% 10716MiB 4p / 0% 10718MiB 4p |
| recursive_join/dense_edge | 1 | verified | 61.25 | 63.82 [61.50, 66.39] | 18.17 | 1.10 [1.08, 1.15] | 1.14 | 58.18x | 0% 10718MiB 4p / 4% 10718MiB 4p |
| recursive_join/path_probe | 1 | verified | 151.30 | 137.13 [135.16, 141.09] | 17.37 | 1.53 [1.50, 1.56] | 1.55 | 89.42x | 0% 10718MiB 4p / 0% 10718MiB 4p |
| recursive_join/sparse_edge | 0 | verified | 11.80 | 1.28 [1.10, 1.47] | 39.80 | 0.14 [0.14, 0.15] | 0.15 | 9.12x | 15% 10718MiB 4p / 13% 10718MiB 4p |
| recursive_join/trail | 1 | verified | 65.06 | 61.87 [56.94, 70.67] | 17.93 | 0.88 [0.87, 0.88] | 0.90 | 70.60x | 0% 10718MiB 4p / 0% 10718MiB 4p |
| scan_after_filter/q01 | 1 | verified | 8.17 | 0.92 [0.86, 1.00] | 28.56 | 1.23 [1.22, 1.24] | 1.24 | 0.75x | 10% 10718MiB 4p / 0% 10718MiB 4p |
| scan_after_filter/q02 | 1 | verified | 7.48 | 0.90 [0.83, 0.96] | 28.10 | 0.82 [0.82, 0.83] | 0.84 | 1.09x | 18% 10718MiB 4p / 14% 10718MiB 4p |
| shortest_path_ldbc100/q37 | 1 | verified | 9.96 | 2.59 [2.41, 2.72] | 17.60 | 1.11 [1.10, 1.13] | 1.13 | 2.33x | 1% 10718MiB 4p / 11% 10718MiB 4p |
| shortest_path_ldbc100/q38 | 1 | verified | 26.43 | 19.88 [18.15, 21.54] | 17.53 | 0.95 [0.94, 0.97] | 0.97 | 21.00x | 0% 10718MiB 4p / 0% 10718MiB 4p |
| shortest_path_ldbc100/q39 | 0 | verified | 9.40 | 0.94 [0.78, 1.09] | 16.90 | 1.06 [1.05, 1.07] | 1.07 | 0.89x | 9% 10718MiB 4p / 0% 10718MiB 4p |
| shortest_path_ldbc100/q40 | 1 | verified | 28.69 | 20.07 [19.26, 20.92] | 17.22 | 0.82 [0.80, 0.83] | 0.84 | 24.63x | 2% 10959MiB 5p / 2% 10718MiB 4p |
| var_size_expr_evaluator/q03 | 1 | verified | 13.81 | 7.96 [7.81, 8.22] | 10.48 | 2.52 [2.49, 3.07] | 2.54 | 3.17x | 0% 10718MiB 4p / 8% 10718MiB 4p |
| var_size_expr_evaluator/q04 | 1 | verified | 14.66 | 8.32 [8.22, 8.52] | 8.45 | 1.73 [1.72, 1.77] | 1.75 | 4.81x | 0% 10718MiB 4p / 0% 10718MiB 4p |
| var_size_expr_evaluator/q05 | 1 | verified | 15.71 | 11.00 [10.73, 13.32] | 8.58 | 2.07 [2.06, 2.08] | 2.09 | 5.32x | 0% 10718MiB 4p / 5% 10718MiB 4p |
| var_size_expr_evaluator/q06 | 1 | verified | 11.41 | 5.60 [5.42, 5.74] | 8.86 | 1.52 [1.52, 1.53] | 1.54 | 3.68x | 9% 10718MiB 4p / 0% 10718MiB 4p |
| var_size_seq_scan/q19 | 1 | verified | 10.04 | 5.33 [5.15, 5.43] | 7.04 | 1.36 [1.35, 1.37] | 1.37 | 3.93x | 0% 10718MiB 4p / 0% 10718MiB 4p |
| var_size_seq_scan/q20 | 1 | verified | 15.63 | 10.20 [9.90, 10.44] | 63.82 | 1.44 [1.43, 1.45] | 1.46 | 7.07x | 0% 10718MiB 4p / 30% 10718MiB 4p |
| var_size_seq_scan/q21 | 1 | verified | 20.10 | 9.34 [9.09, 9.50] | 43.46 | 1.76 [1.76, 1.78] | 1.78 | 5.29x | 0% 10718MiB 4p / 0% 10718MiB 4p |
| var_size_seq_scan/q22 | 1 | verified | 4.69 | 1.34 [1.27, 1.48] | 3.47 | 0.60 [0.59, 0.60] | 0.63 | 2.25x | 0% 10718MiB 4p / 0% 10718MiB 4p |

Load average at end: 5.85 7.14 8.98.
