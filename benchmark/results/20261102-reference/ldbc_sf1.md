# Benchmark ldbc_sf1

Dataset: `ladybug:ldbc-1` (<workspace>/ladybug/dataset/ldbc-1). Query file: `<workspace>/wt/testing/benchmark/queries/ldbc_sf1.bench`.

## Environment

- GPU: NVIDIA RTX A5000, 24564 MiB, 560.35.05
- GPU memory in use by all processes at start: 10798 MiB, 100 % (shared GPU)
- CUDA: toolkit 12.6.85 (build), driver supports 12.6
- CPU: 13th Gen Intel(R) Core(TM) i9-13900K, 32 logical cores
- Memory: 65516016 kB
- Load average at start: 10.98 9.79 6.86 (other agents share this machine)
- Code: 931d876 (with local changes) (<workspace>/wt/testing)
- Reference: Kuzu 0.11.3 shell, all cores, default buffer pool
- Ours: not measured (built without -DCREEKDB_ENGINE_TESTS=ON: Database/Connection not implemented yet)
- Protocol: 3 warm-up + 10 measured runs per query (batches: 1 + 3); median, p5, p95 in ms; answers verified against the reference before timing

## Load

| statement | reference compile+execute ms |
|---|---|
| `CREATE NODE TABLE Comment(ID INT64 PRIMARY KEY, creationDate TIMESTAMP, locationIP STRING, browserUsed STRING, content STRING, length INT64)` | 10.2 |
| `CREATE NODE TABLE Forum(ID INT64 PRIMARY KEY, title STRING, creationDate TIMESTAMP)` | 9.5 |
| `CREATE NODE TABLE Organisation(ID INT64 PRIMARY KEY, type STRING, name STRING, url STRING)` | 9.1 |
| `CREATE NODE TABLE Person(ID INT64 PRIMARY KEY, firstName STRING, lastName STRING, gender STRING, birthday DATE, creationDate TIMESTAMP, locationIP STRING, browserUsed STRING)` | 9.3 |
| `CREATE NODE TABLE Place(ID INT64 PRIMARY KEY, name STRING, url STRING, type STRING)` | 9.2 |
| `CREATE NODE TABLE Post(ID INT64 PRIMARY KEY, imageFile STRING, creationDate TIMESTAMP, locationIP STRING, browserUsed STRING, language STRING, content STRING, length INT64)` | 9.2 |
| `CREATE NODE TABLE Tag(ID INT64 PRIMARY KEY, name STRING, url STRING)` | 9.1 |
| `CREATE NODE TABLE Tagclass(ID INT64 PRIMARY KEY, name STRING, url STRING)` | 9.1 |
| `CREATE REL TABLE containerOf(FROM Forum TO Post, ONE_MANY)` | 6.4 |
| `CREATE REL TABLE commentHasCreator(FROM Comment TO Person, MANY_ONE)` | 6.2 |
| `CREATE REL TABLE postHasCreator(FROM Post TO Person, MANY_ONE)` | 6.5 |
| `CREATE REL TABLE hasInterest(FROM Person TO Tag)` | 6.3 |
| `CREATE REL TABLE hasMember(FROM Forum TO Person, joinDate TIMESTAMP)` | 6.3 |
| `CREATE REL TABLE hasModerator(FROM Forum TO Person, MANY_ONE)` | 6.3 |
| `CREATE REL TABLE commentHasTag(FROM Comment TO Tag)` | 6.3 |
| `CREATE REL TABLE forumHasTag(FROM Forum TO Tag)` | 6.2 |
| `CREATE REL TABLE postHasTag(FROM Post TO Tag)` | 6.2 |
| `CREATE REL TABLE hasType(FROM Tag TO Tagclass, MANY_ONE)` | 6.4 |
| `CREATE REL TABLE commentIsLocatedIn(FROM Comment TO Place, MANY_ONE)` | 6.2 |
| `CREATE REL TABLE organisationIsLocatedIn(FROM Organisation TO Place, MANY_ONE)` | 6.3 |
| `CREATE REL TABLE personIsLocatedIn(FROM Person TO Place, MANY_ONE)` | 6.5 |
| `CREATE REL TABLE postIsLocatedIn(FROM Post TO Place, MANY_ONE)` | 6.3 |
| `CREATE REL TABLE isPartOf(FROM Place TO Place, MANY_ONE)` | 6.2 |
| `CREATE REL TABLE isSubclassOf(FROM Tagclass TO Tagclass, MANY_ONE)` | 6.2 |
| `CREATE REL TABLE knows(FROM Person TO Person, creationDate TIMESTAMP)` | 6.3 |
| `CREATE REL TABLE likeComment(FROM Person TO Comment, creationDate TIMESTAMP)` | 6.3 |
| `CREATE REL TABLE likePost(FROM Person TO Post, creationDate TIMESTAMP)` | 6.2 |
| `CREATE REL TABLE replyOfComment(FROM Comment TO Comment, MANY_ONE)` | 6.2 |
| `CREATE REL TABLE replyOfPost(FROM Comment TO Post, MANY_ONE)` | 6.2 |
| `CREATE REL TABLE studyAt(FROM Person TO Organisation, classYear INT64)` | 6.3 |
| `CREATE REL TABLE workAt(FROM Person TO Organisation, workFrom INT64)` | 6.3 |
| `COPY Comment FROM '<workspace>/ladybug/dataset/ldbc-1/csv/comment_0_0.csv'` | 1213.9 |
| `COPY Forum FROM '<workspace>/ladybug/dataset/ldbc-1/csv/forum_0_0.csv'` | 135.4 |
| `COPY Organisation FROM '<workspace>/ladybug/dataset/ldbc-1/csv/organisation_0_0.csv'` | 72.0 |
| `COPY Person FROM '<workspace>/ladybug/dataset/ldbc-1/csv/person_0_0.csv'` | 79.6 |
| `COPY Place FROM '<workspace>/ladybug/dataset/ldbc-1/csv/place_0_0.csv'` | 60.6 |
| `COPY Post FROM '<workspace>/ladybug/dataset/ldbc-1/csv/post_0_0.csv'` | 771.5 |
| `COPY Tag FROM '<workspace>/ladybug/dataset/ldbc-1/csv/tag_0_0.csv'` | 79.6 |
| `COPY Tagclass FROM '<workspace>/ladybug/dataset/ldbc-1/csv/tagclass_0_0.csv'` | 49.4 |
| `COPY containerOf FROM '<workspace>/ladybug/dataset/ldbc-1/csv/forum_containerOf_post_0_0.csv'` | 137.5 |
| `COPY commentHasCreator FROM '<workspace>/ladybug/dataset/ldbc-1/csv/comment_hasCreator_person_0_0.csv'` | 241.4 |
| `COPY postHasCreator FROM '<workspace>/ladybug/dataset/ldbc-1/csv/post_hasCreator_person_0_0.csv'` | 125.8 |
| `COPY hasInterest FROM '<workspace>/ladybug/dataset/ldbc-1/csv/person_hasInterest_tag_0_0.csv'` | 64.6 |
| `COPY hasMember FROM '<workspace>/ladybug/dataset/ldbc-1/csv/forum_hasMember_person_0_0.csv'` | 324.9 |
| `COPY hasModerator FROM '<workspace>/ladybug/dataset/ldbc-1/csv/forum_hasModerator_person_0_0.csv'` | 50.0 |
| `COPY commentHasTag FROM '<workspace>/ladybug/dataset/ldbc-1/csv/comment_hasTag_tag_0_0.csv'` | 306.0 |
| `COPY forumHasTag FROM '<workspace>/ladybug/dataset/ldbc-1/csv/forum_hasTag_tag_0_0.csv'` | 76.4 |
| `COPY postHasTag FROM '<workspace>/ladybug/dataset/ldbc-1/csv/post_hasTag_tag_0_0.csv'` | 96.5 |
| `COPY hasType FROM '<workspace>/ladybug/dataset/ldbc-1/csv/tag_hasType_tagclass_0_0.csv'` | 40.9 |
| `COPY commentIsLocatedIn FROM '<workspace>/ladybug/dataset/ldbc-1/csv/comment_isLocatedIn_place_0_0.csv'` | 215.7 |
| `COPY organisationIsLocatedIn FROM '<workspace>/ladybug/dataset/ldbc-1/csv/organisation_isLocatedIn_place_0_0.csv'` | 45.6 |
| `COPY personIsLocatedIn FROM '<workspace>/ladybug/dataset/ldbc-1/csv/person_isLocatedIn_place_0_0.csv'` | 45.7 |
| `COPY postIsLocatedIn FROM '<workspace>/ladybug/dataset/ldbc-1/csv/post_isLocatedIn_place_0_0.csv'` | 127.5 |
| `COPY isPartOf FROM '<workspace>/ladybug/dataset/ldbc-1/csv/place_isPartOf_place_0_0.csv'` | 40.1 |
| `COPY isSubclassOf FROM '<workspace>/ladybug/dataset/ldbc-1/csv/tagclass_isSubclassOf_tagclass_0_0.csv'` | 40.0 |
| `COPY knows FROM '<workspace>/ladybug/dataset/ldbc-1/csv/person_knows_person_0_0.csv'` | 76.8 |
| `COPY likeComment FROM '<workspace>/ladybug/dataset/ldbc-1/csv/person_likes_comment_0_0.csv'` | 260.5 |
| `COPY likePost FROM '<workspace>/ladybug/dataset/ldbc-1/csv/person_likes_post_0_0.csv'` | 150.3 |
| `COPY replyOfComment FROM '<workspace>/ladybug/dataset/ldbc-1/csv/comment_replyOf_comment_0_0.csv'` | 145.4 |
| `COPY replyOfPost FROM '<workspace>/ladybug/dataset/ldbc-1/csv/comment_replyOf_post_0_0.csv'` | 142.3 |
| `COPY studyAt FROM '<workspace>/ladybug/dataset/ldbc-1/csv/person_studyAt_organisation_0_0.csv'` | 46.4 |
| `COPY workAt FROM '<workspace>/ladybug/dataset/ldbc-1/csv/person_workAt_organisation_0_0.csv'` | 50.1 |

Reference load wall time (one shell process, schema + all COPY): 5.7 s, peak RSS 987 MiB.

| table | rows |
|---|---|
| isPartOf | 1454 |
| commentHasCreator | 2052169 |
| Comment | 2052169 |
| knows | 180623 |
| Tagclass | 71 |
| postIsLocatedIn | 1003605 |
| Tag | 16080 |
| studyAt | 7949 |
| Place | 1460 |
| Person | 9892 |
| personIsLocatedIn | 9892 |
| hasModerator | 90492 |
| likePost | 751677 |
| replyOfPost | 1011420 |
| hasInterest | 229166 |
| containerOf | 1003605 |
| workAt | 21654 |
| hasMember | 1611869 |
| hasType | 16080 |
| replyOfComment | 1040749 |
| Forum | 90492 |
| commentHasTag | 2698393 |
| forumHasTag | 309766 |
| postHasTag | 713258 |
| isSubclassOf | 70 |
| likeComment | 1438418 |
| postHasCreator | 1003605 |
| Organisation | 7955 |
| commentIsLocatedIn | 2052169 |
| Post | 1003605 |
| organisationIsLocatedIn | 7955 |

Reference database file: 631 MiB.


## Queries (ms; warm = median [p5, p95] of compile + execute)

| query | rows | verdict | reference cold | reference warm | ours cold | ours warm | ours wall | speedup |
|---|---|---|---|---|---|---|---|---|
| is1_profile | 1 | reference only | 5.37 | 0.74 [0.66, 0.81] | n/a | n/a [n/a, n/a] | n/a | n/a |
| is2_recent_comments | 10 | reference only | 28.90 | 18.66 [18.12, 20.62] | n/a | n/a [n/a, n/a] | n/a | n/a |
| is3_friends | 920 | reference only | 6.90 | 2.14 [2.07, 2.56] | n/a | n/a [n/a, n/a] | n/a | n/a |
| is4_message | 1 | reference only | 3.07 | 0.21 [0.18, 0.23] | n/a | n/a [n/a, n/a] | n/a | n/a |
| is5_creator | 1 | reference only | 5.52 | 1.31 [1.13, 1.42] | n/a | n/a [n/a, n/a] | n/a | n/a |
| is6_forum | 1 | reference only | 13.29 | 8.84 [7.51, 9.70] | n/a | n/a [n/a, n/a] | n/a | n/a |
| is7_replies | 14 | reference only | 9.25 | 4.00 [3.67, 4.13] | n/a | n/a [n/a, n/a] | n/a | n/a |
| ic1_friends_by_name | 20 | reference only | 18.05 | 9.04 [8.38, 10.11] | n/a | n/a [n/a, n/a] | n/a | n/a |
| ic2_recent_friend_posts | 20 | reference only | 38.72 | 27.05 [23.47, 28.85] | n/a | n/a [n/a, n/a] | n/a | n/a |
| ic4_tags_in_window | 10 | reference only | 25.89 | 12.48 [11.11, 13.10] | n/a | n/a [n/a, n/a] | n/a | n/a |
| ic5_new_groups | 20 | reference only | 213.37 | 175.23 [166.02, 182.46] | n/a | n/a [n/a, n/a] | n/a | n/a |
| ic7_recent_likers | 20 | reference only | 39.84 | 35.39 [33.72, 43.01] | n/a | n/a [n/a, n/a] | n/a | n/a |
| ic8_recent_replies | 20 | reference only | 13.79 | 7.33 [6.52, 7.70] | n/a | n/a [n/a, n/a] | n/a | n/a |
| ic9_fof_comments | 20 | reference only | 113.87 | 86.37 [77.80, 96.02] | n/a | n/a [n/a, n/a] | n/a | n/a |
| ic11_job_referral | 10 | reference only | 16.76 | 7.19 [6.45, 8.23] | n/a | n/a [n/a, n/a] | n/a | n/a |
| ic13_shortest_path | 1 | reference only | 10.00 | 2.00 [1.64, 2.17] | n/a | n/a [n/a, n/a] | n/a | n/a |
| agg_messages_per_country | 20 | reference only | 42.60 | 42.73 [36.44, 44.49] | n/a | n/a [n/a, n/a] | n/a | n/a |
| agg_posts_per_language_month | 3 | reference only | 12.29 | 3.05 [2.80, 3.51] | n/a | n/a [n/a, n/a] | n/a | n/a |
| agg_tag_class_popularity | 10 | reference only | 14.27 | 5.54 [5.21, 7.24] | n/a | n/a [n/a, n/a] | n/a | n/a |
| join_knows_two_hop_count | 1 | reference only | 4.16 | 1.56 [1.29, 2.41] | n/a | n/a [n/a, n/a] | n/a | n/a |

## Batches (ms for the whole batch, median; QPS = parameter sets per second)

| batch | n | verdict | reference n singles | reference QPS | ours executeBatch | ours QPS | ours n singles | ours singles QPS | speedup |
|---|---|---|---|---|---|---|---|---|---|
| is1_batch | 1 | reference only | 0.73 | 1370 | n/a | n/a | n/a | n/a | n/a |
| is1_batch | 16 | reference only | 8.70 | 1839 | n/a | n/a | n/a | n/a | n/a |
| is1_batch | 256 | reference only | 130.83 | 1957 | n/a | n/a | n/a | n/a | n/a |
| is1_batch | 4096 | reference only | 2709.38 | 1512 | n/a | n/a | n/a | n/a | n/a |
| is3_batch | 1 | reference only | 0.73 | 1370 | n/a | n/a | n/a | n/a | n/a |
| is3_batch | 16 | reference only | 16.48 | 971 | n/a | n/a | n/a | n/a | n/a |
| is3_batch | 256 | reference only | 247.36 | 1035 | n/a | n/a | n/a | n/a | n/a |
| is3_batch | 4096 | reference only | 3631.86 | 1128 | n/a | n/a | n/a | n/a | n/a |
| ic2_batch | 1 | reference only | 1.47 | 680 | n/a | n/a | n/a | n/a | n/a |
| ic2_batch | 16 | reference only | 131.04 | 122 | n/a | n/a | n/a | n/a | n/a |
| ic2_batch | 256 | reference only | 1846.71 | 139 | n/a | n/a | n/a | n/a | n/a |

Load average at end: 10.98 9.79 6.86.
