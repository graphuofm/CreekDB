# Benchmark ldbc_sf1

Dataset: `kuzu-benchmark:ldbc-1` (<workspace>/ladybug/dataset/ldbc-1/csv). Query file: `<workspace>/wt/testing/benchmark/queries/ldbc_sf1.bench`.

## Environment

- GPU: NVIDIA RTX A5000, 24564 MiB, 560.35.05
- GPU memory in use by all processes at start: 10684 MiB, 53 % (shared GPU)
- CUDA: toolkit 12.6.85 (build), driver supports 12.6
- CPU: 13th Gen Intel(R) Core(TM) i9-13900K, 32 logical cores
- Memory: 65516016 kB
- Load average at start: 5.27 7.87 10.81 (other agents share this machine)
- Code: 9a5c857 (with local changes) (<workspace>/wt/testing)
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
| `create node table Person (ID INT64,firstName STRING,lastName STRING,gender STRING,birthday DATE,creationDate TIMESTAMP,locationIP STRING,browserUsed STRING, PRIMARY KEY(ID))` | 19.3 |
| `copy Person from "<workspace>/ladybug/dataset/ldbc-1/csv/person_0_0.csv" (HEADER=true, DELIM="|")` | 52.4 |
| `create node table Forum (ID INT64,title STRING,creationDate TIMESTAMP, PRIMARY KEY(ID))` | 6.9 |
| `copy Forum from "<workspace>/ladybug/dataset/ldbc-1/csv/forum_0_0.csv" (HEADER=true, DELIM="|")` | 27.6 |
| `create node table Post (ID INT64,imageFile STRING,creationDate TIMESTAMP,locationIP STRING,browserUsed STRING,language STRING,content STRING,length INT64, PRIMARY KEY(ID))` | 6.6 |
| `copy Post from "<workspace>/ladybug/dataset/ldbc-1/csv/post_0_0.csv" (HEADER=true, DELIM="|")` | 715.8 |
| `create node table Comment (ID INT64,creationDate TIMESTAMP,locationIP STRING,browserUsed STRING,content STRING,length INT64, PRIMARY KEY(ID))` | 7.0 |
| `copy Comment from "<workspace>/ladybug/dataset/ldbc-1/csv/comment_0_0.csv" (HEADER=true, DELIM="|")` | 1020.3 |
| `create node table Tag (ID INT64,name STRING,url STRING, PRIMARY KEY(ID))` | 7.0 |
| `copy Tag from "<workspace>/ladybug/dataset/ldbc-1/csv/tag_0_0.csv" (HEADER=true, DELIM="|")` | 11.8 |
| `create node table Tagclass (ID INT64,name STRING,url STRING, PRIMARY KEY(ID))` | 6.8 |
| `copy Tagclass from "<workspace>/ladybug/dataset/ldbc-1/csv/tagclass_0_0.csv" (HEADER=true, DELIM="|")` | 8.0 |
| `create node table Place (ID INT64,name STRING,url STRING,type STRING, PRIMARY KEY(ID))` | 6.8 |
| `copy Place from "<workspace>/ladybug/dataset/ldbc-1/csv/place_0_0.csv" (HEADER=true, DELIM="|")` | 8.3 |
| `create node table Organisation (ID INT64,type STRING,name STRING,url STRING, PRIMARY KEY(ID))` | 6.9 |
| `copy Organisation from "<workspace>/ladybug/dataset/ldbc-1/csv/organisation_0_0.csv" (HEADER=true, DELIM="|")` | 9.9 |
| `create rel table containerOf (FROM Forum TO Post,ONE_MANY)` | 6.4 |
| `copy containerOf from "<workspace>/ladybug/dataset/ldbc-1/csv/forum_containerOf_post_0_0.csv" (HEADER=true, DELIM="|")` | 92.8 |
| `create rel table comment_hasCreator (FROM Comment TO Person, MANY_ONE)` | 6.7 |
| `copy comment_hasCreator from "<workspace>/ladybug/dataset/ldbc-1/csv/comment_hasCreator_person_0_0.csv" (HEADER=true, DELIM="|")` | 147.7 |
| `create rel table post_hasCreator (FROM Post TO Person,MANY_ONE)` | 6.8 |
| `copy post_hasCreator from "<workspace>/ladybug/dataset/ldbc-1/csv/post_hasCreator_person_0_0.csv" (HEADER=true, DELIM="|")` | 522.3 |
| `create rel table hasInterest (FROM Person TO Tag, MANY_MANY)` | 6.8 |
| `copy hasInterest from "<workspace>/ladybug/dataset/ldbc-1/csv/person_hasInterest_tag_0_0.csv" (HEADER=true, DELIM="|")` | 19.2 |
| `create rel table hasMember (FROM Forum TO Person,joinDate TIMESTAMP,MANY_MANY)` | 6.9 |
| `copy hasMember from "<workspace>/ladybug/dataset/ldbc-1/csv/forum_hasMember_person_0_0.csv" (HEADER=true, DELIM="|")` | 183.3 |
| `create rel table hasModerator (FROM Forum TO Person,MANY_ONE)` | 6.9 |
| `copy hasModerator from "<workspace>/ladybug/dataset/ldbc-1/csv/forum_hasModerator_person_0_0.csv" (HEADER=true, DELIM="|")` | 12.5 |
| `create rel table comment_hasTag (FROM Comment TO Tag,MANY_MANY)` | 6.7 |
| `copy comment_hasTag from "<workspace>/ladybug/dataset/ldbc-1/csv/comment_hasTag_tag_0_0.csv" (HEADER=true, DELIM="|")` | 569.5 |
| `create rel table forum_hasTag (FROM Forum TO Tag,MANY_MANY)` | 6.9 |
| `copy forum_hasTag from "<workspace>/ladybug/dataset/ldbc-1/csv/forum_hasTag_tag_0_0.csv" (HEADER=true, DELIM="|")` | 29.3 |
| `create rel table post_hasTag (FROM Post TO Tag,MANY_MANY)` | 6.6 |
| `copy post_hasTag from "<workspace>/ladybug/dataset/ldbc-1/csv/post_hasTag_tag_0_0.csv" (HEADER=true, DELIM="|")` | 46.1 |
| `create rel table hasType (FROM Tag TO Tagclass,MANY_ONE)` | 6.6 |
| `copy hasType from "<workspace>/ladybug/dataset/ldbc-1/csv/tag_hasType_tagclass_0_0.csv" (HEADER=true, DELIM="|")` | 39.4 |
| `create rel table comment_isLocatedIn (FROM Comment TO Place,MANY_ONE)` | 6.5 |
| `copy comment_isLocatedIn from "<workspace>/ladybug/dataset/ldbc-1/csv/comment_isLocatedIn_place_0_0.csv" (HEADER=true, DELIM="|")` | 143.0 |
| `create rel table organisation_isLocatedIn (FROM Organisation TO Place,MANY_ONE)` | 6.4 |
| `copy organisation_isLocatedIn from "<workspace>/ladybug/dataset/ldbc-1/csv/organisation_isLocatedIn_place_0_0.csv" (HEADER=true, DELIM="|")` | 8.2 |
| `create rel table person_isLocatedIn (FROM Person TO Place,MANY_ONE)` | 6.4 |
| `copy person_isLocatedIn from "<workspace>/ladybug/dataset/ldbc-1/csv/person_isLocatedIn_place_0_0.csv" (HEADER=true, DELIM="|")` | 8.8 |
| `create rel table post_isLocatedIn (FROM Post TO Place,MANY_ONE)` | 6.4 |
| `copy post_isLocatedIn from "<workspace>/ladybug/dataset/ldbc-1/csv/post_isLocatedIn_place_0_0.csv" (HEADER=true, DELIM="|")` | 60.8 |
| `create rel table isPartOf (FROM Place TO Place,MANY_ONE)` | 6.5 |
| `copy isPartOf from "<workspace>/ladybug/dataset/ldbc-1/csv/place_isPartOf_place_0_0.csv" (HEADER=true, DELIM="|")` | 21.9 |
| `create rel table isSubclassOf (FROM Tagclass TO Tagclass,MANY_ONE)` | 6.5 |
| `copy isSubclassOf from "<workspace>/ladybug/dataset/ldbc-1/csv/tagclass_isSubclassOf_tagclass_0_0.csv" (HEADER=true, DELIM="|")` | 15.6 |
| `create rel table knows (FROM Person TO Person,creationDate TIMESTAMP,MANY_MANY)` | 6.6 |
| `copy knows from "<workspace>/ladybug/dataset/ldbc-1/csv/person_knows_person_0_0.csv" (HEADER=true, DELIM="|")` | 447.9 |
| `create rel table likes_comment (FROM Person TO Comment,creationDate TIMESTAMP,MANY_MANY)` | 6.5 |
| `copy likes_comment from "<workspace>/ladybug/dataset/ldbc-1/csv/person_likes_comment_0_0.csv" (HEADER=true, DELIM="|")` | 160.0 |
| `create rel table likes_post (FROM Person TO Post,creationDate TIMESTAMP,MANY_MANY)` | 6.6 |
| `copy likes_post from "<workspace>/ladybug/dataset/ldbc-1/csv/person_likes_post_0_0.csv" (HEADER=true, DELIM="|")` | 71.9 |
| `create rel table replyOf_comment (FROM Comment TO Comment,MANY_ONE)` | 7.0 |
| `copy replyOf_comment from "<workspace>/ladybug/dataset/ldbc-1/csv/comment_replyOf_comment_0_0.csv" (HEADER=true, DELIM="|")` | 344.2 |
| `create rel table replyOf_post (FROM Comment TO Post,MANY_ONE)` | 7.1 |
| `copy replyOf_post from "<workspace>/ladybug/dataset/ldbc-1/csv/comment_replyOf_post_0_0.csv" (HEADER=true, DELIM="|")` | 56.2 |
| `create rel table studyAt (FROM Person TO Organisation,classYear INT64,MANY_MANY)` | 6.7 |
| `copy studyAt from "<workspace>/ladybug/dataset/ldbc-1/csv/person_studyAt_organisation_0_0.csv" (HEADER=true, DELIM="|")` | 8.2 |
| `create rel table workAt (FROM Person TO Organisation,workFrom INT64,MANY_MANY)` | 6.3 |
| `copy workAt from "<workspace>/ladybug/dataset/ldbc-1/csv/person_workAt_organisation_0_0.csv" (HEADER=true, DELIM="|")` | 8.7 |

Ours: load total 5.1 s.

## Queries (ms; warm = median [p5, p95] of compile + execute)

| query | rows | verdict | reference cold | reference warm | ours cold | ours warm | ours wall | speedup | GPU before / after (util, used, processes) |
|---|---|---|---|---|---|---|---|---|---|
| is1_profile | 1 | verified | 5.74 | 0.58 [0.49, 0.88] | 55.33 | 0.75 [0.72, 0.78] | 1.01 | 0.77x | 0% 10684MiB 4p / 21% 10708MiB 4p |
| is2_recent_comments | 10 | MISMATCH (not timed) | 25.37 | 15.92 [15.60, 16.88] | 136.61 | n/a [n/a, n/a] | n/a | n/a | 0% 10708MiB 4p / 52% 10710MiB 4p |
| is3_friends | 920 | verified | 7.16 | 2.00 [1.91, 2.33] | 27.08 | 0.90 [0.89, 0.92] | 1.40 | 2.21x | 5% 10710MiB 4p / 15% 10710MiB 4p |
| is4_message | 1 | verified | 2.90 | 0.16 [0.12, 0.22] | 52.26 | 0.38 [0.38, 0.40] | 0.40 | 0.42x | 0% 10710MiB 4p / 0% 10710MiB 4p |
| is5_creator | 1 | verified | 4.50 | 1.08 [0.94, 1.53] | 63.19 | 0.47 [0.46, 0.51] | 0.57 | 2.29x | 0% 10710MiB 4p / 0% 10710MiB 4p |
| is6_forum | 1 | verified | 13.46 | 6.54 [6.01, 7.09] | 117.28 | 0.74 [0.73, 0.77] | 0.91 | 8.84x | 0% 10710MiB 4p / 54% 10710MiB 4p |
| is7_replies | 14 | verified | 8.66 | 3.09 [2.30, 3.36] | 111.39 | 1.23 [1.22, 1.25] | 1.37 | 2.52x | 2% 10710MiB 4p / 32% 10710MiB 4p |
| ic1_friends_by_name | 20 | verified | 21.32 | 8.68 [8.07, 9.72] | 33.23 | 2.35 [2.32, 2.39] | 2.43 | 3.70x | 0% 10710MiB 4p / 0% 10712MiB 4p |
| ic2_recent_friend_posts | 20 | verified | 33.80 | 22.12 [21.16, 26.08] | 63.23 | 1.79 [1.77, 1.82] | 1.98 | 12.33x | 0% 10712MiB 4p / 0% 10712MiB 4p |
| ic4_tags_in_window | 10 | verified | 25.03 | 11.37 [10.34, 12.15] | 77.92 | 2.48 [2.44, 2.51] | 2.54 | 4.59x | 0% 10712MiB 4p / 6% 10718MiB 4p |
| ic5_new_groups | 20 | verified | 211.87 | 180.63 [177.98, 189.50] | 88.09 | 4.83 [4.82, 4.86] | 4.90 | 37.39x | 0% 10718MiB 4p / 21% 10718MiB 4p |
| ic7_recent_likers | 20 | verified | 40.79 | 31.90 [31.48, 34.45] | 69.50 | 1.02 [1.00, 1.05] | 1.17 | 31.19x | 0% 10718MiB 4p / 32% 10718MiB 4p |
| ic8_recent_replies | 20 | verified | 14.55 | 6.57 [6.28, 7.37] | 110.29 | 1.23 [1.23, 1.24] | 1.34 | 5.33x | 0% 10718MiB 4p / 0% 10718MiB 4p |
| ic9_fof_comments | 20 | verified | 107.81 | 76.03 [73.53, 86.32] | 92.68 | 3.56 [3.52, 3.60] | 3.64 | 21.34x | 0% 10718MiB 4p / 42% 10718MiB 4p |
| ic11_job_referral | 10 | verified | 18.75 | 6.64 [6.46, 7.41] | 45.16 | 2.46 [2.45, 2.48] | 2.58 | 2.71x | 0% 10718MiB 4p / 0% 10718MiB 4p |
| ic13_shortest_path | 1 | verified | 11.54 | 1.99 [1.80, 2.52] | 16.82 | 1.00 [0.97, 1.02] | 1.04 | 1.98x | 0% 10718MiB 4p / 0% 10718MiB 4p |
| agg_messages_per_country | 20 | verified | 40.16 | 32.50 [26.95, 36.28] | 34.16 | 1.92 [1.89, 1.95] | 1.95 | 16.96x | 0% 10718MiB 4p / 0% 10718MiB 4p |
| agg_posts_per_language | 3 | verified | 12.96 | 2.80 [2.63, 3.29] | 15.35 | 2.92 [2.91, 2.97] | 3.02 | 0.96x | 0% 10718MiB 4p / 0% 10720MiB 4p |
| agg_tag_class_popularity | 10 | verified | 14.83 | 5.31 [5.20, 6.14] | 55.09 | 2.70 [2.68, 2.72] | 2.73 | 1.97x | 0% 10720MiB 4p / 13% 10720MiB 4p |
| join_knows_two_hop_count | 1 | verified | 3.88 | 1.12 [1.07, 1.35] | 14.84 | 3.86 [3.83, 3.89] | 3.88 | 0.29x | 25% 10969MiB 4p / 15% 10720MiB 4p |

## Batches (ms for the whole batch, median; QPS = parameter sets per second)

| batch | n | verdict | reference n singles | reference QPS | ours executeBatch | ours QPS | ours n singles | ours singles QPS | speedup | GPU before / after |
|---|---|---|---|---|---|---|---|---|---|---|
| is1_batch | 1 | verified | 0.75 | 1333 | 0.66 | 1522 | 0.67 | 1502 | 1.14x | 24% 10720MiB 4p / 24% 10720MiB 4p |
| is1_batch | 10 | verified | 4.61 | 2169 | 0.66 | 15094 | 6.27 | 1595 | 6.96x | 9% 10720MiB 4p / 3% 10720MiB 4p |
| is1_batch | 100 | verified | 43.46 | 2301 | 0.72 | 139689 | 60.68 | 1648 | 60.71x | 0% 10720MiB 4p / 21% 10720MiB 4p |
| is1_batch | 1000 | verified | 440.08 | 2272 | 7.28 | 137372 | 2478.71 | 403 | 60.45x | 7% 10963MiB 5p / 39% 10720MiB 4p |
| is1_batch | 10000 | verified (9892 distinct sets, cycled) | 5189.15 | 1927 | 5.35 | 1870069 | 8660.22 | 1155 | 970.41x | 0% 10720MiB 4p / 37% 10720MiB 4p |
| is4_batch | 1 | verified | 0.19 | 5263 | 0.44 | 2264 | 0.43 | 2347 | 0.43x | 4% 10720MiB 4p / 4% 10720MiB 4p |
| is4_batch | 10 | verified | 1.39 | 7194 | 0.45 | 22183 | 4.24 | 2359 | 3.08x | 24% 10720MiB 4p / 24% 10720MiB 4p |
| is4_batch | 100 | MISMATCH (not timed) | 22.29 | 4486 | n/a | n/a | n/a | n/a | n/a | 0% 10720MiB 4p / 0% 10720MiB 4p |
| is4_batch | 1000 | MISMATCH (not timed) | 150.27 | 6655 | n/a | n/a | n/a | n/a | n/a | 0% 10720MiB 4p / 0% 10720MiB 4p |
| is4_batch | 10000 | MISMATCH (not timed) | 1466.22 | 6820 | n/a | n/a | n/a | n/a | n/a | 0% 10720MiB 4p / 0% 10720MiB 4p |
| is3_batch | 1 | verified | 0.59 | 1695 | 0.47 | 2139 | 0.41 | 2417 | 1.26x | 0% 10720MiB 4p / 0% 10720MiB 4p |
| is3_batch | 10 | verified | 6.67 | 1499 | 0.66 | 15194 | 4.61 | 2169 | 10.13x | 0% 10720MiB 4p / 0% 10720MiB 4p |
| is3_batch | 100 | verified | 65.00 | 1538 | 1.86 | 53810 | 47.16 | 2120 | 34.98x | 0% 10720MiB 4p / 5% 10720MiB 4p |
| is3_batch | 1000 | verified | 752.36 | 1329 | 14.04 | 71201 | 478.13 | 2091 | 53.57x | 0% 10720MiB 4p / 33% 10720MiB 4p |
| is3_batch | 10000 | verified (9892 distinct sets, cycled) | 6565.42 | 1523 | 123.20 | 81166 | 7774.22 | 1286 | 53.29x | 2% 11029MiB 5p / 99% 10961MiB 5p |
| friends_of_friends_batch | 1 | verified | 2.41 | 415 | 0.58 | 1737 | 0.31 | 3188 | 4.19x | 54% 10961MiB 5p / 12% 10961MiB 5p |
| friends_of_friends_batch | 10 | verified | 53.84 | 186 | 1.56 | 6427 | 9.65 | 1037 | 34.60x | 0% 10961MiB 5p / 0% 10961MiB 5p |
| friends_of_friends_batch | 100 | verified | 513.41 | 195 | 3.29 | 30387 | 97.44 | 1026 | 156.01x | 0% 10720MiB 4p / 61% 10720MiB 4p |
| friends_of_friends_batch | 1000 | verified | 7525.19 | 133 | 19.17 | 52175 | 8871.44 | 113 | 392.62x | 0% 10720MiB 4p / 99% 11212MiB 6p |
| friends_of_friends_batch | 10000 | verified (9892 distinct sets, cycled) | 60625.64 | 165 | 162.74 | 61449 | 9469.70 | 1056 | 372.54x | 0% 10720MiB 4p / 58% 12736MiB 4p |
| ic2_batch | 1 | verified | 1.58 | 633 | 0.65 | 1534 | 0.39 | 2549 | 2.42x | 0% 12736MiB 4p / 0% 12736MiB 4p |
| ic2_batch | 10 | verified | 64.05 | 156 | 1.18 | 8492 | 7.80 | 1283 | 54.39x | 0% 12736MiB 4p / 0% 12736MiB 4p |
| ic2_batch | 100 | verified | 539.16 | 185 | 2.16 | 46225 | 98.83 | 1012 | 249.22x | 0% 12736MiB 4p / 13% 12736MiB 4p |
| ic2_batch | 1000 | verified | 4890.31 | 204 | 9.70 | 103064 | 788.83 | 1268 | 504.02x | 0% 12736MiB 4p / 35% 12736MiB 4p |

Load average at end: 6.79 7.48 9.16.
