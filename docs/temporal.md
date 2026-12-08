# Temporal manual

Time is part of the data model, the query language and the storage. A table can use any combination
of three time dimensions. A table that uses none behaves like an ordinary table.

| Dimension | Meaning | Who sets it | Declared with |
|---|---|---|---|
| Event time | The moment something happened | You | `EVENT TIME (ts)` |
| Valid time | The period a fact holds in the real world | You | `VALID TIME (from, to)` |
| Transaction time | The period a row existed in the database | The database | `WITH SYSTEM VERSIONING` |

Periods are half-open, `[start, end)`. A NULL end means "still holds". Times can be `TIMESTAMP`,
`DATE` or plain integers; most examples here use integers to keep them short.

As in [cypher.md](cypher.md), every example runs in the test suite (`ctest -R '^Docs\.temporal'`),
output is what `creekdb --mode csv` prints, and each `##` section starts from an empty database.

## Valid time

Two columns declare the period. `vt` NULL means the row is valid until further notice.

```cypher
CREATE NODE TABLE Person(name STRING PRIMARY KEY, vf INT64, vt INT64, VALID TIME (vf, vt));
CREATE REL TABLE Knows(FROM Person TO Person, vf INT64, vt INT64, VALID TIME (vf, vt));
CREATE (:Person {name: 'Alice', vf: 0, vt: NULL}), (:Person {name: 'Bob', vf: 0, vt: 8}),
       (:Person {name: 'Carol', vf: 3, vt: NULL}), (:Person {name: 'Dan', vf: 5, vt: NULL});
MATCH (a:Person {name: 'Alice'}), (b:Person {name: 'Bob'})   CREATE (a)-[:Knows {vf: 1, vt: 6}]->(b);
MATCH (a:Person {name: 'Alice'}), (b:Person {name: 'Carol'}) CREATE (a)-[:Knows {vf: 4, vt: NULL}]->(b);
MATCH (a:Person {name: 'Alice'}), (b:Person {name: 'Dan'})   CREATE (a)-[:Knows {vf: 5, vt: 9}]->(b);
MATCH (a:Person {name: 'Bob'}),   (b:Person {name: 'Carol'}) CREATE (a)-[:Knows {vf: 3, vt: 8}]->(b);
```

### Snapshots: AT VALID TIME

`AT VALID TIME t` runs the query on the graph as it was at `t`. A relationship is visible when it
and both its end nodes are valid at `t`. The clause can follow a `MATCH` or start the query.

```cypher
MATCH (:Person {name: 'Alice'})-[:Knows]->(b) AT VALID TIME 5 RETURN b.name ORDER BY b.name;
```

```output
b.name
Bob
Carol
Dan
```

```cypher
AT VALID TIME 10 MATCH (:Person {name: 'Alice'})-[:Knows]->(b) RETURN b.name;
```

```output
b.name
Carol
```

`CALL valid_time = t` sets a default for the session, for every `MATCH` that has no time clause of
its own. `CALL valid_time = ''` clears it.

```cypher
CALL valid_time = 2;
MATCH (:Person {name: 'Alice'})-[:Knows]->(b) RETURN b.name;
CALL valid_time = '';
```

```output
b.name
Bob
```

### Ranges: DURING and THROUGHOUT

`DURING VALID TIME PERIOD(a, b)` matches rows valid at some point in the range, and `THROUGHOUT`
matches rows valid for all of it.

```cypher
MATCH (:Person {name: 'Alice'})-[:Knows]->(b) DURING VALID TIME PERIOD(6, 9) RETURN b.name ORDER BY b.name;
```

```output
b.name
Carol
Dan
```

```cypher
MATCH (:Person {name: 'Alice'})-[:Knows]->(b) THROUGHOUT VALID TIME PERIOD(1, 3) RETURN b.name;
```

```output
b.name
Bob
```

`FOR ALL VERSIONS` turns the time filter off. `VALID_FROM(x)`, `VALID_TO(x)` and `VALID_PERIOD(x)`
read the period of a node or relationship.

```cypher
MATCH (:Person {name: 'Alice'})-[k:Knows]->(b) FOR ALL VERSIONS
RETURN b.name, VALID_FROM(k) AS from_t, VALID_TO(k) AS to_t, VALID_PERIOD(k) AS p ORDER BY from_t;
```

```output
b.name,from_t,to_t,p
Bob,1,6,"[1, 6)"
Carol,4,,"[4, inf)"
Dan,5,9,"[5, 9)"
```

### Sequenced queries

`SEQUENCED` gives the answer at every point in time, as one row per period in a `_valid` column. An
aggregate becomes a step function:

```cypher
SEQUENCED DURING PERIOD(0, 12) MATCH ()-[k:Knows]->() RETURN count(*) AS rels;
```

```output
_valid,rels
"[0, 1)",0
"[1, 3)",1
"[3, 4)",2
"[4, 5)",3
"[5, 6)",4
"[6, 8)",3
"[8, 9)",2
"[9, 12)",1
```

Rows with the same values in adjacent periods are merged; `SEQUENCED UNCOALESCED` keeps them apart.
Results are ordered by `_valid`. A sequenced query has one `RETURN` over `MATCH`, `UNWIND` or `CALL`;
`WITH`, updates, `OPTIONAL MATCH` and variable-length patterns over valid-time tables are not
supported in it.

### Differences between two times

`TEMPORAL_DIFF(node tables, rel tables, t1, t2)` marks each element: `_diff` is 1 for new, 0 for
unchanged and -1 for removed. `before`, `after` and `changes` show the values.

```cypher
CALL TEMPORAL_DIFF(['Person'], ['Knows'], 2, 7) RETURN kind, key, _diff ORDER BY kind, key;
```

```output
kind,key,_diff
NODE,Alice,0
NODE,Bob,0
NODE,Carol,1
NODE,Dan,1
REL,Alice->Bob,-1
REL,Alice->Carol,1
REL,Alice->Dan,1
REL,Bob->Carol,1
```

## Versions and updates over time

`PRIMARY KEY (id) WITHOUT OVERLAPS` lets one key have several versions, as long as their periods
don't overlap. `VALID FROM t` writes a version from `t` onward. `FOR PORTION OF VALID TIME FROM a TO
b` updates or deletes only that part of the timeline, and splits the versions it touches. A table
with a plain primary key holds one row per key, so there the portion has to cover the whole valid
time of each row it touches; a portion that would split a row is refused.

```cypher
CREATE NODE TABLE Account(id INT64, balance INT64, vf INT64, vt INT64,
                          PRIMARY KEY(id) WITHOUT OVERLAPS, VALID TIME (vf, vt));
CREATE (:Account {id: 1, balance: 100}) VALID FROM 0;
MATCH (a:Account {id: 1}) SET a.balance = 50 FOR PORTION OF VALID TIME FROM 10 TO 20;
```

```cypher
MATCH (a:Account {id: 1}) FOR ALL VERSIONS RETURN a.vf, a.vt, a.balance ORDER BY a.vf;
```

```output
a.vf,a.vt,a.balance
0,10,100
10,20,50
20,,100
```

```cypher
MATCH (a:Account {id: 1}) SET a.balance = 70 FOR PORTION OF VALID TIME FROM 15 TO 30;
MATCH (a:Account {id: 1}) FOR ALL VERSIONS RETURN a.vf, a.vt, a.balance ORDER BY a.vf;
```

```output
a.vf,a.vt,a.balance
0,10,100
10,15,50
15,20,70
20,30,70
30,,100
```

Versions with equal values stay separate, as `[15, 20)` and `[20, 30)` do above. `COALESCE_PERIODS`
merges them when you read:

```cypher
MATCH (a:Account {id: 1}) FOR ALL VERSIONS WITH a.balance AS balance, COALESCE_PERIODS(VALID_PERIOD(a)) AS periods
RETURN balance, periods ORDER BY balance;
```

```output
balance,periods
50,"[[10, 15)]"
70,"[[15, 30)]"
100,"[[0, 10), [30, inf)]"
```

A deletion leaves both ends in place:

```cypher
CREATE (:Account {id: 2, balance: 9}) VALID FROM 0;
MATCH (a:Account {id: 2}) DELETE a FOR PORTION OF VALID TIME FROM 5 TO 12;
MATCH (a:Account {id: 2}) FOR ALL VERSIONS RETURN a.vf, a.vt ORDER BY a.vf;
```

```output
a.vf,a.vt
0,5
12,
```

A version that overlaps an existing one is an error, and the statement changes nothing:

```cypher
CREATE (:Account {id: 2, balance: 1}) VALID FROM 3;
```

```error
Runtime error: Primary key value 2 of Account has versions with overlapping valid times, which violates WITHOUT OVERLAPS.
```

`VALUE_AT`, `HISTORY`, `PROPERTY_HISTORY` and `PROPERTY_SERIES(x, from, to, step)` read other versions
from a row:

```cypher
MATCH (a:Account {id: 1}) AT VALID TIME 12
RETURN a.balance AS now_12, VALUE_AT(a.balance, 3) AS at_3, size(HISTORY(a)) AS versions,
       [x IN PROPERTY_SERIES(a.balance, 5, 30, 10) | x.value] AS sampled;
```

```output
now_12,at_3,versions,sampled
50,100,5,"[100, 70, 70]"
```

On a relationship table, `WITH (temporal_integrity = true)` requires each relationship's period to lie
within the periods of both end nodes. Without it, a relationship just isn't visible while an end node
isn't valid.

## Transaction time

`WITH SYSTEM VERSIONING` keeps every committed version in a history store. `TX_FROM(x)`, `TX_TO(x)`
and `TX_PERIOD(x)` read a row's commit times; `TX_TO` is NULL for the current version.

A `COPY` with `CHANGELOG = true` imports an existing history. Its columns are the operation (`I`, `U`
or `D`), the time, then the table's columns. The examples here use one so their times are fixed.

```shell
cat > log.csv <<'CSV'
op,time,id,balance
I,2024-01-01 00:00:00,1,100
U,2024-02-01 00:00:00,1,80
I,2024-02-15 00:00:00,2,500
D,2024-03-01 00:00:00,1,0
CSV
```

```cypher
CREATE NODE TABLE Account(id INT64 PRIMARY KEY, balance INT64) WITH SYSTEM VERSIONING;
COPY Account FROM 'log.csv' (HEADER = true, CHANGELOG = true);
```

### AS OF SYSTEM TIME

`AS OF SYSTEM TIME t` reads the database as it stood at `t`. `FOR TT AS OF t` is the same. A statement
that reads the past must be read-only and run outside an explicit transaction.

A table without system versioning has no history of its own. When the database has a system-versioned
table, `AS OF` still answers for the other tables: an on-disk database rebuilds their state from the
log, and an in-memory database reads their current state. In a database with no system-versioned
table, a time in the past is an error.

```cypher
MATCH (a:Account) RETURN a.id, a.balance ORDER BY a.id;
```

```output
a.id,a.balance
2,500
```

```cypher
MATCH (a:Account) AS OF SYSTEM TIME timestamp('2024-02-20 00:00:00') RETURN a.id, a.balance ORDER BY a.id;
```

```output
a.id,a.balance
1,80
2,500
```

```cypher
MATCH (a:Account) FOR TT AS OF timestamp('2024-01-15 00:00:00') RETURN a.id, a.balance;
```

```output
a.id,a.balance
1,100
```

A time before the history starts, or outside the retention period, is an error:

```cypher
MATCH (a:Account) AS OF SYSTEM TIME timestamp('2023-01-01 00:00:00') RETURN a.id;
```

```error
Runtime error: AS OF SYSTEM TIME: the state at that time is not available (history is kept for on-disk databases with system-versioned tables).
```

### Ranges of transaction time

`FOR SYSTEM TIME FROM a TO b` excludes `b`, and `FOR SYSTEM TIME BETWEEN a AND b` includes it. `FOR TT
FROM a TO b` is the same as the first. Each version in the range is one row. In a pattern over several
tables, each table contributes its versions in the range and they join by id, so the versions in one
row need not have existed at the same moment.

```cypher
MATCH (a:Account) FOR SYSTEM TIME FROM timestamp('2024-02-01 00:00:00') TO timestamp('2024-02-15 00:00:00')
RETURN a.id, a.balance, TX_FROM(a) AS tx_from, TX_TO(a) AS tx_to ORDER BY a.id;
```

```output
a.id,a.balance,tx_from,tx_to
1,80,2024-02-01 00:00:00,2024-03-01 00:00:00
```

```cypher
MATCH (a:Account) FOR SYSTEM TIME BETWEEN timestamp('2024-02-01 00:00:00') AND timestamp('2024-02-15 00:00:00')
RETURN a.id, a.balance ORDER BY a.id;
```

```output
a.id,a.balance
1,80
2,500
```

### Changes

`CHANGES(table, t1, t2)` lists what commits after `t1` and up to `t2` did:

```cypher
CALL CHANGES('Account', timestamp('2023-12-31 00:00:00'), timestamp('2024-03-01 00:00:00'))
RETURN op, id, balance ORDER BY txn;
```

```output
op,id,balance
insert,1,100
update,1,80
insert,2,500
delete,1,80
```

### Live writes and bitemporal queries

With live writes the times aren't known in advance, so programs read them from the data. This
example also shows a correction on a bitemporal table: `AT VALID TIME t1 AS OF SYSTEM TIME t2` asks
what, at `t2`, the database said held at `t1`.

```python
import creekdb

db = creekdb.Database("", gpu_memory_limit=1 << 30)
conn = creekdb.Connection(db)
conn.execute("""CREATE NODE TABLE Price(id INT64, amount INT64, vf INT64, vt INT64,
                PRIMARY KEY(id) WITHOUT OVERLAPS, VALID TIME (vf, vt)) WITH SYSTEM VERSIONING""")
conn.execute("CREATE (:Price {id: 1, amount: 100}) VALID FROM 0")
before = conn.execute("MATCH (p:Price) RETURN TX_FROM(p)").get_next()[0]

conn.execute("MATCH (p:Price {id: 1}) SET p.amount = 50 FOR PORTION OF VALID TIME FROM 10 TO 20")

now = conn.execute("MATCH (p:Price) AT VALID TIME 15 RETURN p.amount")
then = conn.execute("MATCH (p:Price) AT VALID TIME 15 AS OF SYSTEM TIME $t RETURN p.amount", {"t": before})
print(now.get_next()[0], then.get_next()[0])
```

```output
50 100
```

### Retention and table changes

`HISTORY RETENTION` limits how long history is kept: per table, or as a database default with `CALL
history_retention`. `ALTER TABLE` adds or drops each time dimension later; rows that already exist get
the period `[-inf, +inf)`. `SHOW_TEMPORAL_TABLES` lists what each table uses.

```cypher
CREATE NODE TABLE Audit(id INT64 PRIMARY KEY, what STRING) WITH SYSTEM VERSIONING;
ALTER TABLE Audit SET HISTORY RETENTION INTERVAL('90 days');
CREATE NODE TABLE Plain(id INT64 PRIMARY KEY, vf INT64, vt INT64);
CREATE (:Plain {id: 1});
ALTER TABLE Plain ADD VALID TIME (vf, vt);
ALTER TABLE Plain ADD SYSTEM VERSIONING;
ALTER TABLE Plain DROP SYSTEM VERSIONING;
```

```cypher
MATCH (p:Plain) AT VALID TIME -100 RETURN p.id;
```

```output
p.id
1
```

```cypher
CALL SHOW_TEMPORAL_TABLES() WHERE name <> 'Account' RETURN name, `valid from`, `history retention` ORDER BY name;
```

```output
name,valid from,history retention
Audit,,90 days
Plain,vf,
```

## Periods

`PERIOD(a, b)` builds a period of integers, dates or timestamps. It can also be a column type:
`PERIOD`, `PERIOD(DATE)` or `PERIOD(INT64)`. `START` and `END` return the bound's type; the `END` of an
open period is NULL. `DURATION` returns an INTERVAL, or an INT64 for integer periods.

```cypher
RETURN PERIOD(1, 3) AS p, PERIOD(1, NULL) AS open_ended, START(PERIOD(1, 3)) AS s, END(PERIOD(1, 3)) AS e,
       DURATION(PERIOD(1, 3)) AS d, DURATION(PERIOD(date('2024-01-01'), date('2024-01-03'))) AS days,
       IS_EMPTY(PERIOD(3, 3)) AS empty;
```

```output
p,open_ended,s,e,d,days,empty
"[1, 3)","[1, inf)",1,3,2,2 days,true
```

### Predicates

The SQL:2011 predicates are infix: `OVERLAPS`, `CONTAINS` (a period or a point), `PRECEDES`,
`SUCCEEDS`, `IMMEDIATELY PRECEDES`, `IMMEDIATELY SUCCEEDS`, `EQUALS`. `LENGTH_AT_LEAST`,
`SHORTER_THAN`, `LONGER_THAN` and `CONTAINS_POINT` are functions. Two periods that only touch do not
overlap.

```cypher
RETURN PERIOD(1, 3) OVERLAPS PERIOD(3, 6) AS a, PERIOD(1, 3) IMMEDIATELY PRECEDES PERIOD(3, 6) AS b,
       PERIOD(1, 5) CONTAINS 4 AS c, CONTAINS_POINT(PERIOD(1, 5), 5) AS d, SHORTER_THAN(PERIOD(1, 6), 5) AS e;
```

```output
a,b,c,d,e
false,true,true,false,false
```

`ALLEN(p, q)` names which of Allen's 13 relations holds. Each relation is also a function: `BEFORE`,
`MEETS`, `STARTS`, `DURING`, `FINISHES`, `AFTER`, `MET_BY`, `OVERLAPPED_BY`, `STARTED_BY`,
`FINISHED_BY`. For `OVERLAPS`, `CONTAINS` and `EQUALS`, where the SQL meaning takes the plain name, use
`ALLEN_OVERLAPS`, `ALLEN_CONTAINS` and `ALLEN_EQUALS`. If either period is empty, the result is NULL.

```cypher
RETURN ALLEN(PERIOD(1, 3), PERIOD(4, 6)) AS a, ALLEN(PERIOD(1, 3), PERIOD(3, 6)) AS b, ALLEN(PERIOD(1, 4), PERIOD(3, 6)) AS c,
       ALLEN(PERIOD(1, 3), PERIOD(1, 6)) AS d, ALLEN(PERIOD(2, 4), PERIOD(1, 6)) AS e, ALLEN(PERIOD(3, 6), PERIOD(1, 6)) AS f,
       MEETS(PERIOD(1, 3), PERIOD(3, 6)) AS g;
```

```output
a,b,c,d,e,f,g
BEFORE,MEETS,OVERLAPS,STARTS,DURING,FINISHES,true
```

### Operations and aggregates

`INTERSECT` returns NULL for disjoint periods. `MERGE` and `MINUS` return lists.

```cypher
RETURN INTERSECT(PERIOD(1, 5), PERIOD(3, 9)) AS i, SPAN(PERIOD(1, 2), PERIOD(5, 6)) AS s,
       MERGE(PERIOD(1, 3), PERIOD(3, 6)) AS m, MINUS(PERIOD(1, 5), PERIOD(2, 3)) AS n;
```

```output
i,s,m,n
"[3, 5)","[1, 6)","[[1, 6)]","[[1, 2), [3, 5)]"
```

The aggregates are `COALESCE_PERIODS`, `TOTAL_DURATION` (the length of the union), `MIN_START`,
`MAX_END` and `AVG_DURATION`.

```cypher
UNWIND [[1, 3], [3, 5], [8, 9]] AS x WITH PERIOD(x[1], x[2]) AS p
RETURN COALESCE_PERIODS(p) AS merged, TOTAL_DURATION(p) AS total, MIN_START(p) AS first, MAX_END(p) AS last;
```

```output
merged,total,first,last
"[[1, 5), [8, 9)]",5,1,9
```

### Buckets and windows

`TIME_BUCKET(size, t)` truncates to a bucket counted from 1970-01-01. `TUMBLE_WINDOW(t, size)` returns
the period around `t`, and `HOP_WINDOWS(t, size, slide)` the list of overlapping ones. `SESSIONS(t,
gap)` is an aggregate that splits times where the gap is larger than `gap`; each session is `[first,
last + gap)`.

```cypher
UNWIND [timestamp('2024-03-15 10:05:00'), timestamp('2024-03-15 10:55:00'), timestamp('2024-03-15 11:01:00')] AS t
RETURN TIME_BUCKET(INTERVAL('1 hour'), t) AS hour, count(*) AS events ORDER BY hour;
```

```output
hour,events
2024-03-15 10:00:00,2
2024-03-15 11:00:00,1
```

```cypher
RETURN HOP_WINDOWS(timestamp('2024-03-15 10:30:00'), INTERVAL('1 hour'), INTERVAL('30 minutes')) AS w;
```

```output
w
"[[2024-03-15 10:00:00, 2024-03-15 11:00:00), [2024-03-15 10:30:00, 2024-03-15 11:30:00)]"
```

```cypher
UNWIND [1, 3, 20] AS t RETURN SESSIONS(t, 5) AS sessions;
```

```output
sessions
"[[1, 8), [20, 25)]"
```

### Time zones

Times are stored as UTC microseconds. `CALL timezone = '...'` takes an IANA name or an offset such as
`+08:00`, and affects how text is parsed and how results are shown. `CAST(ts AS STRING)` and time
functions keep using UTC.

```cypher
CALL timezone = '+08:00';
WITH timestamp('2024-01-01 08:00:00') AS t RETURN t, CAST(t AS STRING) AS utc;
```

```output
t,utc
2024-01-01 08:00:00,2024-01-01 00:00:00
```

## Temporal paths

A relationship table with `EVENT TIME (ts)` can be walked in time order. These examples use this
graph, where each relationship happens at one time:

```cypher
CREATE NODE TABLE Account(id INT64 PRIMARY KEY);
CREATE REL TABLE Transfer(FROM Account TO Account, ts INT64, amount INT64, EVENT TIME (ts));
UNWIND range(0, 4) AS i CREATE (:Account {id: i});
UNWIND [[0, 1, 1, 5], [0, 2, 4, 1], [1, 2, 2, 1], [1, 3, 5, 1], [2, 3, 3, 4],
        [2, 4, 6, 2], [3, 4, 7, 1], [3, 0, 8, 1], [4, 0, 2, 1]] AS e
MATCH (a:Account {id: e[1]}), (b:Account {id: e[2]}) CREATE (a)-[:Transfer {ts: e[3], amount: e[4]}]->(b);
```

### Choosing a path

`-[e:Transfer* TEMPORAL <kind> ...]->` walks relationships in strictly increasing time. The kind says
which path counts as best for each end node. Its keyword comes right after `TEMPORAL`; the start
time, a hop range such as `1..3` and the constraints below follow in any order.

| Kind | Finds |
|---|---|
| `FROM t` | Every time-respecting path, leaving after `t` |
| `EARLIEST FROM t` | The earliest arrival |
| `LATEST BY t` | The latest departure that still arrives by `t` |
| `FASTEST FROM t` | The smallest time from first to last relationship |
| `SHORTEST FROM t` | The fewest hops |
| `WSHORTEST(prop) FROM t` | The smallest sum of `prop`, read with `COST(e)` |
| `INTERVAL [DURATION d] FROM t` | The earliest arrival when relationships have valid-time periods |

`ARRIVAL`, `DEPARTURE`, `TRAVEL_TIME`, `WAITS` and `IS_TIME_RESPECTING` read the times of a path
variable or of `e`. A kind that keeps one best time per node has only the times it tracks: `WAITS`
and `IS_TIME_RESPECTING` need `TEMPORAL FROM`, and `EARLIEST` has no `DEPARTURE`.

```cypher
MATCH (:Account {id: 0})-[e:Transfer* TEMPORAL EARLIEST FROM 0]->(b)
RETURN b.id, ARRIVAL(e) AS arrival, length(e) AS hops ORDER BY b.id;
```

```output
b.id,arrival,hops
0,8,3
1,1,1
2,2,2
3,3,3
4,6,2
```

```cypher
MATCH (:Account {id: 0})-[e:Transfer* TEMPORAL FASTEST FROM 0]->(b)
RETURN b.id, TRAVEL_TIME(e) AS took, DEPARTURE(e) AS leave, ARRIVAL(e) AS arrive ORDER BY b.id;
```

```output
b.id,took,leave,arrive
0,7,1,8
1,0,1,1
2,0,4,4
3,2,1,3
4,2,4,6
```

```cypher
MATCH (:Account {id: 0})-[e:Transfer* TEMPORAL SHORTEST FROM 0]->(b)
RETURN b.id, length(e) AS hops, ARRIVAL(e) AS arrival ORDER BY b.id;
```

```output
b.id,hops,arrival
1,1,1
2,1,4
3,2,5
4,2,6
```

```cypher
MATCH (:Account {id: 0})-[e:Transfer* TEMPORAL LATEST BY 7]->(:Account {id: 4}) RETURN DEPARTURE(e) AS leave;
```

```output
leave
4
```

```cypher
MATCH (:Account {id: 0})-[e:Transfer* TEMPORAL WSHORTEST(amount) FROM 0]->(b)
RETURN b.id, COST(e) AS cost, ARRIVAL(e) AS arrival ORDER BY b.id;
```

```output
b.id,cost,arrival
1,5.0,1
2,1.0,4
3,6.0,5
4,3.0,6
```

The kinds that keep one best time per node (all but `FROM`) have no path value; returning `p` or `e`
itself from one is an error. To see the paths, use `TEMPORAL FROM`:

```cypher
MATCH p = (:Account {id: 0})-[:Transfer* TEMPORAL FROM 0 1..3]->(b:Account {id: 3})
RETURN [n IN nodes(p) | n.id] AS route, ARRIVAL(p) AS arrival, WAITS(p) AS waits ORDER BY arrival;
```

```output
route,arrival,waits
"[0, 1, 2, 3]",3,"[1, 1]"
"[0, 1, 3]",5,[4]
```

`TRAIL` and `ACYCLIC` combine with `TEMPORAL FROM`:

```cypher
MATCH (:Account {id: 0})-[:Transfer* TRAIL TEMPORAL FROM 0 1..3]->(b) RETURN count(*) AS paths;
MATCH (:Account {id: 0})-[:Transfer* ACYCLIC TEMPORAL FROM 0 1..3]->(b) RETURN count(*) AS paths;
```

```output
paths
9
paths
8
```

### Constraints

`DEADLINE d` requires arrival by `d`. `WAIT w` requires each step within `w` of the one before.
`NONSTRICT` allows equal times. `WITHIN w` walks backwards in time and looks back at most `w`, on a
pattern written against the arrows. `FASTEST`, `SHORTEST` and `WSHORTEST` refuse `WAIT` and `WITHIN`,
because the pruning they rely on isn't exact there.

```cypher
MATCH (:Account {id: 0})-[e:Transfer* TEMPORAL EARLIEST FROM 0 DEADLINE 5]->(b) RETURN b.id, ARRIVAL(e) AS arrival ORDER BY b.id;
```

```output
b.id,arrival
1,1
2,2
3,3
```

```cypher
MATCH (:Account {id: 0})-[e:Transfer* TEMPORAL EARLIEST FROM 0 WAIT 3]->(b) RETURN b.id, ARRIVAL(e) AS arrival ORDER BY b.id;
```

```output
b.id,arrival
1,1
2,2
3,3
```

Leaving strictly after time 1 misses the relationship at time 1; `NONSTRICT` takes it:

```cypher
MATCH (:Account {id: 0})-[e:Transfer* TEMPORAL EARLIEST FROM 1]->(b) WHERE b.id <> 0
RETURN b.id, ARRIVAL(e) AS arrival ORDER BY b.id;
```

```output
b.id,arrival
2,4
4,6
```

```cypher
MATCH (:Account {id: 0})-[e:Transfer* TEMPORAL EARLIEST FROM 1 NONSTRICT]->(b) WHERE b.id <> 0
RETURN b.id, ARRIVAL(e) AS arrival ORDER BY b.id;
```

```output
b.id,arrival
1,1
2,2
3,3
4,6
```

```cypher
MATCH (:Account {id: 3})<-[e:Transfer* TEMPORAL EARLIEST FROM 9 WITHIN 5]-(b) RETURN b.id ORDER BY b.id;
```

```output
b.id
0
1
```

```cypher
MATCH (:Account {id: 0})-[e:Transfer* TEMPORAL FASTEST FROM 0 WAIT 3]->(b) RETURN b.id;
```

```error
Planner error: Pareto pruning of fastest / fewest-hop / cheapest temporal paths is exact only for monotone time rules (FWD, DEADLINE, BWD); WAIT and BWD_WINDOW are not
```

### Reachability in WHERE

`TEMPORAL_REACHABLE(a, b, t0, t1)` is true when `b` can be reached from `a` within the time range. A
node always reaches itself. A fifth argument names the relationship table.

```cypher
MATCH (a:Account {id: 0}), (b:Account) WHERE TEMPORAL_REACHABLE(a, b, 0, 3) RETURN b.id ORDER BY b.id;
```

```output
b.id
0
1
2
3
```

### Intervals

When a relationship can be used during a period rather than at a moment, `INTERVAL` applies. A walker
arriving at time `τ` may wait, and leaves at `max(τ, start)` if that is before the end. `DURATION d`
adds a travel time, which is a constant or a property.

```cypher
CREATE NODE TABLE Stop(id INT64 PRIMARY KEY);
CREATE REL TABLE Link(FROM Stop TO Stop, vf INT64, vt INT64, d INT64, VALID TIME (vf, vt));
UNWIND [0, 1, 2] AS i CREATE (:Stop {id: i});
UNWIND [[0, 1, 1, 3], [1, 2, 0, 2], [1, 2, 5, 8], [0, 2, 6, 9]] AS e
MATCH (a:Stop {id: e[1]}), (b:Stop {id: e[2]}) CREATE (a)-[:Link {vf: e[3], vt: e[4], d: 1}]->(b);
```

```cypher
MATCH (:Stop {id: 0})-[e:Link* TEMPORAL INTERVAL FROM 2]->(b) RETURN b.id, ARRIVAL(e) AS arrival ORDER BY b.id;
```

```output
b.id,arrival
1,2
2,5
```

```cypher
MATCH (:Stop {id: 0})-[e:Link* TEMPORAL INTERVAL DURATION d FROM 0]->(b) RETURN b.id, ARRIVAL(e) AS arrival ORDER BY b.id;
```

```output
b.id,arrival
1,2
2,6
```

## Batches

Asking at many times, or from many starting points, is one execution rather than many.

```cypher
CREATE NODE TABLE Account(id INT64 PRIMARY KEY);
CREATE REL TABLE Transfer(FROM Account TO Account, ts INT64, amount INT64, EVENT TIME (ts));
UNWIND range(0, 4) AS i CREATE (:Account {id: i});
UNWIND [[0, 1, 1, 5], [0, 2, 4, 1], [1, 2, 2, 1], [1, 3, 5, 1], [2, 3, 3, 4],
        [2, 4, 6, 2], [3, 4, 7, 1], [3, 0, 8, 1], [4, 0, 2, 1]] AS e
MATCH (a:Account {id: e[1]}), (b:Account {id: e[2]}) CREATE (a)-[:Transfer {ts: e[3], amount: e[4]}]->(b);
```

### Snapshot sequences

`UNWIND` over times followed by `AT VALID TIME t` is a sequence of snapshots, answered together.

```cypher
CREATE NODE TABLE Member(name STRING PRIMARY KEY, vf INT64, vt INT64, VALID TIME (vf, vt));
CREATE (:Member {name: 'Alice', vf: 0, vt: NULL}), (:Member {name: 'Bob', vf: 0, vt: 8}),
       (:Member {name: 'Carol', vf: 3, vt: NULL});
```

```cypher
UNWIND [2, 5, 10] AS t MATCH (m:Member) AT VALID TIME t RETURN t, count(*) AS members ORDER BY t;
```

```output
t,members
2,2
5,3
10,2
```

### Table functions

The `T_*` functions take a batch of seeds, a list of structs or the path of a CSV file. The result has
a column `q`, the index of the seed each row belongs to. The first argument is a relationship table
with `EVENT TIME`, or a graph made by `PROJECT_TEMPORAL_GRAPH`. Each seed reaches itself, at its own
`t0` and in 0 hops. A restricted connection ([api.md](api.md)) takes the seeds as a list only.

```cypher
CALL T_REACH('Transfer', seeds := [{v: 0, t0: 0}, {v: 2, t0: 0}])
RETURN q, node.id AS v, arrival, hops ORDER BY q, v;
```

```output
q,v,arrival,hops
0,0,0,0
0,1,1,1
0,2,2,2
0,3,3,3
0,4,6,2
1,0,8,2
1,2,0,0
1,3,3,1
1,4,6,1
```

```cypher
CALL T_CYCLE('Transfer', seeds := [{v: 0, t0: 0, deadline: 10}], k := 4) RETURN q, return_time, hops;
```

```output
q,return_time,hops
0,8,3
```

`PROJECT_TEMPORAL_GRAPH` gives a time meaning to a property of an ordinary table, without changing the
table. A projection belongs to the database that defined it, every connection of that database sees it, and
`CALL DROP_TEMPORAL_GRAPH('name')` removes it:

```cypher
CREATE NODE TABLE Stop(id INT64 PRIMARY KEY);
CREATE REL TABLE Ride(FROM Stop TO Stop, at INT64);
UNWIND [0, 1, 2] AS i CREATE (:Stop {id: i});
MATCH (a:Stop {id: 0}), (b:Stop {id: 1}) CREATE (a)-[:Ride {at: 1}]->(b);
MATCH (a:Stop {id: 1}), (b:Stop {id: 2}) CREATE (a)-[:Ride {at: 5}]->(b);
```

```cypher
CALL PROJECT_TEMPORAL_GRAPH('Rides', ['Stop'], ['Ride'], 'at');
```

```output
name
Rides
```

```cypher
CALL T_REACH('Rides', seeds := [{v: 0, t0: 0}]) RETURN node.id AS v, arrival ORDER BY v;
```

```output
v,arrival
0,0
1,1
2,5
```

| Functions | Purpose |
|---|---|
| `T_KHOP`, `T_REACH`, `T_REACH_WAIT`, `T_EARLIEST`, `T_REACH_SERIES` | Reachability from each seed |
| `T_FASTEST`, `T_SHORTEST`, `T_WSHORTEST`, `T_PATHS`, `T_COUNT_PATHS`, `T_NEW_PATHS` | Paths from each seed |
| `T_CYCLE`, `T_TRIANGLES`, `T_MOTIFS` | Cycles and motifs |
| `T_SAMPLE_RECENT`, `T_WALK`, `T_ASOF`, `T_NODE2VEC`, `T_NEGATIVE_SAMPLES`, `T_DEGREE`, `T_COMMON_NEIGHBORS` | Sampling and features for temporal graph learning |
| `T_PAGERANK`, `T_CLOSENESS`, `T_BETWEENNESS`, `T_INFLUENCE` | Temporal centrality and influence |
| `T_SNAPSHOT_WCC`, `T_SNAPSHOT_SCC`, `T_SNAPSHOT_KCORE`, `T_SNAPSHOT_PAGERANK`, `T_SNAPSHOT_LOUVAIN` | A graph algorithm at each time of a list |
| `T_EVOLUTION`, `T_COMMUNITY_EVOLUTION` | Size, density and components, or communities, across a list of times |
| `CREATE_TEMPORAL_SHORTCUTS`, `DROP_TEMPORAL_SHORTCUTS` | The index that `T_EARLIEST` uses when one exists |
| `T_VALIDATE`, `T_GRAPH_STATS` | Checks and statistics of the time-ordered index |

### Prepared statements

`Connection::executeBatch` in C++, `creekdb_connection_execute_batch` in C and `execute_batch` in Python
run one prepared read-only statement for many parameter sets, against one snapshot, with a leading
column `q`. See [api.md](api.md).

### Streaming

The C++ header `creekdb/temporal_stream.h` appends batches of events, handles late events by watermark
and registers continuous queries, as described in [api.md](api.md).
