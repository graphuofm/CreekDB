# Cypher manual

This manual lists what CreekDB's Cypher supports today. Time-related syntax is in
[temporal.md](temporal.md); the client APIs are in [api.md](api.md).

Every example here runs in the test suite (`ctest -R '^Docs\.cypher'`), and its output is compared
with the text shown. The output is what `creekdb --mode csv` prints, so a NULL is an empty field. Each
`##` section starts from an empty database, and its examples run in order.

Statements end with `;`. Keywords and identifiers are case-insensitive. Comments are `// ...` and
`/* ... */`. Backticks quote identifiers: `` `my column` ``.

## Reading data

The examples in this section use this graph:

```cypher
CREATE NODE TABLE Person(name STRING PRIMARY KEY, age INT64);
CREATE NODE TABLE City(name STRING PRIMARY KEY, population INT64);
CREATE REL TABLE Knows(FROM Person TO Person, since INT64);
CREATE REL TABLE LivesIn(FROM Person TO City);
CREATE (:Person {name: 'Alice', age: 30}), (:Person {name: 'Bob', age: 25}),
       (:Person {name: 'Carol', age: 35}), (:Person {name: 'Dan'});
CREATE (:City {name: 'Oslo', population: 700000}), (:City {name: 'Lyon', population: 520000});
MATCH (a:Person {name: 'Alice'}), (b:Person {name: 'Bob'})   CREATE (a)-[:Knows {since: 2015}]->(b);
MATCH (a:Person {name: 'Alice'}), (b:Person {name: 'Carol'}) CREATE (a)-[:Knows {since: 2018}]->(b);
MATCH (a:Person {name: 'Bob'}),   (b:Person {name: 'Carol'}) CREATE (a)-[:Knows {since: 2020}]->(b);
MATCH (a:Person {name: 'Carol'}), (b:Person {name: 'Dan'})   CREATE (a)-[:Knows {since: 2021}]->(b);
MATCH (a:Person {name: 'Bob'}),   (b:Person {name: 'Dan'})   CREATE (a)-[:Knows {since: 2022}]->(b);
MATCH (p:Person), (c:City {name: 'Oslo'}) WHERE p.name IN ['Alice', 'Bob'] CREATE (p)-[:LivesIn]->(c);
MATCH (p:Person {name: 'Carol'}), (c:City {name: 'Lyon'}) CREATE (p)-[:LivesIn]->(c);
```

### MATCH and WHERE

A node pattern takes no label, one, or several: `:A:B` and `:A|B` both mean either. It can also give
property equalities, as in `{name: 'Bob'}`. `WHERE` takes any boolean expression.

Labels also combine with `&`, `!`, `%` (any label) and parentheses; `!` binds tightest, then `&`,
then `|`. Relationship patterns take the same expressions. A node belongs to one table, so `:A&B`
with two different tables matches nothing. `CREATE` and `MERGE` need one plain label.

```cypher
MATCH (p:Person) WHERE p.age > 26 RETURN p.name, p.age ORDER BY p.age;
```

```output
p.name,p.age
Alice,30
Carol,35
```

```cypher
MATCH (p:Person {name: 'Bob'}) RETURN p.age;
```

```output
p.age
25
```

```cypher
MATCH (x:Person:City) RETURN count(*) AS rows;
```

```output
rows
6
```

```cypher
MATCH (x:!City) RETURN count(*) AS rows;
```

```output
rows
4
```

```cypher
MATCH (x:Person&City) RETURN count(*) AS rows;
```

```output
rows
0
```

```cypher
MATCH (x) RETURN label(x) AS kind, count(*) AS rows ORDER BY kind;
```

```output
kind,rows
City,2
Person,4
```

Relationship patterns can be directed or undirected, can name several tables, and can leave out the
variable. Comma-separated patterns join on shared variables.

```cypher
MATCH (a:Person)-[k:Knows]->(b:Person) WHERE k.since >= 2021 RETURN a.name, b.name, k.since ORDER BY k.since;
```

```output
a.name,b.name,k.since
Carol,Dan,2021
Bob,Dan,2022
```

```cypher
MATCH (:Person {name: 'Carol'})-[:Knows]-(other) RETURN other.name ORDER BY other.name;
```

```output
other.name
Alice
Bob
Dan
```

```cypher
MATCH (:Person {name: 'Alice'})-[:Knows|LivesIn]->(x) RETURN x.name ORDER BY x.name;
```

```output
x.name
Bob
Carol
Oslo
```

```cypher
MATCH (a:Person)-[:LivesIn]->(c:City), (b:Person)-[:LivesIn]->(c) WHERE a.name < b.name
RETURN a.name, b.name, c.name;
```

```output
a.name,b.name,c.name
Alice,Bob,Oslo
```

### OPTIONAL MATCH

Rows with no match are kept, with NULLs:

```cypher
MATCH (p:Person) OPTIONAL MATCH (p)-[:LivesIn]->(c:City) RETURN p.name, c.name ORDER BY p.name;
```

```output
p.name,c.name
Alice,Oslo
Bob,Oslo
Carol,Lyon
Dan,
```

### RETURN and WITH

`RETURN` takes expressions with aliases, `*`, `n.*` and `DISTINCT`. Non-aggregated expressions next
to an aggregate are the grouping keys. `WITH` does the same in the middle of a query and can be
followed by `WHERE`.

```cypher
MATCH (p:Person)-[:LivesIn]->(c:City)
RETURN c.name, count(*) AS people, avg(p.age) AS mean_age, list_sort(collect(p.name)) AS names
ORDER BY c.name;
```

```output
c.name,people,mean_age,names
Lyon,1,35.0,[Carol]
Oslo,2,27.5,"[Alice, Bob]"
```

```cypher
MATCH (p:Person)
RETURN count(*) AS rows, count(p.age) AS ages, sum(p.age) AS total, min(p.age) AS low, max(p.age) AS high;
```

```output
rows,ages,total,low,high
4,3,90,25,35
```

```cypher
MATCH (p:Person)-[:LivesIn]->(c:City) RETURN DISTINCT c.name ORDER BY c.name;
```

```output
c.name
Lyon
Oslo
```

```cypher
MATCH (c:City {name: 'Oslo'}) RETURN c.*;
```

```output
c.name,c.population
Oslo,700000
```

```cypher
MATCH (a:Person)-[:Knows]->(b:Person) WITH a, count(*) AS friends WHERE friends > 1
RETURN a.name, friends ORDER BY a.name;
```

```output
a.name,friends
Alice,2
Bob,2
```

### ORDER BY, SKIP, LIMIT

Sort keys can be expressions. NULL sorts as the largest value: last with `ASC`, first with `DESC`.
`NULLS FIRST` or `NULLS LAST` after the direction says otherwise. Row order is only defined by `ORDER BY`.

```cypher
MATCH (p:Person) RETURN p.name, p.age ORDER BY p.age DESC;
```

```output
p.name,p.age
Dan,
Carol,35
Alice,30
Bob,25
```

```cypher
MATCH (p:Person) RETURN p.name, p.age ORDER BY p.age DESC NULLS LAST;
```

```output
p.name,p.age
Carol,35
Alice,30
Bob,25
Dan,
```

```cypher
MATCH (p:Person) RETURN p.name ORDER BY p.name SKIP 1 LIMIT 2;
```

```output
p.name
Bob
Carol
```

### UNION, INTERSECT, EXCEPT and UNWIND

`UNION` removes duplicates and `UNION ALL` keeps them. `INTERSECT` and `EXCEPT` work as in SQL: they compare
whole rows by position, NULLs and NaNs are equal, and only the `ALL` forms count duplicates. `INTERSECT` binds
tighter than the others, which go from left to right. The result has no order and takes the column names of
the first query; each query's own `ORDER BY` applies to that query.

```cypher
RETURN 1 AS x UNION RETURN 1 AS x;
```

```output
x
1
```

```cypher
RETURN 1 AS x UNION ALL RETURN 1 AS x;
```

```output
x
1
1
```

```cypher
UNWIND [1, 1, 2, 3] AS x RETURN x EXCEPT ALL UNWIND [1, 3] AS x RETURN x;
```

```output
x
1
2
```

```cypher
MATCH (p:Person)-[:LivesIn]->(:City {name: 'Oslo'}) RETURN p.name
INTERSECT
MATCH (p:Person)-[:Knows]->(:Person {name: 'Dan'}) RETURN p.name;
```

```output
p.name
Bob
```

`UNWIND` turns a list into rows. To filter them, write `WITH x WHERE ...` after it.

```cypher
UNWIND [1, 2, 3] AS x WITH x WHERE x > 1 RETURN x * 10 AS y ORDER BY y;
```

```output
y
20
30
```

### EXISTS and COUNT subqueries

They can nest and can read the variables of the outer query. Their body is a pattern; for a whole
query, see the next section.

```cypher
MATCH (p:Person) WHERE EXISTS { MATCH (p)-[:Knows]->(:Person {name: 'Carol'}) } RETURN p.name ORDER BY p.name;
```

```output
p.name
Alice
Bob
```

```cypher
MATCH (p:Person)
RETURN p.name, COUNT { MATCH (p)-[:Knows]->(o) } AS knows,
       COUNT { MATCH (p)-[:Knows]->()-[:LivesIn]->(c) RETURN DISTINCT c.name } AS cities
ORDER BY p.name;
```

```output
p.name,knows,cities
Alice,2,2
Bob,2,1
Carol,1,0
Dan,0,0
```

### VALUE, COLLECT and CTEs

`VALUE { query }` is one value. No rows give NULL, and more than one row for an outer row is an error.
`COLLECT { query }` is a list of the rows, with NULLs and in the order of the body's `ORDER BY`; no rows
give an empty list. The body is a whole query that returns one column and doesn't write. It can read the
outer query's variables anywhere, also after a `WITH`.

```cypher
MATCH (p:Person) WHERE p.age > VALUE { MATCH (o:Person) RETURN avg(o.age) } RETURN p.name;
```

```output
p.name
Carol
```

```cypher
MATCH (p:Person)
RETURN p.name, VALUE { MATCH (p)-[:Knows]->(o) RETURN max(o.age) } AS oldest_friend,
       VALUE { MATCH (p)-[:LivesIn]->(c) RETURN c.name } AS city,
       size(COLLECT { MATCH (p)-[:Knows]->(o) RETURN o.name }) AS friends
ORDER BY p.name;
```

```output
p.name,oldest_friend,city,friends
Alice,35,Oslo,2
Bob,35,Oslo,2
Carol,,Lyon,1
Dan,,,0
```

```cypher
MATCH (p:Person {name: 'Bob'}) RETURN COLLECT { MATCH (p)-[:Knows]->(o) RETURN o.age ORDER BY o.age DESC } AS ages;
```

```output
ages
"[, 35]"
```

```cypher
RETURN VALUE { MATCH (p:Person) RETURN p.name };
```

```error
Runtime error: A VALUE subquery returned more than one row.
```

`x IN COLLECT { query }` and `NOT x IN COLLECT { query }` run as joins, without building a list. They
answer as `x IN [list]` does: when `x` is not found and the set holds a NULL, the answer is NULL, and
a NULL `x` gives NULL unless the set is empty. `IN` binds tighter than arithmetic, so write
`(a + 1) IN COLLECT { ... }`.

```cypher
MATCH (p:Person)
RETURN p.name, p.age IN COLLECT { MATCH (o)-[:LivesIn]->(:City {name: 'Oslo'}) RETURN o.age } AS oslo_age
ORDER BY p.name;
```

```output
p.name,oslo_age
Alice,true
Bob,true
Carol,false
Dan,
```

```cypher
MATCH (p:Person) WHERE NOT p.name IN COLLECT { MATCH (:Person)-[:Knows]->(o) RETURN o.name } RETURN p.name;
```

```output
p.name
Alice
```

`WITH name AS { query }` at the start of a statement names a query, and `LOAD FROM name` reads it, any
number of times. The named query runs once, and its result spills to host memory when it doesn't fit
on the device. A later named query can read an earlier one. Its columns are the names its `RETURN`
gives, and they come into scope like those of a file. To read one twice in the same query, rename the
first read's columns with `WITH`. Named queries are not recursive: use variable-length patterns.

```cypher
WITH friends AS { MATCH (p:Person)-[:Knows]->(o) RETURN p.name AS name, count(*) AS n },
     most AS { LOAD FROM friends RETURN max(n) AS top }
LOAD FROM most
LOAD FROM friends WHERE n = top
RETURN name ORDER BY name;
```

```output
name
Alice
Bob
```

### Variable-length patterns and paths

`*min..max` repeats a relationship. A missing upper bound uses the `var_length_extend_max_depth`
setting (default 30). The semantics are `WALK` (default), `TRAIL` (no repeated relationship) and
`ACYCLIC` (no repeated node); `recursive_pattern_semantic` changes the default.

```cypher
MATCH (:Person {name: 'Alice'})-[:Knows*1..2]->(b) RETURN b.name, count(*) AS paths ORDER BY b.name;
```

```output
b.name,paths
Bob,1
Carol,2
Dan,2
```

```cypher
MATCH (:Person {name: 'Dan'})-[:Knows* WALK 2..2]-(b) RETURN b.name, count(*) AS paths ORDER BY b.name;
```

```output
b.name,paths
Alice,2
Bob,1
Carol,1
Dan,2
```

```cypher
MATCH (:Person {name: 'Dan'})-[:Knows* TRAIL 2..2]-(b) RETURN b.name, count(*) AS paths ORDER BY b.name;
```

```output
b.name,paths
Alice,2
Bob,1
Carol,1
```

A filter on the steps goes in `(r, n | WHERE ...)`, where `r` is the relationship and `n` the node
of each step:

```cypher
MATCH (:Person {name: 'Alice'})-[:Knows*1..2 (r, n | WHERE r.since < 2020)]->(b) RETURN b.name ORDER BY b.name;
```

```output
b.name
Bob
Carol
```

A second part, `(r, n | WHERE ... | {r.since}, {n.name})`, keeps only those properties of the
intermediate steps:

```cypher
MATCH p = (:Person {name: 'Alice'})-[:Knows*1..1 (r, n | WHERE r.since > 2016 | {r.since}, {n.name})]->(b)
RETURN properties(rels(p), 'since') AS since, b.name;
```

```output
since,b.name
[2018],Carol
```

A path can be named and returned, or taken apart with `nodes`, `rels`, `properties`, `length`,
`is_trail` and `is_acyclic`:

```cypher
MATCH p = (:Person {name: 'Alice'})-[:Knows*2..2]->(:Person {name: 'Dan'})
RETURN [n IN nodes(p) | n.name] AS names, properties(rels(p), 'since') AS since, length(p) AS hops
ORDER BY names;
```

```output
names,since,hops
"[Alice, Bob, Dan]","[2015, 2022]",2
"[Alice, Carol, Dan]","[2018, 2021]",2
```

### Quantified path patterns

`((a)-[r:Knows]->(b) WHERE r.since > 2016){1,3}` repeats one hop. The quantifier is `{m,n}`, `{m,}`,
`{,n}`, `{n}`, `+` (one or more) or `*` (zero or more). The condition must hold at every hop. It can
read the relationship and both ends of the hop, but nothing from outside the parentheses.

Nodes can stand on either side, as in `(x)((a)-[r]->(b)){1,3}(y)`: the first hop then starts at `x`
and the last one ends at `y`. A node left out is any node. After the pattern, `a`, `b` and `r` are
lists: the left end, the right end and the relationship of each hop. Paths are matched as `*` paths
are: as walks unless `recursive_pattern_semantic` says otherwise, and a missing upper bound is
`var_length_extend_max_depth`.

```cypher
MATCH (x:Person {name: 'Alice'})((a)-[r:Knows]->(b) WHERE r.since > 2016 AND b.age > a.age){1,2}(y)
RETURN y.name, [n IN a | n.name] AS via, [t IN r | t.since] AS since;
```

```output
y.name,via,since
Carol,[Alice],[2018]
```

The hop can hold only one relationship: `((a)-->(b)-->(c)){2}` is an error. With zero hops, `x` and
`y` are the same node, from a table the relationship connects (as with `*0..n`).

### Shortest paths

`SHORTEST` returns one shortest path per pair of end nodes, and `ALL SHORTEST` returns them all.
`WSHORTEST(prop)` and `ALL WSHORTEST(prop)` minimize the sum of a property, which `cost(e)` returns.

```cypher
MATCH p = (:Person {name: 'Alice'})-[:Knows* SHORTEST 1..5]->(:Person {name: 'Dan'}) RETURN length(p) AS hops;
```

```output
hops
2
```

```cypher
MATCH p = (:Person {name: 'Alice'})-[:Knows* ALL SHORTEST 1..5]->(:Person {name: 'Dan'})
RETURN length(p) AS hops, count(*) AS paths;
```

```output
hops,paths
2,2
```

```cypher
MATCH (:Person {name: 'Alice'})-[k:Knows* WSHORTEST(since) 1..5]->(:Person {name: 'Dan'}) RETURN cost(k) AS total;
```

```output
total
4037.0
```

### CALL table functions

`CALL f(...)` runs a table function. `WHERE` and `RETURN` can follow it. `YIELD`, when written, must
list every output column; it can rename them.

```cypher
CALL SHOW_TABLES() RETURN name, type ORDER BY name;
```

```output
name,type
City,NODE
Knows,REL
LivesIn,REL
Person,NODE
```

```cypher
CALL TABLE_INFO('Person')
YIELD `property id` AS id, name AS property, type AS kind, `default expression` AS dflt, `primary key` AS pk
RETURN property, kind, pk ORDER BY id;
```

```output
property,kind,pk
name,STRING,true
age,INT64,false
```

Other catalog functions: `SHOW_CONNECTION`, `SHOW_SEQUENCES`, `SHOW_MACROS`, `SHOW_FUNCTIONS`,
`SHOW_INDEXES`, `SHOW_CONSTRAINTS`, `SHOW_WARNINGS`, `CLEAR_WARNINGS`, `CATALOG_VERSION`, `DB_VERSION`,
`CURRENT_SETTING`, `STORAGE_INFO`, `STATS_INFO`, `FSM_INFO`, `FILE_INFO`, `BM_INFO`,
`SHOW_ATTACHED_DATABASES`, `SHOW_LOADED_EXTENSIONS`, `SHOW_OFFICIAL_EXTENSIONS`, `SHOW_ISSUES` and
`CLEAR_ISSUES`.

`QUERY_HISTORY` lists the database's latest statements with their times, rows and errors, and whether
they were slow (see `slow_query_threshold_ms`); `CLEAR_QUERY_HISTORY` empties it. `SHOW_PLAN_CACHE`
lists the statements of the plan cache: how often the cached plan was used, how often a plan was
made, how often it was made again because new parameter values changed a range estimate, and why a
statement is not cached. `CLEAR_PLAN_CACHE` empties it.

### CALL subqueries

`CALL { query }` runs a whole query for every incoming row. Its result rows are joined to the row they
came from, so an incoming row with no result is dropped. `CALL (a, b) { query }` lists the outer
variables the body can read, `CALL (*)` means all of them, and without the parentheses it reads none.
A `WITH a` as the body's first clause does not import `a`. Every column the body returns needs a name
(`AS`), and a node it returns is a node variable after the call.

```cypher
MATCH (p:Person)
CALL (p) { MATCH (p)-[:Knows]->(f:Person) RETURN count(f) AS friends }
RETURN p.name, friends ORDER BY p.name;
```

```output
p.name,friends
Alice,2
Bob,2
Carol,1
Dan,0
```

```cypher
MATCH (p:Person) WHERE p.name <> 'Dan'
CALL (p) { MATCH (p)-[:Knows]->(f:Person) RETURN f.name AS friend ORDER BY f.age LIMIT 1 }
RETURN p.name, friend ORDER BY p.name;
```

```output
p.name,friend
Alice,Bob
Bob,Carol
Carol,Dan
```

A query can end with a `CALL` subquery, and then returns what the subquery returns. The body can write.
Without a `RETURN`, the incoming rows go on as they were. A body that writes runs once per row, also
for equal rows. The whole statement still runs in one transaction, and reads in the body see the
database as it was before this clause.

```cypher
CREATE NODE TABLE Note(id INT64 PRIMARY KEY, who STRING);
```

```cypher
MATCH (p:Person) WHERE p.age > 26 CALL (p) { CREATE (n:Note {id: p.age, who: p.name}) RETURN n.id AS note } RETURN p.name, note ORDER BY note;
```

```output
p.name,note
Alice,30
Carol,35
```

`IN TRANSACTIONS [OF n ROWS]` (1000 by default) commits after every n rows, so that a long load or
delete does not hold one big transaction. The clauses before the `CALL` only read, from one snapshot.
After it, only `WITH`, `RETURN` and clauses that read can follow, and they see a new snapshot. If a
batch of rows fails, the statement fails and the earlier batches stay committed. It cannot run inside
`BEGIN TRANSACTION` or through `executeBatch`.

```cypher
UNWIND range(1, 10) AS i CALL (i) { CREATE (:Note {id: 100 + i, who: 'batch'}) } IN TRANSACTIONS OF 4 ROWS;
```

```cypher
MATCH (n:Note {who: 'batch'}) RETURN count(*) AS made;
```

```output
made
10
```

### Parameters

`$name` is a parameter. Parameters are bound through a prepared statement in the client APIs; see
[api.md](api.md). The shell has no way to set them.

### HINT, EXPLAIN and PROFILE

`HINT` fixes the join order of a `MATCH`, whose nodes and relationships must all be named. `EXPLAIN`
prints the plan without running it. `PROFILE` runs the query and prints the plan with measurements.
The plan text is for people and can change between versions.

```cypher
MATCH (a:Person)-[l:LivesIn]->(c:City) HINT (a JOIN l) JOIN c RETURN count(*) AS rows;
```

```output
rows
3
```

```cypher
EXPLAIN MATCH (p:Person) WHERE p.age > 26 RETURN p.name;
```

```sample
physical plan
Projection#0 [p.name AS _c0] {GPU} est=1 ...
  ScanTable#1 [p:Person: ...] {GPU} est=1 ...
```

## Window functions

A window function computes a value for each row from the rows around it. Unlike an aggregate, it keeps
every row. Write it as `f(...) OVER (PARTITION BY ... ORDER BY ... frame)`, in a `RETURN` or `WITH` item
or in their `ORDER BY`. All three parts are optional.

```cypher
CREATE NODE TABLE Tx(id INT64 PRIMARY KEY, acct STRING, amount INT64, at TIMESTAMP);
CREATE (:Tx {id: 1, acct: 'a', amount: 10, at: TIMESTAMP '2026-01-01 09:00:00'}),
       (:Tx {id: 2, acct: 'a', amount: 30, at: TIMESTAMP '2026-01-02 09:00:00'}),
       (:Tx {id: 3, acct: 'a', amount: 30, at: TIMESTAMP '2026-01-04 09:00:00'}),
       (:Tx {id: 4, acct: 'b', amount: 5,  at: TIMESTAMP '2026-01-01 12:00:00'}),
       (:Tx {id: 5, acct: 'b',             at: TIMESTAMP '2026-01-03 12:00:00'});
```

| Kind | Functions |
|---|---|
| Ranking | `row_number()`, `rank()`, `dense_rank()`, `percent_rank()`, `cume_dist()`, `ntile(n)` |
| Value | `lag(x [, offset [, default]])`, `lead(x [, offset [, default]])`, `first_value(x)`, `last_value(x)`, `nth_value(x, n)` |
| Aggregate | `sum(x)`, `avg(x)`, `min(x)`, `max(x)`, `count(x)`, `count(*)` |

The previous transaction of each account, the running total, and the rank within the account:

```cypher
MATCH (t:Tx)
RETURN t.id,
       lag(t.amount) OVER (PARTITION BY t.acct ORDER BY t.at) AS previous,
       sum(t.amount) OVER (PARTITION BY t.acct ORDER BY t.at) AS total,
       rank() OVER (PARTITION BY t.acct ORDER BY t.amount DESC) AS place
ORDER BY t.id;
```

```output
t.id,previous,total,place
1,,10,3
2,10,40,1
3,30,70,1
4,,5,2
5,5,5,1
```

NULL is the largest value, as in `ORDER BY`: it sorts last when ascending and first when descending,
which is why transaction 5 ranks first in its account. `NULLS FIRST` and `NULLS LAST` work here too.
NULL partition keys form one partition. Rows that are equal on the `ORDER BY` keys are peers: they get
the same rank. Without `ORDER BY`, all rows of a partition are peers, and functions that number rows
follow the order the rows arrive in. With `ORDER BY`, the remaining ties are broken by the other
columns, so results don't depend on chunking or batching.

A frame says which rows an aggregate, `first_value`, `last_value` or `nth_value` looks at. `ROWS`
counts rows, `GROUPS` counts groups of peers, and `RANGE` measures the distance in the `ORDER BY` key,
which can be a number, or a `DATE` or `TIMESTAMP` with an `INTERVAL`. Bounds are `UNBOUNDED PRECEDING`,
`n PRECEDING`, `CURRENT ROW`, `n FOLLOWING` and `UNBOUNDED FOLLOWING`, where `n` is a constant or a
parameter. `ROWS 2 PRECEDING` means `ROWS BETWEEN 2 PRECEDING AND CURRENT ROW`. As in SQL, the default
frame is `RANGE BETWEEN UNBOUNDED PRECEDING AND CURRENT ROW` with `ORDER BY`, which reaches the last
peer, and the whole partition without. `EXCLUDE` is not supported.

```cypher
MATCH (t:Tx)
RETURN t.id,
       sum(t.amount) OVER (ORDER BY t.id ROWS BETWEEN 1 PRECEDING AND 1 FOLLOWING) AS nearby,
       count(*) OVER (ORDER BY t.at RANGE BETWEEN INTERVAL('1 day') PRECEDING AND CURRENT ROW) AS last_day
ORDER BY t.id;
```

```output
t.id,nearby,last_day
1,40,1
2,70,3
3,65,2
4,35,2
5,5,1
```

Windowed `SUM` follows the rules of the aggregate: integers are exact, and a frame whose sum leaves
`INT64` is an error. A window over a whole partition gives the same bits as `GROUP BY`.

A `WINDOW` clause after the items of a `RETURN` or `WITH` names windows for that clause. `OVER w` uses one as
it is. `OVER (w ORDER BY ...)` and `v AS (w ...)` build on one, as in SQL: they can add a frame, and an
`ORDER BY` if `w` has none; they cannot change its `PARTITION BY`, and `w` itself must not have a frame.

```cypher
MATCH (t:Tx)
RETURN t.id, rank() OVER w AS place, sum(t.amount) OVER (w ROWS 1 PRECEDING) AS last_two
WINDOW w AS (PARTITION BY t.acct ORDER BY t.id)
ORDER BY t.id;
```

```output
t.id,place,last_two
1,1,10
2,2,40
3,3,60
4,1,5
5,2,5
```

A window function can read the aggregates of its clause, and a later clause can filter on its result:

```cypher
MATCH (t:Tx) RETURN t.acct AS acct, sum(t.amount) AS total, rank() OVER (ORDER BY sum(t.amount) DESC) AS place ORDER BY place;
```

```output
acct,total,place
a,70,1
b,5,2
```

```cypher
MATCH (t:Tx) WITH t, row_number() OVER (PARTITION BY t.acct ORDER BY t.at DESC) AS n WHERE n = 1 RETURN t.id ORDER BY t.id;
```

```output
t.id
3
5
```

In `executeBatch` ([api.md](api.md)) each parameter set is its own partition. Under `SEQUENCED`
([temporal.md](temporal.md)) each instant is its own partition, so the result at any instant is that
of the query `AT VALID TIME` that instant. Input that doesn't fit on the device spills to host memory.

`OVER`, `PARTITION`, `ROWS`, `RANGE`, `PRECEDING` and `FOLLOWING` are not reserved: they can still be names.
A window function can't appear in `WHERE`, in an aggregate's argument or in another window function:

```cypher
MATCH (t:Tx) WHERE rank() OVER (ORDER BY t.id) = 1 RETURN t.id;
```

```error
Binder error: Window functions are only allowed in RETURN and WITH items and in their ORDER BY.
```

Not implemented: `DISTINCT` in window functions, `COLLECT` and the other aggregates that the table
above does not list, and `EXCLUDE` in a frame.

## Expressions and functions

`CALL SHOW_FUNCTIONS()` lists every function. Most have the usual names: `upper`, `substring`,
`list_sort`, `abs`, `date_part`, and so on.

### Arithmetic and NULL

Integer division truncates. `^` returns a DOUBLE. A comparison with NULL returns NULL, and `AND`,
`OR`, `NOT` use three-valued logic.

```cypher
RETURN 7 / 2 AS a, 7 % 2 AS b, 2 ^ 10 AS c, 7.0 / 2 AS d, 5! AS e, 6 & 3 AS f, 6 | 3 AS g, 1 << 4 AS h;
```

```output
a,b,c,d,e,f,g,h
3,1,1024.0,3.5,120,2,7,16
```

```cypher
RETURN (NULL = NULL) IS NULL AS a, true OR NULL AS b, false AND NULL AS c, coalesce(NULL, 3) AS d;
```

```output
a,b,c,d
true,true,false,3
```

### Strings

`STARTS WITH`, `ENDS WITH`, `CONTAINS` and `=~` (a regular expression that must match the whole
string) are operators. Indexes start at 1. A character is a Unicode code point. A backslash in a
literal stands for the next character, so `'a\nb'` is `anb`, not a line break.

```cypher
RETURN upper('abc') AS u, 'abc' STARTS WITH 'a' AS s, 'abc' CONTAINS 'z' AS c, 'abc' =~ 'a.*' AS r,
       'abc' =~ 'b' AS r2, substring('hello', 2, 3) AS sub, concat('a', 'b') AS j, 'a\nb' AS esc;
```

```output
u,s,c,r,r2,sub,j,esc
ABC,true,false,true,false,ell,ab,anb
```

### Lists, structs and maps

List indexes start at 1. `[a:b]` includes both ends.

```cypher
RETURN [1, 2] + [3] AS joined, [10, 20, 30][2] AS item, [10, 20, 30][1:2] AS part, 2 IN [1, 2] AS has, size([1, 2]) AS n;
```

```output
joined,item,part,has,n
"[1, 2, 3]",20,"[10, 20]",true,2
```

```cypher
RETURN [x IN [1, 2, 3] WHERE x > 1 | x * 2] AS comprehension,
       any(x IN [1, 2] WHERE x > 1) AS some, all(x IN [1, 2] WHERE x > 1) AS every,
       none(x IN [1, 2] WHERE x > 5) AS nothing, single(x IN [1, 2] WHERE x > 1) AS one;
```

```output
comprehension,some,every,nothing,one
"[4, 6]",true,false,true,true
```

```cypher
RETURN list_transform([1, 2], x -> x + 1) AS t, list_filter([1, 2, 3], x -> x > 1) AS f,
       list_reduce([1, 2, 3], (a, b) -> a + b) AS r;
```

```output
t,f,r
"[2, 3]","[2, 3]",6
```

```cypher
RETURN {a: 1, b: 'x'}.b AS field, map(['k'], [7]) AS m, map_extract(map(['k'], [7]), 'k') AS v;
```

```output
field,m,v
x,{k=7},[7]
```

### CASE and CAST

```cypher
UNWIND [20, 30, NULL] AS age
RETURN age, CASE WHEN age IS NULL THEN 'unknown' WHEN age > 25 THEN 'older' ELSE 'younger' END AS band ORDER BY age;
```

```output
age,band
20,younger
30,older
,unknown
```

```cypher
RETURN CAST('12' AS INT64) + 1 AS a, CAST(1.5 AS STRING) AS b, to_double(2) AS c, CAST(3.7 AS INT64) AS d;
```

```output
a,b,c,d
13,1.5,2.0,4
```

### Dates and times

```cypher
RETURN date('2024-03-15') + INTERVAL('1 day') AS next_day,
       date_trunc('month', date('2024-03-15')) AS month_start,
       date_part('year', date('2024-03-15')) AS year,
       timestamp('2024-03-15 10:30:00') - timestamp('2024-03-15 10:00:00') AS gap,
       date('2024-03-15') - date('2024-03-01') AS days;
```

```output
next_day,month_start,year,gap,days
2024-03-16,2024-03-01,2024,00:30:00,14
```

### Types

| Type | Notes |
|---|---|
| `INT8` to `INT128`, `UINT8` to `UINT128` | Integers. `SERIAL` is an auto-numbered `INT64`. |
| `FLOAT`, `DOUBLE`, `DECIMAL(p, s)` | `DECIMAL` is exact, up to 38 digits. |
| `BOOL`, `STRING`, `BLOB`, `UUID` | |
| `DATE`, `TIMESTAMP`, `TIMESTAMP_SEC`, `TIMESTAMP_MS`, `TIMESTAMP_NS`, `TIMESTAMP_TZ`, `INTERVAL` | |
| `PERIOD` | A half-open time range; see [temporal.md](temporal.md). |
| `T[]`, `T[n]`, `STRUCT(a T, ...)`, `MAP(K, V)`, `UNION(a T, ...)` | Lists, fixed arrays and other nested types. |
| `NODE`, `REL`, `PATH`, `INTERNAL_ID` | Graph values, returned by queries. They cannot be columns. |
| `JSON` | A JSON document, kept as written. |

```cypher
RETURN typeof(1) AS a, typeof(1.5) AS b, typeof([1]) AS c, typeof({x: 1}) AS d, typeof(date('2024-01-01')) AS e;
```

```output
a,b,c,d,e
INT64,DOUBLE,INT64[],STRUCT(x INT64),DATE
```

## Writing data

```cypher
CREATE NODE TABLE Person(name STRING PRIMARY KEY, age INT64 DEFAULT 18, city STRING);
CREATE REL TABLE Knows(FROM Person TO Person, since INT64);
```

### CREATE

Properties left out take their default, or NULL.

```cypher
CREATE (:Person {name: 'Alice', age: 30}), (:Person {name: 'Bob'});
MATCH (a:Person {name: 'Alice'}), (b:Person {name: 'Bob'}) CREATE (a)-[:Knows {since: 2020}]->(b);
CREATE (:Person {name: 'Carol'})-[:Knows {since: 2021}]->(:Person {name: 'Dan'});
```

```cypher
MATCH (a:Person)-[k:Knows]->(b) RETURN a.name, a.age, b.name, k.since ORDER BY a.name;
```

```output
a.name,a.age,b.name,k.since
Alice,30,Bob,2020
Carol,18,Dan,2021
```

### MERGE

`MERGE` matches the whole pattern or creates it. `ON CREATE SET` and `ON MATCH SET` apply to the
case that happened.

```cypher
MERGE (p:Person {name: 'Erin'}) ON CREATE SET p.age = 40 ON MATCH SET p.age = p.age + 1;
MERGE (p:Person {name: 'Erin'}) ON CREATE SET p.age = 40 ON MATCH SET p.age = p.age + 1;
```

```cypher
MATCH (p:Person {name: 'Erin'}) RETURN p.age;
```

```output
p.age
41
```

When several input rows of one `MERGE` have the same key, the first creates and the rest match.
`SET` expressions in that `MERGE` read the values from before the statement, so they don't accumulate
from row to row; a row that matches a node created by an earlier row reads what `ON CREATE SET` wrote:

```cypher
UNWIND ['Erin', 'Erin', 'Erin'] AS n MERGE (p:Person {name: n}) ON MATCH SET p.age = p.age + 1;
```

```cypher
MATCH (p:Person {name: 'Erin'}) RETURN p.age;
```

```output
p.age
42
```

### FOREACH

`FOREACH (x IN list | clauses)` runs updating clauses (`CREATE`, `MERGE`, `SET`, `DELETE`, `REMOVE`,
another `FOREACH`) for every element of the list, on every row. The rows go on as they were, with what
`SET` changed; `x` and what the clauses bind are not visible after it. A NULL or empty list does
nothing. Over `nodes(p)` and `rels(p)` the variable is a node or a relationship, so `SET` works on it.

```cypher
CREATE NODE TABLE Tag(name STRING PRIMARY KEY, n INT64);
FOREACH (x IN ['red', 'blue'] | CREATE (:Tag {name: x, n: size(x)}));
```

```cypher
MATCH (t:Tag) FOREACH (i IN [t.n * 2] | SET t.n = i) RETURN t.name, t.n ORDER BY t.name;
```

```output
t.name,t.n
blue,8
red,6
```

All elements of a list are written together, as with `UNWIND`: a clause that reads what it sets sees
the value from before the `FOREACH`, not the one the previous element wrote.

### SET and REMOVE

`SET` also accepts `p += {...}` (update the listed properties) and `p = {...}` (set the listed
properties and clear the rest; the primary key stays and can't be listed). `REMOVE p.x` sets a
property to NULL. A write can be followed by `RETURN`, which sees the new values. The items of one
`SET` apply in order, each reading what the ones before it wrote:
`SET p.age = p.age + 1, p.age = p.age * 2` does both.

```cypher
MATCH (p:Person {name: 'Bob'}) SET p.age = 26, p.city = 'Oslo' RETURN p.age, p.city;
```

```output
p.age,p.city
26,Oslo
```

```cypher
MATCH (p:Person {name: 'Bob'}) SET p += {age: 27} REMOVE p.city RETURN p.age, p.city IS NULL AS no_city;
```

```output
p.age,no_city
27,true
```

```cypher
MATCH (p:Person {name: 'Alice'}) SET p.city = 'Lyon';
MATCH (p:Person {name: 'Alice'}) SET p = {age: 31} RETURN p.*;
```

```output
p.name,p.age,p.city
Alice,31,
```

### DELETE

`DELETE` removes relationships, and removes nodes that have no relationships. `DETACH DELETE` also
removes the node's relationships.

```cypher
MATCH (p:Person {name: 'Carol'}) DELETE p;
```

```error
Runtime error: Node(nodeOffset: 2) has connected edges in table Knows in the fwd direction, which cannot be deleted. Please delete the edges first or try DETACH DELETE.
```

```cypher
MATCH (:Person {name: 'Alice'})-[k:Knows]->() DELETE k;
MATCH (p:Person {name: 'Alice'}) DELETE p;
MATCH (p:Person {name: 'Carol'}) DETACH DELETE p;
```

```cypher
MATCH (p:Person) RETURN p.name ORDER BY p.name;
```

```output
p.name
Bob
Dan
Erin
```

### COPY FROM

`COPY` bulk-loads a table from CSV, Parquet, NPY or JSON files, a query, or a table registered by a
client. A relationship table's file starts with the FROM and TO keys. The file type comes from the
extension (`FILE_FORMAT` overrides it), and paths can use the wildcards `*`, `?`, `[abc]`, `[a-z]`.

CSV options: `HEADER`, `DELIM`, `QUOTE`, `ESCAPE`, `SKIP`, `IGNORE_ERRORS`, `NULL_STRINGS`,
`auto_detect`, `sample_size`. For a relationship table with several FROM-TO pairs, `from` and `to`
pick the pair.

```shell
cat > cities.csv <<'CSV'
name,population
Oslo,700000
Lyon,520000
Bergen,many
CSV
```

```cypher
CREATE NODE TABLE City(name STRING PRIMARY KEY, population INT64);
COPY City FROM 'cities.csv' (HEADER=true, IGNORE_ERRORS=true);
```

```cypher
MATCH (c:City) RETURN c.name ORDER BY c.name;
```

```output
c.name
Lyon
Oslo
```

Rows rejected by `IGNORE_ERRORS` are listed by `SHOW_WARNINGS` until `CLEAR_WARNINGS` runs:

```cypher
CALL SHOW_WARNINGS() RETURN line_number;
```

```output
line_number
4
```

```cypher
COPY City FROM (UNWIND ['Rome', 'Riga'] AS n RETURN n, 1000);
MATCH (c:City) RETURN count(*) AS cities;
```

```output
result
2 tuples have been copied to the City table.
cities
4
```

### COPY TO and LOAD FROM

`COPY (query) TO 'file'` writes CSV, Parquet or JSON. `LOAD FROM` reads a file (or a registered
client table) as a query input without importing it; `WITH HEADERS (name TYPE, ...)` sets column
names and types.

`CALL INFER_SCHEMA('file', options...)` lists the columns of a CSV, JSON or Parquet file with the type a table
column should get (`column_type`: integers widened to INT64, FLOAT to DOUBLE, DECIMAL to 18 digits) and the
type the reader infers from a sample (`file_type`: CSV the first `sample_size` rows, JSON lines the first 4 MB,
Parquet its footer). `CALL INFER_CREATE('file', 'Table', primary_key := 'col')` returns the CREATE NODE TABLE
statement (the first column is the key unless named); with `from := 'A', to := 'B'` a CREATE REL TABLE whose
endpoints are the file's first two columns. `CREATE NODE TABLE T AS LOAD FROM 'file' RETURN *` creates and fills a
table in one step, with the reader's types.

```cypher
COPY (MATCH (c:City) WHERE c.population > 5000 RETURN c.name AS name, c.population AS pop ORDER BY name)
TO 'big.parquet';
LOAD FROM 'big.parquet' RETURN name, pop ORDER BY pop;
```

```output
name,pop
Lyon,520000
Oslo,700000
```

```cypher
COPY (RETURN 1 AS a, 'x' AS b) TO 'one.json';
COPY (RETURN 2 AS a, 'y' AS b) TO 'two.csv' (HEADER=true);
LOAD FROM 'one.json' RETURN *;
LOAD FROM 'two.csv' (HEADER=true) RETURN *;
```

```output
a,b
1,x
a,b
2,y
```

```cypher
LOAD WITH HEADERS (city STRING, people INT64) FROM 'cities.csv' (HEADER=true, IGNORE_ERRORS=true)
WHERE people > 600000 RETURN city;
```

```output
city
Oslo
```

## Schema

### Node and relationship tables

Every node table has a primary key. `SERIAL` numbers rows automatically. A relationship table can
connect several table pairs, and takes a multiplicity: `ONE_ONE`, `ONE_MANY`, `MANY_ONE` or
`MANY_MANY` (the default).

```cypher
CREATE NODE TABLE IF NOT EXISTS Item(id SERIAL PRIMARY KEY, title STRING, tags STRING[], price DECIMAL(10, 2) DEFAULT 9.99);
CREATE NODE TABLE Shop(name STRING, PRIMARY KEY(name));
CREATE NODE TABLE Person(name STRING PRIMARY KEY);
CREATE REL TABLE Sells(FROM Shop TO Item, MANY_MANY);
CREATE REL TABLE Likes(FROM Person TO Item, FROM Person TO Shop, score INT64);
CREATE (:Item {title: 'pen'}), (:Item {title: 'ink', tags: ['blue'], price: 4.50});
```

```cypher
MATCH (i:Item) RETURN i.id, i.title, i.tags, i.price ORDER BY i.id;
```

```output
i.id,i.title,i.tags,i.price
0,pen,,9.99
1,ink,[blue],4.50
```

```cypher
CALL SHOW_CONNECTION('Likes') RETURN `source table name`, `destination table name` ORDER BY `destination table name`;
```

```output
source table name,destination table name
Person,Item
Person,Shop
```

`CREATE NODE TABLE T AS <query>` creates a table from a query. The first column is the primary key.

```cypher
CREATE NODE TABLE Cheap AS MATCH (i:Item) WHERE i.price < 5 RETURN i.title AS title, i.price AS price;
```

```cypher
MATCH (c:Cheap) RETURN c.title;
```

```output
c.title
ink
```

A primary key can have several columns, `PRIMARY KEY(a, b)`. Rows are unique on all of them together,
and none can be NULL. `CREATE` and `MERGE` need them all. A relationship file has as many columns per
end as that end's key has, in the key's order, before the properties. Key columns cannot be floats.
A table with time clauses ([temporal.md](temporal.md)) needs a key of one column, and a relationship
table with time clauses cannot connect node tables whose keys have several columns. A condition on
the key columns scans the table as any other condition does; the key's index keeps the rows unique
and finds the end nodes in `COPY`.

```cypher
CREATE NODE TABLE Seat(row INT64, letter STRING, passenger STRING, PRIMARY KEY(row, letter));
CREATE (:Seat {row: 1, letter: 'A', passenger: 'Ann'}), (:Seat {row: 1, letter: 'B', passenger: 'Ben'});
```

```cypher
CREATE (:Seat {row: 1, letter: 'B', passenger: 'Bea'});
```

```error
Runtime error: Found duplicated primary key value (1, B), which violates the uniqueness constraint of the primary key column.
```

```cypher
MERGE (s:Seat {row: 1, letter: 'B'}) SET s.passenger = 'Bea' RETURN s.row, s.letter, s.passenger;
```

```output
s.row,s.letter,s.passenger
1,B,Bea
```

### ALTER, COMMENT, DROP

```cypher
ALTER TABLE Item ADD stock INT64 DEFAULT 0;
ALTER TABLE Item RENAME title TO name;
ALTER TABLE Item DROP tags;
ALTER TABLE Cheap RENAME TO Bargain;
ALTER TABLE Likes ADD FROM Shop TO Item;
ALTER TABLE Likes DROP FROM Shop TO Item;
COMMENT ON TABLE Item IS 'things for sale';
DROP TABLE Bargain;
DROP TABLE IF EXISTS NoSuchTable;
```

```cypher
CALL SHOW_TABLES() WHERE name = 'Item' RETURN comment;
```

```output
comment
things for sale
```

```cypher
MATCH (i:Item) RETURN i.* ORDER BY i.id;
```

```output
i.id,i.name,i.price,i.stock
0,pen,9.99,0
1,ink,4.50,0
```

### Sequences, types and macros

```cypher
CREATE SEQUENCE ticket START WITH 100 INCREMENT BY 10;
CREATE TYPE Point AS STRUCT(x INT64, y INT64);
CREATE MACRO double_it(v, extra := 0) AS v * 2 + extra;
```

```cypher
RETURN nextval('ticket') AS a;
RETURN nextval('ticket') AS b;
RETURN currval('ticket') AS c;
```

```output
a
100
b
110
c
110
```

```cypher
RETURN CAST({x: 1, y: 2} AS Point).y AS y, double_it(4) AS a, double_it(4, 1) AS b;
```

```output
y,a,b
2,8,9
```

### Indexes and constraints

`CREATE INDEX [name] FOR (n:T) ON (n.a [, n.b ...])` keeps the rows of a table sorted by those
properties, on the GPU. The index is up to date after every write and is saved with checkpoints.
`FOR ()-[r:R]-() ON (r.p)` does the same for relationship properties. The planner uses an index for
conditions that compare its properties with constants or parameters: equality on all of them, or
equality on all but the last and a range on that one. Rows with a NULL in any of the properties are
not in the index. A range that keeps much of the table is scanned instead; `EXPLAIN` shows
`IndexLookup` when the index is used.

```cypher
CREATE NODE TABLE Member(id INT64 PRIMARY KEY, email STRING UNIQUE NOT NULL, age INT64 CHECK (age >= 0), city STRING);
CREATE INDEX by_city_age FOR (m:Member) ON (m.city, m.age);
CREATE (:Member {id: 1, email: 'a@x', age: 31, city: 'Lyon'}), (:Member {id: 2, email: 'b@x', age: 45, city: 'Lyon'}), (:Member {id: 3, email: 'c@x', age: 38, city: 'Oslo'});
```

```cypher
MATCH (m:Member) WHERE m.city = 'Lyon' AND m.age > 40 RETURN m.id;
```

```output
m.id
2
```

Constraints are checked at the end of every statement that writes the table, on the rows it inserted
or changed, and on all rows when the constraint is created. A violation fails the statement, which
then has no effect; inside `BEGIN TRANSACTION` the whole transaction rolls back, as for any error.

- `UNIQUE` (one or several properties) ignores rows with a NULL in them and is for node tables only.
  Its index serves lookups too.
- `NOT NULL` requires a value.
- `CHECK (condition)` fails for a row where the condition is false; NULL passes. The condition reads
  the row's properties, by name or through the pattern's variable. It cannot use parameters,
  aggregates, subqueries or random functions.

Constraints are written in the table definition (as above, or as the elements `UNIQUE (a, b)` and
`CHECK (a < b)`) or with `CREATE CONSTRAINT`:

```cypher
CREATE CONSTRAINT city_known FOR (m:Member) REQUIRE m.city IS NOT NULL;
CREATE CONSTRAINT adult FOR (m:Member) REQUIRE CHECK (m.age >= 18);
```

```cypher
CREATE (:Member {id: 4, email: 'a@x', age: 50, city: 'Rome'});
```

```error
Runtime error: Found duplicated value a@x of Member(email), which violates the uniqueness constraint Member_email_unique.
```

```cypher
CREATE (:Member {id: 4, email: 'd@x', age: 12, city: 'Rome'});
```

```error
Runtime error: A row of Member violates the CHECK constraint adult: m.age >= 18.
```

```cypher
CALL SHOW_CONSTRAINTS() RETURN constraint_name, constraint_type ORDER BY constraint_name;
```

```output
constraint_name,constraint_type
Member_age_check,CHECK
Member_email_not_null,NOT NULL
Member_email_unique,UNIQUE
adult,CHECK
city_known,NOT NULL
```

```cypher
DROP CONSTRAINT adult;
DROP INDEX by_city_age;
```

## Transactions

A statement outside a transaction commits by itself. `BEGIN TRANSACTION` (or `BEGIN TRANSACTION READ
ONLY`) opens one on the connection, until `COMMIT` or `ROLLBACK`. There is one writer at a time, and
readers see a snapshot. `CHECKPOINT` moves the write-ahead log into the data files.

```cypher
CREATE NODE TABLE T(id INT64 PRIMARY KEY);
BEGIN TRANSACTION;
CREATE (:T {id: 1});
COMMIT;
BEGIN TRANSACTION;
CREATE (:T {id: 2});
ROLLBACK;
CHECKPOINT;
```

```cypher
MATCH (t:T) RETURN t.id;
```

```output
t.id
1
```

## Graph algorithms and indexes

Algorithms run with cuGraph on a projected graph. `PROJECT_GRAPH(name, node tables, rel tables)`
projects whole tables, and `PROJECT_GRAPH_CYPHER(name, query)` projects what a query returns. Both
last until `DROP_PROJECTED_GRAPH` or until the database closes. The algorithms include `PAGE_RANK`,
`WCC`, `SCC`, `KCORE` (also `K_CORE_DECOMPOSITION`), `LOUVAIN` and `SPANNING_FOREST`; `node` in the
result is the node itself. The algorithms on temporal graphs are in [temporal.md](temporal.md).

```cypher
CREATE NODE TABLE N(id INT64 PRIMARY KEY);
CREATE REL TABLE E(FROM N TO N);
UNWIND [1, 2, 3, 4, 5] AS i CREATE (:N {id: i});
UNWIND [[1, 2], [2, 3], [4, 5]] AS e MATCH (a:N {id: e[1]}), (b:N {id: e[2]}) CREATE (a)-[:E]->(b);
CALL PROJECT_GRAPH('G', ['N'], ['E']);
```

```cypher
CALL WCC('G') WITH group_id, list_sort(collect(node.id)) AS members RETURN members ORDER BY size(members);
```

```output
members
"[4, 5]"
"[1, 2, 3]"
```

```cypher
CALL PAGE_RANK('G', dampingFactor := 0.85) RETURN node.id AS id, round(rank, 3) AS rank ORDER BY rank DESC, id LIMIT 1;
```

```output
id,rank
3,0.077
```

Full-text and vector search use indexes that follow later writes to their table:

```cypher
CREATE NODE TABLE Doc(id INT64 PRIMARY KEY, body STRING, embedding FLOAT[2]);
CREATE (:Doc {id: 1, body: 'graph databases on GPUs', embedding: [1.0, 0.0]}),
       (:Doc {id: 2, body: 'cooking with cast iron', embedding: [0.0, 1.0]});
CALL CREATE_FTS_INDEX('Doc', 'body_idx', ['body']);
CALL CREATE_VECTOR_INDEX('Doc', 'emb_idx', 'embedding');
```

```cypher
CREATE (:Doc {id: 3, body: 'graph theory', embedding: [1.0, 1.0]});
CALL QUERY_FTS_INDEX('Doc', 'body_idx', 'graph') RETURN node.id AS id ORDER BY id;
```

```output
id
1
3
```

```cypher
CALL QUERY_VECTOR_INDEX('Doc', 'emb_idx', [0.1, 0.9], 1) RETURN node.id AS id;
```

```output
id
2
```

## Settings and administration

`CALL name = value` changes a setting, and `CURRENT_SETTING` reads it. Most settings hold for the
connection that set them; [configuration.md](configuration.md) says which ones act on the whole
database or process.

```cypher
CALL var_length_extend_max_depth = 5;
CALL CURRENT_SETTING('var_length_extend_max_depth') RETURN *;
```

```output
var_length_extend_max_depth
5
```

| Setting | Default | Meaning |
|---|---|---|
| `threads` | hardware threads | Host worker threads for file I/O |
| `timeout` | 0 | Query timeout in milliseconds (0: none) |
| `var_length_extend_max_depth` | 30 | Upper bound of `*` without one |
| `recursive_pattern_semantic` | `WALK` | Default path semantics |
| `home_directory`, `file_search_path` | empty | `~` in paths; directories searched for relative paths |
| `checkpoint_threshold`, `auto_checkpoint`, `force_checkpoint_on_close` | 64 MiB, true, true | Checkpoint triggers |
| `warning_limit` | 8192 | Warnings kept per `COPY` |
| `progress_bar` | false | Progress callback and the shell's progress bar |
| `gpu_deterministic` | false | Bit-identical results between runs |
| `valid_time`, `timezone`, `history_retention` | empty, UTC, empty | See [temporal.md](temporal.md) |

[configuration.md](configuration.md) has the full list, including optimizer switches.

`EXPORT DATABASE 'dir'` writes the schema and data to a directory, and `IMPORT DATABASE 'dir'` loads
it into an empty database.

```cypher
CREATE NODE TABLE A(id INT64 PRIMARY KEY, x STRING);
CREATE (:A {id: 1, x: 'one'});
EXPORT DATABASE 'backup';
```

```shell
creekdb --gpu-memory 1GiB --mode csv -c "IMPORT DATABASE 'backup'" -c "MATCH (a:A) RETURN a.id, a.x"
```

```output
result
Imported database successfully.
a.id,a.x
1,one
```

The extensions that `SHOW_OFFICIAL_EXTENSIONS` lists ship with the engine and need no `INSTALL`.
`algo`, `fts`, `json` and `vector` are loaded from the start; the others need `LOAD`. `httpfs` reads
remote files, `llm` computes embeddings, and `sqlite`, `duckdb` and `postgres` let `ATTACH`, `DETACH`
and `USE` read other databases. `USE` holds for the connection that ran it; attached databases are
visible to every connection of the process. Extension names in `INSTALL`, `LOAD`, `UPDATE` and
`UNINSTALL` are plain names (letters, digits, underscores).

```cypher
LOAD sqlite;
```

Attached databases are read-only, and what that means differs by type. A CreekDB or SQLite database
is opened read-only. An attached DuckDB database also runs without external access: its SQL cannot
read host files, install extensions or reach the network. For PostgreSQL the read-only mode is
advisory: the session starts with `default_transaction_read_only = on`, but `SQL_QUERY` sends SQL
to the server as is, and `SET default_transaction_read_only = off` turns it back off. Connect with
a role that has only `SELECT` privileges when the server must be protected.

Statement texts kept by `QUERY_HISTORY`, the slow-query log, the logs and `EXPLAIN` show
`password=***` in place of passwords, URL passwords and other secret-like option values.

`INSTALL` of any other extension downloads a binary and loads it, so its repository must be an
`https://` URL or a local directory (`http://` is accepted for `127.0.0.1` and `localhost` only).

```cypher
CALL SHOW_OFFICIAL_EXTENSIONS() WHERE preinstalled RETURN name ORDER BY name;
```

```output
name
algo
fts
json
vector
```

## Known gaps

`FINISH` and `LOAD CSV` (use `LOAD FROM`) are not implemented. The parser rejects them:

```cypher
MATCH (n) FINISH;
```

```error
Parser error: line 1:11: expected RETURN or another clause after MATCH (a query ends with RETURN, an updating clause or CALL) but found 'FINISH'
MATCH (n) FINISH;
          ^
```

There is no CPU execution mode:

```cypher
CALL device_placement = 'cpu';
```

```error
Binder error: device_placement = CPU is not available: this engine has no CPU execution path.
```

Other limits:

- One process at a time can open a database directory for writing. Several can share it read-only.
- A quantified path pattern repeats one relationship; a window frame has no `EXCLUDE`.
- `gpu_devices` can list several devices: the first holds the storage and the others only run scan
  pipelines. This hasn't been run on real multi-GPU hardware.

## Differences from Kuzu and LadybugDB

The language is close to that of Kuzu and LadybugDB, but CreekDB is not a drop-in replacement. The
file format, catalog versions and error messages are its own. The differences below are deliberate.

```cypher
RETURN CAST(true AS STRING) AS a, CAST(4.5 AS STRING) AS b, CAST([1, 2] AS STRING) AS c,
       0.0 / 0.0 < 1 AS d, CASE NULL WHEN NULL THEN 'then' ELSE 'else' END AS e,
       INTERVAL('-1 days -02:00:00') AS f;
```

```output
a,b,c,d,e,f
true,4.5,"[1, 2]",false,else,-1 day -02:00:00
```

| Topic | This engine |
|---|---|
| `REMOVE`, `SET n += map`, `SET n = map` | Supported. |
| `FOREACH`, `CALL { ... }`, quantified path patterns, `INTERSECT`, `EXCEPT`, label expressions, `NULLS FIRST`, keys of several columns, window functions | Supported. |
| Casting a value to text | `true` for booleans, shortest round-trip for floats (`4.5`), `[1, 2]` for lists. |
| Characters in `reverse`, `substring`, `right` | Unicode code points, not grapheme clusters. |
| `START_NODE(e)` in an undirected match | The stored FROM node, whichever way the match went. |
| NaN comparisons | IEEE: false against any value. |
| `CASE NULL WHEN NULL THEN ...` | Takes `ELSE`, because `NULL = NULL` does not hold. |
| `ACYCLIC` | Repeats no node, except a last step back to the start. |
| A label on a node an earlier clause bound (`MATCH (a:P) MATCH (a:Q)`) | A condition: no row when the labels differ. |
| `WITH a.x / 0 AS y, a.id AS i WITH i RETURN i` | A column nobody reads is not computed, so its error is not raised. |
| `CASE` | A branch runs only on the rows that take it, so its error or `nextval` does not reach the others. |
| A path `OPTIONAL MATCH` did not find | NULL. |
| List of structs with different fields, or unions with different members | Binder error (no common type) rather than a silent rename. |
| `list_position` with an incompatible element type | Binder error rather than 0. |
| Also accepted | Type aliases such as `BIGINT`; `ORDER BY` on ids and nested types; `ORDER BY` in `WITH` without `LIMIT`; `WITH a.*`; `WITH p` for a path, without an alias; `WSHORTEST` on any numeric weight; `HINT` over variables of earlier clauses; `any(x IN NULL ...)`; integer lists in `array_cosine_similarity`; `STATS_INFO` of a relationship table. |
| `DECIMAL` product over 38 digits | The type's precision caps at 38, and only a value that does not fit is an error. |
| Negative intervals | Each part can have its own sign: `INTERVAL('-1 days -02:00:00')`. |
| `TIMESTAMP_NS` printing | Prints all nine digits. |
| Quoted newlines in CSV | Work with the parallel reader; `PARALLEL` is only checked to be a boolean. |
| `storage_direction` on a relationship table | The value is checked, but both directions are always stored. |
| Sequence numbers after a rollback | Not reused. |
| `NEXTVAL` | One value per row, also in constant expressions. |
| `EXPORT DATABASE` | Keeps `DEFAULT` values and sequence positions. |
| `COUNT { MATCH ... RETURN DISTINCT x }` | Supported. |
| File extension in `COPY` / `LOAD` | Matched case-insensitively. |
| `typeof(p)` of a path | `PATH`. |
| `INSTALL` | The official extensions ship with the engine, so nothing is downloaded for them. |
