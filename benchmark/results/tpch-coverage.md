# TPC-H coverage: relational queries on node tables

**22 of 22 run as the SQL writes them and give the right answer at SF1, at a 1 GiB device-memory limit,
with the queries in `benchmark/queries/tpch/`.** Q2, Q11, Q15, Q16, Q17, Q18, Q20 and Q22 were hand
rewrites until the engine got `VALUE { }`, `COLLECT { }` and CTEs (guide/12 RL-01..RL-03); their rewritten
forms stay in `benchmark/queries/tpch/rewritten/` as a check, and also give the right answer. There is
still no SQL front end: these are Cypher queries with the structure of the SQL. No result was wrong.

## Setup

- Data: TPC-H SF1 from DuckDB's `tpch` extension (`dbgen`, DuckDB library 1.2.2), loaded from Parquet.
  8 node tables, no rel tables; every join is a property equality. Same column types as dbgen. Node
  tables take one primary key, so `partsupp` and `lineitem` get a SERIAL surrogate no query reads.
- Standard answers: DuckDB running its bundled official SQL (`PRAGMA tpch(n)`) on the same data. These
  also match, on all 22, the SF1 answer table DuckDB ships (`tpch_answers()`).
- Comparison: rows in order, cell by cell; numbers within a relative 1e-12. The comparator was checked
  against deliberately altered answers (a wrong number, a wrong count, a missing row, an extra row, two
  swapped rows): all five were caught.
- Execution: each query in a fresh process, one at a time, database read-only, on branch `subq` at
  `5885516` (sm_86). Data regenerated for this run and deleted after it.
- SF0.01 and SF0.1: 22 of 22 correct at a 1 GiB limit, last run before the engine fixes below, with the
  rewritten forms of Q1 and Q19 that those fixes made unnecessary.

## Result

Time is wall time for one cold run at the 1 GiB limit, **measured on a shared GPU: rough orientation only,
not valid as a benchmark.**

| Q | Verdict | Form | What the translation needed | Non-key join | ~Time |
|---|---|---|---|---|---|
| 1 | correct | direct | | | 1.7 s |
| 2 | correct | direct | correlated scalar subquery as `VALUE { }` | partly | 0.8 s |
| 3 | correct | direct | | | 0.9 s |
| 4 | correct | direct | correlated EXISTS as written | | 1.1 s |
| 5 | correct | direct | | yes | 1.2 s |
| 6 | correct | direct | BETWEEN as two comparisons | | 0.9 s |
| 7 | correct | direct | FROM subquery as WITH, `date_part`, BETWEEN | | 0.9 s |
| 8 | correct | direct | same as Q7, CASE | | 1.2 s |
| 9 | correct | direct | same as Q7, LIKE as CONTAINS | yes | 1.3 s |
| 10 | correct | direct | | | 1.2 s |
| 11 | correct | direct | HAVING as the WHERE of a WITH, scalar subquery as `VALUE { }` | | 0.8 s |
| 12 | correct | direct | | | 0.9 s |
| 13 | correct | direct | LEFT JOIN as OPTIONAL MATCH, NOT LIKE as `=~` | | 1.0 s |
| 14 | correct | direct | LIKE as STARTS WITH | | 1.1 s |
| 15 | correct | direct | CTE read twice: `WITH revenue AS { }`, `LOAD FROM revenue` | | 0.9 s |
| 16 | correct | direct | NOT IN as `NOT x IN COLLECT { }` | | 0.9 s |
| 17 | correct | direct | correlated scalar subquery as `VALUE { }` | yes | 1.0 s |
| 18 | correct | direct | IN (subquery + HAVING) as `x IN COLLECT { }` | | 0.9 s |
| 19 | correct | direct | BETWEEN as two comparisons | | 1.1 s |
| 20 | correct | direct | nested IN and correlated scalar subquery as written | yes | 1.3 s |
| 21 | correct | direct | correlated EXISTS and NOT EXISTS as written | yes | 1.2 s |
| 22 | correct | direct | `VALUE { }`, NOT EXISTS as written, FROM subquery as WITH, `substring` | | 1.0 s |

Counts: runs and correct 22, all direct; runs but wrong 0; rejected 0; fails 0. The 8 rewritten forms: 8 of 8
correct.

Plans of the 8 at SF1, from PROFILE. None blew up: no cross product beyond one row on the other side, and
each subquery ran on the distinct outer values.

| Q | How the subquery ran | Peak device memory |
|---|---|---|
| 2 | 642 outer rows, 460 distinct parts; `min` grouped by part, left-joined back | 54 MB |
| 11 | threshold once, one row crossed with the 1,048-row groups before the filter | 71 MB |
| 15 | `revenue` once as a `SharedTable`, 10,000 rows; a hash join on the key and one `max` over a second read | 174 MB |
| 16 | counts of the set once for NULLs, then an anti join | 86 MB |
| 17 | 6,088 outer rows, 204 distinct parts; `avg` grouped by part, left-joined back | 178 MB |
| 18 | 57 distinct order keys became the input of the MATCH: primary key lookups, then the rest | 233 MB |
| 20 | inner IN became a hash join on 2,127 parts; `sum` on 8,508 distinct partsupp rows; outer IN became a primary key lookup | 199 MB |
| 22 | average once, one row crossed before the filter | 95 MB |

Memory: all 22 pass at 1 GiB. At 512 MiB 20 pass, all 8 subquery forms among them; Q1 and Q13 fail with out of
memory, as they did before these features, and neither has a subquery.

## Gaps left open

None blocks a query now. Syntax that maps one to one: LIKE (Q2, Q9, Q13, Q14, Q16, Q20), BETWEEN (Q6, Q7, Q8,
Q19), EXTRACT (Q7, Q8, Q9), SUBSTRING FROM FOR (Q22), FROM subquery and HAVING as WITH. TPC-H uses no RIGHT or
FULL join, so those were not needed; Cypher has only the left form (OPTIONAL MATCH).

## Gaps fixed

| Query | Before | Fix | Commit |
|---|---|---|---|
| Q2, Q11, Q15, Q17, Q20, Q22 | no scalar subquery: `(MATCH ...)` is not an expression, so each was decorrelated by hand into a grouped WITH | `VALUE { }`, RL-01 | branch `subq` |
| Q15, Q16, Q18, Q20 | no IN (subquery), no CTE: NOT EXISTS, a leading WITH, or the aggregation written twice | `COLLECT { }` and `WITH name AS { }`, RL-02, RL-03 | branch `subq` |
| Q1 | rejected at bind time: a DECIMAL product above 38 digits | precision capped at 38, overflow only if a value does not fit, as DuckDB does; deliberate difference from the reference, SPEC_DECISIONS E9 | `6470348` |
| Q19 | no answer in 300 s: a 1.2e12-row cross product | conjuncts common to every OR branch are factored out; volatile calls are not | `752b4b4` |
| Q5 | out of memory at 2 GiB, 3.1 GB peak: the many-to-many `c_nationkey = s_nationkey` ran early (12.1M, then 18.4M rows, for a final 7,243) | property equalities go through `enumerateJoinPlans`; peak now 269 MB | `2ab0a11` |
| Large join output | out of memory: HashJoin spilled on build-side size only (a 60M-row count failed at 1 GiB) | output comes in pieces, a slice of probe rows at a time; the same count now passes at 512 MiB, with a payload sum that matches DuckDB | `cf465a7` |
| Join estimates | Q9's two-column join: 231 estimated, 319,404 actual | tuple count capped by a side's rows; a primary-key lookup keeps its input rows | `6a3acda`, `67800ae` |

Two-column join estimates now, against actual rows: Q2 256 / 460, Q9 603,249 / 319,404, Q20 79,999 /
9,741. Known limit: Q5's top join (`l_orderkey = o_orderkey AND s_nationkey = c_nationkey`) is 166,666 /
7,243, 23x high, because the cap assumes the columns are correlated. Treating a unique column specially
improved that to 16x but took Q2 to 150x too low, so it was dropped.

## Non-key hash joins

Non-key means neither side of the equality is the primary key of its node table. Numbers are from
PROFILE at SF1 of the rewritten forms, before the subquery forms; input rows are both sides together. Of the other 16 queries, Q1 and Q6 have no join and
the rest join only with a primary key on one side.

| Q | Join | Input rows | Output rows | Note |
|---|---|---|---|---|
| 2 | `ps_partkey = p_partkey AND ps_supplycost = min` | 800K | 460 | mixed: one key column is a primary key; the second is a DECIMAL against an aggregate |
| 5 | `l_orderkey = o_orderkey AND s_nationkey = c_nationkey` | 1.4M | 7.2K | the many-to-many column is now a second key at the top, so it no longer multiplies rows |
| 9 | `ps_suppkey = l_suppkey AND ps_partkey = l_partkey` | 1.1M | 319K | really partsupp's composite key, which a node table cannot declare |
| 17 | `l_partkey = <grouped part key>` | 6.0M | 6.1K | |
| 20 | `l_partkey = ps_partkey AND l_suppkey = ps_suppkey` | 918K | 9.7K | same composite key as Q9 |
| 21 | `l2.l_orderkey = l1.l_orderkey`; `l3.l_orderkey = l1.l_orderkey` | 6.1M; 3.9M | 378K; 267K | self-joins inside EXISTS and NOT EXISTS |

All six are correct. Eight extra non-key probes agreed with DuckDB at SF1 before the engine fixes: INT64 =
INT32, STRING, DATE, DECIMAL, DECIMAL = INT32, DOUBLE as a group key, LEFT join with a residual condition,
EXISTS with an inequality. Many-to-many joins now: `c_nationkey = s_nationkey` with no filter (60.0M rows
out) passes at 512 MiB, and `l1.l_partkey = l2.l_partkey` (186M rows out, count only) passes at 1 GiB.

## Also observed

- The issue ledger, pointed at a scratch file for the 22-query run, recorded 0 `cpu_fallback` entries.
- It recorded 12 `cardinality_error` entries (over 10x off). These entries are not in the main ledger, because
  this run stayed inside its worktree. A subquery's conjunct gets a default selectivity, so the filter above one
  is often far off (Q2: 0 estimated, 460 actual).

## What this does and doesn't say

It says the engine executes the operators and types of a reporting workload correctly at SF1: multi-way
property joins, left, semi and anti joins, grouping, DECIMAL arithmetic, string predicates, and top-k.

It does not give a share of a relational workload:

- **All 22 are hand translations.** There is no SQL front end. They keep the structure of the SQL, 22 of 22,
  but a person wrote each one, and the plans depend on the shape: in Q18 and Q20 an uncorrelated `IN` on a
  first MATCH without rels becomes the input of that MATCH; elsewhere it is a semi join after the pattern.
- **TPC-H is narrow.** Eight clean tables, integer keys, no NULLs, uniform data. 16 of the 22 have no
  non-key join. Skew and NULL-heavy keys were not measured on this data.
- **Features TPC-H does not use are not counted.** TPC-H never hits the NULL cases of `NOT IN`; those have their
  own tests (`test/e2e/cases/subquery.e2e`). The parser rejects window functions (`OVER`), `GROUP BY ROLLUP`, `INTERSECT`, `EXCEPT`, composite primary keys and foreign keys. Real workloads use these.
- **Writes were not tested.** Refresh functions RF1 and RF2, transactions and concurrent clients were not
  run. Reads only.
- **Larger scales were not run.** SF1 fits in memory. Spilling was barely exercised: in the one check at a
  1 GiB limit, made before the join fixes, only Q1 spilled.
- **Timings say nothing about speed.** See the note above the table.

## Reproduce

```bash
JOBS=8 scripts/build.sh tpch_check
T=build/release/benchmark/tpch_check; Q=benchmark/queries/tpch; D=<scratch directory>
$T gen $D 1                                 # needs the network once, for INSTALL tpch
$T load $D $Q --gpu-memory 1GiB
$T run $D $Q --gpu-memory 1GiB --timeout 280 --tolerance 1e-12   # the table above
$T run $D $Q/rewritten --gpu-memory 1GiB --timeout 280 --tolerance 1e-12 --out $D/out-rewritten  # the 8 rewritten forms
```
