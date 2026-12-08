// TPC-H Q11: important stock identification.
// Rewrite: HAVING with an uncorrelated scalar subquery: the threshold is computed first in a WITH,
// which carries one row into the grouped query.
MATCH (ps0:partsupp), (s0:supplier), (n0:nation)
WHERE ps0.ps_suppkey = s0.s_suppkey
  AND s0.s_nationkey = n0.n_nationkey
  AND n0.n_name = 'GERMANY'
WITH sum(ps0.ps_supplycost * ps0.ps_availqty) * 0.0001 AS threshold
MATCH (ps:partsupp), (s:supplier), (n:nation)
WHERE ps.ps_suppkey = s.s_suppkey
  AND s.s_nationkey = n.n_nationkey
  AND n.n_name = 'GERMANY'
WITH threshold, ps.ps_partkey AS ps_partkey, sum(ps.ps_supplycost * ps.ps_availqty) AS value
WHERE value > threshold
RETURN ps_partkey, value
ORDER BY value DESC;
