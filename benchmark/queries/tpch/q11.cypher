// TPC-H Q11: important stock identification. HAVING with an uncorrelated scalar subquery, as the WHERE
// of the WITH that groups.
MATCH (ps:partsupp), (s:supplier), (n:nation)
WHERE ps.ps_suppkey = s.s_suppkey
  AND s.s_nationkey = n.n_nationkey
  AND n.n_name = 'GERMANY'
WITH ps.ps_partkey AS ps_partkey, sum(ps.ps_supplycost * ps.ps_availqty) AS value
WHERE value > VALUE {
  MATCH (ps2:partsupp), (s2:supplier), (n2:nation)
  WHERE ps2.ps_suppkey = s2.s_suppkey
    AND s2.s_nationkey = n2.n_nationkey
    AND n2.n_name = 'GERMANY'
  RETURN sum(ps2.ps_supplycost * ps2.ps_availqty) * 0.0001
}
RETURN ps_partkey, value
ORDER BY value DESC;
