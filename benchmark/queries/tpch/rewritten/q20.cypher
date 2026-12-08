// TPC-H Q20: potential part promotion.
// Rewrite: the nested IN subqueries and the correlated scalar subquery are decorrelated. A partsupp
// row with no lines in the period has sum = NULL in the SQL and fails the comparison, so an inner
// join against lineitem keeps exactly the same rows. WITH DISTINCT stands for IN.
MATCH (p:part), (ps:partsupp), (l:lineitem)
WHERE p.p_name STARTS WITH 'forest'
  AND ps.ps_partkey = p.p_partkey
  AND l.l_partkey = ps.ps_partkey
  AND l.l_suppkey = ps.ps_suppkey
  AND l.l_shipdate >= date('1994-01-01')
  AND l.l_shipdate < date('1995-01-01')
WITH ps.ps_partkey AS ps_partkey, ps.ps_suppkey AS ps_suppkey, ps.ps_availqty AS ps_availqty,
     0.5 * sum(l.l_quantity) AS half_qty
WHERE ps_availqty > half_qty
WITH DISTINCT ps_suppkey
MATCH (s:supplier), (n:nation)
WHERE s.s_suppkey = ps_suppkey
  AND s.s_nationkey = n.n_nationkey
  AND n.n_name = 'CANADA'
RETURN s.s_name AS s_name, s.s_address AS s_address
ORDER BY s_name;
