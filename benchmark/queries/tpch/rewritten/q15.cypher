// TPC-H Q15: top supplier.
// Rewrite: the view / CTE `revenue` is read twice in the SQL (a join and a scalar subquery); there
// are no CTEs in Cypher, so the aggregation is written out twice: the first pass finds the maximum,
// the second keeps the supplier(s) that reach it.
MATCH (l0:lineitem)
WHERE l0.l_shipdate >= date('1996-01-01')
  AND l0.l_shipdate < date('1996-04-01')
WITH l0.l_suppkey AS supplier_no0, sum(l0.l_extendedprice * (1 - l0.l_discount)) AS total_revenue0
WITH max(total_revenue0) AS max_revenue
MATCH (l:lineitem)
WHERE l.l_shipdate >= date('1996-01-01')
  AND l.l_shipdate < date('1996-04-01')
WITH max_revenue, l.l_suppkey AS supplier_no, sum(l.l_extendedprice * (1 - l.l_discount)) AS total_revenue
WHERE total_revenue = max_revenue
MATCH (s:supplier)
WHERE s.s_suppkey = supplier_no
RETURN s.s_suppkey AS s_suppkey,
       s.s_name AS s_name,
       s.s_address AS s_address,
       s.s_phone AS s_phone,
       total_revenue
ORDER BY s_suppkey;
