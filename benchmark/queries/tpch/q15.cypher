// TPC-H Q15: top supplier. The CTE `revenue` read twice: in the join and in the scalar subquery.
WITH revenue AS {
  MATCH (l:lineitem)
  WHERE l.l_shipdate >= date('1996-01-01')
    AND l.l_shipdate < date('1996-04-01')
  RETURN l.l_suppkey AS supplier_no, sum(l.l_extendedprice * (1 - l.l_discount)) AS total_revenue
}
MATCH (s:supplier)
LOAD FROM revenue
WHERE s.s_suppkey = supplier_no
  AND total_revenue = VALUE { LOAD FROM revenue RETURN max(total_revenue) }
RETURN s.s_suppkey AS s_suppkey,
       s.s_name AS s_name,
       s.s_address AS s_address,
       s.s_phone AS s_phone,
       total_revenue
ORDER BY s_suppkey;
