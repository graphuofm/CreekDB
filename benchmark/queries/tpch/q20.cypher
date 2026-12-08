// TPC-H Q20: potential part promotion. Nested IN subqueries and a correlated scalar subquery as the SQL
// writes them.
MATCH (s:supplier), (n:nation)
WHERE s.s_suppkey IN COLLECT {
    MATCH (ps:partsupp)
    WHERE ps.ps_partkey IN COLLECT {
        MATCH (p:part)
        WHERE p.p_name STARTS WITH 'forest'
        RETURN p.p_partkey
      }
      AND ps.ps_availqty > VALUE {
        MATCH (l:lineitem)
        WHERE l.l_partkey = ps.ps_partkey
          AND l.l_suppkey = ps.ps_suppkey
          AND l.l_shipdate >= date('1994-01-01')
          AND l.l_shipdate < date('1995-01-01')
        RETURN 0.5 * sum(l.l_quantity)
      }
    RETURN ps.ps_suppkey
  }
  AND s.s_nationkey = n.n_nationkey
  AND n.n_name = 'CANADA'
RETURN s.s_name AS s_name, s.s_address AS s_address
ORDER BY s_name;
