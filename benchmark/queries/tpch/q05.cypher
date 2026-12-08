// TPC-H Q5: local supplier volume. Direct translation (the join graph has a cycle through
// c_nationkey = s_nationkey).
MATCH (c:customer), (o:orders), (l:lineitem), (s:supplier), (n:nation), (r:region)
WHERE c.c_custkey = o.o_custkey
  AND l.l_orderkey = o.o_orderkey
  AND l.l_suppkey = s.s_suppkey
  AND c.c_nationkey = s.s_nationkey
  AND s.s_nationkey = n.n_nationkey
  AND n.n_regionkey = r.r_regionkey
  AND r.r_name = 'ASIA'
  AND o.o_orderdate >= date('1994-01-01')
  AND o.o_orderdate < date('1995-01-01')
RETURN n.n_name AS n_name, sum(l.l_extendedprice * (1 - l.l_discount)) AS revenue
ORDER BY revenue DESC;
