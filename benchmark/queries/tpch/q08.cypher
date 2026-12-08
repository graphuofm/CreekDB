// TPC-H Q8: national market share. The FROM subquery becomes a WITH.
MATCH (p:part), (s:supplier), (l:lineitem), (o:orders), (c:customer), (n1:nation), (n2:nation), (r:region)
WHERE p.p_partkey = l.l_partkey
  AND s.s_suppkey = l.l_suppkey
  AND l.l_orderkey = o.o_orderkey
  AND o.o_custkey = c.c_custkey
  AND c.c_nationkey = n1.n_nationkey
  AND n1.n_regionkey = r.r_regionkey
  AND r.r_name = 'AMERICA'
  AND s.s_nationkey = n2.n_nationkey
  AND o.o_orderdate >= date('1995-01-01')
  AND o.o_orderdate <= date('1996-12-31')
  AND p.p_type = 'ECONOMY ANODIZED STEEL'
WITH date_part('year', o.o_orderdate) AS o_year,
     l.l_extendedprice * (1 - l.l_discount) AS volume,
     n2.n_name AS nation
RETURN o_year,
       sum(CASE WHEN nation = 'BRAZIL' THEN volume ELSE 0 END) / sum(volume) AS mkt_share
ORDER BY o_year;
