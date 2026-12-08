// TPC-H Q7: volume shipping. The FROM subquery becomes a WITH.
MATCH (s:supplier), (l:lineitem), (o:orders), (c:customer), (n1:nation), (n2:nation)
WHERE s.s_suppkey = l.l_suppkey
  AND o.o_orderkey = l.l_orderkey
  AND c.c_custkey = o.o_custkey
  AND s.s_nationkey = n1.n_nationkey
  AND c.c_nationkey = n2.n_nationkey
  AND ((n1.n_name = 'FRANCE' AND n2.n_name = 'GERMANY') OR (n1.n_name = 'GERMANY' AND n2.n_name = 'FRANCE'))
  AND l.l_shipdate >= date('1995-01-01')
  AND l.l_shipdate <= date('1996-12-31')
WITH n1.n_name AS supp_nation,
     n2.n_name AS cust_nation,
     date_part('year', l.l_shipdate) AS l_year,
     l.l_extendedprice * (1 - l.l_discount) AS volume
RETURN supp_nation, cust_nation, l_year, sum(volume) AS revenue
ORDER BY supp_nation, cust_nation, l_year;
