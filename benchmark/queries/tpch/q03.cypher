// TPC-H Q3: shipping priority. Direct translation.
MATCH (c:customer), (o:orders), (l:lineitem)
WHERE c.c_mktsegment = 'BUILDING'
  AND c.c_custkey = o.o_custkey
  AND l.l_orderkey = o.o_orderkey
  AND o.o_orderdate < date('1995-03-15')
  AND l.l_shipdate > date('1995-03-15')
RETURN l.l_orderkey AS l_orderkey,
       sum(l.l_extendedprice * (1 - l.l_discount)) AS revenue,
       o.o_orderdate AS o_orderdate,
       o.o_shippriority AS o_shippriority
ORDER BY revenue DESC, o_orderdate
LIMIT 10;
