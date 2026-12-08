// TPC-H Q10: returned item reporting. Direct translation.
MATCH (c:customer), (o:orders), (l:lineitem), (n:nation)
WHERE c.c_custkey = o.o_custkey
  AND l.l_orderkey = o.o_orderkey
  AND o.o_orderdate >= date('1993-10-01')
  AND o.o_orderdate < date('1994-01-01')
  AND l.l_returnflag = 'R'
  AND c.c_nationkey = n.n_nationkey
RETURN c.c_custkey AS c_custkey,
       c.c_name AS c_name,
       sum(l.l_extendedprice * (1 - l.l_discount)) AS revenue,
       c.c_acctbal AS c_acctbal,
       n.n_name AS n_name,
       c.c_address AS c_address,
       c.c_phone AS c_phone,
       c.c_comment AS c_comment
ORDER BY revenue DESC
LIMIT 20;
