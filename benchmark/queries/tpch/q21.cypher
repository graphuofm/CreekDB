// TPC-H Q21: suppliers who kept orders waiting. EXISTS and NOT EXISTS translate directly; both are
// correlated on an equality plus an inequality.
MATCH (s:supplier), (l1:lineitem), (o:orders), (n:nation)
WHERE s.s_suppkey = l1.l_suppkey
  AND o.o_orderkey = l1.l_orderkey
  AND o.o_orderstatus = 'F'
  AND l1.l_receiptdate > l1.l_commitdate
  AND EXISTS {
    MATCH (l2:lineitem)
    WHERE l2.l_orderkey = l1.l_orderkey AND l2.l_suppkey <> l1.l_suppkey
  }
  AND NOT EXISTS {
    MATCH (l3:lineitem)
    WHERE l3.l_orderkey = l1.l_orderkey AND l3.l_suppkey <> l1.l_suppkey AND l3.l_receiptdate > l3.l_commitdate
  }
  AND s.s_nationkey = n.n_nationkey
  AND n.n_name = 'SAUDI ARABIA'
RETURN s.s_name AS s_name, count(*) AS numwait
ORDER BY numwait DESC, s_name
LIMIT 100;
