// TPC-H Q4: order priority checking. The correlated EXISTS translates directly.
MATCH (o:orders)
WHERE o.o_orderdate >= date('1993-07-01')
  AND o.o_orderdate < date('1993-10-01')
  AND EXISTS { MATCH (l:lineitem) WHERE l.l_orderkey = o.o_orderkey AND l.l_commitdate < l.l_receiptdate }
RETURN o.o_orderpriority AS o_orderpriority, count(*) AS order_count
ORDER BY o_orderpriority;
