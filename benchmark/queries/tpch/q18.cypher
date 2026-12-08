// TPC-H Q18: large volume customer. IN (subquery with GROUP BY / HAVING) as the SQL writes it.
MATCH (c:customer), (o:orders), (l:lineitem)
WHERE o.o_orderkey IN COLLECT {
    MATCH (l2:lineitem)
    WITH l2.l_orderkey AS orderkey, sum(l2.l_quantity) AS total_qty
    WHERE total_qty > 300
    RETURN orderkey
  }
  AND c.c_custkey = o.o_custkey
  AND o.o_orderkey = l.l_orderkey
RETURN c.c_name AS c_name,
       c.c_custkey AS c_custkey,
       o.o_orderkey AS o_orderkey,
       o.o_orderdate AS o_orderdate,
       o.o_totalprice AS o_totalprice,
       sum(l.l_quantity) AS sum_qty
ORDER BY o_totalprice DESC, o_orderdate
LIMIT 100;
