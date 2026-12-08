// TPC-H Q12: shipping modes and order priority. Direct translation.
MATCH (o:orders), (l:lineitem)
WHERE o.o_orderkey = l.l_orderkey
  AND l.l_shipmode IN ['MAIL', 'SHIP']
  AND l.l_commitdate < l.l_receiptdate
  AND l.l_shipdate < l.l_commitdate
  AND l.l_receiptdate >= date('1994-01-01')
  AND l.l_receiptdate < date('1995-01-01')
RETURN l.l_shipmode AS l_shipmode,
       sum(CASE WHEN o.o_orderpriority = '1-URGENT' OR o.o_orderpriority = '2-HIGH' THEN 1 ELSE 0 END) AS high_line_count,
       sum(CASE WHEN o.o_orderpriority <> '1-URGENT' AND o.o_orderpriority <> '2-HIGH' THEN 1 ELSE 0 END) AS low_line_count
ORDER BY l_shipmode;
