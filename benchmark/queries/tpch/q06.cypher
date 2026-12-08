// TPC-H Q6: forecasting revenue change. Direct translation (BETWEEN written as two comparisons).
MATCH (l:lineitem)
WHERE l.l_shipdate >= date('1994-01-01')
  AND l.l_shipdate < date('1995-01-01')
  AND l.l_discount >= 0.05
  AND l.l_discount <= 0.07
  AND l.l_quantity < 24
RETURN sum(l.l_extendedprice * l.l_discount) AS revenue;
