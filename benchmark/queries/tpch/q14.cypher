// TPC-H Q14: promotion effect. LIKE 'PROMO%' is STARTS WITH.
MATCH (l:lineitem), (p:part)
WHERE l.l_partkey = p.p_partkey
  AND l.l_shipdate >= date('1995-09-01')
  AND l.l_shipdate < date('1995-10-01')
RETURN 100.00 * sum(CASE WHEN p.p_type STARTS WITH 'PROMO' THEN l.l_extendedprice * (1 - l.l_discount) ELSE 0 END)
       / sum(l.l_extendedprice * (1 - l.l_discount)) AS promo_revenue;
