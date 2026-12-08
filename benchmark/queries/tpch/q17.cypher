// TPC-H Q17: small-quantity-order revenue. The correlated scalar subquery as the SQL writes it.
MATCH (l:lineitem), (p:part)
WHERE p.p_partkey = l.l_partkey
  AND p.p_brand = 'Brand#23'
  AND p.p_container = 'MED BOX'
  AND l.l_quantity < VALUE {
    MATCH (l2:lineitem)
    WHERE l2.l_partkey = p.p_partkey
    RETURN 0.2 * avg(l2.l_quantity)
  }
RETURN sum(l.l_extendedprice) / 7.0 AS avg_yearly;
