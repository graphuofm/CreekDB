// TPC-H Q17: small-quantity-order revenue.
// Rewrite: the correlated scalar subquery (0.2 * avg over this part's lines) is decorrelated into a
// grouped WITH, joined back through the part key.
MATCH (p:part), (l2:lineitem)
WHERE p.p_brand = 'Brand#23'
  AND p.p_container = 'MED BOX'
  AND l2.l_partkey = p.p_partkey
WITH p.p_partkey AS partkey, 0.2 * avg(l2.l_quantity) AS small_qty
MATCH (l:lineitem)
WHERE l.l_partkey = partkey
  AND l.l_quantity < small_qty
RETURN sum(l.l_extendedprice) / 7.0 AS avg_yearly;
