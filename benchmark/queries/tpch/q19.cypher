// TPC-H Q19: discounted revenue. Direct translation: the join key stays inside each branch of the
// OR, as in the SQL; the planner factors out what the branches share.
MATCH (l:lineitem), (p:part)
WHERE (p.p_partkey = l.l_partkey
       AND p.p_brand = 'Brand#12'
       AND p.p_container IN ['SM CASE', 'SM BOX', 'SM PACK', 'SM PKG']
       AND l.l_quantity >= 1 AND l.l_quantity <= 1 + 10
       AND p.p_size >= 1 AND p.p_size <= 5
       AND l.l_shipmode IN ['AIR', 'AIR REG']
       AND l.l_shipinstruct = 'DELIVER IN PERSON')
   OR (p.p_partkey = l.l_partkey
       AND p.p_brand = 'Brand#23'
       AND p.p_container IN ['MED BAG', 'MED BOX', 'MED PKG', 'MED PACK']
       AND l.l_quantity >= 10 AND l.l_quantity <= 10 + 10
       AND p.p_size >= 1 AND p.p_size <= 10
       AND l.l_shipmode IN ['AIR', 'AIR REG']
       AND l.l_shipinstruct = 'DELIVER IN PERSON')
   OR (p.p_partkey = l.l_partkey
       AND p.p_brand = 'Brand#34'
       AND p.p_container IN ['LG CASE', 'LG BOX', 'LG PACK', 'LG PKG']
       AND l.l_quantity >= 20 AND l.l_quantity <= 20 + 10
       AND p.p_size >= 1 AND p.p_size <= 15
       AND l.l_shipmode IN ['AIR', 'AIR REG']
       AND l.l_shipinstruct = 'DELIVER IN PERSON')
RETURN sum(l.l_extendedprice * (1 - l.l_discount)) AS revenue;
