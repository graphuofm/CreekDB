// TPC-H Q9: product type profit measure. The FROM subquery becomes a WITH; LIKE '%green%' is
// CONTAINS. partsupp joins lineitem on two properties.
MATCH (p:part), (s:supplier), (l:lineitem), (ps:partsupp), (o:orders), (n:nation)
WHERE s.s_suppkey = l.l_suppkey
  AND ps.ps_suppkey = l.l_suppkey
  AND ps.ps_partkey = l.l_partkey
  AND p.p_partkey = l.l_partkey
  AND o.o_orderkey = l.l_orderkey
  AND s.s_nationkey = n.n_nationkey
  AND p.p_name CONTAINS 'green'
WITH n.n_name AS nation,
     date_part('year', o.o_orderdate) AS o_year,
     l.l_extendedprice * (1 - l.l_discount) - ps.ps_supplycost * l.l_quantity AS amount
RETURN nation, o_year, sum(amount) AS sum_profit
ORDER BY nation, o_year DESC;
