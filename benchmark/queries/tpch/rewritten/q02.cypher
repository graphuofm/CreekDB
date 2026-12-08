// TPC-H Q2: minimum cost supplier.
// Rewrite: the correlated scalar subquery (min(ps_supplycost) for this part in EUROPE) has no form
// in Cypher, so it is decorrelated: a WITH computes the minimum per part and is joined back on
// partkey and cost.
MATCH (ps2:partsupp), (s2:supplier), (n2:nation), (r2:region)
WHERE s2.s_suppkey = ps2.ps_suppkey
  AND s2.s_nationkey = n2.n_nationkey
  AND n2.n_regionkey = r2.r_regionkey
  AND r2.r_name = 'EUROPE'
WITH ps2.ps_partkey AS min_partkey, min(ps2.ps_supplycost) AS min_cost
MATCH (p:part), (s:supplier), (ps:partsupp), (n:nation), (r:region)
WHERE p.p_partkey = min_partkey
  AND p.p_partkey = ps.ps_partkey
  AND s.s_suppkey = ps.ps_suppkey
  AND p.p_size = 15
  AND p.p_type ENDS WITH 'BRASS'
  AND s.s_nationkey = n.n_nationkey
  AND n.n_regionkey = r.r_regionkey
  AND r.r_name = 'EUROPE'
  AND ps.ps_supplycost = min_cost
RETURN s.s_acctbal AS s_acctbal,
       s.s_name AS s_name,
       n.n_name AS n_name,
       p.p_partkey AS p_partkey,
       p.p_mfgr AS p_mfgr,
       s.s_address AS s_address,
       s.s_phone AS s_phone,
       s.s_comment AS s_comment
ORDER BY s_acctbal DESC, n_name, s_name, p_partkey
LIMIT 100;
