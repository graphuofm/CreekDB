// TPC-H Q16: parts/supplier relationship. NOT LIKE 'MEDIUM POLISHED%' is NOT STARTS WITH; NOT IN
// (subquery) is NOT EXISTS (s_suppkey has no NULLs, so they agree).
MATCH (ps:partsupp), (p:part)
WHERE p.p_partkey = ps.ps_partkey
  AND p.p_brand <> 'Brand#45'
  AND NOT p.p_type STARTS WITH 'MEDIUM POLISHED'
  AND p.p_size IN [49, 14, 23, 45, 19, 3, 36, 9]
  AND NOT EXISTS {
    MATCH (s:supplier)
    WHERE s.s_suppkey = ps.ps_suppkey AND s.s_comment =~ '.*Customer.*Complaints.*'
  }
RETURN p.p_brand AS p_brand, p.p_type AS p_type, p.p_size AS p_size, count(DISTINCT ps.ps_suppkey) AS supplier_cnt
ORDER BY supplier_cnt DESC, p_brand, p_type, p_size;
