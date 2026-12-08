// TPC-H Q22: global sales opportunity. The uncorrelated scalar subquery and NOT EXISTS as the SQL writes
// them; the FROM subquery as a WITH.
MATCH (c:customer)
WHERE substring(c.c_phone, 1, 2) IN ['13', '31', '23', '29', '30', '18', '17']
  AND c.c_acctbal > VALUE {
    MATCH (c2:customer)
    WHERE c2.c_acctbal > 0.00
      AND substring(c2.c_phone, 1, 2) IN ['13', '31', '23', '29', '30', '18', '17']
    RETURN avg(c2.c_acctbal)
  }
  AND NOT EXISTS { MATCH (o:orders) WHERE o.o_custkey = c.c_custkey }
WITH substring(c.c_phone, 1, 2) AS cntrycode, c.c_acctbal AS c_acctbal
RETURN cntrycode, count(*) AS numcust, sum(c_acctbal) AS totacctbal
ORDER BY cntrycode;
