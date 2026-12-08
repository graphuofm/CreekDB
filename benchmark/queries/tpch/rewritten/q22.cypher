// TPC-H Q22: global sales opportunity.
// Rewrite: the uncorrelated scalar subquery (average balance) is computed first in a WITH; NOT
// EXISTS translates directly.
MATCH (c0:customer)
WHERE c0.c_acctbal > 0.00
  AND substring(c0.c_phone, 1, 2) IN ['13', '31', '23', '29', '30', '18', '17']
WITH avg(c0.c_acctbal) AS avg_acctbal
MATCH (c:customer)
WHERE substring(c.c_phone, 1, 2) IN ['13', '31', '23', '29', '30', '18', '17']
  AND c.c_acctbal > avg_acctbal
  AND NOT EXISTS { MATCH (o:orders) WHERE o.o_custkey = c.c_custkey }
WITH substring(c.c_phone, 1, 2) AS cntrycode, c.c_acctbal AS c_acctbal
RETURN cntrycode, count(*) AS numcust, sum(c_acctbal) AS totacctbal
ORDER BY cntrycode;
