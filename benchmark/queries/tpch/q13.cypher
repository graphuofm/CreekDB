// TPC-H Q13: customer distribution. LEFT OUTER JOIN ... ON is OPTIONAL MATCH ... WHERE; NOT LIKE
// '%special%requests%' is a regular expression.
MATCH (c:customer)
OPTIONAL MATCH (o:orders)
WHERE c.c_custkey = o.o_custkey
  AND NOT o.o_comment =~ '.*special.*requests.*'
WITH c.c_custkey AS c_custkey, count(o.o_orderkey) AS c_count
RETURN c_count, count(*) AS custdist
ORDER BY custdist DESC, c_count DESC;
