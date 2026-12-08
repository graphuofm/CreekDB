-- creek cookbook: questions a GPU answers well, on the sample graph of pg/try.sh
-- (graph 'g': Person nodes from table person, KNOWS relationships from table knows; a friendship
-- holds from knows.since until knows.until, NULL = it still holds: the graph's valid time).
--
--   pg/try.sh < pg/cookbook.sql
--
-- Every statement here runs in the test suite (creek_pg.cookbook). Copy one, change the labels and
-- property names to yours, and keep the values in the JSON argument.

-- 1. Neighbourhood: how many persons are within three steps of one person?
SELECT * FROM creek.cypher('g',
  $$ MATCH (a:Person)-[:KNOWS*1..3]->(b) WHERE a.id = $id RETURN count(DISTINCT b) AS within_3 $$,
  '{"id": 42}');

-- 2. Shortest path between two persons: its length, and how many shortest paths there are.
SELECT * FROM creek.cypher('g',
  $$ MATCH p = (a:Person)-[:KNOWS* ALL SHORTEST 1..10]->(b:Person)
     WHERE a.id = $from AND b.id = $to RETURN min(length(p)) AS hops, count(*) AS paths $$,
  '{"from": 1, "to": 2}');

-- 3. Reachability: can one person reach another in at most four steps?
SELECT * FROM creek.cypher('g',
  $$ MATCH (a:Person), (b:Person) WHERE a.id = $from AND b.id = $to
     RETURN EXISTS { MATCH (a)-[:KNOWS*1..4]->(b) } AS reachable $$,
  '{"from": 1, "to": 2}');

-- 4. Recommendation: who shares the most friends with this person?
SELECT * FROM creek.cypher('g',
  $$ MATCH (a:Person)-[:KNOWS]->(x)<-[:KNOWS]-(b:Person) WHERE a.id = $id AND b.id <> a.id
     RETURN b.id AS id, count(DISTINCT x) AS shared ORDER BY shared DESC, id LIMIT 5 $$,
  '{"id": 42}');

-- 5. Cycles: rings of three that pass through any of several persons (fraud rings, feedback loops).
SELECT * FROM creek.cypher('g',
  $$ MATCH (a:Person)-[:KNOWS]->(b)-[:KNOWS]->(c)-[:KNOWS]->(a) WHERE a.id IN $ids
     RETURN count(*) AS rings $$,
  '{"ids": [1, 2, 3, 4, 5, 6, 7, 8, 9, 10]}');

-- 6. Conditions on relationships: only friendships made since 2020.
SELECT * FROM creek.cypher('g',
  $$ MATCH (a:Person)-[k:KNOWS]->(b) WHERE a.id = $id AND k.since >= date($since)
     RETURN count(*) AS recent $$,
  '{"id": 42, "since": "2020-01-01"}');

-- 7. Many starting points in one call: pass a list.
SELECT * FROM creek.cypher('g',
  $$ MATCH (a:Person)-[:KNOWS*1..2]->(b) WHERE a.id IN $ids
     RETURN a.id AS id, count(DISTINCT b) AS within_2 ORDER BY id $$,
  '{"ids": [1, 2, 3]}');

-- 8. Ranking: the most connected persons, with their rank.
SELECT * FROM creek.cypher('g',
  $$ MATCH (a:Person)-[:KNOWS]->() WITH a, count(*) AS friends
     RETURN a.id AS id, friends, rank() OVER (ORDER BY friends DESC) AS place ORDER BY place, id LIMIT 5 $$);

-- 9. PageRank: the most important persons.
SELECT * FROM creek.cypher('g',
  $$ CALL page_rank('g') RETURN node.id AS id, rank ORDER BY rank DESC LIMIT 5 $$);

-- 10. Communities (Louvain): how many there are and the size of the largest.
SELECT * FROM creek.cypher('g',
  $$ CALL louvain('g') WITH louvain_id, count(*) AS members
     RETURN count(*) AS communities, max(members) AS largest $$);

-- 11. Connected components, ignoring direction (wcc) and following it (scc).
SELECT * FROM creek.cypher('g', $$ CALL wcc('g') RETURN count(DISTINCT group_id) AS components $$);
SELECT * FROM creek.cypher('g', $$ CALL scc('g') RETURN count(DISTINCT group_id) AS components $$);

-- 12. Dense cores: the highest k such that a person sits in a group where everyone has k links.
SELECT * FROM creek.cypher('g',
  $$ CALL k_core_decomposition('g') RETURN max(k_degree) AS deepest_core $$);

-- 13. Back into SQL: a graph result is a set of rows, so join it with your tables.
SELECT p.name, p.age, round((r ->> 'rank')::numeric, 5) AS rank
FROM creek.cypher('g', $$ CALL page_rank('g') RETURN node.id AS id, rank ORDER BY rank DESC LIMIT 5 $$) AS r
JOIN person AS p ON p.id = (r ->> 'id')::bigint
ORDER BY rank DESC;

-- 14. The plan of a query, when it is slower than you expect.
SELECT * FROM creek.cypher('g',
  $$ EXPLAIN MATCH (a:Person)-[:KNOWS*1..2]->(b) WHERE a.id = 42 RETURN count(DISTINCT b) $$);

-- Time. The sample graph maps knows with valid_from => 'since', valid_to => 'until'. A query without
-- a time clause sees every friendship, ended or not, as the statements above do.

-- 15. The graph as it was on a day: friendships of one person that held then.
SELECT * FROM creek.cypher('g',
  $$ MATCH (a:Person)-[k:KNOWS]->(b) AT VALID TIME date($day) WHERE a.id = $id
     RETURN count(*) AS friends $$,
  '{"id": 42, "day": "2019-06-30"}');

-- 16. Today's graph: only friendships that hold now.
SELECT * FROM creek.cypher('g',
  $$ MATCH ()-[k:KNOWS]->() AT VALID TIME current_date() RETURN count(*) AS friendships $$);

-- 17. Several days in one call.
SELECT * FROM creek.cypher('g',
  $$ UNWIND [d IN $days | date(d)] AS day MATCH ()-[k:KNOWS]->() AT VALID TIME day
     RETURN day, count(*) AS friendships ORDER BY day $$,
  '{"days": ["2016-01-01", "2020-01-01", "2024-01-01"]}');

-- 18. A number over time: one row for each period in which it stayed the same.
SELECT * FROM creek.cypher('g',
  $$ SEQUENCED DURING PERIOD(date($from), date($to)) MATCH (a:Person)-[k:KNOWS]->(b) WHERE a.id = $id
     RETURN count(*) AS friends $$,
  '{"id": 42, "from": "2018-01-01", "to": "2021-01-01"}');

-- 19. What changed between two days: friendships that began (1) and that ended (-1).
SELECT * FROM creek.cypher('g',
  $$ CALL TEMPORAL_DIFF([], ['KNOWS'], date($a), date($b)) WHERE _diff <> 0
     RETURN _diff AS change, count(*) AS friendships ORDER BY change $$,
  '{"a": "2020-01-01", "b": "2021-01-01"}');

-- 20. Spreading in time order: whom news starting at one person on a day can reach, and when at the
--     earliest, if it only travels along a friendship at the moment it is made.
SELECT * FROM creek.cypher('g',
  $$ CALL T_REACH('g', seeds := [{v: $id, t0: date($from)}]) WHERE hops > 0
     RETURN node.id AS id, arrival, hops ORDER BY arrival, id LIMIT 5 $$,
  '{"id": 42, "from": "2020-01-01"}');

-- 21. The same between two persons, as a path pattern.
SELECT * FROM creek.cypher('g',
  $$ MATCH (a:Person)-[e:KNOWS* TEMPORAL EARLIEST FROM date($from)]->(b:Person) WHERE a.id = $id AND b.id = $to
     RETURN ARRIVAL(e) AS arrival, length(e) AS hops $$,
  '{"id": 42, "to": 7, "from": "2015-01-01"}');

-- 22. The shape of the graph over time: friendships and connected components at each day.
SELECT * FROM creek.cypher('g',
  $$ CALL T_EVOLUTION('g', [d IN $days | date(d)])
     RETURN t AS day, edges AS friendships, components ORDER BY day $$,
  '{"days": ["2016-01-01", "2020-01-01", "2024-01-01"]}');
