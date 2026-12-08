-- Builds the AGE graph `social` from the same rows as public.person / public.knows.
-- Vertex ids are graphid(label Person, person.id), so edges are written with a plain join-free
-- INSERT ... SELECT (no per-row Cypher CREATE). `since` is kept as epoch seconds (agtype has no
-- timestamp type); queries compare it with the epoch of the window bounds.
LOAD 'age';
SET search_path = ag_catalog, "$user", public;
SELECT create_graph('social');
SELECT create_vlabel('social', 'Person');
SELECT create_elabel('social', 'KNOWS');
INSERT INTO social."Person"(id, properties)
SELECT _graphid(_label_id('social', 'Person'), p.id),
       format('{"id": %s, "name": %s, "age": %s, "created_at": %s}',
              p.id, to_json(p.name), coalesce(p.age::text, 'null'),
              extract(epoch FROM p.created_at)::bigint)::agtype
FROM public.person p;
INSERT INTO social."KNOWS"(start_id, end_id, properties)
SELECT _graphid(_label_id('social', 'Person'), k.src), _graphid(_label_id('social', 'Person'), k.dst),
       format('{"since": %s, "weight": %s}', extract(epoch FROM k.since)::bigint, k.weight)::agtype
FROM public.knows k;
-- Indexes AGE needs for a fair run: property lookup by id (both the {id: x} containment form and
-- the WHERE a.id = x form), and edge endpoints for expansion.
CREATE INDEX ON social."Person" USING gin (properties);
CREATE INDEX ON social."Person" (agtype_access_operator(VARIADIC ARRAY[properties, '"id"'::agtype]));
CREATE INDEX ON social."KNOWS" (start_id);
CREATE INDEX ON social."KNOWS" (end_id);
ANALYZE social."Person";
ANALYZE social."KNOWS";
