-- creek 0.1: graph catalog and the functions that reach the GPU worker.
\echo Use "CREATE EXTENSION creek" to load this file. \quit

-- A schema called creek that someone else created could hold objects that run with the installing
-- (super)user's rights: refuse it. (CREATE EXTENSION has just created the schema when it was missing,
-- owned by the installing role.)
DO $$
BEGIN
    IF EXISTS (SELECT 1 FROM pg_catalog.pg_namespace
               WHERE nspname OPERATOR(pg_catalog.=) 'creek'
                 AND nspowner OPERATOR(pg_catalog.<>) (SELECT oid FROM pg_catalog.pg_roles
                                                       WHERE rolname OPERATOR(pg_catalog.=) CURRENT_USER)) THEN
        RAISE EXCEPTION 'creek: schema creek exists and is not owned by %; drop it or install as its owner', CURRENT_USER;
    END IF;
END $$;

-- Graph definitions. PostgreSQL tables stay the source of truth; a graph names which tables are
-- its node and relationship tables. creek.refresh(graph) snapshots them into the worker's GPU copy.
-- `owner`: the role that created the graph; only it (and roles with its privileges) and superusers
-- may refresh the graph or change its mapping, because a refresh replaces the copy every reader is
-- served. `generation`: a new value for every definition, so a graph dropped and created again under
-- the same name is never served from the old definition's copy.
CREATE SEQUENCE creek.graph_generation;
CREATE TABLE creek.graphs (
    name       text PRIMARY KEY CHECK (pg_catalog.octet_length(name) OPERATOR(pg_catalog.<) 64),
    created    timestamptz NOT NULL DEFAULT pg_catalog.now(),
    owner      regrole NOT NULL DEFAULT pg_catalog.quote_ident(CURRENT_USER)::pg_catalog.regrole,
    generation bigint NOT NULL DEFAULT pg_catalog.nextval('creek.graph_generation') UNIQUE
);

CREATE TABLE creek.node_tables (
    graph      text NOT NULL REFERENCES creek.graphs(name) ON DELETE CASCADE,
    label      text NOT NULL,
    relid      regclass NOT NULL,
    key_column name NOT NULL,
    PRIMARY KEY (graph, label)
);

CREATE TABLE creek.rel_tables (
    graph      text NOT NULL REFERENCES creek.graphs(name) ON DELETE CASCADE,
    label      text NOT NULL,
    relid      regclass NOT NULL,
    src_column name NOT NULL,
    dst_column name NOT NULL,
    src_label  text NOT NULL,
    dst_label  text NOT NULL,
    PRIMARY KEY (graph, label),
    FOREIGN KEY (graph, src_label) REFERENCES creek.node_tables(graph, label) ON DELETE CASCADE,
    FOREIGN KEY (graph, dst_label) REFERENCES creek.node_tables(graph, label) ON DELETE CASCADE
);

-- pg_dump keeps the graph definitions (the tables belong to the extension).
SELECT pg_catalog.pg_extension_config_dump('creek.graph_generation', '');
SELECT pg_catalog.pg_extension_config_dump('creek.graphs', '');
SELECT pg_catalog.pg_extension_config_dump('creek.node_tables', '');
SELECT pg_catalog.pg_extension_config_dump('creek.rel_tables', '');

-- Every role may read the catalog (the privilege check on a query reads it as the caller);
-- changing it is left to the extension owner.
GRANT USAGE ON SCHEMA creek TO PUBLIC;
GRANT SELECT ON creek.graphs, creek.node_tables, creek.rel_tables TO PUBLIC;

-- Refuses what the worker must not read: anything but an ordinary or partitioned table (a view or
-- foreign table would run code or reach other servers as the worker's superuser), and a missing column.
CREATE FUNCTION creek._check_table(t regclass, cols name[]) RETURNS void
LANGUAGE plpgsql SET search_path = pg_catalog, pg_temp AS $$
DECLARE kind "char"; col name; bad regclass;
BEGIN
    SELECT relkind INTO kind FROM pg_catalog.pg_class WHERE oid OPERATOR(pg_catalog.=) t;
    IF kind IS NULL OR kind NOT IN ('r', 'p') THEN
        RAISE EXCEPTION 'creek: % is not a table (creek maps ordinary and partitioned tables only)', t;
    END IF;
    -- Reading the table reads its partitions and inheritance children (any depth): no foreign tables.
    SELECT c.oid::regclass INTO bad FROM pg_catalog.pg_class c
    WHERE c.oid OPERATOR(pg_catalog.=) ANY (ARRAY(
        WITH RECURSIVE m(relid) AS (
            SELECT inhrelid FROM pg_catalog.pg_inherits WHERE inhparent OPERATOR(pg_catalog.=) t
            UNION SELECT i.inhrelid FROM pg_catalog.pg_inherits i JOIN m ON i.inhparent OPERATOR(pg_catalog.=) m.relid)
        SELECT relid FROM m))
      AND c.relkind NOT IN ('r', 'p')
    LIMIT 1;
    IF bad IS NOT NULL THEN
        RAISE EXCEPTION 'creek: %, a partition or inheritance child of %, is not a table (no foreign tables)', bad, t;
    END IF;
    FOREACH col IN ARRAY cols LOOP
        IF NOT EXISTS (SELECT 1 FROM pg_catalog.pg_attribute
                       WHERE attrelid OPERATOR(pg_catalog.=) t AND attname OPERATOR(pg_catalog.=) col
                         AND attnum OPERATOR(pg_catalog.>) 0 AND NOT attisdropped) THEN
            RAISE EXCEPTION 'creek: table % has no column %', t, col;
        END IF;
    END LOOP;
END $$;

-- Only the graph's owner (or a role with its privileges) and superusers change a graph.
CREATE FUNCTION creek._check_owner(graph text) RETURNS void
LANGUAGE plpgsql SET search_path = pg_catalog, pg_temp AS $$
DECLARE o regrole;
BEGIN
    SELECT owner INTO o FROM creek.graphs WHERE name OPERATOR(pg_catalog.=) graph;
    IF NOT FOUND THEN
        RAISE EXCEPTION 'creek: graph % does not exist', graph;
    END IF;
    IF NOT (SELECT rolsuper FROM pg_catalog.pg_roles WHERE rolname OPERATOR(pg_catalog.=) CURRENT_USER)
       AND NOT pg_catalog.pg_has_role(CURRENT_USER, o, 'USAGE') THEN
        RAISE EXCEPTION 'creek: permission denied to change graph %', graph
            USING ERRCODE = 'insufficient_privilege',
                  DETAIL = pg_catalog.format('Only the graph''s owner (role %s) and superusers may refresh it or change its mapping.', o);
    END IF;
END $$;

CREATE FUNCTION creek.create_graph(graph text) RETURNS void
LANGUAGE sql SET search_path = pg_catalog, pg_temp AS $$ INSERT INTO creek.graphs(name) VALUES (graph) $$;

CREATE FUNCTION creek._unload(graph text) RETURNS void
AS 'MODULE_PATHNAME', 'creek_unload' LANGUAGE C STRICT;
REVOKE ALL ON FUNCTION creek._unload(text) FROM PUBLIC;

-- Removes the definition and frees the worker's GPU copy at once (should the transaction roll back,
-- the definition stays and needs creek.refresh again).
CREATE FUNCTION creek.drop_graph(graph text) RETURNS void
LANGUAGE plpgsql SET search_path = pg_catalog, pg_temp AS $$
BEGIN
    PERFORM creek._check_owner(graph);
    DELETE FROM creek.graphs WHERE name OPERATOR(pg_catalog.=) graph;
    IF NOT FOUND THEN
        RAISE EXCEPTION 'creek: graph % does not exist', graph;
    END IF;
    PERFORM creek._unload(graph);
END $$;

CREATE FUNCTION creek.add_node_table(graph text, label text, tbl regclass, key_column name)
RETURNS void LANGUAGE plpgsql SET search_path = pg_catalog, pg_temp AS $$
BEGIN
    PERFORM creek._check_owner(graph);
    PERFORM creek._check_table(tbl, ARRAY[key_column]);
    INSERT INTO creek.node_tables(graph, label, relid, key_column) VALUES (graph, label, tbl, key_column);
END $$;

CREATE FUNCTION creek.add_rel_table(graph text, label text, tbl regclass, src_column name,
                                    dst_column name, src_label text, dst_label text)
RETURNS void LANGUAGE plpgsql SET search_path = pg_catalog, pg_temp AS $$
BEGIN
    PERFORM creek._check_owner(graph);
    PERFORM creek._check_table(tbl, ARRAY[src_column, dst_column]);
    INSERT INTO creek.rel_tables(graph, label, relid, src_column, dst_column, src_label, dst_label)
    VALUES (graph, label, tbl, src_column, dst_column, src_label, dst_label);
END $$;

-- Reads the mapped tables (one snapshot) into the GPU worker's copy of the graph. Returns what
-- was loaded and how long it took. Sees committed data only. Only the graph's owner (or a role with
-- its privileges) and superusers may call it, and only if they may read every mapped table. The copy
-- also holds a projected graph named after the graph (all its node and rel tables), so creek.cypher
-- can CALL graph algorithms on it: CALL page_rank('<graph>') RETURN node, rank.
CREATE FUNCTION creek.refresh(graph text) RETURNS jsonb
AS 'MODULE_PATHNAME', 'creek_refresh' LANGUAGE C STRICT;

-- Runs a read-only Cypher query on the graph's GPU copy; one jsonb object per result row, keys are
-- the result's column names. The engine runs it on a restricted connection: no writes, files,
-- extensions, ATTACH or settings. params: a jsonb object with a value for each $name of the query
-- (numbers that are integers become INT64, other numbers DOUBLE; arrays lists, objects structs).
-- Calls from concurrent sessions with the same graph, query text and parameter types are run as one
-- batch on the GPU: give the values as params instead of writing them into the query text.
-- NULL graph or query returns no rows.
CREATE FUNCTION creek.cypher(graph text, query text, params jsonb DEFAULT NULL) RETURNS SETOF jsonb
AS 'MODULE_PATHNAME', 'creek_cypher' LANGUAGE C;

-- The worker's state: pid, database, the loaded graphs the caller may read.
CREATE FUNCTION creek.worker_status() RETURNS jsonb
AS 'MODULE_PATHNAME', 'creek_worker_status' LANGUAGE C STRICT;
