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

-- Valid time (optional, per table): `valid_from` names the column that says since when a row's fact
-- holds, `valid_to` the column that says until when (exclusive; NULL or 'infinity' = still holds). With
-- valid_from alone a row holds from that moment on. Columns of type timestamptz, timestamp (read as
-- UTC), date, or bigint / integer / smallint (any unit, e.g. a version number); all the valid-time
-- columns of one graph are of one kind: timestamps, dates or integers. PostgreSQL tables have no
-- transaction time, so creek has none: the GPU copy is the tables as of the last creek.refresh.
CREATE TABLE creek.node_tables (
    graph      text NOT NULL REFERENCES creek.graphs(name) ON DELETE CASCADE,
    label      text NOT NULL,
    relid      regclass NOT NULL,
    key_column name NOT NULL,
    valid_from name,
    valid_to   name,
    PRIMARY KEY (graph, label),
    CHECK (valid_to IS NULL OR valid_from IS NOT NULL)
);

CREATE TABLE creek.rel_tables (
    graph      text NOT NULL REFERENCES creek.graphs(name) ON DELETE CASCADE,
    label      text NOT NULL,
    relid      regclass NOT NULL,
    src_column name NOT NULL,
    dst_column name NOT NULL,
    src_label  text NOT NULL,
    dst_label  text NOT NULL,
    valid_from name,
    valid_to   name,
    PRIMARY KEY (graph, label),
    CHECK (valid_to IS NULL OR valid_from IS NOT NULL),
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

-- The kind of time a column holds: 'timestamp' (timestamptz, timestamp), 'date' or 'integer' (bigint,
-- integer, smallint); domains count as their base type. Anything else cannot be a valid-time column.
CREATE FUNCTION creek._time_kind(t regclass, col name) RETURNS text
LANGUAGE plpgsql STABLE SET search_path = pg_catalog, pg_temp AS $$
DECLARE typ oid; base oid;
BEGIN
    SELECT atttypid INTO typ FROM pg_catalog.pg_attribute
    WHERE attrelid OPERATOR(pg_catalog.=) t AND attname OPERATOR(pg_catalog.=) col
      AND attnum OPERATOR(pg_catalog.>) 0 AND NOT attisdropped;
    IF typ IS NULL THEN
        RAISE EXCEPTION 'creek: table % has no column %', t, col;
    END IF;
    LOOP
        SELECT typbasetype INTO base FROM pg_catalog.pg_type
        WHERE oid OPERATOR(pg_catalog.=) typ AND typtype OPERATOR(pg_catalog.=) 'd';
        EXIT WHEN NOT FOUND;
        typ := base;
    END LOOP;
    IF typ IN ('pg_catalog.timestamptz'::regtype, 'pg_catalog.timestamp'::regtype) THEN
        RETURN 'timestamp';
    ELSIF typ OPERATOR(pg_catalog.=) 'pg_catalog.date'::regtype THEN
        RETURN 'date';
    ELSIF typ IN ('pg_catalog.int8'::regtype, 'pg_catalog.int4'::regtype, 'pg_catalog.int2'::regtype) THEN
        RETURN 'integer';
    END IF;
    RAISE EXCEPTION 'creek: column % of % is %, which cannot hold a valid time', col, t, typ::regtype
        USING ERRCODE = 'datatype_mismatch',
              HINT = 'Valid-time columns are timestamptz, timestamp, date, bigint, integer or smallint.';
END $$;

-- The valid-time declaration of a table that is being mapped into `g` (creek.refresh checks the same
-- again, against the tables as they are then). The GPU copy keeps each row's period in two properties
-- of its own, _valid_from and _valid_to, so those names are taken in a graph that uses time.
CREATE FUNCTION creek._check_time(g text, t regclass, vfrom name, vto name) RETURNS void
LANGUAGE plpgsql SET search_path = pg_catalog, pg_temp AS $$
DECLARE kind text; other text; r record; uses_time boolean;
BEGIN
    IF vfrom IS NULL AND vto IS NOT NULL THEN
        RAISE EXCEPTION 'creek: valid_to needs valid_from (the column that says since when a row holds)';
    END IF;
    uses_time := vfrom IS NOT NULL
        OR EXISTS (SELECT 1 FROM creek.node_tables WHERE graph OPERATOR(pg_catalog.=) g AND valid_from IS NOT NULL)
        OR EXISTS (SELECT 1 FROM creek.rel_tables WHERE graph OPERATOR(pg_catalog.=) g AND valid_from IS NOT NULL);
    IF uses_time AND EXISTS (SELECT 1 FROM pg_catalog.pg_attribute
                             WHERE attrelid OPERATOR(pg_catalog.=) t AND attname IN ('_valid_from', '_valid_to')
                               AND attnum OPERATOR(pg_catalog.>) 0 AND NOT attisdropped) THEN
        RAISE EXCEPTION 'creek: table % has a column named _valid_from or _valid_to; a graph with valid time keeps those names for itself', t;
    END IF;
    IF vfrom IS NULL THEN
        RETURN;
    END IF;
    IF vfrom OPERATOR(pg_catalog.=) vto THEN
        RAISE EXCEPTION 'creek: valid_from and valid_to are the same column (%)', vfrom;
    END IF;
    kind := creek._time_kind(t, vfrom);
    IF vto IS NOT NULL AND creek._time_kind(t, vto) OPERATOR(pg_catalog.<>) kind THEN
        RAISE EXCEPTION 'creek: valid_from (%) is a % and valid_to (%) is a %; both must be of one kind',
            vfrom, kind, vto, creek._time_kind(t, vto) USING ERRCODE = 'datatype_mismatch';
    END IF;
    FOR r IN SELECT label, relid, valid_from FROM creek.node_tables
             WHERE graph OPERATOR(pg_catalog.=) g AND valid_from IS NOT NULL
             UNION ALL
             SELECT label, relid, valid_from FROM creek.rel_tables
             WHERE graph OPERATOR(pg_catalog.=) g AND valid_from IS NOT NULL LOOP
        BEGIN
            other := creek._time_kind(r.relid, r.valid_from);
        EXCEPTION WHEN OTHERS THEN
            CONTINUE;   -- that table changed since it was mapped: creek.refresh reports it
        END;
        IF other OPERATOR(pg_catalog.<>) kind THEN
            RAISE EXCEPTION 'creek: % holds a % but the valid time of % in graph % is a %; a graph has one kind of time',
                vfrom, kind, r.label, g, other USING ERRCODE = 'datatype_mismatch';
        END IF;
    END LOOP;
    -- Tables mapped before this graph used time must leave the two names free as well.
    FOR r IN SELECT relid FROM creek.node_tables WHERE graph OPERATOR(pg_catalog.=) g
             UNION SELECT relid FROM creek.rel_tables WHERE graph OPERATOR(pg_catalog.=) g LOOP
        IF EXISTS (SELECT 1 FROM pg_catalog.pg_attribute
                   WHERE attrelid OPERATOR(pg_catalog.=) r.relid AND attname IN ('_valid_from', '_valid_to')
                     AND attnum OPERATOR(pg_catalog.>) 0 AND NOT attisdropped) THEN
            RAISE EXCEPTION 'creek: table % of graph % has a column named _valid_from or _valid_to; a graph with valid time keeps those names for itself', r.relid, g;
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

-- valid_from / valid_to: see creek.node_tables. A node is in the graph AT VALID TIME t when
-- valid_from <= t and (valid_to is NULL or t < valid_to).
CREATE FUNCTION creek.add_node_table(graph text, label text, tbl regclass, key_column name,
                                     valid_from name DEFAULT NULL, valid_to name DEFAULT NULL)
RETURNS void LANGUAGE plpgsql SET search_path = pg_catalog, pg_temp AS $$
BEGIN
    PERFORM creek._check_owner(graph);
    PERFORM creek._check_table(tbl, ARRAY[key_column]);
    PERFORM creek._check_time(graph, tbl, valid_from, valid_to);
    INSERT INTO creek.node_tables(graph, label, relid, key_column, valid_from, valid_to)
    VALUES (graph, label, tbl, key_column, valid_from, valid_to);
END $$;

-- valid_from / valid_to: a relationship is in the graph AT VALID TIME t when its own period and those
-- of both end nodes hold t. valid_from is also the moment the relationship happens for time-respecting
-- paths (T_REACH, T_EARLIEST, ... and -[:LABEL* TEMPORAL ...]->).
CREATE FUNCTION creek.add_rel_table(graph text, label text, tbl regclass, src_column name,
                                    dst_column name, src_label text, dst_label text,
                                    valid_from name DEFAULT NULL, valid_to name DEFAULT NULL)
RETURNS void LANGUAGE plpgsql SET search_path = pg_catalog, pg_temp AS $$
BEGIN
    PERFORM creek._check_owner(graph);
    PERFORM creek._check_table(tbl, ARRAY[src_column, dst_column]);
    PERFORM creek._check_time(graph, tbl, valid_from, valid_to);
    INSERT INTO creek.rel_tables(graph, label, relid, src_column, dst_column, src_label, dst_label,
                                 valid_from, valid_to)
    VALUES (graph, label, tbl, src_column, dst_column, src_label, dst_label, valid_from, valid_to);
END $$;

-- Reads the mapped tables (one snapshot) into the GPU worker's copy of the graph. Returns what
-- was loaded and how long it took. Sees committed data only. Only the graph's owner (or a role with
-- its privileges) and superusers may call it, and only if they may read every mapped table. The copy
-- also holds a projected graph named after the graph (all its node and rel tables), so creek.cypher
-- can CALL graph algorithms on it: CALL page_rank('<graph>') RETURN node, rank.
-- With valid time: every row of a table mapped with valid_from must have a value there (a NULL fails
-- the refresh); valid_to NULL or 'infinity' is an open end; a valid_to before valid_from is a row that
-- is in no snapshot. The copy then also holds a temporal projection named after the graph, over the
-- rel tables with valid time, for the T_* functions: CALL T_REACH('<graph>', seeds := [...]). The
-- result's "time" entry lists the tables with valid time and says whether that projection exists.
CREATE FUNCTION creek.refresh(graph text) RETURNS jsonb
AS 'MODULE_PATHNAME', 'creek_refresh' LANGUAGE C STRICT;

-- Runs a read-only Cypher query on the graph's GPU copy; one jsonb object per result row, keys are
-- the result's column names. The engine runs it on a restricted connection: no writes, files,
-- extensions, ATTACH or settings. Time, on tables mapped with valid_from: MATCH ... AT VALID TIME t,
-- DURING / THROUGHOUT VALID TIME PERIOD(a, b), SEQUENCED queries, time-respecting paths and the
-- read-only T_* functions; a query without a time clause sees every row, as before.
-- params: a jsonb object with a value for each $name of the query
-- (numbers that are integers become INT64, other numbers DOUBLE; arrays lists, objects structs).
-- Calls from concurrent sessions with the same graph, query text and parameter types are run as one
-- batch on the GPU: give the values as params instead of writing them into the query text.
-- NULL graph or query returns no rows.
CREATE FUNCTION creek.cypher(graph text, query text, params jsonb DEFAULT NULL) RETURNS SETOF jsonb
AS 'MODULE_PATHNAME', 'creek_cypher' LANGUAGE C;

-- The worker's state: pid, database, the loaded graphs the caller may read.
CREATE FUNCTION creek.worker_status() RETURNS jsonb
AS 'MODULE_PATHNAME', 'creek_worker_status' LANGUAGE C STRICT;
