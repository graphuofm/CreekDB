// TPC-H schema as node tables, with the same column types DuckDB's dbgen uses. There are no rel
// tables: every join is a property equality (the relational path). partsupp and lineitem have
// composite keys in TPC-H and a node table takes a single primary key, so each gets a SERIAL
// surrogate (ps_id, l_id) that no query reads.
CREATE NODE TABLE region(r_regionkey INT32 PRIMARY KEY, r_name STRING, r_comment STRING);
CREATE NODE TABLE nation(n_nationkey INT32 PRIMARY KEY, n_name STRING, n_regionkey INT32, n_comment STRING);
CREATE NODE TABLE part(p_partkey INT64 PRIMARY KEY, p_name STRING, p_mfgr STRING, p_brand STRING, p_type STRING,
    p_size INT32, p_container STRING, p_retailprice DECIMAL(15,2), p_comment STRING);
CREATE NODE TABLE supplier(s_suppkey INT64 PRIMARY KEY, s_name STRING, s_address STRING, s_nationkey INT32,
    s_phone STRING, s_acctbal DECIMAL(15,2), s_comment STRING);
CREATE NODE TABLE partsupp(ps_id SERIAL PRIMARY KEY, ps_partkey INT64, ps_suppkey INT64, ps_availqty INT64,
    ps_supplycost DECIMAL(15,2), ps_comment STRING);
CREATE NODE TABLE customer(c_custkey INT64 PRIMARY KEY, c_name STRING, c_address STRING, c_nationkey INT32,
    c_phone STRING, c_acctbal DECIMAL(15,2), c_mktsegment STRING, c_comment STRING);
CREATE NODE TABLE orders(o_orderkey INT64 PRIMARY KEY, o_custkey INT64, o_orderstatus STRING,
    o_totalprice DECIMAL(15,2), o_orderdate DATE, o_orderpriority STRING, o_clerk STRING,
    o_shippriority INT32, o_comment STRING);
CREATE NODE TABLE lineitem(l_id SERIAL PRIMARY KEY, l_orderkey INT64, l_partkey INT64, l_suppkey INT64,
    l_linenumber INT64, l_quantity DECIMAL(15,2), l_extendedprice DECIMAL(15,2), l_discount DECIMAL(15,2),
    l_tax DECIMAL(15,2), l_returnflag STRING, l_linestatus STRING, l_shipdate DATE, l_commitdate DATE,
    l_receiptdate DATE, l_shipinstruct STRING, l_shipmode STRING, l_comment STRING);
