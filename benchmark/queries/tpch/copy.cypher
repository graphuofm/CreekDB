// Run from the directory holding the Parquet files (dbgen output). The SERIAL columns are filled
// by COPY, so partsupp and lineitem name their columns.
COPY region FROM 'region.parquet';
COPY nation FROM 'nation.parquet';
COPY part FROM 'part.parquet';
COPY supplier FROM 'supplier.parquet';
COPY partsupp(ps_partkey, ps_suppkey, ps_availqty, ps_supplycost, ps_comment) FROM 'partsupp.parquet';
COPY customer FROM 'customer.parquet';
COPY orders FROM 'orders.parquet';
COPY lineitem(l_orderkey, l_partkey, l_suppkey, l_linenumber, l_quantity, l_extendedprice, l_discount, l_tax,
    l_returnflag, l_linestatus, l_shipdate, l_commitdate, l_receiptdate, l_shipinstruct, l_shipmode, l_comment)
    FROM 'lineitem.parquet';
