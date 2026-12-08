"""AP-06, AP-09: results and frames between the engine and cuDF, torch, PyArrow, pandas and polars, in
one process with one libcudf. Run by ctest as python.interop in conda env creekdb-py.
"""
import datetime
import decimal
import gc
import os
import sys
import unittest

import cudf
import pandas as pd
import polars as pl
import pyarrow as pa
import pylibcudf as plc
import torch

import creekdb

GPU_MEMORY = 1 << 30


def data_pointer(plc_column):
    data = plc_column.data()
    return data.ptr if data is not None else 0


def same_buffers(testcase, engine, consumer, path):
    testcase.assertEqual(engine["data"], data_pointer(consumer), f"{path}: data")
    if engine["null_mask"]:
        testcase.assertEqual(engine["null_mask"], consumer.null_mask().ptr, f"{path}: null mask")
    children = consumer.children()
    testcase.assertEqual(len(engine["children"]), len(children), path)
    for i, (e, c) in enumerate(zip(engine["children"], children)):
        same_buffers(testcase, e, c, f"{path}.{i}")


class OneLibrary(unittest.TestCase):
    def test_each_library_once(self):
        import cugraph  # noqa: F401
        import torch_geometric  # noqa: F401

        db = creekdb.Database(gpu_memory_limit=GPU_MEMORY)
        conn = creekdb.Connection(db)
        conn.execute("UNWIND [1, 2] AS x RETURN x").to_cudf()
        loaded = creekdb.check_single_libraries()
        prefix = os.path.realpath(sys.prefix)
        for name in ("libcudf", "librmm", "libcugraph", "libkvikio", "libcudart", "libstdc++"):
            self.assertIn(name, loaded)
            self.assertTrue(loaded[name].startswith(prefix), f"{name}: {loaded[name]}")
        conn.close()
        db.close()


class Results(unittest.TestCase):
    @classmethod
    def setUpClass(cls):
        cls.db = creekdb.Database(gpu_memory_limit=GPU_MEMORY)
        cls.conn = creekdb.Connection(cls.db)
        cls.conn.execute(
            "CREATE NODE TABLE Person(id INT64 PRIMARY KEY, name STRING, age INT32, score DOUBLE, ok BOOLEAN, "
            "tags STRING[], emb FLOAT[3], info STRUCT(city STRING, zip INT64), born DATE, seen TIMESTAMP, "
            "money DECIMAL(10, 2), big DECIMAL(30, 3), raw BLOB, note STRING)"
        )
        for i in range(5):
            note = "NULL" if i % 2 else f"'n{i}'"
            cls.conn.execute(
                f"CREATE (:Person {{id: {i}, name: 'p{i}', age: {20 + i}, score: {i * 1.5}, ok: {str(i % 2 == 0).lower()}, "
                f"tags: ['a{i}', 'b'], emb: [{i}.0, 1.0, 2.0], info: {{city: 'c{i}', zip: {i}}}, "
                f"born: date('2000-01-0{i + 1}'), seen: timestamp('2020-01-01 00:00:0{i}'), money: {i}.25, "
                f"big: {i}.125, raw: BLOB('\\\\xAA\\\\x0{i}'), note: {note}}})"
            )

    @classmethod
    def tearDownClass(cls):
        cls.conn.close()
        cls.db.close()

    def everything(self):
        return self.conn.execute(
            "MATCH (p:Person) RETURN p.id AS id, p.name AS name, p.age AS age, p.score AS score, p.ok AS ok, "
            "p.tags AS tags, p.emb AS emb, p.info AS info, p.born AS born, p.seen AS seen, p.money AS money, "
            "p.big AS big, p.note AS note ORDER BY id"
        )

    def test_cudf_is_the_same_memory(self):
        r = self.everything()
        buffers = dict(zip(r.get_column_names(), r._device_buffers()))
        frame = r.to_cudf()
        # Every buffer, nested ones and null masks included, except the two conversions cuDF needs:
        # Arrow booleans are bits, and cuDF Python has no days resolution.
        for name in ("id", "name", "age", "score", "tags", "emb", "info", "seen", "money", "big", "note"):
            same_buffers(self, buffers[name], frame[name]._column.plc_column, name)
        self.assertEqual(frame["id"].to_arrow().to_pylist(), list(range(5)))
        self.assertEqual(frame["ok"].to_arrow().to_pylist(), [True, False, True, False, True])
        self.assertEqual(frame["born"].to_arrow().to_pylist()[1], datetime.datetime(2000, 1, 2))
        self.assertEqual(frame["info"].struct.field("city").to_arrow().to_pylist()[2], "c2")
        self.assertEqual(frame["tags"].list.leaves.to_arrow().to_pylist()[:2], ["a0", "b"])
        self.assertEqual(frame["note"].to_arrow().to_pylist(), ["n0", None, "n2", None, "n4"])
        self.assertEqual(float(frame["money"].sum()), 11.25)
        # The result stays readable and exports again, over the same memory.
        self.assertEqual(r.get_value(3, 1), "p3")
        self.assertEqual(data_pointer(r.to_cudf()["id"]._column.plc_column), buffers["id"]["data"])

    def test_torch_is_the_same_memory(self):
        r = self.everything()
        buffers = dict(zip(r.get_column_names(), r._device_buffers()))
        age = r.to_torch("age")
        self.assertEqual(age.device.type, "cuda")
        self.assertEqual(age.dtype, torch.int32)
        self.assertEqual(age.data_ptr(), buffers["age"]["data"])
        self.assertEqual(age.tolist(), [20, 21, 22, 23, 24])
        emb = r.to_torch("emb")
        self.assertEqual(emb.shape, (5, 3))
        self.assertEqual(emb.dtype, torch.float32)
        self.assertEqual(emb.data_ptr(), buffers["emb"]["children"][1]["data"])
        self.assertEqual(emb[2].tolist(), [2.0, 1.0, 2.0])
        ok = r.to_torch("ok")
        self.assertEqual(ok.dtype, torch.bool)
        self.assertEqual(ok.data_ptr(), buffers["ok"]["data"])
        self.assertEqual(ok.tolist(), [True, False, True, False, True])
        self.assertEqual(r.to_torch("seen").dtype, torch.int64)
        cpu = r.to_torch("score", device="cpu")
        self.assertEqual(cpu.device.type, "cpu")
        self.assertEqual(cpu.tolist(), [i * 1.5 for i in range(5)])
        # Arithmetic with tensors torch allocated: one context, one device.
        self.assertEqual(float((r.to_torch("score") * torch.ones(5, device="cuda")).sum()), 15.0)
        with self.assertRaisesRegex(ValueError, "NULLs"):
            r.to_torch("note")
        with self.assertRaises(TypeError):
            r.to_torch("name")
        columns = self.conn.execute("RETURN 1 AS a, 2.5 AS b").to_torch()
        self.assertEqual(sorted(columns), ["a", "b"])

    def test_lifetime(self):
        # The frame and the tensor hold the buffers past the result, the connection and the
        # database; the buffers go when the last holder does.
        db = creekdb.Database(gpu_memory_limit=GPU_MEMORY)
        conn = creekdb.Connection(db)
        conn.execute("CREATE NODE TABLE L(id INT64 PRIMARY KEY)")
        n = 2_000_000
        frame = pa.table({"id": pa.array(range(n), type=pa.int64())})
        conn.copy_from("L", frame)
        gc.collect()
        before = creekdb._creekdb._memory_used()
        r = conn.execute("MATCH (l:L) RETURN l.id + 1 AS x")
        held = creekdb._creekdb._memory_used()
        self.assertGreaterEqual(held - before, n * 8)
        df = r.to_cudf()
        tensor = r.to_torch("x")
        pointer = tensor.data_ptr()
        del r
        gc.collect()
        conn.close()
        db.close()
        gc.collect()
        self.assertEqual(df["x"].sum(), n * (n + 1) // 2)
        self.assertEqual(int(tensor.sum()), n * (n + 1) // 2)
        self.assertEqual(data_pointer(df["x"]._column.plc_column), pointer)
        del df
        gc.collect()
        self.assertEqual(int(tensor.max()), n)  # still held by the tensor
        del tensor
        gc.collect()
        self.assertLess(creekdb._creekdb._memory_used(), held - n * 4)

    def test_frames_out_exact(self):
        expected_money = [decimal.Decimal(f"{i}.25") for i in range(5)]
        r = self.everything()
        table = r.to_arrow()
        self.assertEqual(table.column("id").to_pylist(), list(range(5)))
        self.assertEqual(table.column("money").to_pylist(), expected_money)
        self.assertEqual(table.column("big").to_pylist()[1], decimal.Decimal("1.125"))
        self.assertEqual(table.column("born").to_pylist()[0], datetime.date(2000, 1, 1))
        self.assertEqual(table.column("seen").to_pylist()[1], datetime.datetime(2020, 1, 1, 0, 0, 1))
        self.assertEqual(table.column("info").to_pylist()[3], {"city": "c3", "zip": 3})
        self.assertEqual(table.column("tags").to_pylist()[0], ["a0", "b"])
        self.assertEqual(table.column("note").null_count, 2)
        self.assertEqual(table.schema.names, r.get_column_names())
        pdf = r.to_pandas()
        self.assertEqual(pdf["id"].dtype, "int64")
        self.assertEqual(list(pdf["money"]), expected_money)
        self.assertEqual(pdf["born"][0], datetime.date(2000, 1, 1))
        self.assertEqual(pdf["seen"][1], pd.Timestamp("2020-01-01 00:00:01"))
        self.assertEqual(pdf["info"][3], {"city": "c3", "zip": 3})
        self.assertTrue(pd.isna(pdf["note"][1]))
        ldf = r.to_polars()
        self.assertEqual(ldf["id"].to_list(), list(range(5)))
        self.assertEqual(ldf["money"].to_list(), expected_money)
        self.assertEqual(ldf["born"].to_list()[0], datetime.date(2000, 1, 1))
        self.assertEqual(ldf["info"].to_list()[3], {"city": "c3", "zip": 3})
        self.assertEqual(ldf["note"].to_list(), ["n0", None, "n2", None, "n4"])
        # The result is still there; other names for the same conversions.
        self.assertEqual(len(r), 5)
        self.assertEqual(list(r.get_as_df()["age"]), [20, 21, 22, 23, 24])

    def test_null_integers_stay_exact(self):
        big = 2**53 + 1  # a double cannot hold this
        pdf = self.conn.execute(f"UNWIND [{big}, NULL] AS x RETURN x").to_pandas()
        self.assertEqual(str(pdf["x"].dtype), "Int64")
        self.assertEqual(int(pdf["x"][0]), big)
        self.assertTrue(pd.isna(pdf["x"][1]))

    def test_other_value_types(self):
        table = self.conn.execute(
            "RETURN BLOB('\\\\xAA\\\\xBB') AS raw, UUID('a0eebc99-9c0b-4ef8-bb6d-6bb9bd380a11') AS u, "
            "CAST('2024-01-01 00:00:00+00' AS TIMESTAMP_TZ) AS z, "
            "PERIOD(timestamp('2024-01-01'), timestamp('2024-02-01')) AS p, interval('2 days') AS i, "
            "map(['a'], [1]) AS m"
        ).to_arrow()
        self.assertEqual(table.column("raw").type, pa.binary())
        self.assertEqual(table.column("raw").to_pylist(), [b"\xaa\xbb"])
        self.assertEqual(table.column("u").to_pylist(), ["a0eebc99-9c0b-4ef8-bb6d-6bb9bd380a11"])
        self.assertEqual(table.column("z").type, pa.timestamp("us", tz="UTC"))
        self.assertEqual(
            table.column("p").to_pylist(),
            [{"start": datetime.datetime(2024, 1, 1), "end": datetime.datetime(2024, 2, 1)}],
        )
        self.assertEqual(table.column("i").to_pylist()[0]["days"], 2)
        # An unbounded PERIOD is None to Python, in a cell as in a frame.
        result = self.conn.execute("RETURN PERIOD(timestamp('2024-01-01'), NULL) AS p")
        self.assertEqual(result.get_value(0, 0), (datetime.datetime(2024, 1, 1), None))
        self.assertEqual(result.to_arrow().column("p").to_pylist(), [{"start": datetime.datetime(2024, 1, 1), "end": None}])
        self.assertEqual(table.column("m").to_pylist(), [[{"key": "a", "value": 1}]])

    def test_empty_and_no_rows(self):
        r = self.conn.execute("MATCH (p:Person) WHERE p.id < 0 RETURN p.id AS id, p.name AS name")
        self.assertEqual(len(r.to_cudf()), 0)
        self.assertEqual(r.to_arrow().num_rows, 0)
        self.assertEqual(len(r.to_pandas()), 0)
        self.assertEqual(r.to_polars().height, 0)
        self.assertEqual(r.to_torch("id").shape, (0,))


def sample(n=4):
    """Columns of every type a frame library round-trips, as Python values."""
    return {
        "id": list(range(n)),
        "i32": [None if i == 1 else 2**30 + i for i in range(n)],
        "f": [i / 4 for i in range(n)],
        "s": [None if i == 2 else f"héllo {i}" for i in range(n)],
        "b": [i % 2 == 0 for i in range(n)],
        "d": [datetime.date(2024, 1, 1 + i) for i in range(n)],
        "t": [datetime.datetime(2024, 1, 1, 12, 0, 0, i) for i in range(n)],
        "x": [decimal.Decimal(f"{i}.25") for i in range(n)],
        "l": [[i, i + 1] for i in range(n)],
        "st": [{"a": i, "b": f"v{i}"} for i in range(n)],
    }


def arrow_sample(n=4):
    return pa.table(
        sample(n),
        schema=pa.schema(
            [
                ("id", pa.int64()),
                ("i32", pa.int32()),
                ("f", pa.float64()),
                ("s", pa.string()),
                ("b", pa.bool_()),
                ("d", pa.date32()),
                ("t", pa.timestamp("us")),
                ("x", pa.decimal128(10, 2)),
                ("l", pa.list_(pa.int64())),
                ("st", pa.struct([("a", pa.int64()), ("b", pa.string())])),
            ]
        ),
    )


DDL = (
    "(id INT64 PRIMARY KEY, i32 INT32, f DOUBLE, s STRING, b BOOLEAN, d DATE, t TIMESTAMP, x DECIMAL(10, 2), "
    "l INT64[], st STRUCT(a INT64, b STRING))"
)
RETURN = (
    "n.id AS id, n.i32 AS i32, n.f AS f, n.s AS s, n.b AS b, n.d AS d, n.t AS t, n.x AS x, n.l AS l, n.st AS st"
)


class FramesIn(unittest.TestCase):
    @classmethod
    def setUpClass(cls):
        cls.db = creekdb.Database(gpu_memory_limit=GPU_MEMORY)
        cls.conn = creekdb.Connection(cls.db)
        cls.counter = 0

    @classmethod
    def tearDownClass(cls):
        cls.conn.close()
        cls.db.close()

    def round_trip(self, frame, n=4, load=True):
        """COPY the frame into a new table, LOAD it, read both back: all equal to sample(n)."""
        FramesIn.counter += 1
        table = f"T{FramesIn.counter}"
        self.conn.execute(f"CREATE NODE TABLE {table}{DDL}")
        self.conn.execute(f"COPY {table} FROM $df", {"df": frame})
        got = self.conn.execute(f"MATCH (n:{table}) RETURN {RETURN} ORDER BY id").to_arrow().to_pydict()
        self.assertEqual(got, sample(n))
        if load:
            loaded = self.conn.execute("LOAD FROM $df RETURN * ORDER BY id", {"df": frame}).to_arrow().to_pydict()
            self.assertEqual(loaded, sample(n))
        return table

    def test_pyarrow(self):
        self.round_trip(arrow_sample())

    def test_pyarrow_record_batch_and_chunks(self):
        table = arrow_sample()
        self.round_trip(table.to_batches()[0])
        chunked = pa.concat_tables([table.slice(0, 1), table.slice(1, 2), table.slice(3, 1)])
        self.assertEqual(chunked.column("id").num_chunks, 3)
        self.round_trip(chunked)

    def test_pandas(self):
        frame = arrow_sample().to_pandas()
        # An integer column with a NULL is floats in pandas: use the nullable dtype, as to_pandas does.
        frame["i32"] = pd.array(sample()["i32"], dtype="Int32")
        table = self.round_trip(frame)
        back = self.conn.execute(f"MATCH (n:{table}) RETURN n.id AS id, n.i32 AS i32 ORDER BY id").to_pandas()
        pd.testing.assert_series_equal(back["i32"], frame["i32"], check_names=False)

    def test_polars(self):
        frame = pl.from_arrow(arrow_sample())
        table = self.round_trip(frame)
        back = self.conn.execute(f"MATCH (n:{table}) RETURN {RETURN} ORDER BY id").to_polars()
        self.assertTrue(back.equals(frame))
        self.round_trip(frame.lazy())

    def test_cudf(self):
        frame = cudf.DataFrame.from_arrow(arrow_sample())
        table = self.round_trip(frame, load=False)
        back = self.conn.execute(f"MATCH (n:{table}) RETURN {RETURN} ORDER BY id").to_cudf()
        expected = sample()
        # cuDF Python has no date type: DATE reads as a datetime at midnight.
        expected["d"] = [datetime.datetime(d.year, d.month, d.day) for d in expected["d"]]
        self.assertEqual(back.to_arrow().to_pydict(), expected)
        # LOAD FROM keeps the frame's own types (a datetime column), on the GPU.
        loaded = self.conn.execute("LOAD FROM $df RETURN * ORDER BY id", {"df": frame}).to_arrow().to_pydict()
        self.assertEqual(loaded, expected)
        # A frame's own struct and list columns keep their field names.
        self.assertEqual(self.conn.execute("LOAD FROM $df RETURN st.b ORDER BY id", {"df": frame}).get_all()[1], ["v1"])
        # Another row order: the index does not count.
        shuffled = frame.sort_values("id", ascending=False)
        rows = self.conn.execute("LOAD FROM $df RETURN id", {"df": shuffled}).get_all()
        self.assertEqual([r[0] for r in rows], [3, 2, 1, 0])

    def test_result_as_frame(self):
        result = self.conn.execute("UNWIND [1, 2] AS x RETURN x")
        self.assertEqual(self.conn.execute("LOAD FROM $r RETURN x * 2 ORDER BY x", {"r": result}).get_all(), [[2], [4]])

    def test_copy_from_and_register(self):
        self.conn.execute("CREATE NODE TABLE N(id INT64 PRIMARY KEY, name STRING)")
        self.conn.execute("CREATE REL TABLE E(FROM N TO N, w DOUBLE)")
        self.conn.copy_from("N", pd.DataFrame({"id": [1, 2, 3], "name": ["a", "b", "c"]}))
        self.conn.copy_from("E", pl.DataFrame({"src": [1, 2], "dst": [2, 3], "w": [0.5, 1.5]}))
        rows = self.conn.execute("MATCH (a:N)-[e:E]->(b:N) RETURN a.name, b.name, e.w ORDER BY e.w").get_all()
        self.assertEqual(rows, [["a", "b", 0.5], ["b", "c", 1.5]])
        # A rel table with several FROM-TO pairs.
        self.conn.execute("CREATE NODE TABLE M(id INT64 PRIMARY KEY)")
        self.conn.execute("CREATE REL TABLE Multi(FROM N TO N, FROM N TO M)")
        self.conn.copy_from("M", pd.DataFrame({"id": [9]}))
        self.conn.copy_from("Multi", pd.DataFrame({"s": [1], "d": [9]}), **{"from": "N", "to": "M"})
        self.assertEqual(self.conn.execute("MATCH (a:N)-[:Multi]->(b:M) RETURN a.id, b.id").get_all(), [[1, 9]])
        self.conn.register("people", cudf.DataFrame({"k": [3, 1], "v": ["x", "y"]}))
        joined = self.conn.execute(
            "LOAD FROM people MATCH (n:N) WHERE n.id = k RETURN n.name, v ORDER BY n.name"
        ).get_all()
        self.assertEqual(joined, [["a", "y"], ["c", "x"]])
        self.conn.unregister_table("people")
        with self.assertRaises(RuntimeError):
            self.conn.execute("LOAD FROM people RETURN *")

    def test_host_types_without_an_engine_type(self):
        # Dictionary, large and fixed-size variants, nanosecond and zoned timestamps.
        table = pa.table(
            {
                "cat": pa.array(["a", "b", "a"]).dictionary_encode(),
                "large": pa.array(["x", None, "z"], type=pa.large_string()),
                "fixed": pa.array([[1.0, 2.0]] * 3, type=pa.list_(pa.float32(), 2)),
                "biglist": pa.array([[1], [], [2, 3]], type=pa.large_list(pa.int64())),
                "ns": pa.array([1_000, 2_000, 3_000], type=pa.timestamp("ns")),
                "zoned": pa.array([0, 1, 2], type=pa.timestamp("us", tz="UTC")),
            }
        )
        got = self.conn.execute("LOAD FROM $t RETURN *", {"t": table}).to_arrow().to_pydict()
        self.assertEqual(got["cat"], ["a", "b", "a"])
        self.assertEqual(got["large"], ["x", None, "z"])
        self.assertEqual(got["fixed"], [[1.0, 2.0]] * 3)
        self.assertEqual(got["biglist"], [[1], [], [2, 3]])
        self.assertEqual(got["ns"][1], datetime.datetime(1970, 1, 1, 0, 0, 0, 2))
        self.assertEqual(got["zoned"][2], datetime.datetime(1970, 1, 1, 0, 0, 0, 2))
        pdf = pd.DataFrame({"cat": pd.Categorical(["u", "v"]), "txt": ["a", None]})
        self.assertEqual(self.conn.execute("LOAD FROM $t RETURN *", {"t": pdf}).get_all(), [["u", "a"], ["v", None]])
        ldf = pl.DataFrame({"cat": ["u", "v"], "txt": ["a", None]}, schema={"cat": pl.Categorical, "txt": pl.String})
        self.assertEqual(self.conn.execute("LOAD FROM $t RETURN *", {"t": ldf}).get_all(), [["u", "a"], ["v", None]])

    def test_arrow_of_a_result_comes_back_the_same(self):
        # Every logical type Arrow can carry: result -> Arrow -> client table -> result.
        query = (
            "RETURN 1 AS id, CAST(1.25 AS DECIMAL(5, 2)) AS d32, CAST(1.25 AS DECIMAL(15, 2)) AS d64, "
            "CAST(1.25 AS DECIMAL(25, 2)) AS d128, BLOB('\\\\xAA\\\\x00') AS raw, interval('1 month 2 days 3 seconds') AS iv, "
            "date('2024-02-29') AS day, timestamp('2024-02-29 01:02:03.5') AS ts, CAST(7 AS INT8) AS i8, "
            "CAST(200 AS UINT8) AS u8, CAST(1.5 AS FLOAT) AS f32, [{a: BLOB('\\\\xFF')}] AS nested"
        )
        result = self.conn.execute(query)
        table = result.to_arrow()
        again = self.conn.execute("LOAD FROM $t RETURN *", {"t": table})
        self.assertEqual(again.get_all(), result.get_all())
        self.assertEqual(again.to_arrow().to_pydict(), table.to_pydict())
        self.assertEqual(again.get_column_data_types()[1:6], result.get_column_data_types()[1:6])

    def test_blobs_and_durations_from_frames(self):
        table = pa.table(
            {
                "id": [1, 2],
                "raw": pa.array([b"\x00\xff", None], pa.binary()),
                "big": pa.array([b"\xfe", b""], pa.large_binary()),
                "span": pa.array([datetime.timedelta(days=2, seconds=3), None], pa.duration("ms")),
                "old": pa.array([datetime.datetime(2024, 1, 1), None], pa.date64()),
            }
        )
        self.conn.execute("CREATE NODE TABLE Bin(id INT64 PRIMARY KEY, raw BLOB, big BLOB, span INTERVAL, old DATE)")
        self.conn.execute("COPY Bin FROM $t", {"t": table})
        rows = self.conn.execute("MATCH (b:Bin) RETURN b.raw, b.big, b.span, b.old ORDER BY b.id").get_all()
        self.assertEqual(rows[0], [b"\x00\xff", b"\xfe", datetime.timedelta(days=2, seconds=3), datetime.date(2024, 1, 1)])
        self.assertEqual(rows[1], [None, b"", None, None])
        with self.assertRaisesRegex(TypeError, "time"):
            self.conn.register("clock", pa.table({"t": pa.array([1], pa.time32("s"))}))
        # pandas' and polars' own timedelta types.
        pdf = pd.DataFrame({"d": pd.to_timedelta(["1 days 00:00:01", "-1 days"])})
        self.assertEqual(
            self.conn.execute("LOAD FROM $t RETURN d", {"t": pdf}).get_all(),
            [[datetime.timedelta(days=1, seconds=1)], [datetime.timedelta(days=-1)]],
        )
        ldf = pl.DataFrame({"d": [datetime.timedelta(hours=25)]})
        self.assertEqual(self.conn.execute("LOAD FROM $t RETURN d", {"t": ldf}).get_all(), [[datetime.timedelta(hours=25)]])

    def test_empty_frames(self):
        self.conn.execute("CREATE NODE TABLE Empty1(id INT64 PRIMARY KEY, s STRING)")
        self.conn.copy_from("Empty1", pd.DataFrame({"id": pd.Series([], dtype="int64"), "s": pd.Series([], dtype="str")}))
        self.assertEqual(self.conn.execute("MATCH (n:Empty1) RETURN count(*)").get_all(), [[0]])
        self.conn.copy_from("Empty1", pa.table({"id": pa.array([], pa.int64()), "s": pa.array([], pa.string())}))
        self.assertEqual(self.conn.execute("MATCH (n:Empty1) RETURN count(*)").get_all(), [[0]])

    def test_numpy_and_torch_parameters(self):
        import numpy as np

        one = lambda v: self.conn.execute("RETURN $v AS v", {"v": v}).get_value(0, 0)
        self.assertEqual(one(np.int64(5)), 5)
        self.assertEqual(one(np.float32(1.5)), 1.5)
        self.assertEqual(one(np.array([[1, 2], [3, 4]])), [[1, 2], [3, 4]])
        self.assertEqual(one(torch.tensor([1.5, 2.5], device="cuda")), [1.5, 2.5])
        self.assertEqual(one(pd.Timestamp("2024-01-01 12:00:00")), datetime.datetime(2024, 1, 1, 12))
        # Scalars of the frame libraries are parameters, not client tables.
        self.assertEqual(self.conn.execute("RETURN $t AS t", {"t": pd.Timestamp("2024-01-01")}).get_all(), [[datetime.datetime(2024, 1, 1)]])

    def test_bad_frames(self):
        with self.assertRaises(RuntimeError):
            self.conn.execute("COPY NoSuchTable FROM $df", {"df": pd.DataFrame({"a": [1]})})
        with self.assertRaises(TypeError):
            self.conn.register("bad", object())
        # A parameter that is not a frame still is a parameter.
        self.assertEqual(self.conn.execute("RETURN $a", {"a": 1}).get_all(), [[1]])
        self.assertEqual(self.conn.execute("LOAD FROM $df RETURN x + $a", {"df": pa.table({"x": [1]}), "a": 2}).get_all(), [[3]])

    def test_pylibcudf_table(self):
        table, _ = cudf.DataFrame({"a": [1, 2]}).to_pylibcudf()
        self.assertIsInstance(table, plc.Table)
        self.conn.register_table("plain", table)
        rows = self.conn.execute("LOAD FROM plain RETURN column0").get_all()
        self.assertEqual(sorted(r[0] for r in rows), [1, 2])
        self.conn.unregister_table("plain")


if __name__ == "__main__":
    unittest.main()
