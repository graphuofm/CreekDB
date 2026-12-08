"""Tests of the Python client binding (tools/python) that need no other Python package. Run by ctest
as python.binding: PYTHONPATH=<build>/tools/python python -m unittest -v test_creekdb
"""
import ctypes
import datetime
import decimal
import pathlib
import shutil
import tempfile
import threading
import time
import unittest

import creekdb

GPU_MEMORY = 1 << 30  # tests stay within 1 GiB of device memory


class ArrowSchema(ctypes.Structure):
    pass


ArrowSchema._fields_ = [
    ("format", ctypes.c_char_p),
    ("name", ctypes.c_char_p),
    ("metadata", ctypes.c_char_p),
    ("flags", ctypes.c_int64),
    ("n_children", ctypes.c_int64),
    ("children", ctypes.POINTER(ctypes.POINTER(ArrowSchema))),
    ("dictionary", ctypes.POINTER(ArrowSchema)),
    ("release", ctypes.c_void_p),
    ("private_data", ctypes.c_void_p),
]


class ArrowArray(ctypes.Structure):
    _fields_ = [
        ("length", ctypes.c_int64),
        ("null_count", ctypes.c_int64),
        ("offset", ctypes.c_int64),
        ("n_buffers", ctypes.c_int64),
        ("n_children", ctypes.c_int64),
        ("buffers", ctypes.c_void_p),
        ("children", ctypes.c_void_p),
        ("dictionary", ctypes.c_void_p),
        ("release", ctypes.c_void_p),
        ("private_data", ctypes.c_void_p),
    ]


class ArrowDeviceArray(ctypes.Structure):
    _fields_ = [
        ("array", ArrowArray),
        ("device_id", ctypes.c_int64),
        ("device_type", ctypes.c_int32),
        ("sync_event", ctypes.c_void_p),
        ("reserved", ctypes.c_int64 * 3),
    ]


def capsule_pointer(capsule, name):
    get = ctypes.pythonapi.PyCapsule_GetPointer
    get.restype = ctypes.c_void_p
    get.argtypes = [ctypes.py_object, ctypes.c_char_p]
    return get(capsule, name)


_new_capsule = ctypes.pythonapi.PyCapsule_New
_new_capsule.restype = ctypes.py_object
_new_capsule.argtypes = [ctypes.c_void_p, ctypes.c_char_p, ctypes.c_void_p]
_SCHEMA_CAPSULE = b"arrow_schema"
_ARRAY_CAPSULE = b"arrow_array"


class HostBatch:
    """k INT64, s STRING: (7, 'seven'), (8, NULL) through the Arrow PyCapsule interface. Built by
    hand: pyarrow is not a dependency of these tests."""

    def __init__(self):
        self.keys = (ctypes.c_int64 * 2)(7, 8)
        self.offsets = (ctypes.c_int32 * 3)(0, 5, 5)
        self.chars = ctypes.create_string_buffer(b"seven")
        self.valid = (ctypes.c_uint8 * 1)(1)
        self.release = ctypes.CFUNCTYPE(None, ctypes.c_void_p)(lambda _: None)
        release = ctypes.cast(self.release, ctypes.c_void_p).value

        def schema(fmt, name, flags=0, children=None):
            s = ArrowSchema(format=fmt, name=name, flags=flags, n_children=len(children or []), release=release)
            if children:
                s.children = (ctypes.POINTER(ArrowSchema) * len(children))(*[ctypes.pointer(c) for c in children])
            return s

        def array(length, nulls, buffers, children=()):
            pointers = (ctypes.c_void_p * len(buffers))(*[b and ctypes.addressof(b) for b in buffers])
            kids = (ctypes.c_void_p * len(children))(*[ctypes.addressof(c) for c in children])
            self.keep.extend([pointers, kids])
            return ArrowArray(length=length, null_count=nulls, n_buffers=len(buffers), n_children=len(children),
                              buffers=ctypes.addressof(pointers), children=ctypes.addressof(kids), release=release)

        self.keep = []
        self.fields = [schema(b"l", b"k"), schema(b"u", b"s", flags=2)]
        self.columns = [array(2, 0, [None, self.keys]), array(2, 1, [self.valid, self.offsets, self.chars])]
        self.schema = schema(b"+s", b"", children=self.fields)
        self.array = array(2, 0, [None], self.columns)

    def __arrow_c_array__(self, requested_schema=None):
        return (_new_capsule(ctypes.addressof(self.schema), _SCHEMA_CAPSULE, None),
                _new_capsule(ctypes.addressof(self.array), _ARRAY_CAPSULE, None))


class BindingTest(unittest.TestCase):
    @classmethod
    def setUpClass(cls):
        cls.db = creekdb.Database(gpu_memory_limit=GPU_MEMORY)
        cls.conn = creekdb.Connection(cls.db)
        for q in [
            "CREATE NODE TABLE Person(id INT64 PRIMARY KEY, name STRING, age INT32, tags STRING[], "
            "born DATE, info STRUCT(city STRING, zip INT64))",
            "CREATE REL TABLE Knows(FROM Person TO Person, since INT64)",
            "CREATE (:Person {id: 1, name: 'Alice', age: 30, tags: ['a', 'b'], born: date('1994-05-06'), "
            "info: {city: 'Paris', zip: 75001}})",
            "CREATE (:Person {id: 2, name: 'Bob', age: 25, tags: ['c'], born: date('1999-01-02'), "
            "info: {city: 'Rome', zip: 100}})",
            "MATCH (a:Person {id: 1}), (b:Person {id: 2}) CREATE (a)-[:Knows {since: 2020}]->(b)",
        ]:
            cls.conn.execute(q)

    @classmethod
    def tearDownClass(cls):
        cls.conn.close()
        cls.db.close()

    def test_rows_and_shape(self):
        r = self.conn.execute("MATCH (p:Person) RETURN p.id AS id, p.name AS name ORDER BY id")
        self.assertEqual(r.get_column_names(), ["id", "name"])
        self.assertEqual(r.get_column_data_types(), ["INT64", "STRING"])
        self.assertEqual(len(r), 2)
        self.assertEqual(r.num_columns, 2)
        self.assertEqual(list(r), [[1, "Alice"], [2, "Bob"]])
        self.assertFalse(r.has_next())
        r.reset_iterator()
        self.assertTrue(r.has_next())
        self.assertEqual(r.get_next(), [1, "Alice"])
        self.assertEqual(r.get_all(), [[1, "Alice"], [2, "Bob"]])
        self.assertEqual(r.get_value(1, 1), "Bob")
        with self.assertRaises(IndexError):
            r.get_value(2, 0)
        self.assertGreaterEqual(r.get_compiling_time(), 0)
        self.assertGreaterEqual(r.get_execution_time(), 0)
        self.assertEqual(str(r), "1|Alice\n2|Bob")

    def test_errors_raise(self):
        with self.assertRaises(RuntimeError) as e:
            self.conn.execute("RETURN nope")
        self.assertIn("nope", str(e.exception))
        with self.assertRaises(RuntimeError) as e:
            self.conn.execute("MATCH (p RETURN p")
        self.assertIn("Parser error", str(e.exception))
        with self.assertRaises(TypeError):
            self.conn.execute("RETURN $x AS x", {"x": object()})

    def test_several_statements(self):
        r = self.conn.execute("RETURN 1 AS a; RETURN 'two' AS b")
        self.assertEqual(r.get_all(), [[1]])
        self.assertTrue(r.has_next_query_result())
        second = r.get_next_query_result()
        del r  # the second result stays valid
        self.assertEqual(second.get_all(), [["two"]])
        self.assertIsNone(second.get_next_query_result())

    def test_value_conversions(self):
        r = self.conn.execute(
            "RETURN true, CAST(7 AS INT8), CAST(300 AS UINT32), 2.5, CAST('3.50' AS DECIMAL(10, 2)), 'héllo', "
            "date('2024-02-29'), timestamp('2024-02-29 12:34:56.5'), interval('1 month 2 days 3 seconds'), "
            "[1, NULL, 3], {a: 1, b: 'x'}, NULL, "
            "PERIOD(timestamp('2024-01-01'), timestamp('2024-02-01'))")
        row = r.get_next()
        self.assertEqual(row[0], True)
        self.assertEqual(row[1], 7)
        self.assertEqual(row[2], 300)
        self.assertEqual(row[3], 2.5)
        self.assertEqual(row[4], decimal.Decimal("3.50"))
        self.assertEqual(row[5], "héllo")
        self.assertEqual(row[6], datetime.date(2024, 2, 29))
        self.assertEqual(row[7], datetime.datetime(2024, 2, 29, 12, 34, 56, 500000))
        self.assertEqual(row[8], datetime.timedelta(days=32, seconds=3))
        self.assertEqual(row[9], [1, None, 3])
        self.assertEqual(row[10], {"a": 1, "b": "x"})
        self.assertIsNone(row[11])
        self.assertEqual(row[12], (datetime.datetime(2024, 1, 1), datetime.datetime(2024, 2, 1)))

    def test_graph_values(self):
        r = self.conn.execute("MATCH (a:Person)-[e:Knows]->(b:Person) RETURN a, e")
        a, e = r.get_next()
        self.assertEqual(a["_LABEL"], "Person")
        self.assertEqual(a["name"], "Alice")
        self.assertEqual(a["tags"], ["a", "b"])
        self.assertEqual(a["info"], {"city": "Paris", "zip": 75001})
        self.assertEqual(set(a["_ID"]), {"table", "offset"})
        self.assertEqual(e["_LABEL"], "Knows")
        self.assertEqual(e["since"], 2020)
        self.assertEqual(e["_SRC"], a["_ID"])

    def test_parameters(self):
        def one(value):
            return self.conn.execute("RETURN $v AS v", {"v": value}).get_next()[0]

        self.assertEqual(one(None), None)
        self.assertEqual(one(True), True)
        self.assertEqual(one(42), 42)
        self.assertEqual(one(2**63 + 5), 2**63 + 5)  # UINT64
        # Integers beyond 64 bits are INT128 / UINT128 parameters.
        # (The engine cannot return INT128 columns yet, so only their type is checked.)
        def type_of(value):
            return self.conn.execute("RETURN typeof($v)", {"v": value}).get_next()[0]

        self.assertEqual(type_of(-(2**100)), "INT128")
        self.assertEqual(type_of(2**127 - 1), "INT128")
        self.assertEqual(type_of(2**127 + 1), "UINT128")
        with self.assertRaises(ValueError):
            one(2**128)
        self.assertEqual(one(1.25), 1.25)
        self.assertEqual(one("text"), "text")
        self.assertEqual(one(b"\x00\xff"), b"\x00\xff")
        self.assertEqual(one(datetime.date(2000, 3, 1)), datetime.date(2000, 3, 1))
        self.assertEqual(one(datetime.datetime(2001, 2, 3, 4, 5, 6, 7)), datetime.datetime(2001, 2, 3, 4, 5, 6, 7))
        utc_plus_2 = datetime.timezone(datetime.timedelta(hours=2))
        self.assertEqual(one(datetime.datetime(2001, 2, 3, 6, 0, tzinfo=utc_plus_2)), datetime.datetime(2001, 2, 3, 4, 0))
        self.assertEqual(one(datetime.timedelta(days=3, seconds=4)), datetime.timedelta(days=3, seconds=4))
        self.assertEqual(one(decimal.Decimal("-12.345")), decimal.Decimal("-12.345"))
        # A-25: refused before any arithmetic (this used to loop two billion times with the GIL held).
        for huge in ("1E+2000000000", "1E+39", "1" * 39, "12E+37"):
            with self.assertRaises(ValueError):
                one(decimal.Decimal(huge))
        self.assertEqual(type_of(decimal.Decimal("1E+37")), "DECIMAL(38, 0)")
        # A-20: a value that contains itself, or is nested too deep, is an error (it was a stack overflow).
        cyclic = []
        cyclic.append(cyclic)
        with self.assertRaises(ValueError):
            one(cyclic)
        deep = 1
        for _ in range(100):
            deep = [deep]
        with self.assertRaises(ValueError):
            one(deep)
        self.assertEqual(one([1, None, 3]), [1, None, 3])
        self.assertEqual(one({"x": 1, "y": ["a"]}), {"x": 1, "y": ["a"]})
        with self.assertRaises(TypeError):
            one([1, "mixed"])
        r = self.conn.execute("MATCH (p:Person) WHERE p.age > $min RETURN p.name", {"$min": 26})
        self.assertEqual(r.get_all(), [["Alice"]])

    def test_prepared_and_batch(self):
        stmt = self.conn.prepare("MATCH (p:Person) WHERE p.id = $id RETURN p.name")
        self.assertTrue(stmt.is_success())
        self.assertEqual(self.conn.execute(stmt, {"id": 2}).get_all(), [["Bob"]])
        r = self.conn.execute_batch(stmt, [{"id": 2}, {"id": 1}, {"id": 3}, {"id": 1}])
        self.assertEqual(r.get_column_names()[0], "q")
        self.assertEqual(sorted(r.get_all()), [[0, "Bob"], [1, "Alice"], [3, "Alice"]])
        with self.assertRaises(ValueError):
            self.conn.execute_batch(stmt, [])
        bad = self.conn.prepare("MATCH (p RETURN p")
        self.assertFalse(bad.is_success())
        self.assertIn("Parser error", bad.get_error_message())
        with self.assertRaises(RuntimeError):
            self.conn.execute(bad)

    def test_batch_equals_single_runs(self):
        # AP-08: the batch's rows for each q are what the statement returns alone.
        query = "MATCH (p:Person) WHERE p.age >= $min AND p.id >= $id RETURN p.name AS name, p.age AS age ORDER BY name"
        sets = [{"min": 0, "id": 0}, {"min": 26, "id": 0}, {"min": 0, "id": 2}, {"min": 99, "id": 0}]
        batch = self.conn.execute_batch(self.conn.prepare(query), sets)
        by_q = {i: [] for i in range(len(sets))}
        for row in batch:
            by_q[row[0]].append(row[1:])
        for i, parameters in enumerate(sets):
            single = self.conn.execute(query, parameters).get_all()
            self.assertEqual(sorted(by_q[i]), sorted(single), parameters)
        self.assertEqual(batch.get_batch_errors(), {})
        # A query string works as well as a prepared statement.
        again = self.conn.execute_batch(query, sets)
        self.assertEqual(sorted(again.get_all()), sorted(batch.get_all()))

    def test_batch_errors(self):
        # AP-08: a parameter set that fails on its own loses its rows; the others are complete.
        query = "MATCH (p:Person) WHERE p.id = 1 RETURN CAST($text AS INT64) AS n"
        batch = self.conn.execute_batch(query, [{"text": "7"}, {"text": "oops"}, {"text": "9"}])
        self.assertEqual(batch.get_column_names()[0], "q")
        self.assertEqual(sorted(batch.get_all()), [[0, 7], [2, 9]])
        errors = batch.get_batch_errors()
        self.assertEqual(list(errors), [1])
        self.assertIn("oops", errors[1])
        with self.assertRaises(RuntimeError):
            self.conn.execute_batch(query, [{"text": "bad"}, {"text": "worse"}])
        with self.assertRaises(RuntimeError):
            self.conn.execute_batch("CREATE (:Person {id: $id})", [{"id": 10}])  # read-only queries only

    def test_copy_from_quotes_what_it_is_given(self):
        # A-6: the table, option names and option values of copy_from are not pasted as they are.
        from creekdb import frames

        self.assertEqual(frames._table_name("T"), "T")
        self.assertEqual(frames._table_name("T FROM $x; MATCH (t) DELETE t; //"), "`T FROM $x; MATCH (t) DELETE t; //`")
        self.assertEqual(frames._table_name("a`b"), "`a``b`")
        with self.assertRaises(ValueError):
            frames._option_name("header = true); CREATE NODE TABLE x(id INT64 PRIMARY KEY); //")

        class Sneaky:
            def __str__(self):
                return "true); CREATE NODE TABLE injected2(id INT64 PRIMARY KEY); //"

        with self.assertRaises(TypeError):
            frames._option_literal(Sneaky())
        self.assertEqual(frames._option_literal(True), "true")
        self.assertEqual(frames._option_literal(3), "3")
        self.assertEqual(frames._option_literal("a'b"), "'a\\'b'")

    def test_export_graph(self):
        # AP-10: the arrays' shapes and sharing; test_graph_export.py reads them with torch and cuDF.
        self.conn.execute("CREATE NODE TABLE V(id INT64 PRIMARY KEY)")
        self.conn.execute("CREATE REL TABLE W(FROM V TO V, w DOUBLE)")
        for i in range(4):
            self.conn.execute("CREATE (:V {id: $i})", {"i": i})
        for a, b in [(0, 1), (0, 2), (2, 3)]:
            self.conn.execute("MATCH (a:V {id: $a}), (b:V {id: $b}) CREATE (a)-[:W {w: 0.5}]->(b)", {"a": a, "b": b})
        self.conn.execute("CALL PROJECT_GRAPH('VW', ['V'], ['W'])")
        first = self.conn.export_graph("VW", weight="w")
        again = self.conn.export_graph("VW")
        self.assertTrue(first.shares_storage)
        self.assertEqual((first.num_vertices, first.num_edges), (4, 3))
        self.assertEqual(first.offsets.shape, (5,))
        self.assertEqual(first.indices.shape, (3,))
        self.assertEqual(first.node_ids.shape, (4,))
        self.assertEqual(first.weights.shape, (3,))
        self.assertIsNone(again.weights)
        self.assertEqual(first.indices.ptr, again.indices.ptr)
        self.assertEqual(first.offsets.__cuda_array_interface__["typestr"], "<i8")
        self.assertEqual(first.weights.__cuda_array_interface__["typestr"], "<f8")
        self.conn.execute("CALL PROJECT_GRAPH('VF', ['V'], {'W': 'r.w > 1.0'})")
        self.assertFalse(self.conn.export_graph("VF").shares_storage)
        self.assertEqual(self.conn.export_graph("VF").num_edges, 0)
        with self.assertRaises(RuntimeError):
            self.conn.export_graph("nope")

    def test_index_queries_take_parameters(self):
        # The vector and the query text of an index search are often parameters: PREPARE does not
        # know their values yet.
        self.conn.execute("CREATE NODE TABLE Doc(id INT64 PRIMARY KEY, text STRING, emb FLOAT[2])")
        self.conn.execute("CREATE (:Doc {id: 0, text: 'graph kernels', emb: [1.0, 0.0]})")
        self.conn.execute("CREATE (:Doc {id: 1, text: 'river boats', emb: [0.0, 1.0]})")
        self.conn.execute("CALL CREATE_VECTOR_INDEX('Doc', 'doc_v', 'emb')")
        self.conn.execute("CALL CREATE_FTS_INDEX('Doc', 'doc_t', ['text'])")
        vector = "CALL QUERY_VECTOR_INDEX('Doc', 'doc_v', $v, $k) RETURN node.id ORDER BY distance"
        self.assertEqual(self.conn.execute(vector, {"v": [0.1, 0.9], "k": 1}).get_all(), [[1]])
        words = "CALL QUERY_FTS_INDEX('Doc', 'doc_t', $q) RETURN node.id"
        self.assertEqual(self.conn.execute(words, {"q": "kernels"}).get_all(), [[0]])
        batch = self.conn.execute_batch(vector, [{"v": [1.0, 0.0], "k": 1}, {"v": [0.0, 1.0], "k": 1}])
        self.assertEqual(sorted(batch.get_all()), [[0, 0], [1, 1]])
        with self.assertRaisesRegex(RuntimeError, "query vector"):
            self.conn.execute(vector, {"v": None, "k": 1})

    def test_arrow_device_export(self):
        r = self.conn.execute("MATCH (p:Person) RETURN p.id AS id, p.name AS name, p.tags AS tags ORDER BY id")
        schema_capsule, array_capsule = r.__arrow_c_device_array__()
        schema = ctypes.cast(capsule_pointer(schema_capsule, b"arrow_schema"), ctypes.POINTER(ArrowSchema)).contents
        array = ctypes.cast(capsule_pointer(array_capsule, b"arrow_device_array"),
                            ctypes.POINTER(ArrowDeviceArray)).contents
        self.assertEqual(schema.format, b"+s")
        self.assertEqual(schema.n_children, 3)
        names = [schema.children[i].contents.name for i in range(3)]
        self.assertEqual(names, [b"id", b"name", b"tags"])
        self.assertEqual(schema.children[2].contents.format, b"+l")
        self.assertEqual(array.device_type, 2)  # ARROW_DEVICE_CUDA: the data stayed on the GPU
        self.assertEqual(array.array.length, 2)
        self.assertEqual(array.array.n_children, 3)
        # The export holds the result's buffers; the result stays readable and can export again.
        self.assertEqual(len(r), 2)
        self.assertEqual(r.get_all()[0][:2], [1, "Alice"])
        schema2, array2 = r.__arrow_c_device_array__()
        del schema_capsule, array_capsule, schema2, array2  # the capsule destructors release the data

    def test_device_array(self):
        # A column as a tensor over its own memory, no third-party library involved.
        r = self.conn.execute("MATCH (p:Person) RETURN p.id AS id, p.name AS name, [p.age, 1] AS pair ORDER BY id")
        ids = r.column_array("id")
        self.assertEqual(ids.ptr, r._device_buffers()[0]["data"])
        self.assertEqual(ids.shape, (2,))
        self.assertEqual(len(ids), 2)
        interface = ids.__cuda_array_interface__
        self.assertEqual(interface["typestr"], "<i8")
        self.assertEqual(interface["data"][0], ids.ptr)
        self.assertEqual(ids.__dlpack_device__()[0], 2)  # kDLCUDA
        capsule = ids.__dlpack__()
        self.assertIsNotNone(capsule_pointer(capsule, b"dltensor"))
        del capsule  # not consumed: the capsule's destructor frees the tensor
        pair = r.column_array(2)
        self.assertEqual(pair.shape, (2, 2))
        self.assertEqual(pair.ptr, r._device_buffers()[2]["children"][1]["data"])
        with self.assertRaises(TypeError):
            pair.__arrow_c_device_array__()  # two dimensions
        with self.assertRaises(TypeError):
            r.column_array("name")
        with self.assertRaises(KeyError):
            r.column_array("nope")
        with_null = self.conn.execute("UNWIND [1, NULL] AS x RETURN x")
        with self.assertRaises(ValueError):
            with_null.column_array("x")
        uneven = self.conn.execute("UNWIND [[1], [1, 2]] AS x RETURN x")
        with self.assertRaises(ValueError):
            uneven.column_array("x")

    def test_interrupt_from_another_thread(self):
        # The query runs with the GIL released, so another thread can interrupt it. Whether the
        # interrupt lands before the query finishes is a race: either outcome is fine, the
        # connection must stay usable.
        conn = creekdb.Connection(self.db)
        values = "[" + ", ".join(str(i) for i in range(300)) + "]"
        timer = threading.Timer(0.01, conn.interrupt)
        timer.start()
        try:
            r = conn.execute(f"UNWIND {values} AS x UNWIND {values} AS y RETURN count(*)")
            self.assertEqual(r.get_all(), [[300 * 300]])
        except RuntimeError as e:
            self.assertIn("nterrupt", str(e))
        timer.join()
        self.assertEqual(conn.execute("RETURN 1").get_all(), [[1]])
        conn.close()
        with self.assertRaises(ValueError):
            conn.execute("RETURN 1")

    # A-2 (security review 2026-11-17): closing while a statement runs used to be a use-after-free.
    def _slow_connection(self, db):
        conn = creekdb.Connection(db)

        def slow(x):
            time.sleep(0.6)
            return x

        conn.create_function("py_slow", slow, params_type=[int], return_type=int)
        return conn

    def _run_and_close(self, conn, closer):
        outcome = []

        def run():
            try:
                outcome.append(conn.execute("RETURN py_slow(1)").get_all())
            except Exception as e:  # interrupted, or closed: both are fine
                outcome.append(e)

        worker = threading.Thread(target=run)
        worker.start()
        time.sleep(0.2)
        closer()
        worker.join(30)
        self.assertFalse(worker.is_alive())
        self.assertEqual(len(outcome), 1)
        with self.assertRaises(ValueError):
            conn.execute("RETURN 1")

    def test_close_connection_while_statement_runs(self):
        conn = self._slow_connection(self.db)
        self._run_and_close(conn, conn.close)

    def test_close_database_while_statement_runs(self):
        db = creekdb.Database(gpu_memory_limit=GPU_MEMORY)
        conn = self._slow_connection(db)
        self._run_and_close(conn, db.close)

    def test_close_from_inside_a_statement_raises(self):
        db = creekdb.Database(gpu_memory_limit=GPU_MEMORY)
        conn = creekdb.Connection(db)
        for name, target in (("py_close_conn", conn), ("py_close_db", db)):
            def closes(x, target=target):
                target.close()
                return x

            conn.create_function(name, closes, params_type=[int], return_type=int)
            with self.assertRaisesRegex(RuntimeError, "cannot be closed from inside"):
                conn.execute(f"RETURN {name}(1)")
            self.assertEqual(conn.execute("RETURN 1").get_all(), [[1]])
        conn.close()
        db.close()


class TestClientTablesAndConfig(unittest.TestCase):
    @classmethod
    def setUpClass(cls):
        cls.db = creekdb.Database(gpu_memory_limit=GPU_MEMORY, max_num_threads=3, enable_compression=False,
                               checkpoint_threshold=1 << 20, auto_checkpoint=False)
        cls.conn = creekdb.Connection(cls.db)

    @classmethod
    def tearDownClass(cls):
        cls.conn.close()
        cls.db.close()

    def setting(self, name):
        return self.conn.execute("CALL current_setting('%s') RETURN *" % name).get_next()[0]

    def test_config_fields(self):
        self.assertEqual(str(self.setting("threads")), "3")
        self.assertEqual(str(self.setting("checkpoint_threshold")), str(1 << 20))
        self.assertIn(str(self.setting("auto_checkpoint")).lower(), ("false", "0"))

    def test_register_arrow(self):
        self.conn.register_arrow("host_batch", HostBatch())
        r = self.conn.execute("LOAD FROM host_batch RETURN k, s ORDER BY k")
        self.assertEqual([r.get_next(), r.get_next()], [[7, "seven"], [8, None]])
        self.conn.execute("CREATE NODE TABLE FromArrow(k INT64 PRIMARY KEY, s STRING)")
        self.conn.execute("COPY FromArrow FROM host_batch")
        self.assertEqual(self.conn.execute("MATCH (f:FromArrow) WHERE f.s IS NULL RETURN f.k").get_next(), [8])
        with self.assertRaises(TypeError):
            self.conn.register_arrow("bad", object())

    def test_register_table(self):
        result = self.conn.execute("UNWIND [1, 2, 3] AS i RETURN i AS id, CAST(i AS STRING) AS txt")
        self.conn.register_table("device_table", result)
        r = self.conn.execute("LOAD FROM device_table RETURN id, txt ORDER BY id")
        self.assertEqual([r.get_next() for _ in range(3)], [[1, "1"], [2, "2"], [3, "3"]])
        self.conn.unregister_table("device_table")
        with self.assertRaises(Exception):
            self.conn.execute("LOAD FROM device_table RETURN *")
        with self.assertRaises(Exception):
            self.conn.unregister_table("device_table")
        with self.assertRaises(TypeError):
            self.conn.register_table("bad", HostBatch())


class TestDatabaseClose(unittest.TestCase):
    """Review C1 (2026-11-10): a Connection outliving its Database held a dangling pointer and crashed on
    its next call or at GC. Closing the database closes its connections; their calls raise instead."""

    def test_close_with_live_connections(self):
        with creekdb.Database(gpu_memory_limit=GPU_MEMORY) as db:
            conn = creekdb.Connection(db)
            conn.execute("CREATE NODE TABLE T(id INT64 PRIMARY KEY)")
            conn.execute("BEGIN TRANSACTION")
            conn.execute("CREATE (:T {id: 1})")
            other = creekdb.Connection(db)
            self.assertEqual(other.execute("RETURN 1").get_next(), [1])
        with self.assertRaises(ValueError):
            conn.execute("RETURN 1")
        with self.assertRaises(ValueError):
            other.execute("RETURN 1")
        with self.assertRaises(ValueError):
            creekdb.Connection(db)
        conn.close()
        db.close()
        del conn, other, db

    def test_close_then_connection_garbage_collected(self):
        db = creekdb.Database(gpu_memory_limit=GPU_MEMORY)
        conn = creekdb.Connection(db)
        conn.execute("BEGIN TRANSACTION")
        db.close()
        with self.assertRaises(ValueError):
            conn.execute("RETURN 1")
        del conn
        # The Database object itself may go first; the connection keeps the engine alive until it goes.
        db = creekdb.Database(gpu_memory_limit=GPU_MEMORY)
        conn = creekdb.Connection(db)
        del db
        self.assertEqual(conn.execute("RETURN 2").get_next(), [2])
        conn.close()


class TestStorageUpgrade(unittest.TestCase):
    def test_only_on_request(self):
        source = pathlib.Path(__file__).resolve().parents[1] / "compat" / "storage_v1"
        with tempfile.TemporaryDirectory() as directory:
            path = str(pathlib.Path(directory) / "db")
            shutil.copytree(source, path)
            with self.assertRaisesRegex(RuntimeError, "upgrade_storage"):
                creekdb.Database(path, gpu_memory_limit=GPU_MEMORY)
            db = creekdb.Database(path, gpu_memory_limit=GPU_MEMORY, upgrade_storage=True)
            conn = creekdb.Connection(db)
            r = conn.execute("MATCH (p:Person {id: 4}) RETURN p.name")
            self.assertEqual(r.get_next(), ["Dora"])
            del r
            conn.close()
            db.close()
            creekdb.Database(path, gpu_memory_limit=GPU_MEMORY).close()


class TestUserFunctions(unittest.TestCase):
    """FN-UDF: Python functions called from Cypher."""

    @classmethod
    def setUpClass(cls):
        cls.db = creekdb.Database(":memory:", gpu_memory_limit=GPU_MEMORY)

    @classmethod
    def tearDownClass(cls):
        cls.db.close()

    def setUp(self):
        self.conn = creekdb.Connection(self.db)

    def rows(self, query):
        return [row for row in self.conn.execute(query)]

    def test_declared_types(self):
        self.conn.create_function("py_plus", lambda a, b: a + b, params_type=["INT64", "INT64"], return_type="INT64")
        self.assertEqual(self.rows("UNWIND [1, 2, NULL] AS x RETURN py_plus(x, 10)"), [[11], [12], [None]])
        self.conn.remove_function("py_plus")
        with self.assertRaises(RuntimeError):
            self.conn.execute("RETURN py_plus(1, 2)")

    def test_annotations(self):
        def shout(text: str) -> str:
            return text.upper() + "!"

        def half(x: float) -> float:
            return x / 2

        self.conn.create_function("py_shout", shout)
        self.conn.create_function("py_half", half)
        self.assertEqual(self.rows("UNWIND ['ab', NULL] AS s RETURN py_shout(s)"), [["AB!"], [None]])
        self.assertEqual(self.rows("RETURN py_half(3.0)"), [[1.5]])
        self.conn.remove_function("py_shout")
        self.conn.remove_function("py_half")

    def test_python_types_and_nulls(self):
        def seen(x):
            return "none" if x is None else str(x)

        self.conn.create_function("py_seen", seen, params_type=[int], return_type=str, default_null_handling=False)
        self.assertEqual(self.rows("UNWIND [1, NULL] AS x RETURN py_seen(x)"), [["1"], ["none"]])
        self.conn.remove_function("py_seen")
        # An int result converts to the declared DOUBLE; nested types work.
        self.conn.create_function("py_int", lambda x: 2, params_type=[float], return_type="DOUBLE")
        self.assertEqual(self.rows("RETURN py_int(1.0)"), [[2.0]])
        self.conn.remove_function("py_int")
        self.conn.create_function("py_rev", lambda l: l[::-1], params_type=["INT64[]"], return_type="INT64[]")
        self.assertEqual(self.rows("RETURN py_rev([1, 2, 3])"), [[[3, 2, 1]]])
        self.conn.remove_function("py_rev")

    def test_exceptions_reach_python(self):
        def fails(x):
            raise ValueError("boom")

        self.conn.create_function("py_fails", fails, params_type=[int], return_type=int)
        with self.assertRaisesRegex(RuntimeError, "boom"):
            self.conn.execute("UNWIND [1] AS x RETURN py_fails(x)")
        self.conn.remove_function("py_fails")

    def test_missing_types(self):
        with self.assertRaises(TypeError):
            self.conn.create_function("py_untyped", lambda x: x)


if __name__ == "__main__":
    unittest.main()
