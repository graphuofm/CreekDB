"""ML-01, ML-02, ML-03, ML-06 from Python: GNN sampling handed to torch / PyG without copies, the
feature store (bit-identical to the properties, read in chunks), the minibatch loader (one epoch
covers every seed once, also through torch's DataLoader, with background prefetch) and write-back
(queryable afterwards). Run by ctest as python.ml in conda env creekdb-py.
"""
import random
import threading
import unittest

import numpy as np
import pandas as pd
import pylibcugraph
import torch
import torch_geometric
from torch.utils.data import DataLoader

import creekdb
import creekdb.ml

GPU_MEMORY = 1 << 30
N = 400


def paper_graph():
    rng = random.Random(3)
    nodes = pd.DataFrame(
        {
            "id": list(range(N)),
            "x": [[rng.uniform(-1, 1) for _ in range(5)] for _ in range(N)],
            "y": [i % 3 for i in range(N)],
            "year": [1990 + i % 30 for i in range(N)],
            "weight": [rng.random() for _ in range(N)],
        }
    )
    pairs = set()
    while len(pairs) < 2400:
        a, b = rng.randrange(N), rng.randrange(N)
        if a != b:
            pairs.add((a, b))
    pairs = sorted(pairs)
    edges = pd.DataFrame({"src": [a for a, _ in pairs], "dst": [b for _, b in pairs], "w": [1.0 + (a % 4) for a, _ in pairs]})
    return nodes, edges


class MlTest(unittest.TestCase):
    @classmethod
    def setUpClass(cls):
        cls.db = creekdb.Database(gpu_memory_limit=GPU_MEMORY)
        cls.conn = creekdb.Connection(cls.db)
        cls.nodes, cls.edges = paper_graph()
        cls.conn.execute("CREATE NODE TABLE Paper(id INT64 PRIMARY KEY, x FLOAT[5], y INT64, year INT32, weight DOUBLE)")
        cls.conn.execute("CREATE REL TABLE Cites(FROM Paper TO Paper, w DOUBLE)")
        cls.conn.copy_from("Paper", cls.nodes)
        cls.conn.copy_from("Cites", cls.edges)
        cls.conn.execute("CALL PROJECT_GRAPH('G', ['Paper'], ['Cites'])")
        cls.edge_set = set(zip(cls.edges["src"], cls.edges["dst"]))

    # ---- ML-01
    def test_sample_is_zero_copy_csr_plus_tensors(self):
        graph = self.conn.export_graph("G")
        seeds = torch.tensor([0, 7, 7, 42, 99], device="cuda")
        batches = torch.tensor([0, 0, 0, 1, 1], dtype=torch.int32, device="cuda")
        s = creekdb.ml.sample_neighbors(graph, seeds, [4, 2], batches=batches, rng_seed=5)
        self.assertEqual(s.num_batches, 2)
        self.assertEqual(s.nodes.device.type, "cuda")
        # Seeds first, duplicates merged.
        self.assertEqual(s.nodes[: 2].tolist(), [0, 7])
        self.assertEqual(s.nodes[int(s.node_offsets[1]) : int(s.node_offsets[1]) + 2].tolist(), [42, 99])
        # Every sampled edge is a real Cites rel; the local numbers name the same vertices.
        major, minor = s.major.tolist(), s.minor.tolist()
        for a, b in zip(major, minor):
            self.assertIn((a, b), self.edge_set)
        batch = s.batch.tolist()
        base = s.node_offsets.tolist()
        nodes = s.nodes.tolist()
        for e, (ml, nl) in enumerate(zip(s.major_local.tolist(), s.minor_local.tolist())):
            self.assertEqual(nodes[base[batch[e]] + ml], major[e])
            self.assertEqual(nodes[base[batch[e]] + nl], minor[e])
        # CSR over the local numbers agrees with the COO.
        offsets = s.major_offsets.tolist()
        for k in range(len(nodes)):
            for e in range(offsets[k], offsets[k + 1]):
                self.assertEqual(base[batch[e]] + s.major_local[e].item(), k)
        # PyG and cuGraph layouts.
        data = s.to_pyg(1)
        self.assertIsInstance(data, torch_geometric.data.Data)
        self.assertEqual(data.batch_size, 2)
        self.assertEqual(sum(data.num_sampled_edges), data.edge_index.shape[1])
        self.assertEqual(sum(data.num_sampled_nodes), data.num_nodes)
        d = s.to_cugraph_dict()
        self.assertEqual(d["label_hop_offsets"].numel(), 2 * 2 + 1)
        self.assertTrue(torch.equal(d["majors"], s.major_local))

    def test_sampling_distribution_agrees_with_pylibcugraph(self):
        # One vertex, many independent minibatches: inclusion counts of ours and of cuGraph's own
        # sampler (pylibcugraph) agree (chi-square homogeneity, 0.1%).
        graph = self.conn.export_graph("G")
        offsets = graph.to_torch()["offsets"]
        degrees = (offsets[1:] - offsets[:-1]).tolist()
        v = max(range(N), key=lambda i: degrees[i])
        trials = 4000
        s = creekdb.ml.sample_neighbors(graph, [v] * trials, [3], batches=list(range(trials)), rng_seed=1)
        ours = np.bincount(s.minor.cpu().numpy(), minlength=N)
        sg = graph.to_pylibcugraph()
        import cupy

        result = pylibcugraph.homogeneous_uniform_neighbor_sample(
            pylibcugraph.ResourceHandle(),
            sg,
            cupy.full(trials, v, dtype=cupy.int64),
            cupy.arange(trials + 1, dtype=cupy.int64),  # one label (minibatch) per trial
            np.array([3], dtype=np.int32),
            with_replacement=False,
            do_expensive_check=False,
            random_state=11,
        )
        minors = result["minors"] if isinstance(result, dict) else result[1]
        theirs = np.bincount(cupy.asnumpy(minors), minlength=N)
        support = (ours + theirs) > 0
        a, b = ours[support].astype(float), theirs[support].astype(float)
        col = a + b
        ea, eb = col * a.sum() / col.sum(), col * b.sum() / col.sum()
        chi = (((a - ea) ** 2) / ea + ((b - eb) ** 2) / eb).sum()
        dof = support.sum() - 1
        # Upper 0.1% point of chi-square, Wilson-Hilferty approximation.
        crit = dof * (1 - 2 / (9 * dof) + 3.09 * (2 / (9 * dof)) ** 0.5) ** 3
        self.assertEqual(a.sum(), 3 * trials)
        self.assertLess(chi, crit)

    # ---- ML-02
    def test_feature_store_is_bit_identical_in_chunks(self):
        store = creekdb.ml.FeatureStore(self.conn, chunk_rows=37, cache=False)
        table = self.conn.execute("MATCH (p:Paper) RETURN offset(id(p)) AS o, p.x, p.y, p.year, p.weight ORDER BY o").to_arrow()
        x = np.array(table.column("p.x").to_pylist(), dtype=np.float32)
        tx = store.tensor("Paper", "x")
        self.assertEqual(tx.shape, (N, 5))
        self.assertEqual(tx.device.type, "cuda")
        self.assertEqual(tx.cpu().numpy().tobytes(), x.tobytes())
        self.assertEqual(store.tensor("Paper", "weight").cpu().numpy().tobytes(),
                         np.array(table.column("p.weight").to_pylist(), dtype=np.float64).tobytes())
        self.assertEqual(store.tensor("Paper", "year").dtype, torch.int32)
        # Rows by offset, without holding the table.
        index = torch.tensor([5, 399, 0, 37, 38, 5], device="cuda")
        self.assertEqual(store.tensor("Paper", "x", index).cpu().numpy().tobytes(), x[[5, 399, 0, 37, 38, 5]].tobytes())
        # The torch_geometric FeatureStore interface.
        self.assertIsInstance(store, torch_geometric.data.FeatureStore)
        y = store.get_tensor("Paper", "y", index=index)
        self.assertEqual(y.tolist(), [5 % 3, 399 % 3, 0, 37 % 3, 38 % 3, 5 % 3])
        self.assertEqual(tuple(store.get_tensor_size("Paper", "x")), (N, 5))
        names = {(a.group_name, a.attr_name) for a in store.get_all_tensor_attrs()}
        self.assertIn(("Paper", "y"), names)
        # Rel properties too.
        w = store.tensor("Cites", "w")
        self.assertEqual(sorted(w.tolist()), sorted(self.edges["w"].tolist()))

    # ---- ML-03
    def test_one_epoch_covers_every_seed_once(self):
        seeds = torch.arange(0, N, 3, device="cuda")
        loader = creekdb.ml.NeighborLoader(
            self.conn, "G", seeds, [5, 3], batch_size=17, shuffle=True, prefetch=2, rng_seed=4,
            x=("Paper", "x"), y=("Paper", "y"),
        )
        self.assertEqual(len(loader), (len(seeds) + 16) // 17)
        store = creekdb.ml.FeatureStore(self.conn)
        all_x = store.tensor("Paper", "x")
        for epoch in range(2):
            covered = []
            batches = 0
            for data in loader:
                batches += 1
                self.assertLessEqual(data.batch_size, 17)
                inputs = data.n_id[: data.batch_size] & ((1 << 48) - 1)
                self.assertTrue(torch.equal(inputs, seeds[data.input_id]))
                covered.append(inputs)
                self.assertTrue(torch.equal(data.x, all_x[data.n_id & ((1 << 48) - 1)]))
                self.assertTrue(torch.equal(data.y, (data.n_id & ((1 << 48) - 1)) % 3))
                self.assertLess(int(data.edge_index.max()) if data.edge_index.numel() else 0, data.num_nodes)
            self.assertEqual(batches, len(loader))
            covered = torch.cat(covered).sort().values
            self.assertTrue(torch.equal(covered, seeds), f"epoch {epoch}")

    def test_torch_dataloader_with_collate(self):
        seeds = torch.arange(1, N, 5, device="cuda")
        loader = creekdb.ml.NeighborLoader(self.conn, "G", seeds, [4], batch_size=10, x=("Paper", "x"))
        covered = []
        for data in DataLoader(loader.dataset, batch_size=10, shuffle=True, collate_fn=loader.collate):
            covered.append(data.n_id[: data.batch_size] & ((1 << 48) - 1))
            self.assertTrue(torch.equal(covered[-1].sort().values, data.seeds.sort().values))
        self.assertTrue(torch.equal(torch.cat(covered).sort().values, seeds))

    def test_prefetch_gives_the_same_batches(self):
        seeds = torch.arange(0, N, 7, device="cuda")
        a = creekdb.ml.NeighborLoader(self.conn, "G", seeds, [3, 3], batch_size=9, prefetch=3, rng_seed=8)
        b = creekdb.ml.NeighborLoader(self.conn, "G", seeds, [3, 3], batch_size=9, prefetch=0, rng_seed=8)
        for x, y in zip(a, b):
            self.assertTrue(torch.equal(x.n_id, y.n_id))
            self.assertTrue(torch.equal(x.edge_index, y.edge_index))

    # ---- ML-06
    def test_write_back_is_queryable(self):
        scores = torch.arange(N, dtype=torch.float64, device="cuda") / 8
        emb = torch.randn(N, 4, device="cuda")
        self.assertEqual(creekdb.ml.write_back(self.conn, "Paper", "score", scores, batch_rows=150), N)
        creekdb.ml.write_back(self.conn, "Paper", "emb", emb, batch_rows=128)
        rows = self.conn.execute("MATCH (p:Paper) RETURN offset(id(p)) AS o, p.score, p.emb ORDER BY o").get_all()
        self.assertEqual([r[1] for r in rows], (scores.cpu().numpy()).tolist())
        got = np.array([r[2] for r in rows], dtype=np.float32)
        self.assertEqual(got.tobytes(), emb.cpu().numpy().tobytes())
        # Some rows only, through the FeatureStore interface.
        store = creekdb.ml.FeatureStore(self.conn)
        store.put_tensor(torch.tensor([-1.0, -2.0], dtype=torch.float64, device="cuda"), group_name="Paper",
                         attr_name="score", index=torch.tensor([3, 9], device="cuda"))
        r = self.conn.execute("MATCH (p:Paper) WHERE p.id IN [3, 9, 10] RETURN p.id, p.score ORDER BY p.id").get_all()
        self.assertEqual(r, [[3, -1.0], [9, -2.0], [10, 10 / 8]])
        # A failing batch leaves nothing behind.
        before = self.conn.execute("MATCH (p:Paper) RETURN sum(p.score)").get_value(0, 0)
        with self.assertRaises(Exception):
            creekdb.ml.write_back(self.conn, "Paper", "score", torch.ones(N, 3, device="cuda"), batch_rows=100, create=False)
        self.assertEqual(self.conn.execute("MATCH (p:Paper) RETURN sum(p.score)").get_value(0, 0), before)


def small_graph(n=20):
    """N(id, x FLOAT[3], y = 10 * id, f), E(N -> N, w), graph G; ids are the row offsets."""
    db = creekdb.Database(gpu_memory_limit=GPU_MEMORY)
    conn = creekdb.Connection(db)
    conn.execute("CREATE NODE TABLE N(id INT64 PRIMARY KEY, x FLOAT[3], y INT64, f DOUBLE)")
    conn.execute("CREATE REL TABLE E(FROM N TO N, w DOUBLE)")
    conn.copy_from("N", pd.DataFrame({"id": list(range(n)), "x": [[float(i), i + 0.5, -float(i)] for i in range(n)],
                                      "y": [i * 10 for i in range(n)], "f": [i / 4 for i in range(n)]}))
    pairs = [(i, (i + j) % n) for i in range(n) for j in (1, 2, 5)]
    conn.copy_from("E", pd.DataFrame({"src": [a for a, _ in pairs], "dst": [b for _, b in pairs],
                                      "w": [1.0 + (a % 3) for a, _ in pairs]}))
    conn.execute("CALL PROJECT_GRAPH('G', ['N'], ['E'])")
    return db, conn


class MlReviewTest(unittest.TestCase):
    """Regression tests of review 3, part B (issues/REVIEW_2026-11-10_review3.md): each on a database of
    its own, because they write."""

    def setUp(self):
        self.db, self.conn = small_graph()

    def tearDown(self):
        self.conn.close()
        self.db.close()

    def column(self, prop, table="N"):
        return [r[0] for r in self.conn.execute(f"MATCH (n:{table}) RETURN n.{prop} ORDER BY n.id").get_all()]

    def test_put_tensor_with_a_slice_writes_those_rows(self):
        # B-D1: index=slice(10, 12) wrote rows 0 and 1.
        store = creekdb.ml.FeatureStore(self.conn)
        before = self.column("y")
        self.assertTrue(store.put_tensor(torch.tensor([-1, -2]), group_name="N", attr_name="y", index=slice(10, 12)))
        want = list(before)
        want[10:12] = [-1, -2]
        self.assertEqual(self.column("y"), want)
        self.assertEqual(store.get_tensor("N", "y", index=slice(10, 12)).tolist(), [-1, -2])
        store.put_tensor(torch.tensor([-7]), group_name="N", attr_name="y", index=3)
        want[3] = -7
        store.put_tensor(torch.tensor([5, 6, 7]), group_name="N", attr_name="y", index=slice(0, 6, 2))
        want[0:6:2] = [5, 6, 7]
        self.assertEqual(self.column("y"), want)
        # A slice that names another number of rows than the tensor has is refused, nothing written.
        with self.assertRaises(ValueError):
            store.put_tensor(torch.tensor([1, 2, 3]), group_name="N", attr_name="y", index=slice(10, 12))
        self.assertEqual(self.column("y"), want)

    def test_write_back_joins_the_callers_transaction(self):
        # B-D2: BEGIN inside the caller's transaction failed and took the caller's writes with it.
        conn = self.conn
        self.assertFalse(conn.in_transaction())
        conn.execute("BEGIN TRANSACTION")
        self.assertTrue(conn.in_transaction())
        conn.execute("MATCH (n:N {id: 0}) SET n.y = -5")
        self.assertEqual(creekdb.ml.write_back(conn, "N", "y", torch.tensor([42]), index=[1]), 1)
        self.assertTrue(conn.in_transaction())
        self.assertEqual(self.column("y")[:2], [-5, 42])
        conn.execute("COMMIT")
        self.assertEqual(self.column("y")[:2], [-5, 42])
        # The caller's ROLLBACK takes the write-back, and a property it added, with it.
        conn.execute("BEGIN TRANSACTION")
        conn.execute("MATCH (n:N {id: 0}) SET n.y = -6")
        creekdb.ml.write_back(conn, "N", "y", torch.tensor([43]), index=[1])
        creekdb.ml.write_back(conn, "N", "fresh", torch.tensor([1.5]), index=[1])
        conn.execute("ROLLBACK")
        self.assertFalse(conn.in_transaction())
        self.assertEqual(self.column("y")[:2], [-5, 42])
        props = [r[0] for r in conn.execute("CALL TABLE_INFO('N') RETURN name").get_all()]
        self.assertNotIn("fresh", props)
        # What can be known beforehand is refused before any statement: the transaction stays open.
        conn.execute("BEGIN TRANSACTION")
        conn.execute("MATCH (n:N {id: 0}) SET n.y = -7")
        with self.assertRaises(ValueError):
            creekdb.ml.write_back(conn, "N", "x", torch.tensor([[9.0, 9.0]]), index=[0])
        with self.assertRaises(ValueError):
            creekdb.ml.write_back(conn, "N", "y", torch.ones(2, 3), index=[0, 1])
        self.assertTrue(conn.in_transaction())
        self.assertEqual(self.column("y")[0], -7)
        # A batch the engine refuses ends the caller's transaction (any failed statement does): the
        # error says so.
        with self.assertRaisesRegex(RuntimeError, "caller's open transaction"):
            creekdb.ml.write_back(conn, "N", "y", torch.tensor([1e30], dtype=torch.float64), index=[1])
        self.assertFalse(conn.in_transaction())
        self.assertEqual(self.column("y")[:2], [-5, 42])

    def test_write_back_failure_leaves_no_new_property(self):
        # B-D2: ALTER TABLE ADD ran before BEGIN, so a failure between batches left the property.
        saved = creekdb.ml._write_names
        creekdb.ml._write_names = iter(["_creekdb_write_back_once"])  # the second batch's name raises
        try:
            with self.assertRaises(StopIteration):
                creekdb.ml.write_back(self.conn, "N", "emb2", torch.tensor([[1.0, 2.0], [3.0, 4.0]]), index=[0, 1], batch_rows=1)
        finally:
            creekdb.ml._write_names = saved
        props = [r[0] for r in self.conn.execute("CALL TABLE_INFO('N') RETURN name").get_all()]
        self.assertNotIn("emb2", props)
        self.assertFalse(self.conn.in_transaction())
        self.assertEqual(creekdb.ml.write_back(self.conn, "N", "emb2", torch.tensor([[1.0, 2.0]]), index=[4]), 1)
        self.assertEqual(self.column("emb2")[4], [1.0, 2.0])

    def test_write_back_refuses_a_rel_table_with_several_pairs(self):
        # B-D3: offset 0 named the first rel of every FROM-TO pair, and all of them were written.
        conn = self.conn
        conn.execute("CREATE NODE TABLE M(id INT64 PRIMARY KEY)")
        conn.execute("CREATE REL TABLE R(FROM N TO N, FROM N TO M, w DOUBLE)")
        conn.execute("CREATE (:M {id: 0})")
        conn.execute("MATCH (a:N {id: 0}), (b:N {id: 1}) CREATE (a)-[:R {w: 0.5}]->(b)")
        conn.execute("MATCH (a:N {id: 0}), (b:M {id: 0}) CREATE (a)-[:R {w: 0.25}]->(b)")
        with self.assertRaisesRegex(ValueError, "2 FROM-TO pairs"):
            creekdb.ml.write_back(conn, "R", "w", torch.tensor([99.0], dtype=torch.float64), index=[0])
        self.assertEqual(conn.execute("MATCH ()-[r:R]->() RETURN r.w ORDER BY r.w").get_all(), [[0.25], [0.5]])
        # One pair: the rel with that offset, and only it.
        offset = conn.execute("MATCH (:N {id: 3})-[e:E]->(:N {id: 4}) RETURN offset(id(e))").get_value(0, 0)
        self.assertEqual(creekdb.ml.write_back(conn, "E", "w", torch.tensor([99.0], dtype=torch.float64), index=[offset]), 1)
        self.assertEqual(conn.execute("MATCH (a)-[e:E]->(b) WHERE e.w = 99.0 RETURN a.id, b.id").get_all(), [[3, 4]])

    def test_write_back_counts_rows_written_and_refuses_duplicates(self):
        # B-W4: it answered len(values) whatever matched, and a repeated offset took whichever value.
        conn = self.conn
        conn.execute("MATCH (n:N {id: 7}) DETACH DELETE n")
        before = self.column("y")
        self.assertEqual(creekdb.ml.write_back(conn, "N", "y", torch.tensor([1, 2, 3, 4]), index=[6, 7, 50, 60]), 1)
        self.assertEqual(creekdb.ml.write_back(conn, "N", "y", torch.tensor([5, 6, 7]), index=[8, 7, 9], batch_rows=1), 2)
        want = list(before)  # ids 0..6, 8..19
        want[6], want[7], want[8] = 1, 5, 7
        self.assertEqual(self.column("y"), want)
        for batch_rows in (1 << 20, 1):
            with self.assertRaisesRegex(ValueError, "more than once"):
                creekdb.ml.write_back(conn, "N", "y", torch.tensor([100, 200, 300]), index=[3, 3, 3], batch_rows=batch_rows)
        with self.assertRaises(ValueError):
            creekdb.ml.write_back(conn, "N", "y", torch.tensor([100]), index=[-1])
        self.assertEqual(self.column("y"), want)
        self.assertEqual(creekdb.ml.write_back(conn, "N", "y", torch.tensor([], dtype=torch.int64)), 0)

    def test_feature_store_cache_follows_the_table(self):
        # B-W3: the cache was keyed on (table, property) only and kept answering with the old rows.
        conn = self.conn
        store = creekdb.ml.FeatureStore(conn)
        first = store.tensor("N", "y")
        self.assertEqual(first.tolist(), [i * 10 for i in range(20)])
        self.assertIs(store.tensor("N", "y"), first)  # nothing changed: no second read
        version = store.table_version("N")
        self.assertEqual(store.table_version("N"), version)
        conn.execute("MATCH (n:N {id: 3}) SET n.y = 12345")
        self.assertNotEqual(store.table_version("N")[0], version[0])
        self.assertEqual(int(store.tensor("N", "y")[3]), 12345)
        self.assertEqual(int(first[3]), 30)  # a tensor handed out earlier is a snapshot
        creekdb.ml.write_back(conn, "N", "y", torch.tensor([777]), index=[4])
        self.assertEqual(store.tensor("N", "y", [4, 3]).tolist(), [777, 12345])
        # Another connection's committed write, a delete (the row reads 0) and a new row.
        other = creekdb.Connection(self.db)
        other.execute("MATCH (n:N {id: 5}) SET n.y = -1")
        other.execute("MATCH (n:N {id: 2}) DETACH DELETE n")
        other.execute("CREATE (:N {id: 100, x: [1.0, 2.0, 3.0], y: 4242, f: 0.5})")
        other.close()
        y = store.tensor("N", "y")
        self.assertEqual(y.shape, (21,))
        self.assertEqual([int(y[i]) for i in (2, 5, 20)], [0, -1, 4242])
        self.assertEqual(store.table_version("N")[1], 21)
        # Inside this connection's transaction the uncommitted rows, after ROLLBACK the old ones.
        conn.execute("BEGIN TRANSACTION")
        conn.execute("MATCH (n:N {id: 6}) SET n.y = 66")
        self.assertEqual(int(store.tensor("N", "y")[6]), 66)
        conn.execute("ROLLBACK")
        self.assertEqual(int(store.tensor("N", "y")[6]), 60)
        # The PyG interface reads through the same cache.
        conn.execute("MATCH (n:N {id: 7}) SET n.y = 71")
        self.assertEqual(store.get_tensor("N", "y", index=slice(6, 8)).tolist(), [60, 71])
        # An offset no row ever had is an error, not a read past the tensor; a deleted tail row is 0.
        with self.assertRaises(IndexError):
            store.tensor("N", "y", [21])
        with self.assertRaises(IndexError):
            store.tensor("N", "y", [-1])
        conn.execute("MATCH (n:N {id: 100}) DELETE n")
        self.assertEqual(store.tensor("N", "y").shape, (20,))
        self.assertEqual(store.tensor("N", "y", [20, 19]).tolist(), [0, 190])

    def test_loader_reads_changed_features_at_the_next_epoch(self):
        # B-W3: the loader indexed the tensor cached at its start for ever; rows the table got or lost
        # afterwards were outside it.
        conn = self.conn
        seeds = torch.arange(20, device="cuda")
        loader = creekdb.ml.NeighborLoader(conn, "G", seeds, [3], batch_size=7, prefetch=2, y=("N", "y"))
        for data in loader:
            self.assertTrue(torch.equal(data.y, (data.n_id & ((1 << 48) - 1)) * 10))
        conn.execute("MATCH (n:N) SET n.y = n.id * 7")
        conn.execute("MATCH (n:N {id: 19}) DETACH DELETE n")  # the tensor is one row shorter now
        seen = 0
        for data in loader:  # the graph is the loader's export: vertex 19 is still sampled, its row reads 0
            offsets = data.n_id & ((1 << 48) - 1)
            self.assertTrue(torch.equal(data.y, torch.where(offsets == 19, 0, offsets * 7)))
            seen += data.batch_size
        self.assertEqual(seen, 20)
        data = loader.collate(seeds[:5])
        self.assertTrue(torch.equal(data.y, (data.n_id & ((1 << 48) - 1)) * 7))

    def test_loader_close_ends_an_abandoned_iteration(self):
        # B-L2: an iterator left after its first batch kept the prefetch thread, blocked on its full queue,
        # and the batches in it, for as long as the iterator object lived.
        def prefetchers():
            return [t for t in threading.enumerate() if t.name == "creek-prefetch"]

        seeds = torch.arange(20, device="cuda")
        loader = creekdb.ml.NeighborLoader(self.conn, "G", seeds, [3], batch_size=2, prefetch=2, y=("N", "y"))
        it = iter(loader)
        first = next(it)
        self.assertEqual(first.batch_size, 2)
        self.assertEqual(len(prefetchers()), 1)
        loader.close()
        self.assertEqual(prefetchers(), [])
        with self.assertRaisesRegex(RuntimeError, "closed"):
            next(it)
        loader.close()  # twice is fine
        # The loader goes on: a whole epoch, and an iterator closed on its own.
        self.assertEqual(sum(data.batch_size for data in loader), 20)
        it = iter(loader)
        next(it)
        it.close()
        self.assertEqual(prefetchers(), [])
        # As a context manager, and two iterations at once.
        with creekdb.ml.NeighborLoader(self.conn, "G", seeds, [3], batch_size=2, prefetch=1) as other:
            a, b = iter(other), iter(other)
            next(a), next(b)
            self.assertEqual(len(prefetchers()), 2)
        self.assertEqual(prefetchers(), [])
        # A worker that fails still hands its exception over, and leaves no thread.
        bad = creekdb.ml.NeighborLoader(self.conn, "G", torch.tensor([0, 1, 999], device="cuda"), [3], batch_size=1, prefetch=2)
        with self.assertRaises(Exception):
            for _ in bad:
                pass
        self.assertEqual(prefetchers(), [])

    def test_feature_store_rows_masks_and_sizes(self):
        # B-M9: without the cache, rows with no live row in their range gave None; a boolean mask was read as
        # offsets 0 and 1; get_tensor_size read row 0 and lost the vector length once that row was deleted.
        conn = self.conn
        for i in (0, 2, 18, 19):
            conn.execute(f"MATCH (n:N {{id: {i}}}) DETACH DELETE n")
        for cache in (False, True):
            store = creekdb.ml.FeatureStore(conn, chunk_rows=7, cache=cache)
            self.assertEqual(store.num_rows("N"), 18)
            self.assertEqual(store.tensor("N", "y", [18, 19]).tolist(), [0, 0], cache)  # the deleted tail
            self.assertEqual(store.tensor("N", "y", [2, 17, 19, 1]).tolist(), [0, 170, 0, 10], cache)
            x = store.tensor("N", "x", [19, 0])
            self.assertEqual((tuple(x.shape), x.dtype), ((2, 3), torch.float32), cache)
            self.assertEqual(float(x.abs().sum()), 0.0)
            empty = store.tensor("N", "x", [])
            self.assertEqual((tuple(empty.shape), empty.dtype), ((0, 3), torch.float32), cache)
            self.assertEqual(store.tensor("N", "y", []).dtype, torch.int64)
            for bad in ([20], [25], [-1], [3, 4000000000]):
                with self.assertRaises(IndexError, msg=(cache, bad)):
                    store.tensor("N", "y", bad)
            mask = torch.zeros(18, dtype=torch.bool)
            mask[[1, 5, 17]] = True
            self.assertEqual(store.tensor("N", "y", mask).tolist(), [10, 50, 170], cache)
            self.assertEqual(store.get_tensor("N", "y", index=mask.cuda()).tolist(), [10, 50, 170], cache)
            with self.assertRaises(IndexError):
                store.tensor("N", "y", torch.tensor([True, False]))
            self.assertEqual(tuple(store.get_tensor_size("N", "x")), (18, 3), cache)
            self.assertEqual(tuple(store.get_tensor_size("N", "y")), (18,), cache)
            self.assertEqual(tuple(store.tensor("N", "x").shape), (18, 3))
        # Writing through a mask takes the same rows as reading through it.
        store = creekdb.ml.FeatureStore(conn)
        store.put_tensor(torch.tensor([-1, -5, -17]), group_name="N", attr_name="y", index=mask)
        self.assertEqual(store.tensor("N", "y", [1, 5, 17, 3]).tolist(), [-1, -5, -17, 30])
        # A table with every row deleted.
        conn.execute("MATCH (n:N) DETACH DELETE n")
        for cache in (False, True):
            store = creekdb.ml.FeatureStore(conn, cache=cache)
            self.assertEqual(tuple(store.tensor("N", "x").shape), (0, 3))
            self.assertEqual(tuple(store.get_tensor_size("N", "x")), (0, 3))

    def test_loader_arguments_and_repeated_seeds(self):
        # B-M10: batch_size=0 was a ZeroDivisionError, a large rng_seed with shuffle an overflow in torch,
        # and a seed twice in a batch gave batch_size 2 with an input_id of 4.
        conn = self.conn
        with self.assertRaisesRegex(ValueError, "batch_size"):
            creekdb.ml.NeighborLoader(conn, "G", [0, 1], [2], batch_size=0)
        loader = creekdb.ml.NeighborLoader(conn, "G", torch.arange(20), [2], batch_size=6, shuffle=True, prefetch=0,
                                        rng_seed=10**13)
        self.assertEqual(sorted(int(s) for data in loader for s in loader.seeds[data.input_id]), list(range(20)))
        loader = creekdb.ml.NeighborLoader(conn, "G", torch.arange(20), [2], batch_size=6, shuffle=True, prefetch=0,
                                        rng_seed=-(10**30))
        self.assertEqual(sum(data.batch_size for data in loader), 20)
        seeds = torch.tensor([5, 9, 5, 9, 7, 5], device="cuda")
        for prefetch in (0, 2):
            loader = creekdb.ml.NeighborLoader(conn, "G", seeds, [2], batch_size=4, prefetch=prefetch, y=("N", "y"))
            batches = list(loader)
            self.assertEqual([d.batch_size for d in batches], [2, 2])
            self.assertEqual([d.input_id.tolist() for d in batches], [[0, 1], [4, 5]])
            for d in batches:
                self.assertEqual((d.n_id[: d.batch_size] & ((1 << 48) - 1)).tolist(), seeds[d.input_id].tolist())
                self.assertTrue(torch.equal(d.y, (d.n_id & ((1 << 48) - 1)) * 10))


if __name__ == "__main__":
    unittest.main()
