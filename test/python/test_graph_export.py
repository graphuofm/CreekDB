"""AP-10: graphs from the database into NetworkX, cuGraph and PyG, compared with the database's own
answers and with NetworkX as an independent reference. Run by ctest as python.graph_export in conda
env creekdb-py.
"""
import random
import unittest
import warnings

import cudf
import cugraph
import cupy
import networkx as nx
import pandas as pd
import pylibcugraph
import torch
import torch_geometric

import creekdb

GPU_MEMORY = 1 << 30
N = 200


def random_graph():
    rng = random.Random(7)
    nodes = pd.DataFrame(
        {
            "id": list(range(N)),
            "age": [20 + i % 50 for i in range(N)],
            "score": [i / 8 for i in range(N)],
            "name": [f"p{i}" for i in range(N)],
            "emb": [[float(i), float(i % 7), 1.0] for i in range(N)],
        }
    )
    pairs = set()
    while len(pairs) < 900:
        a, b = rng.randrange(N), rng.randrange(N)
        if a != b:
            pairs.add((a, b))
    pairs = sorted(pairs)
    edges = pd.DataFrame(
        {
            "src": [a for a, _ in pairs],
            "dst": [b for _, b in pairs],
            "since": [2000 + (a + b) % 20 for a, b in pairs],
            "w": [1.0 + ((a * 7 + b) % 10) / 4 for a, b in pairs],
        }
    )
    return nodes, edges


class GraphExport(unittest.TestCase):
    @classmethod
    def setUpClass(cls):
        cls.db = creekdb.Database(gpu_memory_limit=GPU_MEMORY)
        cls.conn = creekdb.Connection(cls.db)
        cls.nodes, cls.edges = random_graph()
        cls.conn.execute("CREATE NODE TABLE Person(id INT64 PRIMARY KEY, age INT32, score DOUBLE, name STRING, emb FLOAT[3])")
        cls.conn.execute("CREATE REL TABLE Knows(FROM Person TO Person, since INT64, w DOUBLE)")
        cls.conn.copy_from("Person", cls.nodes)
        cls.conn.copy_from("Knows", cls.edges)
        cls.conn.execute("CALL PROJECT_GRAPH('G', ['Person'], ['Knows'])")
        cls.reference = nx.DiGraph()
        cls.reference.add_nodes_from(range(N))
        cls.reference.add_weighted_edges_from(zip(cls.edges["src"], cls.edges["dst"], cls.edges["w"]))
        ids = cls.conn.execute("MATCH (p:Person) RETURN id(p) AS internal, p.id AS id").to_arrow().to_pydict()
        cls.key_of = dict(zip(ids["internal"], ids["id"]))
        cls.internal_of = {v: k for k, v in cls.key_of.items()}

    @classmethod
    def tearDownClass(cls):
        cls.conn.close()
        cls.db.close()

    def edge_set(self):
        return set(zip(self.edges["src"], self.edges["dst"]))

    # ------------------------------------------------------------------------------- NetworkX

    def test_networkx_nodes_edges_properties(self):
        r = self.conn.execute("MATCH (a:Person)-[e:Knows]->(b:Person) RETURN a, e, b")
        graph = r.to_networkx()
        self.assertIsInstance(graph, nx.MultiDiGraph)
        self.assertEqual(graph.number_of_edges(), len(self.edges))
        for vertex, attributes in graph.nodes(data=True):
            self.assertEqual(attributes["_LABEL"], "Person")
            key = attributes["id"]
            self.assertEqual(self.key_of[vertex], key)
            self.assertEqual(attributes["name"], f"p{key}")
            self.assertEqual(attributes["emb"], [float(key), float(key % 7), 1.0])
        found = {(self.key_of[a], self.key_of[b]): d for a, b, d in graph.edges(data=True)}
        self.assertEqual(set(found), self.edge_set())
        for _, row in self.edges.iterrows():
            attributes = found[(row["src"], row["dst"])]
            self.assertEqual(attributes["_LABEL"], "Knows")
            self.assertEqual(attributes["since"], row["since"])
            self.assertEqual(attributes["w"], row["w"])
        self.assertEqual(nx.DiGraph(graph).number_of_edges(), len(self.edges))

    def test_networkx_paths_and_id_columns(self):
        path = self.conn.execute("MATCH p = (a:Person {id: 0})-[:Knows*1..2]->(b:Person) RETURN p").to_networkx()
        reach = set(nx.single_source_shortest_path_length(self.reference, 0, cutoff=2))
        self.assertEqual({path.nodes[v]["id"] for v in path}, reach)
        self.assertGreater(path.number_of_edges(), 0)
        columns = self.conn.execute(
            "MATCH (a:Person)-[e:Knows]->(b:Person) RETURN a.id AS s, b.id AS d, e.w AS w"
        ).to_networkx(source="s", destination="d", multigraph=False)
        self.assertEqual(set(columns.edges()), self.edge_set())
        self.assertEqual(columns[self.edges["src"][0]][self.edges["dst"][0]]["w"], self.edges["w"][0])
        undirected = self.conn.execute("MATCH (a:Person)-[e:Knows]->(b:Person) RETURN e").to_networkx(directed=False)
        self.assertFalse(undirected.is_directed())

    def test_networkx_round_trip(self):
        # Export, load the object's nodes and edges into a new database through frames, export again.
        graph = self.conn.execute("MATCH (a:Person)-[e:Knows]->(b:Person) RETURN a, e, b").to_networkx()
        db = creekdb.Database(gpu_memory_limit=GPU_MEMORY)
        conn = creekdb.Connection(db)
        conn.execute("CREATE NODE TABLE Person(id INT64 PRIMARY KEY, age INT32, score DOUBLE, name STRING, emb FLOAT[3])")
        conn.execute("CREATE REL TABLE Knows(FROM Person TO Person, since INT64, w DOUBLE)")
        names = ["id", "age", "score", "name", "emb"]
        nodes = pd.DataFrame([{n: d[n] for n in names} for _, d in graph.nodes(data=True)])
        edges = pd.DataFrame(
            [
                {"src": graph.nodes[a]["id"], "dst": graph.nodes[b]["id"], "since": d["since"], "w": d["w"]}
                for a, b, d in graph.edges(data=True)
            ]
        )
        conn.copy_from("Person", nodes)
        conn.copy_from("Knows", edges)
        again = conn.execute("MATCH (a:Person)-[e:Knows]->(b:Person) RETURN a, e, b").to_networkx()
        key = lambda g: sorted((d["id"], d["age"], d["score"], d["name"], d["emb"]) for _, d in g.nodes(data=True))
        self.assertEqual(key(again), key(graph))
        rels = lambda g: sorted((g.nodes[a]["id"], g.nodes[b]["id"], d["since"], d["w"]) for a, b, d in g.edges(data=True))
        self.assertEqual(rels(again), rels(graph))
        conn.close()
        db.close()

    # -------------------------------------------------------------------------------- cuGraph

    def assert_same_partition(self, a, b):
        """Two {vertex: group} maps group the vertices the same way."""
        self.assertEqual(set(a), set(b))
        forward, backward = {}, {}
        for vertex in a:
            self.assertEqual(forward.setdefault(a[vertex], b[vertex]), b[vertex])
            self.assertEqual(backward.setdefault(b[vertex], a[vertex]), a[vertex])

    def engine_groups(self, call):
        rows = self.conn.execute(f"CALL {call}('G') RETURN node.id, group_id").get_all()
        return {node: group for node, group in rows}

    def test_cugraph_from_a_query(self):
        r = self.conn.execute("MATCH (a:Person)-[e:Knows]->(b:Person) RETURN id(a) AS src, id(b) AS dst, e.w AS w")
        graph = r.to_cugraph(source="src", destination="dst", weight="w", directed=False)
        self.assertEqual(graph.number_of_vertices(), len(set(self.edges["src"]) | set(self.edges["dst"])))
        components = cugraph.weakly_connected_components(graph).to_arrow().to_pydict()
        ours = {self.key_of[v]: c for v, c in zip(components["vertex"], components["labels"])}
        engine = self.engine_groups("wcc")
        self.assert_same_partition(ours, {k: engine[k] for k in ours})

        # A REL column names the edges by itself, and a WHERE clause makes a subgraph.
        recent = self.conn.execute("MATCH (a:Person)-[e:Knows]->(b:Person) WHERE e.since >= 2010 RETURN e")
        directed = recent.to_cugraph(weight="w")
        expected = self.edges[self.edges["since"] >= 2010]
        self.assertEqual(directed.number_of_edges(), len(expected))
        view = directed.view_edge_list().to_arrow().to_pydict()
        self.assertEqual(
            {(self.key_of[s], self.key_of[d]) for s, d in zip(view["_SRC"], view["_DST"])},
            set(zip(expected["src"], expected["dst"])),
        )

    def test_csr_is_the_engine_topology(self):
        first = self.conn.export_graph("G")
        second = self.conn.export_graph("G")
        self.assertTrue(first.shares_storage)
        self.assertFalse(first.symmetric)
        self.assertEqual(first.num_vertices, N)
        self.assertEqual(first.num_edges, len(self.edges))
        # Two exports see one set of arrays: nobody copied them per export.
        self.assertEqual(first.offsets.ptr, second.offsets.ptr)
        self.assertEqual(first.indices.ptr, second.indices.ptr)
        self.assertEqual(first.edge_ids.ptr, second.edge_ids.ptr)
        # And every consumer holds those arrays.
        frames = first.to_cudf()
        for name in ("offsets", "indices", "edge_ids", "node_ids"):
            self.assertEqual(frames[name]._column.plc_column.data().ptr, getattr(first, name).ptr, name)
        tensors = first.to_torch()
        for name in ("offsets", "indices", "edge_ids", "node_ids"):
            self.assertEqual(tensors[name].data_ptr(), getattr(first, name).ptr, name)
            self.assertEqual(tensors[name].device.type, "cuda")
        arrays = first.to_cupy()
        for name in ("offsets", "indices", "edge_ids", "node_ids"):
            self.assertEqual(arrays[name].__cuda_array_interface__["data"][0], getattr(first, name).ptr, name)
        # The content is the graph.
        offsets = tensors["offsets"].tolist()
        indices = tensors["indices"].tolist()
        keys = [self.key_of[i] for i in tensors["node_ids"].tolist()]
        found = {(keys[v], keys[indices[p]]) for v in range(N) for p in range(offsets[v], offsets[v + 1])}
        self.assertEqual(found, self.edge_set())
        for v in range(N):
            self.assertEqual(indices[offsets[v]:offsets[v + 1]], sorted(indices[offsets[v]:offsets[v + 1]]))
        # Weights in CSR position order, computed for the export.
        weighted = self.conn.export_graph("G", weight="w")
        self.assertEqual(weighted.indices.ptr, first.indices.ptr)
        w = torch.from_dlpack(weighted.weights).tolist()
        expected = {(a, b): c for a, b, c in zip(self.edges["src"], self.edges["dst"], self.edges["w"])}
        at = 0
        for v in range(N):
            for p in range(offsets[v], offsets[v + 1]):
                self.assertEqual(w[at], expected[(keys[v], keys[indices[p]])])
                at += 1

    def test_csr_algorithms_match_the_reference(self):
        csr = self.conn.export_graph("G", weight="w")
        keys = [self.key_of[i] for i in torch.from_dlpack(csr.node_ids).tolist()]
        graph = csr.to_cugraph()
        self.assertTrue(graph.is_directed())
        self.assertEqual(graph.number_of_vertices(), N)
        self.assertEqual(graph.number_of_edges(), len(self.edges))
        # Weakly and strongly connected components: the engine's own CALL, which also runs cuGraph.
        scc = cugraph.strongly_connected_components(graph).to_arrow().to_pydict()
        ours = {keys[v]: c for v, c in zip(scc["vertex"], scc["labels"])}
        self.assert_same_partition(ours, self.engine_groups("scc"))
        # BFS and SSSP against NetworkX.
        start = 0
        bfs = cugraph.bfs(graph, start=keys.index(start)).to_arrow().to_pydict()
        distances = {keys[v]: d for v, d in zip(bfs["vertex"], bfs["distance"]) if d < 2**31 - 1}
        self.assertEqual(distances, nx.single_source_shortest_path_length(self.reference, start))
        sssp = cugraph.sssp(graph, source=keys.index(start)).to_arrow().to_pydict()
        weighted = {keys[v]: d for v, d in zip(sssp["vertex"], sssp["distance"]) if d < 1e300}
        reference = nx.single_source_dijkstra_path_length(self.reference, start, weight="weight")
        self.assertEqual(set(weighted), set(reference))
        for vertex, distance in reference.items():
            self.assertAlmostEqual(weighted[vertex], distance, places=9)
        # PageRank with the textbook definition on both sides.
        unweighted = self.conn.export_graph("G").to_cugraph()
        with warnings.catch_warnings():
            warnings.simplefilter("ignore")  # cuGraph notes that it stores the graph transposed itself
            rank = cugraph.pagerank(unweighted, alpha=0.85, tol=1e-6, max_iter=500).to_arrow().to_pydict()
        reference = textbook_pagerank(self.edges, 0.85)
        ours = {keys[v]: x for v, x in zip(rank["vertex"], rank["pagerank"])}
        self.assertEqual(set(ours), set(reference))
        for vertex, value in reference.items():
            self.assertAlmostEqual(ours[vertex], value, places=4)
        # pylibcugraph directly, without going through the cugraph package.
        direct = csr.to_pylibcugraph()
        vertices, _, predecessors = pylibcugraph.bfs(
            pylibcugraph.ResourceHandle(),
            direct,
            cudf.Series([keys.index(start)], dtype="int64"),
            False,
            2**31 - 1,
            True,
            False,
        )
        self.assertEqual(len(vertices), N)

    def test_csr_of_filtered_and_symmetric_graphs(self):
        self.conn.execute("CALL PROJECT_GRAPH('Old', {'Person': 'n.age < 40'}, {'Knows': 'r.since < 2010'})")
        filtered = self.conn.export_graph("Old")
        self.assertFalse(filtered.shares_storage)
        keep = self.nodes[self.nodes["age"] < 40]["id"]
        self.assertEqual(filtered.num_vertices, len(keep))
        keys = [self.key_of[i] for i in torch.from_dlpack(filtered.node_ids).tolist()]
        self.assertEqual(sorted(keys), sorted(keep))
        frame = filtered.edge_frame().to_arrow().to_pydict()
        found = {(keys[s], keys[d]) for s, d in zip(frame["src"], frame["dst"])}
        kept = set(keep)
        expected = {
            (a, b)
            for a, b, since in zip(self.edges["src"], self.edges["dst"], self.edges["since"])
            if a in kept and b in kept and since < 2010
        }
        self.assertEqual(found, expected)

        self.conn.execute("CALL PROJECT_GRAPH('Both', ['Person'], ['Knows'], 'both')")
        both = self.conn.export_graph("Both")
        self.assertTrue(both.symmetric)
        self.assertFalse(both.shares_storage)
        self.assertEqual(both.num_edges, 2 * len(self.edges))
        undirected = both.to_cugraph()
        self.assertFalse(undirected.is_directed())
        components = cugraph.weakly_connected_components(undirected).to_arrow().to_pydict()
        ids = [self.key_of[i] for i in torch.from_dlpack(both.node_ids).tolist()]
        ours = {ids[v]: c for v, c in zip(components["vertex"], components["labels"])}
        self.assert_same_partition(ours, self.engine_groups("wcc"))
        core = cugraph.core_number(simple_undirected(both)).to_arrow().to_pydict()
        reference = nx.core_number(self.reference.to_undirected())
        self.assertEqual({ids[v]: k for v, k in zip(core["vertex"], core["core_number"])}, reference)

        self.conn.execute("CALL PROJECT_GRAPH('Back', ['Person'], ['Knows'], 'backward')")
        back = self.conn.export_graph("Back")
        self.assertTrue(back.shares_storage)
        frame = back.edge_frame().to_arrow().to_pydict()
        ids = [self.key_of[i] for i in torch.from_dlpack(back.node_ids).tolist()]
        self.assertEqual({(ids[d], ids[s]) for s, d in zip(frame["src"], frame["dst"])}, self.edge_set())

        with self.assertRaisesRegex(RuntimeError, "does not exist"):
            self.conn.export_graph("NoSuchGraph")
        with self.assertRaisesRegex(RuntimeError, "numeric"):
            self.conn.export_graph("G", weight="nope")

    def test_csr_survives_writes(self):
        self.conn.execute("CREATE NODE TABLE W(id INT64 PRIMARY KEY)")
        self.conn.execute("CREATE REL TABLE WE(FROM W TO W)")
        self.conn.copy_from("W", pd.DataFrame({"id": [1, 2, 3]}))
        self.conn.copy_from("WE", pd.DataFrame({"a": [1], "b": [2]}))
        self.conn.execute("CALL PROJECT_GRAPH('WG', ['W'], ['WE'])")
        old = self.conn.export_graph("WG")
        self.assertEqual(old.num_edges, 1)
        self.conn.execute("MATCH (a:W {id: 2}), (b:W {id: 3}) CREATE (a)-[:WE]->(b)")
        new = self.conn.export_graph("WG")
        self.assertEqual(new.num_edges, 2)
        self.assertEqual(torch.from_dlpack(old.indices).tolist(), [1])
        self.assertEqual(torch.from_dlpack(old.offsets).tolist(), [0, 1, 1, 1])

    # ------------------------------------------------------------------------------------ PyG

    def subgraph(self):
        return self.conn.subgraph(
            nodes="MATCH (p:Person) WHERE p.age < 40 RETURN id(p) AS id, p.emb AS x, p.age AS y",
            edges="MATCH (a:Person)-[e:Knows]->(b:Person) RETURN id(a) AS src, id(b) AS dst, e.w AS edge_attr",
        )

    def test_pyg_subgraph_with_features(self):
        sub = self.subgraph()
        data = sub.to_pyg()
        self.assertIsInstance(data, torch_geometric.data.Data)
        data.validate()
        kept = self.nodes[self.nodes["age"] < 40]
        self.assertEqual(data.num_nodes, len(kept))
        self.assertEqual(data.x.device.type, "cuda")
        # The features are the query result's buffers.
        leaves = sub.nodes["node"]["x"].list.leaves._column.plc_column.data().ptr
        self.assertEqual(data.x.data_ptr(), leaves)
        self.assertEqual(data.y.data_ptr(), sub.nodes["node"]["y"]._column.plc_column.data().ptr)
        self.assertEqual(data.node_id.data_ptr(), sub.nodes["node"]["_ID"]._column.plc_column.data().ptr)
        # Values line up with node_id, and edge_index with the local numbers.
        keys = [self.key_of[i] for i in data.node_id.tolist()]
        self.assertEqual(sorted(keys), sorted(kept["id"]))
        for local, key in enumerate(keys):
            self.assertEqual(data.x[local].tolist(), [float(key), float(key % 7), 1.0])
            self.assertEqual(data.y[local].item(), 20 + key % 50)
        keep = set(kept["id"])
        expected = {
            (a, b): w for a, b, w in zip(self.edges["src"], self.edges["dst"], self.edges["w"]) if a in keep and b in keep
        }
        found = {
            (keys[s], keys[d]): w
            for (s, d), w in zip(data.edge_index.t().tolist(), data.edge_attr.tolist())
        }
        self.assertEqual(found, expected)
        # A GNN layer runs on it, on the GPU.
        layer = torch_geometric.nn.GCNConv(3, 4).cuda()
        out = layer(data.x, data.edge_index)
        self.assertEqual(out.shape, (data.num_nodes, 4))
        self.assertTrue(torch.isfinite(out).all())

    def test_pyg_round_trip(self):
        # Features and edges into a new database through cuDF, back out through the same export.
        data = self.subgraph().to_pyg()
        db = creekdb.Database(gpu_memory_limit=GPU_MEMORY)
        conn = creekdb.Connection(db)
        conn.execute("CREATE NODE TABLE N(id INT64 PRIMARY KEY, y INT32, a DOUBLE)")
        conn.execute("CREATE REL TABLE R(FROM N TO N, w DOUBLE)")
        keys = torch.arange(data.num_nodes, device="cuda")
        conn.copy_from(
            "N",
            cudf.DataFrame(
                {"id": cupy.asarray(keys), "y": cupy.asarray(data.y), "a": cupy.asarray(data.x[:, 0].double())}
            ),
        )
        conn.copy_from(
            "R",
            cudf.DataFrame(
                {
                    "s": cupy.asarray(data.edge_index[0]),
                    "d": cupy.asarray(data.edge_index[1]),
                    "w": cupy.asarray(data.edge_attr),
                }
            ),
        )
        again = conn.subgraph(
            nodes="MATCH (n:N) RETURN id(n) AS id, n.id AS key, n.y AS y, n.a AS a ORDER BY key",
            edges="MATCH (a:N)-[r:R]->(b:N) RETURN id(a) AS src, id(b) AS dst, r.w AS edge_attr",
        ).to_pyg()
        self.assertEqual(again.y.tolist(), data.y.tolist())
        self.assertEqual(again.a.tolist(), data.x[:, 0].tolist())
        pair = lambda d: sorted(zip(d.edge_index[0].tolist(), d.edge_index[1].tolist(), d.edge_attr.tolist()))
        self.assertEqual(pair(again), pair(data))
        conn.close()
        db.close()

    def test_pyg_from_node_and_rel_columns(self):
        r = self.conn.execute("MATCH (a:Person)-[e:Knows]->(b:Person) RETURN a, e, b")
        with warnings.catch_warnings(record=True) as caught:
            warnings.simplefilter("always")
            data = r.to_pyg()
        self.assertTrue(any("name" in str(w.message) for w in caught), "the string column is reported")
        data.validate()
        vertices = set(self.edges["src"]) | set(self.edges["dst"])
        self.assertEqual(data.num_nodes, len(vertices))
        keys = data.id.tolist()  # the property; node_id has the internal IDs
        self.assertEqual(sorted(keys), sorted(vertices))
        self.assertEqual([self.key_of[i] for i in data.node_id.tolist()], keys)
        self.assertEqual(data.edge_index.shape, (2, len(self.edges)))
        self.assertEqual(data.emb.shape, (len(vertices), 3))
        found = {(keys[s], keys[d]) for s, d in data.edge_index.t().tolist()}
        self.assertEqual(found, self.edge_set())
        self.assertEqual(sorted(data.w.tolist()), sorted(self.edges["w"]))
        subgraph = r.to_subgraph()
        self.assertEqual(list(subgraph.nodes), ["Person"])
        self.assertEqual(list(subgraph.edges), [("Person", "Knows", "Person")])
        graph = subgraph.to_networkx()
        self.assertEqual(graph.number_of_edges(), len(self.edges))
        cugraph_graph = subgraph.to_cugraph(weight="w")
        self.assertEqual(cugraph_graph.number_of_edges(), len(self.edges))

    def test_pyg_hetero(self):
        self.conn.execute("CREATE NODE TABLE City(name STRING PRIMARY KEY, size INT64)")
        self.conn.execute("CREATE REL TABLE LivesIn(FROM Person TO City)")
        self.conn.copy_from("City", pd.DataFrame({"name": ["a", "b"], "size": [10, 20]}))
        self.conn.copy_from("LivesIn", pd.DataFrame({"p": [0, 1, 2], "c": ["a", "b", "a"]}))
        sub = self.conn.subgraph(
            nodes={
                "Person": "MATCH (p:Person) RETURN id(p) AS id, p.age AS age ORDER BY p.id",
                "City": "MATCH (c:City) RETURN id(c) AS id, c.size AS size ORDER BY c.name",
            },
            edges={
                ("Person", "LivesIn", "City"): "MATCH (p:Person)-[:LivesIn]->(c:City) RETURN id(p) AS src, id(c) AS dst",
                ("Person", "Knows", "Person"): "MATCH (a:Person)-[:Knows]->(b:Person) RETURN id(a) AS src, id(b) AS dst",
            },
        )
        data = sub.to_pyg()
        self.assertIsInstance(data, torch_geometric.data.HeteroData)
        data.validate()
        self.assertEqual(data["City"].size.tolist(), [10, 20])
        lives = data["Person", "LivesIn", "City"].edge_index.t().tolist()
        self.assertEqual(sorted(lives), [[0, 0], [1, 1], [2, 0]])
        self.assertEqual(data["Person", "Knows", "Person"].edge_index.shape[1], len(self.edges))
        self.assertEqual(data["Person"].age.tolist(), [20 + i % 50 for i in range(N)])

    def test_csr_to_pyg(self):
        csr = self.conn.export_graph("G", weight="w")
        features = self.conn.execute("MATCH (p:Person) RETURN p.emb AS x ORDER BY offset(id(p))")
        data = csr.to_pyg(x=features.to_torch("x"))
        self.assertEqual(data.x.data_ptr(), features._device_buffers()[0]["children"][1]["data"])
        data.validate()
        self.assertEqual(data.num_edges, len(self.edges))
        self.assertEqual(data.edge_index[1].data_ptr() == csr.indices.ptr, False)  # stack copies edge_index
        keys = [self.key_of[i] for i in data.node_id.tolist()]
        found = {(keys[s], keys[d]) for s, d in data.edge_index.t().tolist()}
        self.assertEqual(found, self.edge_set())
        for local in (0, 5, 17):
            self.assertEqual(data.x[local].tolist()[0], float(keys[local]))


def textbook_pagerank(edges, alpha):
    """Power iteration, with dangling vertices spread over all vertices, as cuGraph and NetworkX do."""
    out = {v: [] for v in range(N)}
    for a, b in zip(edges["src"], edges["dst"]):
        out[int(a)].append(int(b))
    rank = {v: 1 / N for v in range(N)}
    for _ in range(200):
        dangling = sum(rank[v] for v in range(N) if not out[v])
        following = {v: (1 - alpha) / N + alpha * dangling / N for v in range(N)}
        for v in range(N):
            for w in out[v]:
                following[w] += alpha * rank[v] / len(out[v])
        rank = following
    return rank


def simple_undirected(csr):
    """core_number needs an undirected graph without parallel edges. Direction BOTH doubles a pair
    of opposite edges, so this takes the distinct edges."""
    frame = csr.edge_frame()[["src", "dst"]].drop_duplicates()
    graph = cugraph.Graph(directed=False)
    graph.from_cudf_edgelist(frame, source="src", destination="dst", renumber=False, symmetrize=False)
    return graph


if __name__ == "__main__":
    unittest.main()
