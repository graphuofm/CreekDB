"""Graph objects out of the database (guide/05 AP-10).

Three ways to name the graph:

    result.to_networkx() / to_cugraph() / to_pyg()    what a query returned: NODE, REL and PATH
                                                      columns, or columns named by source= and
                                                      destination=
    conn.subgraph(nodes=query, edges=query)           a subgraph with features, from two queries
    conn.export_graph("G", weight="w")                a projected graph's CSR, without copying

A vertex in NetworkX, in a cuGraph result and in `node_id` of PyG is the packed internal ID: the
value of id(n) in a query, (table id << 48) | offset. CSR exports use local vertex numbers, and
`CsrGraph.node_ids` maps them back. Frames of a Subgraph keep the engine's names for what is not a
property: `_ID`, `_SRC`, `_DST`.
"""
import warnings

from .frames import _need, to_cudf

TABLE_SHIFT = 48
OFFSET_MASK = (1 << TABLE_SHIFT) - 1


def internal_id(id_dict):
    """The packed internal ID of an ID as Python sees it: {"table": t, "offset": o}."""
    return (id_dict["table"] << TABLE_SHIFT) | id_dict["offset"]


# --------------------------------------------------------------------------------- NetworkX


def _is_node(cell):
    return isinstance(cell, dict) and "_ID" in cell and "_LABEL" in cell and "_SRC" not in cell


def _is_rel(cell):
    return isinstance(cell, dict) and "_SRC" in cell and "_DST" in cell


def _add_cell(graph, cell):
    if _is_rel(cell):
        attributes = {k: v for k, v in cell.items() if k not in ("_SRC", "_DST", "_ID")}
        source, target = internal_id(cell["_SRC"]), internal_id(cell["_DST"])
        if graph.is_multigraph():
            graph.add_edge(source, target, key=internal_id(cell["_ID"]), **attributes)
        else:
            graph.add_edge(source, target, **attributes)
    elif _is_node(cell):
        attributes = {k: v for k, v in cell.items() if k != "_ID"}
        graph.add_node(internal_id(cell["_ID"]), **attributes)
    elif isinstance(cell, dict):
        for value in cell.values():
            _add_cell(graph, value)
    elif isinstance(cell, list):
        for value in cell:
            _add_cell(graph, value)


def to_networkx(self, *, source=None, destination=None, directed=True, multigraph=True):
    """The nodes and rels of the result as a NetworkX graph. NODE, REL and PATH cells, also inside
    lists and structs, give nodes and edges with their properties as attributes (`_LABEL` too);
    parallel rels stay apart, keyed by rel ID, unless multigraph=False. With source= and destination=
    two columns are the edge's ends and the other columns its attributes. Vertices are internal IDs
    (see the module's documentation). Reads the rows on the host."""
    nx = _need("networkx", "to_networkx")
    kinds = {
        (True, True): nx.MultiDiGraph,
        (True, False): nx.DiGraph,
        (False, True): nx.MultiGraph,
        (False, False): nx.Graph,
    }
    graph = kinds[(directed, multigraph)]()
    if (source is None) != (destination is None):
        raise ValueError("to_networkx: give both source and destination, or neither")
    names = self.get_column_names()
    if source is not None:
        s, d = names.index(source), names.index(destination)
    for r in range(len(self)):
        row = [self.get_value(r, c) for c in range(len(names))]
        if source is None:
            for cell in row:
                _add_cell(graph, cell)
            continue
        ends = [row[s], row[d]]
        ends = [internal_id(e) if isinstance(e, dict) else e for e in ends]
        attributes = {n: v for i, (n, v) in enumerate(zip(names, row)) if i not in (s, d)}
        graph.add_edge(ends[0], ends[1], **attributes)
    return graph


# ---------------------------------------------------------------------------- cuGraph, frames


def _table_numbers(series):
    """The table number of each internal ID, on the GPU."""
    cudf = _need("cudf", "a subgraph")
    plc = _need("pylibcudf", "a subgraph")
    int64 = plc.types.DataType(plc.types.TypeId.INT64)
    shifted = plc.binaryop.binary_operation(
        series.to_pylibcudf()[0],
        plc.Scalar.from_py(TABLE_SHIFT, int64),
        plc.binaryop.BinaryOperator.SHIFT_RIGHT,
        int64,
    )
    return cudf.Series.from_pylibcudf(shifted)


def _struct_frame(cudf, series):
    return cudf.DataFrame({name: series.struct.field(name) for name in series.dtype.fields})


def _frames_of_result(result):
    """({label: nodes}, {(from label, rel label, to label): edges}) of a result's NODE and REL
    columns, as cuDF frames over the result's buffers, each node and rel once. All of a NODE's
    fields are columns, those of other labels dropped; the same for a REL."""
    cudf = _need("cudf", "a subgraph")
    frame = to_cudf(result)
    nodes, rels = [], []
    for name, logical in zip(result.get_column_names(), result.get_column_data_types()):
        if logical.startswith("NODE"):
            nodes.append(_struct_frame(cudf, frame[name]))
        elif logical.startswith("REL"):
            rels.append(_struct_frame(cudf, frame[name]))
    if not nodes and not rels:
        raise ValueError(
            "the result has no NODE or REL column: RETURN nodes and rels, or use conn.subgraph(nodes=, edges=)"
        )

    def by_label(parts):
        grouped = {}
        for part in parts:
            part = part[part["_ID"].notna()]
            for label in part["_LABEL"].unique().to_pandas():
                rows = part[part["_LABEL"] == label].drop(columns=["_LABEL"])
                grouped.setdefault(label, []).append(rows.dropna(axis=1, how="all"))
        return {
            label: (group[0] if len(group) == 1 else cudf.concat(group, ignore_index=True))
            .drop_duplicates(subset=["_ID"])
            .sort_values("_ID")
            .reset_index(drop=True)
            for label, group in grouped.items()
        }

    node_frames = by_label(nodes)
    table_of = {int(f["_ID"].iloc[0]) >> TABLE_SHIFT: label for label, f in node_frames.items() if len(f)}
    edge_frames = {}
    for label, rows in by_label(rels).items():
        sources, targets = _table_numbers(rows["_SRC"]), _table_numbers(rows["_DST"])
        pairs = cudf.DataFrame({"s": sources, "d": targets}).drop_duplicates().to_pandas()
        for s, d in zip(pairs["s"], pairs["d"]):
            # A rel's end whose node is not in the result has no label: its table number stands in.
            key = (table_of.get(int(s), f"table{int(s)}"), label, table_of.get(int(d), f"table{int(d)}"))
            edge_frames[key] = rows[(sources == s) & (targets == d)].reset_index(drop=True)
    return node_frames, edge_frames


def to_cugraph(self, *, source=None, destination=None, weight=None, directed=True, symmetrize=None):
    """A cugraph.Graph of the result's rels: the first REL column, or the columns named by source=
    and destination= (internal IDs or any integers). `weight` names a numeric column or rel
    property. cuGraph renumbers the vertices itself and gives results in the original IDs. The edge
    list reaches cuGraph without copying; cuGraph then builds its own graph from it."""
    cugraph = _need("cugraph", "to_cugraph")
    cudf = _need("cudf", "to_cugraph")
    frame = to_cudf(self)
    if (source is None) != (destination is None):
        raise ValueError("to_cugraph: give both source and destination, or neither")
    if source is None:
        kinds = self.get_column_data_types()
        names = self.get_column_names()
        rel = next((n for n, k in zip(names, kinds) if k.startswith("REL")), None)
        if rel is None:
            raise ValueError("to_cugraph: the result has no REL column; name the columns with source=, destination=")
        edges = _struct_frame(cudf, frame[rel])
        edges = edges[edges["_ID"].notna()]
        source, destination = "_SRC", "_DST"
        frame = edges
    columns = [source, destination] + ([weight] if weight else [])
    edges = frame[columns]
    graph = cugraph.Graph(directed=directed)
    graph.from_cudf_edgelist(
        edges, source=source, destination=destination, weight=weight, renumber=True, symmetrize=symmetrize
    )
    return graph


# ------------------------------------------------------------------------------- Subgraph, PyG


def _column_tensor(torch, cudf, series):
    """A tensor over a cuDF column's buffer (one dimension, or two for equal-length lists); None when
    it has no tensor form: strings, NULLs, uneven lists."""
    if series.isna().any():
        return None
    if isinstance(series.dtype, cudf.ListDtype):
        lengths = series.list.len()
        if len(series) == 0 or lengths.min() != lengths.max():
            return None
        leaves = series.list.leaves
        if not leaves.dtype.kind in "biuf" or leaves.isna().any():
            return None
        if len(leaves) != len(series) * int(lengths.iloc[0]):
            return None
        return torch.from_dlpack(leaves.to_cupy()).reshape(len(series), int(lengths.iloc[0]))
    if getattr(series.dtype, "kind", "O") not in "biufmM":
        return None
    if series.dtype.kind in "mM":
        series = series.astype("int64")
    return torch.from_dlpack(series.to_cupy())


class Subgraph:
    """A subgraph with features: cuDF frames on the GPU, by label.

    nodes  {label: frame}, column `_ID` is the internal ID, the others are node features
    edges  {(from label, rel label, to label): frame}, columns `_SRC` and `_DST` are internal IDs,
           `_ID` if present the rel's internal ID, the others edge features
    """

    def __init__(self, nodes, edges):
        self.nodes = nodes
        self.edges = edges

    def to_cugraph(self, *, weight=None, directed=True, symmetrize=None):
        """All edges as one cugraph.Graph; results come back in internal IDs. Every node of `nodes`
        is a vertex, also without edges. The frames reach cuGraph without copying; cuGraph then
        builds its own graph from them."""
        cugraph = _need("cugraph", "Subgraph.to_cugraph")
        cudf = _need("cudf", "Subgraph.to_cugraph")
        frames = [frame[["_SRC", "_DST"] + ([weight] if weight else [])] for frame in self.edges.values()]
        edges = frames[0] if len(frames) == 1 else cudf.concat(frames, ignore_index=True)
        vertices = [frame["_ID"] for frame in self.nodes.values() if len(frame)]
        graph = cugraph.Graph(directed=directed)
        graph.from_cudf_edgelist(
            edges,
            source="_SRC",
            destination="_DST",
            weight=weight,
            renumber=True,
            symmetrize=symmetrize,
            vertices=(cudf.concat(vertices, ignore_index=True) if vertices else None),
        )
        return graph

    def to_networkx(self, *, directed=True, multigraph=True):
        """Nodes and edges as a NetworkX graph; read on the host."""
        nx = _need("networkx", "Subgraph.to_networkx")
        kinds = {
            (True, True): nx.MultiDiGraph,
            (True, False): nx.DiGraph,
            (False, True): nx.MultiGraph,
            (False, False): nx.Graph,
        }
        graph = kinds[(directed, multigraph)]()
        for label, frame in self.nodes.items():
            for row in frame.to_arrow().to_pylist():
                graph.add_node(row.pop("_ID"), _LABEL=label, **row)
        for (_, label, _), frame in self.edges.items():
            for row in frame.to_arrow().to_pylist():
                attributes = {k: v for k, v in row.items() if k not in ("_SRC", "_DST", "_ID")}
                if graph.is_multigraph() and "_ID" in row:
                    graph.add_edge(row["_SRC"], row["_DST"], key=row["_ID"], _LABEL=label, **attributes)
                else:
                    graph.add_edge(row["_SRC"], row["_DST"], _LABEL=label, **attributes)
        return graph

    def to_pyg(self):
        """torch_geometric.data.Data for one node label and one edge type, HeteroData otherwise, on
        the GPU. Numeric columns and equal-length list columns become tensors under their own names
        (`x`, `y`, ...) over the frame's buffers, without copying; `node_id` holds the internal IDs
        and `edge_index` the local numbers, computed on the GPU (a new tensor: two columns are not
        one 2 x E block of memory). Edges whose ends are not among `nodes` are dropped: the induced
        subgraph. Columns with no tensor form (strings, NULLs) are left out with a warning."""
        torch = _need("torch", "to_pyg")
        cudf = _need("cudf", "to_pyg")
        pyg = _need("torch_geometric.data", "to_pyg")

        def attach(store, frame, skip, keep=None):
            for name in frame.columns:
                if name in skip:
                    continue
                tensor = _column_tensor(torch, cudf, frame[name])
                if tensor is None:
                    warnings.warn(f"to_pyg: column {name} has no tensor form and is left out")
                else:
                    setattr(store, name, tensor if keep is None or bool(keep.all()) else tensor[keep])

        ids = {label: _column_tensor(torch, cudf, frame["_ID"]) for label, frame in self.nodes.items()}

        def edge_index(frame, source_label, target_label):
            src = _column_tensor(torch, cudf, frame["_SRC"])
            dst = _column_tensor(torch, cudf, frame["_DST"])
            source_ids, source_order = ids[source_label].sort()
            target_ids, target_order = ids[target_label].sort()
            s = torch.searchsorted(source_ids, src).clamp(max=len(source_ids) - 1)
            d = torch.searchsorted(target_ids, dst).clamp(max=len(target_ids) - 1)
            keep = (source_ids[s] == src) & (target_ids[d] == dst)
            return torch.stack([source_order[s[keep]], target_order[d[keep]]]), keep

        homogeneous = len(self.nodes) == 1 and len(self.edges) <= 1
        data = pyg.Data() if homogeneous else pyg.HeteroData()
        for label, frame in self.nodes.items():
            store = data if homogeneous else data[label]
            attach(store, frame, {"_ID"})
            store.node_id = ids[label]
            store.num_nodes = len(frame)
        for (source_label, rel, target_label), frame in self.edges.items():
            if source_label not in ids or target_label not in ids:
                raise ValueError(f"to_pyg: rel {rel} ends in a label the subgraph has no nodes for")
            store = data if homogeneous else data[source_label, rel, target_label]
            index, keep = edge_index(frame, source_label, target_label)
            store.edge_index = index
            attach(store, frame, {"_SRC", "_DST", "_ID"}, keep)
        return data


def to_subgraph(self):
    """The result's NODE and REL columns as a Subgraph (each node and rel once)."""
    nodes, edges = _frames_of_result(self)
    return Subgraph(nodes, edges)


def result_to_pyg(self):
    """to_subgraph().to_pyg()."""
    return to_subgraph(self).to_pyg()


def _query_frame(conn, query, parameters, renames, what):
    frame = to_cudf(conn.execute(query, parameters))
    for name in renames:
        if name not in frame.columns:
            raise ValueError(f"subgraph: the {what} query must return a column `{name}`: {query}")
    return frame.rename(columns=renames)


def subgraph(self, nodes, edges, parameters=None):
    """A Subgraph with features from queries over this connection, one snapshot per query:

        conn.subgraph(
            nodes="MATCH (p:Paper) WHERE p.year > 2000 RETURN id(p) AS id, p.embedding AS x, p.label AS y",
            edges="MATCH (a:Paper)-[c:Cites]->(b:Paper) RETURN id(a) AS src, id(b) AS dst, c.weight AS w")

    For several labels pass {label: query} for nodes and {(from label, rel label, to label): query}
    for edges. The frames are the queries' results, not copies."""
    if isinstance(nodes, str):
        nodes = {"node": nodes}
    if isinstance(edges, str):
        edges = {("node", "edge", "node"): edges}
    return Subgraph(
        {label: _query_frame(self, q, parameters, {"id": "_ID"}, "node") for label, q in nodes.items()},
        {key: _query_frame(self, q, parameters, {"src": "_SRC", "dst": "_DST"}, "edge") for key, q in edges.items()},
    )


# ------------------------------------------------------------------------------------ CsrGraph


class CsrGraph:
    """A projected graph's adjacency in device memory.

    offsets, indices, edge_ids, node_ids, weights are creekdb.DeviceArray: they speak the CUDA array
    interface, DLPack and the Arrow device interface. `offsets` has num_vertices + 1 entries,
    `indices` and `edge_ids` num_edges, `node_ids` (internal ID of each vertex) num_vertices, and
    `weights` is None unless export_graph was given a weight property. Neighbors are sorted within
    each vertex.

    With no filters on the projected graph, `shares_storage` is True: offsets, indices and edge_ids
    are the engine's own topology arrays, not a copy. A graph with predicates or deleted rows, or
    direction BOTH, is computed for the export (on the GPU, numbers renumbered); its `shares_storage`
    is False.

    Arrays that share the engine's storage are for reading only. torch and CuPy have no read-only GPU
    arrays, so the tensors of to_torch(), to_cupy() and to_pyg() over them can be written: an in-place
    operation on one changes what later queries see. clone() / copy() before any in-place operation.
    """

    def __init__(self, native):
        self._native = native
        self.num_vertices = native.num_vertices
        self.num_edges = native.num_edges
        self.offsets = native.offsets
        self.indices = native.indices
        self.edge_ids = native.edge_ids
        self.node_ids = native.node_ids
        self.weights = native.weights
        self.shares_storage = native.shares_storage
        self.symmetric = native.symmetric

    def _series(self, array):
        cudf = _need("cudf", "CsrGraph.to_cudf")
        plc = _need("pylibcudf", "CsrGraph.to_cudf")
        return cudf.Series.from_pylibcudf(plc.Column.from_arrow(array))

    def to_cudf(self):
        """{name: cudf.Series} over the same device memory."""
        out = {
            "offsets": self._series(self.offsets),
            "indices": self._series(self.indices),
            "edge_ids": self._series(self.edge_ids),
            "node_ids": self._series(self.node_ids),
        }
        if self.weights is not None:
            out["weights"] = self._series(self.weights)
        return out

    def to_torch(self):
        """{name: torch.Tensor} over the same device memory (DLPack)."""
        torch = _need("torch", "CsrGraph.to_torch")
        out = {
            "offsets": torch.from_dlpack(self.offsets),
            "indices": torch.from_dlpack(self.indices),
            "edge_ids": torch.from_dlpack(self.edge_ids),
            "node_ids": torch.from_dlpack(self.node_ids),
        }
        if self.weights is not None:
            out["weights"] = torch.from_dlpack(self.weights)
        return out

    def _torch_arrays(self):
        """to_torch(), made once (creekdb.ml indexes node_ids and edge_ids for every sample)."""
        if getattr(self, "_torch_cache", None) is None:
            self._torch_cache = self.to_torch()
        return self._torch_cache

    def to_cupy(self):
        """{name: cupy.ndarray} over the same device memory (CUDA array interface)."""
        cupy = _need("cupy", "CsrGraph.to_cupy")
        out = {
            "offsets": cupy.asarray(self.offsets),
            "indices": cupy.asarray(self.indices),
            "edge_ids": cupy.asarray(self.edge_ids),
            "node_ids": cupy.asarray(self.node_ids),
        }
        if self.weights is not None:
            out["weights"] = cupy.asarray(self.weights)
        return out

    def _vertex_numbers(self):
        cudf = _need("cudf", "CsrGraph")
        plc = _need("pylibcudf", "CsrGraph")
        int64 = plc.types.DataType(plc.types.TypeId.INT64)
        start, step = plc.Scalar.from_py(0, int64), plc.Scalar.from_py(1, int64)
        return cudf.Series.from_pylibcudf(plc.filling.sequence(self.num_vertices, start, step))

    def _sources(self):
        """Each edge's source vertex, expanded from the offsets on the GPU."""
        cudf = _need("cudf", "CsrGraph")
        plc = _need("pylibcudf", "CsrGraph")
        int64 = plc.types.DataType(plc.types.TypeId.INT64)
        offsets = plc.Column.from_arrow(self.offsets)
        high, low = plc.copying.slice(offsets, [1, self.num_vertices + 1, 0, self.num_vertices])
        degrees = plc.binaryop.binary_operation(high, low, plc.binaryop.BinaryOperator.SUB, int64)
        numbers = self._vertex_numbers().to_pylibcudf()[0]
        return cudf.Series.from_pylibcudf(plc.filling.repeat(plc.Table([numbers]), degrees).columns()[0])

    def edge_frame(self):
        """cudf.DataFrame (src, dst, edge_id[, weight]) of local vertex numbers. `dst`, `edge_id` and
        `weight` are the CSR's arrays; `src` is expanded from the offsets on the GPU."""
        cudf = _need("cudf", "CsrGraph.edge_frame")
        data = {"src": self._sources(), "dst": self._series(self.indices), "edge_id": self._series(self.edge_ids)}
        if self.weights is not None:
            data["weight"] = self._series(self.weights)
        return cudf.DataFrame(data)

    def to_pylibcugraph(self, *, store_transposed=False, is_multigraph=True, do_expensive_check=False):
        """pylibcugraph.SGGraph over local vertex numbers, as an edge list: libcugraph 26.10's CSR
        constructor rejects 64-bit offsets and indices, which is what the engine holds. The indices
        and weights reach libcugraph without an intermediate copy; libcugraph builds its own
        graph_t from them. (The engine's own CALL algorithms view the CSR directly through the C++
        API, graph/cugraph_bridge.h, with no copy at all.)"""
        plg = _need("pylibcugraph", "to_pylibcugraph")
        return plg.SGGraph(
            resource_handle=plg.ResourceHandle(),
            graph_properties=plg.GraphProperties(is_symmetric=self.symmetric, is_multigraph=is_multigraph),
            src_or_offset_array=self._sources(),
            dst_or_index_array=self.indices,
            weight_array=self.weights,
            store_transposed=store_transposed,
            renumber=False,
            do_expensive_check=do_expensive_check,
            input_array_format="COO",
            vertices_array=self._vertex_numbers(),
        )

    def to_cugraph(self, *, directed=None):
        """cugraph.Graph over local vertex numbers (take `node_ids` to map results back to internal
        IDs), with vertices without edges kept. Undirected when the graph is symmetric (direction
        BOTH), unless directed= says otherwise. See to_pylibcugraph for what is and is not copied."""
        cugraph = _need("cugraph", "CsrGraph.to_cugraph")
        graph = cugraph.Graph(directed=(not self.symmetric) if directed is None else directed)
        graph.from_cudf_edgelist(
            self.edge_frame(),
            source="src",
            destination="dst",
            weight="weight" if self.weights is not None else None,
            renumber=False,
            symmetrize=False,
            vertices=self._vertex_numbers(),
        )
        return graph

    def to_pyg(self, **features):
        """torch_geometric.data.Data with edge_index over local vertex numbers, node_id, and each
        keyword (a tensor or a device array over the vertices) as an attribute."""
        torch = _need("torch", "to_pyg")
        pyg = _need("torch_geometric.data", "to_pyg")
        arrays = self.to_torch()
        degrees = arrays["offsets"][1:] - arrays["offsets"][:-1]
        sources = torch.repeat_interleave(torch.arange(self.num_vertices, device=degrees.device), degrees)
        data = pyg.Data(edge_index=torch.stack([sources, arrays["indices"]]), num_nodes=self.num_vertices)
        data.node_id = arrays["node_ids"]
        data.edge_id = arrays["edge_ids"]
        if self.weights is not None:
            data.edge_weight = arrays["weights"]
        for name, value in features.items():
            setattr(data, name, value if isinstance(value, torch.Tensor) else torch.from_dlpack(value))
        return data


def export_graph(self, name, *, weight=None):
    """The adjacency of the projected graph `name` (CALL PROJECT_GRAPH or PROJECT_GRAPH_CYPHER on this
    connection) as a CsrGraph, in device memory. `weight` names a numeric rel property."""
    return CsrGraph(self._export_graph(name, weight or ""))


def install(connection, result):
    connection.subgraph = subgraph
    connection.export_graph = export_graph
    result.to_networkx = to_networkx
    result.to_cugraph = to_cugraph
    result.to_subgraph = to_subgraph
    result.to_pyg = result_to_pyg
    result.get_as_networkx = to_networkx
    result.get_as_torch_geometric = result_to_pyg
