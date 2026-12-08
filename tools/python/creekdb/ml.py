"""Graph learning on the database's GPU data (guide/11 §2: ML-01, ML-02, ML-03, ML-06).

    import creekdb, creekdb.ml
    conn.execute("CALL PROJECT_GRAPH('G', ['Paper'], ['Cites'], direction := 'BACKWARD')")
    features = creekdb.ml.FeatureStore(conn)                       # ML-02, a torch_geometric FeatureStore
    loader = creekdb.ml.NeighborLoader(conn, "G", seeds, fanouts=[10, 5], batch_size=512, shuffle=True,
                                    features=features, x=("Paper", "x"), y=("Paper", "y"))   # ML-03
    for data in loader:                                         # torch_geometric.data.Data per minibatch
        out = model(data.x, data.edge_index)[: data.batch_size]
    creekdb.ml.write_back(conn, "Paper", "score", scores)          # ML-06

Sampling (ML-01) runs in the engine on the projected graph's CSR (`conn.export_graph`, no copy when
the graph is one rel table without filters); a sample comes back as device arrays over the engine's
memory: the renumber map (sampled vertices, seeds first), a CSR over the local numbers, and COO arrays
in cuGraph's sampler layout. Messages flow from a sampled neighbour to the vertex that sampled it:
`edge_index = [minor_local, major_local]`. A graph projected FORWARD samples out-neighbours, so a
vertex hears from the vertices it points to; project with direction := 'BACKWARD' to aggregate over
in-neighbours as PyG's NeighborLoader does. Vertex numbers are the export's local numbers: for one
node table without a predicate, the node offsets.

Everything stays on the GPU: torch tensors over the engine's buffers (DLPack), features read in
chunks of rows, write-back through a device table in one transaction.
"""
import itertools
import queue
import re
import threading

from .frames import _need
from .graphs import OFFSET_MASK, TABLE_SHIFT

try:  # torch_geometric's FeatureStore interface when PyG is there; a plain base otherwise.
    from torch_geometric.data import FeatureStore as _FeatureStoreBase
    from torch_geometric.data import TensorAttr as _TensorAttr
except ImportError:  # pragma: no cover - PyG is optional
    _FeatureStoreBase = object
    _TensorAttr = None


def _quote(name):
    return "`" + name.replace("`", "``") + "`"


def _literal(text):
    return "'" + text.replace("\\", "\\\\").replace("'", "\\'") + "'"


def _torch():
    return _need("torch", "creekdb.ml")


def _device_int64(torch, values, what):
    """values as a contiguous int64 CUDA tensor."""
    if not isinstance(values, torch.Tensor):
        values = torch.as_tensor(values)
    if values.dim() != 1:
        raise ValueError(f"{what} must be one-dimensional")
    return values.to(device="cuda", dtype=torch.int64).contiguous()


# ------------------------------------------------------------------------------------- ML-01


class SampledSubgraph:
    """One call of the GNN sampler (ml/sampling.h): torch tensors over the engine's memory.

    nodes            vertex number of each local number, minibatch after minibatch
    node_ids         the same as internal IDs (table << 48 | offset)
    node_offsets     num_batches + 1: minibatch b owns nodes[node_offsets[b]:node_offsets[b + 1]]
    level_offsets    num_batches * (num_hops + 1) + 1: level l of minibatch b (seeds are level 0)
    major_offsets    len(nodes) + 1: CSR over the sampled vertices (rows of the last level are empty)
    minor_local, major_local, major, minor, hop, batch, edge_id: one per sampled edge, CSR order
    """

    def __init__(self, graph, arrays):
        torch = _torch()
        self.graph = graph
        self.num_batches = arrays.pop("num_batches")
        self.num_hops = arrays.pop("num_hops")
        self._arrays = arrays
        t = {name: torch.from_dlpack(array) for name, array in arrays.items()}
        self.nodes = t["nodes"]
        self.node_offsets = t["node_offsets"]
        self.level_offsets = t["level_offsets"]
        self.major_offsets = t["major_offsets"]
        self.major_local = t["major_local"]
        self.minor_local = t["minor_local"]
        self.major = t["major"]
        self.minor = t["minor"]
        self.position = t["position"]
        self.hop = t["hop"]
        self.batch = t["batch"]
        graph_arrays = graph._torch_arrays()
        self.node_ids = graph_arrays["node_ids"][self.nodes]
        self.edge_id = graph_arrays["edge_ids"][self.position]

    def num_sampled_nodes(self, b=0):
        """Nodes per level of minibatch b (level 0: the seeds), as a list."""
        levels = self.num_hops + 1
        lo = self.level_offsets[b * levels : (b + 1) * levels + 1]
        return (lo[1:] - lo[:-1]).tolist()

    def num_sampled_edges(self, b=0):
        """Edges per hop of minibatch b, as a list."""
        levels = self.num_hops + 1
        starts = self.level_offsets[b * levels : (b + 1) * levels]
        at = self.major_offsets[starts]
        return (at[1:] - at[:-1]).tolist()

    def batch_slice(self, b=0):
        """(node range, edge range) of minibatch b as two slices."""
        n0, n1 = int(self.node_offsets[b]), int(self.node_offsets[b + 1])
        e0, e1 = int(self.major_offsets[n0]), int(self.major_offsets[n1])
        return slice(n0, n1), slice(e0, e1)

    def to_cugraph_dict(self):
        """The sample in the names of cuGraph's sampler output (COO plus renumbering, CSR form):
        majors, minors (local numbers), edge_id, hop_id, batch_id, renumber_map,
        renumber_map_offsets, major_offsets, label_hop_offsets."""
        torch = _torch()
        levels = self.num_hops + 1
        # label_hop_offsets: per (minibatch, hop) the first CSR row of that hop's majors.
        starts = self.level_offsets.view(-1)[:-1].view(self.num_batches, levels)[:, : self.num_hops]
        label_hop = torch.cat([starts.reshape(-1), self.node_offsets[-1:]])
        return {
            "majors": self.major_local,
            "minors": self.minor_local,
            "edge_id": self.edge_id,
            "hop_id": self.hop,
            "batch_id": self.batch,
            "renumber_map": self.nodes,
            "renumber_map_offsets": self.node_offsets,
            "major_offsets": self.major_offsets,
            "label_hop_offsets": label_hop,
        }

    def to_pyg(self, b=0, **node_features):
        """torch_geometric.data.Data of minibatch b, with the attributes PyG's NeighborLoader sets:
        edge_index (local numbers, [neighbour, sampler]), n_id (internal IDs), e_id, batch_size
        (seeds), num_sampled_nodes, num_sampled_edges; each keyword is a tensor over the minibatch's
        nodes."""
        pyg = _need("torch_geometric.data", "to_pyg")
        torch = _torch()
        nodes, edges = self.batch_slice(b)
        data = pyg.Data(
            edge_index=torch.stack([self.minor_local[edges], self.major_local[edges]]),
            num_nodes=nodes.stop - nodes.start,
        )
        data.n_id = self.node_ids[nodes]
        data.e_id = self.edge_id[edges]
        data.batch_size = self.num_sampled_nodes(b)[0]
        data.num_sampled_nodes = self.num_sampled_nodes(b)
        data.num_sampled_edges = self.num_sampled_edges(b)
        for name, value in node_features.items():
            setattr(data, name, value)
        return data


def sample_neighbors(graph, seeds, fanouts, *, batches=None, replace=False, weighted=False, rng_seed=0):
    """GNN neighbour sampling on the GPU (ML-01) over a CsrGraph from conn.export_graph. seeds: vertex
    numbers of the graph (a tensor or a sequence); batches: the minibatch of each seed (default: one),
    numbered from 0 and below the number of seeds;
    fanouts: per hop, -1 for all neighbours; weighted: sample proportionally to the weights the graph
    was exported with. Returns a SampledSubgraph. See ml/sampling.h for the exact semantics."""
    torch = _torch()
    from . import _creekdb

    seeds = _device_int64(torch, seeds, "seeds")
    batch_ptr = 0
    if batches is not None:
        batches = torch.as_tensor(batches).to(device="cuda", dtype=torch.int32).contiguous()
        if batches.numel() != seeds.numel():
            raise ValueError("sample_neighbors: one batch number per seed")
        batch_ptr = batches.data_ptr()
    # The engine reads the seeds on its own stream.
    torch.cuda.current_stream().synchronize()
    arrays = _creekdb._sample_neighbors(
        graph._native, seeds.data_ptr(), seeds.numel(), batch_ptr, [int(k) for k in fanouts], bool(replace),
        bool(weighted), int(rng_seed) & ((1 << 63) - 1),
    )
    return SampledSubgraph(graph, arrays)


# ------------------------------------------------------------------------------------- ML-02


class FeatureStore(_FeatureStoreBase):
    """Node and rel properties as GPU tensors (ML-02); a torch_geometric.data.FeatureStore when PyG is
    installed (group_name = table, attr_name = property, index = row offsets).

    Row i of a tensor is the row with offset i of the table: for node tables, offset(id(n)), which is
    the vertex number of a graph projected from that one table. Numeric and BOOL properties give one
    dimension, fixed-length lists (FLOAT[k]) two. Rows of deleted nodes are zero; NULLs are an error.
    Tables are read `chunk_rows` rows at a time (CALL FEATURE_CHUNK), each chunk a tensor over the
    engine's result buffers; with cache=True a whole table's tensor is kept after the first read,
    together with the table's data version: once the table has changed (any write, through this
    connection or another), the next read loads it again, so a cached store never answers with rows
    of an older version. A tensor already handed out is a snapshot and does not change."""

    def __init__(self, conn, *, chunk_rows=1 << 20, cache=True):
        if _TensorAttr is not None:
            super().__init__()
        self._conn = conn
        self.chunk_rows = int(chunk_rows)
        self.cache = cache
        self._cached = {}

    # ---- reading
    def num_rows(self, table):
        """Rows of a table counted by offset: the largest live offset + 1."""
        kind = self._table_kind(table)
        pattern = f"(n:{_quote(table)})" if kind == "NODE" else f"()-[n:{_quote(table)}]->()"
        r = self._conn.execute(f"MATCH {pattern} RETURN max(offset(id(n)))")
        value = r.get_value(0, 0)
        return 0 if value is None else int(value) + 1

    def _table_kind(self, table):
        for row in self._conn.execute("CALL SHOW_TABLES() RETURN name, type").get_all():
            if row[0].lower() == table.lower():
                return row[1]
        raise KeyError(f"no table {table}")

    def chunks(self, table, prop, *, start=0, stop=None):
        """(offsets, values) tensor pairs for rows [start, stop) of a table, chunk_rows rows at a
        time, both over the engine's buffers."""
        torch = _torch()
        stop = self.num_rows(table) if stop is None else stop
        for lo in range(start, stop, self.chunk_rows):
            count = min(self.chunk_rows, stop - lo)
            result = self._conn.execute(
                f"CALL FEATURE_CHUNK({_literal(table)}, [{_literal(prop)}], start := {lo}, count := {count}) "
                f"RETURN offset, {_quote(prop)}"
            )
            if len(result) == 0:
                continue
            offsets = result.to_torch("offset")
            try:
                values = result.to_torch(prop)
            except Exception as e:
                raise ValueError(f"FeatureStore: {table}.{prop} has no tensor form here: {e}") from e
            yield offsets, values

    def table_version(self, table):
        """(version, offsets) of a table as the connection sees it now (CALL FEATURE_VERSION): `version`
        changes with every write to the table (0: unknown), `offsets` counts the row offsets the table
        has handed out, live or deleted."""
        r = self._conn.execute(f"CALL FEATURE_VERSION({_literal(table)}) RETURN version, offsets")
        return int(r.get_value(0, 0)), int(r.get_value(0, 1))

    def _whole(self, table, prop, check=True):
        """(tensor of the whole property, the table's offsets when it was read). A cached tensor is kept
        with the table's data version and read again once the table has another one: after any write
        to it, by this connection or another, committed or inside this connection's transaction.
        check=False takes the cached tensor as it is (no statement on the connection)."""
        torch = _torch()
        key = (table.lower(), prop.lower())
        entry = self._cached.get(key) if self.cache else None
        if entry is not None and not check:
            return entry[1], entry[2]
        version, total = self.table_version(table)
        if entry is not None and version != 0 and entry[0] == version:
            return entry[1], entry[2]
        n = self.num_rows(table)
        full = None
        for offsets, values in self.chunks(table, prop, stop=n):
            if full is None:
                full = torch.zeros((n, *values.shape[1:]), dtype=values.dtype, device=values.device)
            full[offsets] = values
        if full is None:
            full = self._empty(table, prop, n)
        if self.cache:
            self._cached[key] = (version, full, total)
        return full, total

    @staticmethod
    def _take(full, total, index, what):
        """full[index] for row offsets: an offset past the tensor but below `total` is a deleted row
        (zero, like the deleted rows inside); one at or past `total` names no row of the table."""
        torch = _torch()
        if index.numel() == 0:
            return full[index]
        lo, hi = (int(v) for v in torch.aminmax(index))
        if lo < 0 or hi >= max(total, full.shape[0]):
            raise IndexError(f"FeatureStore: row offset {lo if lo < 0 else hi} is outside {what}, which has {total} row "
                             "offsets (as of when its tensor was read)")
        if hi < full.shape[0]:
            return full[index]
        out = torch.zeros((index.numel(), *full.shape[1:]), dtype=full.dtype, device=full.device)
        inside = index < full.shape[0]
        out[inside] = full[index[inside]]
        return out

    def _offsets_of(self, table, index):
        """An index as row offsets on the device. A boolean tensor is a mask over the table's rows (one
        entry per row of the whole tensor), not offsets 0 and 1."""
        torch = _torch()
        if not isinstance(index, torch.Tensor):
            index = torch.as_tensor(index)
        if index.dtype == torch.bool:
            n = self.num_rows(table)
            if index.dim() != 1 or index.numel() != n:
                raise IndexError(f"FeatureStore: a boolean mask over {table} needs one entry per row ({n}), "
                                 f"not {tuple(index.shape)}")
            return torch.nonzero(index.to("cuda")).reshape(-1)
        return _device_int64(torch, index, "index")

    def tensor(self, table, prop, index=None):
        """The property as a tensor over rows by offset, or the rows `index` of it: row offsets, or a
        boolean mask over the rows. A deleted row reads 0; an offset the table never had is an
        IndexError."""
        torch = _torch()
        if index is not None:
            index = self._offsets_of(table, index)
            if not self.cache:
                return self._rows(table, prop, index)
        full, total = self._whole(table, prop)
        return full if index is None else self._take(full, total, index, f"{table}.{prop}")

    def _empty(self, table, prop, rows):
        """A tensor of `rows` zero rows with the property's dtype and row shape: what rows without a
        live row read as. The dtype comes from an empty chunk (the engine's own mapping), the length of
        a fixed-length list from the property's type: no row is needed, so a deleted row 0 does not matter."""
        torch = _torch()
        result = self._conn.execute(
            f"CALL FEATURE_CHUNK({_literal(table)}, [{_literal(prop)}], start := 0, count := 0) RETURN {_quote(prop)}"
        )
        try:
            like = result.to_torch(prop)
        except Exception as e:
            raise ValueError(f"FeatureStore: {table}.{prop} has no tensor form here: {e}") from e
        shape = (rows,)
        if like.dim() == 2:
            types = {row[0].lower(): str(row[1]) for row in
                     self._conn.execute(f"CALL TABLE_INFO({_literal(table)}) RETURN name, type").get_all()}
            fixed = re.fullmatch(r".*\[(\d+)\]", types.get(prop.lower(), ""))
            if not fixed:
                raise ValueError(f"FeatureStore: {table}.{prop} is a list without a fixed length: no tensor form")
            shape = (rows, int(fixed.group(1)))
        return torch.zeros(shape, dtype=like.dtype, device="cuda")

    def _rows(self, table, prop, index):
        """Rows `index` without holding the whole table: each chunk that holds some of them. Rows that
        are deleted read 0, as in the whole tensor; an offset the table never had is an IndexError."""
        torch = _torch()
        if index.numel() == 0:
            return self._empty(table, prop, 0)
        lo_all, hi_all = (int(v) for v in torch.aminmax(index))
        total = self.table_version(table)[1]
        if lo_all < 0 or hi_all >= total:
            raise IndexError(f"FeatureStore: row offset {lo_all if lo_all < 0 else hi_all} is outside {table}.{prop}, "
                             f"which has {total} row offsets")
        out = None
        for offsets, values in self.chunks(table, prop, start=lo_all, stop=hi_all + 1):
            lo, hi = int(offsets[0]), int(offsets[-1]) + 1
            dense = torch.zeros((hi - lo, *values.shape[1:]), dtype=values.dtype, device=values.device)
            dense[offsets - lo] = values
            if out is None:
                out = torch.zeros((index.numel(), *values.shape[1:]), dtype=values.dtype, device=values.device)
            inside = (index >= lo) & (index < hi)
            out[inside] = dense[index[inside] - lo]
        return out if out is not None else self._empty(table, prop, index.numel())

    def invalidate(self, table=None, prop=None):
        """Forgets cached tensors (all, a table's, or one property's) to free their memory. Not needed
        after writes: the cache follows the table's data version by itself."""
        for key in list(self._cached):
            if (table is None or key[0] == table.lower()) and (prop is None or key[1] == prop.lower()):
                del self._cached[key]

    # ---- torch_geometric.data.FeatureStore
    def _row_offsets(self, table, index):
        """A TensorAttr index as row offsets: None (every row), a slice over the table's rows, one
        row, or offsets. Reading and writing take the same rows for the same index."""
        if isinstance(index, slice):
            return _torch().arange(*index.indices(self.num_rows(table)), device="cuda")
        if isinstance(index, int):
            return [index]
        if index is None:
            return None
        return self._offsets_of(table, index)

    def _get_tensor(self, attr):
        return self.tensor(attr.group_name, attr.attr_name, self._row_offsets(attr.group_name, attr.index))

    def _put_tensor(self, tensor, attr):
        index = self._row_offsets(attr.group_name, attr.index)
        write_back(self._conn, attr.group_name, attr.attr_name, tensor, index=index)
        self.invalidate(attr.group_name, attr.attr_name)
        return True

    def _remove_tensor(self, attr):
        return False  # properties are dropped with ALTER TABLE, not through the feature store

    def _get_tensor_size(self, attr):
        # The row shape from the engine's types (an empty chunk), not from row 0, which may be deleted.
        n = self.num_rows(attr.group_name)
        return (n, *self._empty(attr.group_name, attr.attr_name, 0).shape[1:])

    def get_all_tensor_attrs(self):
        attrs = []
        numeric = ("INT", "UINT", "FLOAT", "DOUBLE", "BOOL", "SERIAL")
        for table, kind in self._conn.execute("CALL SHOW_TABLES() RETURN name, type").get_all():
            if kind not in ("NODE", "REL"):
                continue
            for row in self._conn.execute(f"CALL TABLE_INFO({_literal(table)}) RETURN name, type").get_all():
                if str(row[1]).startswith(numeric):
                    attrs.append(_TensorAttr(table, row[0]) if _TensorAttr else (table, row[0]))
        return attrs


# ------------------------------------------------------------------------------------- ML-03


class SeedDataset:
    """The seeds as a torch Dataset (len, [i]) for torch.utils.data.DataLoader; see NeighborLoader."""

    def __init__(self, seeds):
        self.seeds = seeds

    def __len__(self):
        return int(self.seeds.numel())

    def __getitem__(self, i):
        return self.seeds[i]


class NeighborLoader:
    """Minibatches for GNN training (ML-03): seeds cut into batches (shuffled per epoch with
    shuffle=True), each sampled on the GPU (ML-01) and joined with node features from a FeatureStore
    (ML-02) into a torch_geometric.data.Data, prepared `prefetch` batches ahead on a background thread.

        loader = NeighborLoader(conn, "G", seeds, fanouts=[10, 5], batch_size=512, shuffle=True,
                                features=FeatureStore(conn), x=("Paper", "x"), y=("Paper", "y"))
        for data in loader: ...          # one epoch; iterate again for the next

    Plugging into torch.utils.data.DataLoader instead (its own batching and shuffling, workers=0):

        DataLoader(loader.dataset, batch_size=512, shuffle=True, collate_fn=loader.collate)

    seeds: vertex numbers of the projected graph (node offsets for one node table without a
    predicate). Keyword features `name=(table, property)` become attributes of each Data, indexed by
    the node offsets of n_id. A seed that is in a minibatch more than once is sampled once there:
    batch_size counts the distinct seeds and input_id their first positions, so n_id[:batch_size]
    is seeds[input_id]. Randomness: minibatch i of epoch e samples with rng_seed hashed with
    (e, i), so a run is reproducible and epochs differ. Do not use the connection for other
    statements while a prefetching iteration runs. close() (or `with NeighborLoader(...) as loader`)
    ends iterations that were left open.

    The graph is exported once, when the loader is made. Feature tensors of a caching FeatureStore
    are checked against their tables' data versions at the start of every epoch (and at every
    collate call) and read again when a table has changed; within an epoch they stay as they are.
    """

    def __init__(self, conn, graph, seeds, fanouts, *, batch_size=512, shuffle=False, drop_last=False,
                 replace=False, weight=None, features=None, prefetch=2, rng_seed=0, **node_features):
        torch = _torch()
        self.conn = conn
        self.graph = conn.export_graph(graph, weight=weight) if isinstance(graph, str) else graph
        self.weighted = weight is not None or (not isinstance(graph, str) and graph.weights is not None)
        self.seeds = _device_int64(torch, seeds, "seeds")
        self.fanouts = [int(k) for k in fanouts]
        self.batch_size = int(batch_size)
        if self.batch_size < 1:
            raise ValueError("NeighborLoader: batch_size must be at least 1")
        self.shuffle = shuffle
        self.drop_last = drop_last
        self.replace = replace
        self.prefetch = max(0, int(prefetch))
        self.rng_seed = int(rng_seed)
        self.features = features if features is not None else (FeatureStore(self.conn) if node_features else None)
        self.node_features = node_features
        self.epoch = 0
        self.dataset = SeedDataset(self.seeds)
        self._calls = itertools.count()
        self._running = []  # (stop event, end function) of iterations with a prefetch thread
        self._lock = threading.Lock()
        tables = {int(t) for t in torch.unique(self.graph._torch_arrays()["node_ids"] >> TABLE_SHIFT).tolist()}
        if node_features and len(tables) > 1:
            raise ValueError("NeighborLoader: features are read by node offset, so the graph must have one node table")
        # Load every feature tensor once, chunk by chunk, before the first epoch.
        for table, prop in node_features.values():
            self.features.tensor(table, prop)

    def __len__(self):
        n = int(self.seeds.numel())
        return n // self.batch_size if self.drop_last else (n + self.batch_size - 1) // self.batch_size

    def _order(self, epoch):
        torch = _torch()
        if not self.shuffle:
            return torch.arange(self.seeds.numel(), device=self.seeds.device)
        generator = torch.Generator(device="cpu")
        generator.manual_seed((self.rng_seed * 1000003 + epoch) & ((1 << 63) - 1))  # any Python integer
        return torch.randperm(self.seeds.numel(), generator=generator).to(self.seeds.device)

    def _features_of(self, offsets, check):
        """Each node feature for the rows `offsets`. check=False (inside an epoch, possibly on the
        prefetch thread) takes a caching store's tensors as the epoch's start left them, without a
        statement on the connection."""
        store = self.features
        if not self.node_features:
            return {}
        if not store.cache:
            return {name: store.tensor(table, prop, offsets) for name, (table, prop) in self.node_features.items()}
        out = {}
        for name, (table, prop) in self.node_features.items():
            full, total = store._whole(table, prop, check=check)
            out[name] = store._take(full, total, offsets, f"{table}.{prop}")
        return out

    def _make(self, input_id, key):
        torch = _torch()
        seeds = self.seeds[input_id]
        # The sampler merges a seed that is in the minibatch twice (M1): input_id names its first
        # position only, so that n_id[:batch_size] is seeds[input_id] with or without repeats.
        distinct, inverse = torch.unique(seeds, return_inverse=True)
        if distinct.numel() != seeds.numel():
            positions = torch.arange(seeds.numel(), device=seeds.device)
            first = torch.full((distinct.numel(),), seeds.numel(), device=seeds.device)
            first = first.scatter_reduce(0, inverse, positions, reduce="amin")
            input_id = input_id[first.sort().values]
            seeds = self.seeds[input_id]
        seed = (self.rng_seed * 0x9E3779B97F4A7C15 + key * 0xBF58476D1CE4E5B9) & ((1 << 63) - 1)
        sample = sample_neighbors(self.graph, seeds, self.fanouts, replace=self.replace, weighted=self.weighted,
                                  rng_seed=seed)
        offsets = sample.node_ids & OFFSET_MASK
        extra = self._features_of(offsets, check=False)
        data = sample.to_pyg(0, **extra)
        data.input_id = input_id
        return data

    def collate(self, seeds):
        """collate_fn for torch.utils.data.DataLoader over `dataset`: the batch of seeds (a list or a
        tensor of vertex numbers) as one sampled Data. input_id is not set (DataLoader hands over the
        seeds, not their positions); data.seeds holds them."""
        torch = _torch()
        seeds = torch.stack(seeds) if isinstance(seeds, list) else seeds
        sample = sample_neighbors(self.graph, seeds, self.fanouts, replace=self.replace, weighted=self.weighted,
                                  rng_seed=(self.rng_seed * 31 + next(self._calls)) & ((1 << 63) - 1))
        offsets = sample.node_ids & OFFSET_MASK
        extra = self._features_of(offsets, check=True)
        data = sample.to_pyg(0, **extra)
        data.seeds = seeds
        return data

    def _batches(self, epoch):
        order = self._order(epoch)
        n = int(order.numel())
        stop = n - n % self.batch_size if self.drop_last else n
        for i, lo in enumerate(range(0, stop, self.batch_size)):
            yield i, order[lo : lo + self.batch_size]

    def __iter__(self):
        epoch = self.epoch
        self.epoch += 1
        # On the consumer's thread, before any batch: feature tensors of tables that changed since
        # they were read are read again.
        if self.features is not None and self.features.cache:
            for table, prop in self.node_features.values():
                self.features._whole(table, prop)
        if self.prefetch == 0:
            for i, input_id in self._batches(epoch):
                yield self._make(input_id, (epoch << 32) + i)
            return
        torch = _torch()
        out = queue.Queue(maxsize=self.prefetch)
        stop = threading.Event()
        done = object()

        def hand_over(item):
            # Never waits past a stop: an iteration nobody reads any more (abandoned, or closed) must not
            # keep its thread, and the batches it holds, for ever.
            while not stop.is_set():
                try:
                    out.put(item, timeout=0.1)
                    return True
                except queue.Full:
                    pass
            return False

        def produce():
            try:
                stream = torch.cuda.Stream()
                with torch.cuda.stream(stream):
                    for i, input_id in self._batches(epoch):
                        if stop.is_set():
                            return
                        data = self._make(input_id, (epoch << 32) + i)
                        stream.synchronize()  # the consumer reads it on its own stream
                        if not hand_over(data):
                            return
                hand_over(done)
            except BaseException as e:  # handed to the consumer
                hand_over(e)

        def end():
            stop.set()
            while worker.is_alive():
                try:
                    out.get(timeout=0.1)
                except queue.Empty:
                    pass
            worker.join()
            while True:  # what was prepared and not read: free it now
                try:
                    out.get_nowait()
                except queue.Empty:
                    break

        worker = threading.Thread(target=produce, name="creek-prefetch", daemon=True)
        running = (stop, end)
        with self._lock:
            self._running.append(running)
        worker.start()
        try:
            while True:
                try:
                    item = out.get(timeout=0.1)
                except queue.Empty:
                    if stop.is_set():
                        raise RuntimeError("NeighborLoader: this iteration was closed (NeighborLoader.close)") from None
                    continue
                if item is done:
                    break
                if isinstance(item, BaseException):
                    raise item
                yield item
        finally:
            end()
            with self._lock:
                if running in self._running:
                    self._running.remove(running)

    def close(self):
        """Ends every iteration of this loader that is still open: its prefetch thread stops and the
        batches it had prepared are freed. An iterator that was left before its end (`it = iter(loader);
        next(it)` and then kept) holds both until it is closed (`it.close()`), collected, or the loader
        is closed; `break` and exceptions in a for loop close it by themselves. A closed iteration
        raises RuntimeError when it is resumed; the loader itself can be iterated again."""
        with self._lock:
            running, self._running = self._running, []
        for _, end in running:
            end()

    def __enter__(self):
        return self

    def __exit__(self, *exc):
        self.close()

    def __del__(self):
        try:
            self.close()
        except Exception:
            pass


# ------------------------------------------------------------------------------------- ML-06


_write_names = (f"_creekdb_write_back_{i}" for i in itertools.count())


def _engine_type(torch, values):
    scalar = {
        torch.float32: "FLOAT",
        torch.float64: "DOUBLE",
        torch.int64: "INT64",
        torch.int32: "INT32",
        torch.int16: "INT16",
        torch.int8: "INT8",
        torch.uint8: "UINT8",
        torch.bool: "BOOL",
    }
    if values.dtype not in scalar:
        raise TypeError(f"write_back: no property type for {values.dtype}")
    if values.dim() == 1:
        return scalar[values.dtype]
    if values.dim() == 2:
        return f"{scalar[values.dtype]}[{values.shape[1]}]"
    raise ValueError("write_back: values must have one or two dimensions")


def _check_shape(table, prop, have, values):
    """Refuses what the engine would refuse at the first batch: a vector for a scalar property, a
    scalar for a vector property, another vector length."""
    fixed = re.fullmatch(r".*\[(\d+)\]", have)
    if values.dim() == 1 and have.endswith("]"):
        raise ValueError(f"write_back: {table}.{prop} is {have}, the values have one dimension")
    if values.dim() == 2 and (not have.endswith("]") or (fixed and int(fixed.group(1)) != values.shape[1])):
        raise ValueError(f"write_back: {table}.{prop} is {have}, the values have {values.shape[1]} per row")


def write_back(conn, table, prop, values, *, index=None, batch_rows=1 << 20, create=True, transaction=True):
    """Writes inference results back as a property (ML-06): row index[i] (default i) of `table` gets
    values[i]; one value per row, or one fixed-length vector per row (embeddings, stored as
    TYPE[k]). Runs in one transaction (all rows or none), batch_rows rows per statement, from GPU
    memory: each batch is a device table joined to the table on the GPU. create=True adds the property
    when it does not exist (its type from the tensor), inside the same transaction.

    When the connection already has an open transaction (conn.in_transaction()), the write joins it:
    no BEGIN, COMMIT or ROLLBACK of its own, the caller's COMMIT or ROLLBACK decides. A statement that
    fails inside a transaction ends that transaction (the engine's rule), so what can be checked is
    checked before the first statement, and the error of a failed batch says that the caller's
    transaction is gone. transaction=False without an open transaction commits statement by statement.

    Returns the number of rows written: offsets of deleted rows and offsets past the table name no row
    and are not counted. An offset given twice is refused (ValueError) before anything is written."""
    torch = _torch()
    plc = _need("pylibcudf", "write_back")
    values = values if isinstance(values, torch.Tensor) else torch.as_tensor(values)
    values = values.to("cuda").contiguous()
    n = values.shape[0]
    index = torch.arange(n, device="cuda") if index is None else _device_int64(torch, index, "index")
    if index.numel() != n:
        raise ValueError("write_back: one index per row of values")
    if n and int(index.min()) < 0:
        raise ValueError("write_back: row offsets must be >= 0")
    if torch.unique(index).numel() != n:
        raise ValueError("write_back: a row offset is given more than once; which value it would get is not defined")
    kind = None
    for name, t in conn.execute("CALL SHOW_TABLES() RETURN name, type").get_all():
        if name.lower() == table.lower():
            kind = t
    if kind not in ("NODE", "REL"):
        raise KeyError(f"write_back: no node or rel table {table}")
    if kind == "REL":
        # Rel offsets count within one FROM-TO pair: with several pairs an offset names one rel of each.
        pairs = len(conn.execute(f"CALL SHOW_CONNECTION({_literal(table)}) RETURN *"))
        if pairs != 1:
            raise ValueError(f"write_back: rel table {table} has {pairs} FROM-TO pairs; it writes tables of one "
                             "pair, as FEATURE_CHUNK reads them (row offsets count within a pair)")
    existing = {row[0].lower(): row[1] for row in conn.execute(f"CALL TABLE_INFO({_literal(table)}) RETURN name, type").get_all()}
    wanted = _engine_type(torch, values)
    have = existing.get(prop.lower())
    if have is None and not create:
        raise KeyError(f"write_back: {table} has no property {prop}")
    if have is not None:
        _check_shape(table, prop, str(have), values)
    pattern = f"(n:{_quote(table)})" if kind == "NODE" else f"()-[n:{_quote(table)}]->()"
    torch.cuda.current_stream().synchronize()
    # BEGIN inside an open transaction fails, and a failed statement ends the whole transaction: the
    # caller's transaction is joined, never begun again or ended here.
    joined = conn.in_transaction()
    transaction = transaction and not joined
    written = 0
    if transaction:
        conn.execute("BEGIN TRANSACTION")
    try:
        if have is None:
            conn.execute(f"ALTER TABLE {_quote(table)} ADD {_quote(prop)} {wanted}")
        for lo in range(0, n, batch_rows):
            hi = min(n, lo + batch_rows)
            name = next(_write_names)
            columns = [plc.Column.from_array(index[lo:hi].contiguous()), plc.Column.from_array(values[lo:hi].contiguous())]
            conn._register_device(name, plc.Table(columns), ["o", "v"], [None, [None] if values.dim() == 2 else None])
            try:
                result = conn.execute(
                    f"LOAD FROM {name} MATCH {pattern} WHERE offset(id(n)) = o SET n.{_quote(prop)} = v RETURN count(*)"
                )
                if hasattr(result, "is_success") and not result.is_success():
                    raise RuntimeError(result.get_error_message())
                written += int(result.get_value(0, 0))
            finally:
                conn.unregister_table(name)
        if transaction:
            conn.execute("COMMIT")
    except BaseException as e:
        if transaction:
            try:
                conn.execute("ROLLBACK")
            except Exception:
                pass  # a failed statement rolls the whole transaction back itself: nothing left to end
        elif joined and isinstance(e, Exception) and not conn.in_transaction():
            raise RuntimeError(
                "write_back: a statement failed inside the caller's open transaction, and a failed statement "
                f"ends its transaction: the earlier writes of that transaction are rolled back too ({e})"
            ) from e
        raise
    return written
