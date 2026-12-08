# %% [markdown]
# # GNN sampling and training on the database's graph
#
# Neighbor sampling is where a GNN spends its time outside the model. Here the sampler runs on the
# database's own CSR, through torch tensors over the same device memory, so no edge list is ever copied
# to the host. A GraphSAGE model trains on the samples. Temporal graphs get the engine's batched
# `T_SAMPLE_RECENT`, which never looks into the future of the seed.

# %%
import pandas as pd
import torch
import torch.nn.functional as F
from torch_geometric.data import Data
from torch_geometric.nn import SAGEConv

import creekdb

torch.manual_seed(5)
db = creekdb.Database(gpu_memory_limit=1 << 30)
conn = creekdb.Connection(db)
device = "cuda"

# %% [markdown]
# ## A graph with features and labels, from frames
#
# A stochastic block model: four communities, noisy features, and the label to predict is the community.

# %%
num_nodes, communities, feature_size = 2000, 4, 16
labels = torch.arange(num_nodes) % communities
centers = torch.randn(communities, feature_size) * 0.6
features = centers[labels] + torch.randn(num_nodes, feature_size)

generator = torch.Generator().manual_seed(6)
same = torch.randint(0, num_nodes, (2, 24000), generator=generator)
same = same[:, labels[same[0]] == labels[same[1]]]
other = torch.randint(0, num_nodes, (2, 2000), generator=generator)
edges = torch.unique(torch.cat([same, other], dim=1), dim=1)
edges = edges[:, edges[0] != edges[1]]

conn.execute(f"CREATE NODE TABLE Item(id INT64 PRIMARY KEY, x FLOAT[{feature_size}], y INT64)")
conn.execute("CREATE REL TABLE Link(FROM Item TO Item)")
conn.copy_from("Item", pd.DataFrame({"id": range(num_nodes), "x": features.tolist(), "y": labels.tolist()}))
conn.copy_from("Link", pd.DataFrame({"src": edges[0].tolist(), "dst": edges[1].tolist()}))
conn.execute("CALL PROJECT_GRAPH('Items', ['Item'], ['Link'], 'both')")

# %% [markdown]
# ## Features and topology as tensors
#
# `to_torch` hands over the result's own buffers: the tensor's address is the column's address. The graph
# of direction BOTH is computed once on the GPU for the export; a plain projection would share the
# engine's own arrays.

# %%
result = conn.execute("MATCH (i:Item) RETURN i.x AS x, i.y AS y ORDER BY i.id")
x, y = result.to_torch("x"), result.to_torch("y")
assert x.data_ptr() == result._device_buffers()[0]["children"][1]["data"]
csr = conn.export_graph("Items")
arrays = csr.to_torch()
offsets, indices = arrays["offsets"], arrays["indices"]
assert indices.data_ptr() == csr.indices.ptr
print(x.shape, y.shape, offsets.shape, indices.shape, x.device)

# %% [markdown]
# ## A neighbor sampler on the CSR
#
# Uniform with replacement, one vectorized GPU step per hop: draw `fanout` positions in each frontier
# vertex's neighbor list.

# %%
def sample_neighbors(seeds, fanouts):
    """A subgraph around the seeds: (nodes, edge_index in local numbers). The seeds come first."""
    nodes, sources, targets = [seeds], [], []
    frontier = seeds
    for fanout in fanouts:
        start = offsets[frontier]
        degree = offsets[frontier + 1] - start
        has_neighbors = degree > 0
        chosen = frontier[has_neighbors].repeat_interleave(fanout)
        degree = degree[has_neighbors].repeat_interleave(fanout)
        start = start[has_neighbors].repeat_interleave(fanout)
        neighbors = indices[start + (torch.rand(len(chosen), device=device) * degree).long()]
        sources.append(neighbors)
        targets.append(chosen)
        frontier = neighbors.unique()
        nodes.append(frontier)
    all_nodes = torch.cat(nodes)
    # Local numbers: the seeds keep their positions, each other node takes its first appearance.
    unique, inverse = all_nodes.unique(return_inverse=True)
    first = torch.full((len(unique),), len(all_nodes), device=device)
    first.scatter_reduce_(0, inverse, torch.arange(len(all_nodes), device=device), reduce="amin")
    order = first.argsort()
    unique = unique[order]
    rank = torch.empty_like(order)
    rank[order] = torch.arange(len(order), device=device)
    local = lambda vertices: rank[torch.searchsorted(all_nodes.unique(), vertices)]
    edge_index = torch.stack([local(torch.cat(sources)), local(torch.cat(targets))])
    return unique, edge_index


seeds = torch.tensor([0, 1, 2, 3], device=device)
nodes, edge_index = sample_neighbors(seeds, [5, 5])
assert (nodes[:4] == seeds).all() and edge_index.max() < len(nodes)
# Every sampled edge is an edge of the graph.
check = set(zip(edges[0].tolist(), edges[1].tolist()))
for a, b in zip(nodes[edge_index[0]].tolist(), nodes[edge_index[1]].tolist()):
    assert (a, b) in check or (b, a) in check
print("sampled", len(nodes), "nodes", edge_index.shape[1], "edges")

# %% [markdown]
# ## Train GraphSAGE on the samples

# %%
class Sage(torch.nn.Module):
    def __init__(self):
        super().__init__()
        self.first = SAGEConv(feature_size, 32)
        self.second = SAGEConv(32, communities)

    def forward(self, features, edge_index):
        return self.second(F.relu(self.first(features, edge_index)), edge_index)


permutation = torch.randperm(num_nodes, device=device)
train, test = permutation[:1400], permutation[1400:]
model = Sage().to(device)
optimizer = torch.optim.Adam(model.parameters(), lr=0.02)
for epoch in range(6):
    model.train()
    shuffled = train[torch.randperm(len(train), device=device)]
    for batch in shuffled.split(128):
        nodes, edge_index = sample_neighbors(batch, [8, 4])
        optimizer.zero_grad()
        loss = F.cross_entropy(model(x[nodes], edge_index)[: len(batch)], y[batch])
        loss.backward()
        optimizer.step()
    print("epoch", epoch, "loss", round(float(loss), 3))

# %%
model.eval()
with torch.no_grad():
    nodes, edge_index = sample_neighbors(test, [16, 8])
    accuracy = (model(x[nodes], edge_index)[: len(test)].argmax(dim=1) == y[test]).float().mean().item()
print("test accuracy", round(accuracy, 3))
assert accuracy > 0.8

# %% [markdown]
# ## All of it as one PyG object
#
# `to_pyg` makes the `Data` for full-graph training or for PyG's own tools.

# %%
data = csr.to_pyg(x=x, y=y)
data.validate()
assert isinstance(data, Data) and data.x.data_ptr() == x.data_ptr()
data

# %% [markdown]
# ## Sampling that respects time
#
# In a graph of events, a model must not see the future of the event it predicts. `T_SAMPLE_RECENT` gives
# each seed its most recent neighbors before the seed's time, hop by hop, in one GPU run over all seeds.

# %%
times = torch.arange(edges.shape[1])
conn.execute("CREATE REL TABLE Event(FROM Item TO Item, ts INT64, EVENT TIME (ts))")
conn.copy_from(
    "Event", pd.DataFrame({"src": edges[0].tolist(), "dst": edges[1].tolist(), "ts": times.tolist()})
)
seen = edges.shape[1] // 2
sample = conn.execute(
    f"""
    CALL T_SAMPLE_RECENT('Event', seeds := [{{v: 0, t0: {seen}}}, {{v: 1, t0: {seen}}}], fanouts := [4, 2], dir := 'IN')
    RETURN q, layer, offset(id(nbr)) AS neighbor, t
    """
)
frame = sample.to_cudf()
frame.head()

# %%
assert bool((frame["t"] <= seen).all()) and frame["q"].nunique() == 2
history = {int(q): group for q, group in frame.to_pandas().groupby("q")}
print({q: len(rows) for q, rows in history.items()})
# Tensors for the model, over the result's memory.
neighbors = sample.to_torch("neighbor")
assert neighbors.data_ptr() == sample._device_buffers()[2]["data"]

# %%
conn.close()
db.close()
print("gnn_sampling: ok")
