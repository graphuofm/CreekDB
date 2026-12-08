# %% [markdown]
# # cuGraph on the database's graph
#
# The database keeps its graph as a CSR in device memory. This example hands that CSR to torch and cuDF
# without copying, runs cuGraph on it, joins the answers back in Cypher, and checks them against the
# engine's own `CALL wcc`.

# %%
import random

import cudf
import cugraph
import creekdb
import pandas as pd

db = creekdb.Database(gpu_memory_limit=1 << 30)
conn = creekdb.Connection(db)

# %% [markdown]
# ## A social network, from frames
#
# A planted community structure, so that the algorithms have something to find.

# %%
rng = random.Random(11)
people = 400
community_of = [i % 4 for i in range(people)]
pairs = set()
while len(pairs) < 3000:
    a, b = rng.randrange(people), rng.randrange(people)
    if a != b and (community_of[a] == community_of[b] or rng.random() < 0.03):
        pairs.add((a, b))
pairs = sorted(pairs)
conn.execute("CREATE NODE TABLE Person(id INT64 PRIMARY KEY, community INT64)")
conn.execute("CREATE REL TABLE Knows(FROM Person TO Person, weight DOUBLE)")
conn.copy_from("Person", pd.DataFrame({"id": range(people), "community": community_of}))
conn.copy_from(
    "Knows",
    pd.DataFrame(
        {"src": [a for a, _ in pairs], "dst": [b for _, b in pairs], "weight": [1.0 + (a + b) % 3 for a, b in pairs]}
    ),
)
conn.execute("CALL PROJECT_GRAPH('Social', ['Person'], ['Knows'])")

# %% [markdown]
# ## The CSR, without a copy
#
# `export_graph` gives the engine's own arrays. `shares_storage` says so, and the pointers prove it: two
# exports and every consumer see the same device address.

# %%
csr = conn.export_graph("Social", weight="weight")
again = conn.export_graph("Social")
print("vertices", csr.num_vertices, "edges", csr.num_edges, "shares_storage", csr.shares_storage)
assert csr.shares_storage and again.indices.ptr == csr.indices.ptr

tensors = csr.to_torch()
series = csr.to_cudf()
assert tensors["indices"].data_ptr() == csr.indices.ptr
assert series["indices"]._column.plc_column.data().ptr == csr.indices.ptr
print("indices live at", hex(csr.indices.ptr), "on", tensors["indices"].device)

# %% [markdown]
# ## cuGraph algorithms
#
# `to_cugraph` builds a `cugraph.Graph` over local vertex numbers. `node_ids` turns those numbers back
# into the internal IDs Cypher knows as `id(n)`.

# %%
directed = conn.export_graph("Social").to_cugraph()
pagerank = cugraph.pagerank(directed)
pagerank.sort_values("pagerank", ascending=False).head()

# %%
conn.execute("CALL PROJECT_GRAPH('Undirected', ['Person'], ['Knows'], 'both')")
both = conn.export_graph("Undirected")
print("direction BOTH: symmetric", both.symmetric, "edges", both.num_edges)
simple = cugraph.Graph(directed=False)
simple.from_cudf_edgelist(
    both.edge_frame()[["src", "dst"]].drop_duplicates(), source="src", destination="dst", renumber=False, symmetrize=False
)
communities, modularity = cugraph.louvain(simple)
print("louvain modularity", modularity, "communities", communities["partition"].nunique())
assert modularity > 0.5

# %%
core = cugraph.core_number(simple)
triangles = cugraph.triangle_count(simple)
print("largest core", int(core["core_number"].max()), "triangles", int(triangles["counts"].sum()) // 3)

# %%
weighted = csr.to_cugraph()
distances = cugraph.sssp(weighted, source=0)
reachable = distances[distances["distance"] < 1e300]
print("reachable from vertex 0:", len(reachable), "farthest", float(reachable["distance"].max()))

# %% [markdown]
# ## Answers back into Cypher
#
# A cuDF frame is a client table: `LOAD FROM $name` joins it to the graph, on the GPU. The vertex number
# is the node's offset in its table, which `offset(id(p))` gives.

# %%
top = conn.execute(
    """
    LOAD FROM $ranks
    MATCH (p:Person) WHERE offset(id(p)) = vertex
    RETURN p.id AS person, p.community AS community, pagerank
    ORDER BY pagerank DESC LIMIT 5
    """,
    {"ranks": pagerank},
).to_pandas()
top

# %%
assert len(top) == 5 and top["pagerank"].is_monotonic_decreasing

# %% [markdown]
# ## Persist an answer as a property
#
# The same join can write: every person gets its rank, and an ordinary query can read it later.

# %%
conn.execute("ALTER TABLE Person ADD rank DOUBLE")
conn.execute(
    "LOAD FROM $ranks MATCH (p:Person) WHERE offset(id(p)) = vertex SET p.rank = pagerank", {"ranks": pagerank}
)
stored = conn.execute("MATCH (p:Person) RETURN offset(id(p)) AS vertex, p.rank AS rank ORDER BY vertex").to_cudf()
expected = pagerank.sort_values("vertex").reset_index(drop=True)
assert bool(((stored["rank"] - expected["pagerank"]).abs() < 1e-12).all())

# %% [markdown]
# ## A subgraph from any query
#
# A query can define the graph. Here: only the strong ties. `to_cugraph` takes the columns as an edge
# list and cuGraph renumbers by itself, so results come back in internal IDs.

# %%
strong = conn.execute(
    "MATCH (a:Person)-[k:Knows]->(b:Person) WHERE k.weight >= 2 RETURN id(a) AS src, id(b) AS dst, k.weight AS weight"
)
graph = strong.to_cugraph(source="src", destination="dst", weight="weight", directed=False)
components = cugraph.weakly_connected_components(graph)
print("strong-tie graph:", graph.number_of_vertices(), "vertices,", components["labels"].nunique(), "components")

# %% [markdown]
# ## Same answer as the engine
#
# `CALL wcc` runs cuGraph inside the engine, on a view of the CSR with no copy at all. The Python route
# must find the same components.

# %%
engine = conn.execute("CALL wcc('Social') RETURN offset(id(node)) AS vertex, group_id").to_cudf()
ours = cugraph.weakly_connected_components(conn.export_graph("Undirected").to_cugraph())
merged = engine.merge(ours, on="vertex")
assert len(merged) == people
assert merged.groupby("group_id")["labels"].nunique().max() == 1
assert merged.groupby("labels")["group_id"].nunique().max() == 1

# %%
creekdb.check_single_libraries()

# %%
conn.close()
db.close()
print("cugraph_algorithms: ok")
