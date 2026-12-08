# %% [markdown]
# # GraphRAG: retrieve by meaning, by words and through the graph
#
# Retrieval for a language model that uses all three: vector search and full-text search find passages,
# the graph expands them to the entities they mention and to what those entities connect to, and the
# result is a context to send to a model.
#
# The example runs with no network. Embeddings come from a small hashing function, standing in for a real
# model (`CREATE_EMBEDDING` of the `llm` extension calls the usual providers), and the model call at the
# end is left to you.

# %%
import hashlib
import re

import creekdb
import numpy as np
import pandas as pd

db = creekdb.Database(gpu_memory_limit=1 << 30)
conn = creekdb.Connection(db)

# %% [markdown]
# ## The knowledge base

# %%
passages = [
    (0, "RMM manages GPU memory for RAPIDS. Pools make allocation fast on the device."),
    (1, "libcudf provides GPU columns and tables, and its joins run as CUDA kernels."),
    (2, "cuGraph runs PageRank and Louvain on the GPU, on top of libcudf and RMM."),
    (3, "NVIDIA makes the A5000 GPU, which has 24 GB of memory."),
    (4, "PageRank ranks the pages of the web by the links between them."),
    (5, "Louvain finds communities by moving vertices to raise modularity."),
    (6, "Paris is the capital of France, on the river Seine."),
]
entities = ["RMM", "libcudf", "cuGraph", "NVIDIA", "PageRank", "Louvain", "RAPIDS", "Paris", "France"]
related = [
    ("cuGraph", "uses", "libcudf"),
    ("cuGraph", "uses", "RMM"),
    ("cuGraph", "implements", "PageRank"),
    ("cuGraph", "implements", "Louvain"),
    ("RAPIDS", "includes", "cuGraph"),
    ("RAPIDS", "includes", "libcudf"),
    ("RAPIDS", "includes", "RMM"),
    ("NVIDIA", "develops", "RAPIDS"),
    ("Paris", "capital_of", "France"),
]
mentions = [(pid, name) for pid, text in passages for name in entities if re.search(rf"\b{name}\b", text)]
DIMENSIONS = 128


def embed(text):
    """A bag of hashed words, normalized. Replace it with a real model."""
    vector = np.zeros(DIMENSIONS, dtype=np.float32)
    for word in re.findall(r"[a-z0-9]+", text.lower()):
        digest = int(hashlib.sha256(word.encode()).hexdigest(), 16)
        vector[digest % DIMENSIONS] += 1.0 if digest >> 200 & 1 else -1.0
    return vector / max(float(np.linalg.norm(vector)), 1e-9)


# %% [markdown]
# ## Load it from frames

# %%
conn.execute(f"CREATE NODE TABLE Passage(id INT64 PRIMARY KEY, text STRING, embedding FLOAT[{DIMENSIONS}])")
conn.execute("CREATE NODE TABLE Entity(name STRING PRIMARY KEY)")
conn.execute("CREATE REL TABLE Mentions(FROM Passage TO Entity)")
conn.execute("CREATE REL TABLE Related(FROM Entity TO Entity, kind STRING)")

conn.copy_from(
    "Passage",
    pd.DataFrame(
        {
            "id": [p for p, _ in passages],
            "text": [t for _, t in passages],
            "embedding": [embed(t).tolist() for _, t in passages],
        }
    ),
)
conn.copy_from("Entity", pd.DataFrame({"name": entities}))
conn.copy_from("Mentions", pd.DataFrame({"src": [m[0] for m in mentions], "dst": [m[1] for m in mentions]}))
conn.copy_from(
    "Related",
    pd.DataFrame({"src": [r[0] for r in related], "dst": [r[2] for r in related], "kind": [r[1] for r in related]}),
)

conn.execute("CALL CREATE_VECTOR_INDEX('Passage', 'by_meaning', 'embedding')")
conn.execute("CALL CREATE_FTS_INDEX('Passage', 'by_words', ['text'])")

# %% [markdown]
# ## Retrieval, in three steps
#
# Vector search and BM25 each give a ranking, reciprocal rank fusion merges them, and the graph supplies
# what the top passages do not say themselves.

# %%
def search(question, k=3):
    vector = conn.execute(
        "CALL QUERY_VECTOR_INDEX('Passage', 'by_meaning', $v, $k) RETURN node.id AS id, distance ORDER BY distance",
        {"v": embed(question).tolist(), "k": k},
    ).get_all()
    words = conn.execute(
        "CALL QUERY_FTS_INDEX('Passage', 'by_words', $q, top := $k) RETURN node.id AS id, score ORDER BY score DESC",
        {"q": question, "k": k},
    ).get_all()
    fused = {}
    for ranking in (vector, words):
        for rank, row in enumerate(ranking):
            fused[row[0]] = fused.get(row[0], 0.0) + 1.0 / (60 + rank)
    return sorted(fused, key=fused.get, reverse=True)[:k]


def expand(passage_ids, hops=2):
    """The entities the passages mention, and what they relate to within `hops`."""
    return conn.execute(
        f"""
        MATCH (p:Passage)-[:Mentions]->(e:Entity)-[r:Related*0..{hops}]-(other:Entity)
        WHERE p.id IN $ids
        RETURN DISTINCT e.name AS entity, other.name AS other
        ORDER BY entity, other
        """,
        {"ids": passage_ids},
    ).to_pandas()


def facts(names):
    """The graph's own statements about these entities."""
    return conn.execute(
        """
        MATCH (a:Entity)-[r:Related]->(b:Entity)
        WHERE a.name IN $names AND b.name IN $names
        RETURN a.name + ' ' + r.kind + ' ' + b.name AS fact ORDER BY fact
        """,
        {"names": names},
    ).to_pandas()["fact"].tolist()


# %%
question = "Which GPU library computes PageRank and what does it use for memory?"
top = search(question)
top

# %%
assert 2 in top
print(conn.execute("MATCH (p:Passage) WHERE p.id = $id RETURN p.text", {"id": 2}).get_all()[0][0])

# %%
neighbourhood = expand(top)
neighbourhood

# %%
names = sorted(set(neighbourhood["entity"]) | set(neighbourhood["other"]))
statements = facts(names)
assert "cuGraph uses RMM" in statements and "cuGraph implements PageRank" in statements
# RMM is reached through the graph; the answer to "what does it use for memory" need not be in the top
# passage's sentence about it.
assert "RMM" in names
assert "Paris" not in names

# %% [markdown]
# ## The context for the model

# %%
texts = conn.execute("MATCH (p:Passage) WHERE p.id IN $ids RETURN p.id AS id, p.text AS text", {"ids": top}).to_pandas()
context = "\n".join(f"- {t}" for t in texts.set_index("id").loc[top, "text"])
prompt = (
    f"Answer from the passages and facts.\n\nPassages:\n{context}\n\nFacts:\n"
    + "\n".join(f"- {f}" for f in statements)
    + f"\n\nQuestion: {question}\n"
)
print(prompt)

# %% [markdown]
# ## Many questions, one GPU call
#
# Retrieval for a whole batch of questions runs as one statement. `q` says which question a row is for.

# %%
questions = ["communities by modularity", "capital of France", "GPU memory pools"]
vectors = [embed(q).tolist() for q in questions]
statement = conn.prepare("CALL QUERY_VECTOR_INDEX('Passage', 'by_meaning', $v, 1) RETURN node.id AS id, node.text AS text")
single_answers = [conn.execute(statement, {"v": v}).get_all()[0][0] for v in vectors]
batch = conn.execute_batch(statement, [{"v": v} for v in vectors]).to_pandas().sort_values("q")
assert list(batch["id"]) == single_answers
batch

# %%
assert 6 in set(batch["id"]) and 5 in set(batch["id"])

# %%
conn.close()
db.close()
print("graphrag: ok")
