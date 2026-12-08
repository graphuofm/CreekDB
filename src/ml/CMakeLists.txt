# The ml module (guide/11 §2 graph learning, §3 GraphRAG): GNN sampling, feature store, embeddings,
# link features, write-back, text chunking and GraphRAG retrieval helpers.
target_sources(creekdb PRIVATE
    sampling.cu
    ml_functions.cu
    features.cu
    link_features.cu
    embeddings.cu
    text.cu
    community.cu)
