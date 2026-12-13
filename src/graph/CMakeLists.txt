target_sources(creekdb PRIVATE
    csr.cu
    expand.cu
    recursive.cu
    path_probe.cu
    algorithms.cu
    vector_index.cu
    fts.cu
    louvain.cu
    graph_functions.cu
    own_cc.cu
    own_traversal.cu
    own_triangle.cu
    own_similarity.cu
    own_centrality.cu
    own_betweenness.cu
    own_walks.cu
    own_leiden.cu)
# cuGraph and cuVS are not linked. The graph algorithms are all our own kernels (own_*.cu, for those cuGraph
# used to provide); cuVS's calls are in its plug-in (src/plugins/).
