target_sources(creekdb PRIVATE
    csr.cu
    expand.cu
    recursive.cu
    path_probe.cu
    algorithms.cu
    vector_index.cu
    own_knn.cu
    fts.cu
    stopwords_file.cpp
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
# used to provide); exact vector search is ours too (own_knn.cu), and CAGRA, when the optional cuVS plug-in is
# installed, is called through it (src/plugins/).
