target_sources(creekdb PRIVATE
    csr.cu
    expand.cu
    recursive.cu
    path_probe.cu
    algorithms.cu
    vector_index.cu
    fts.cu
    louvain.cu
    graph_functions.cu)
# cuGraph and cuVS are not linked: their calls are in the plug-ins (src/plugins/).
