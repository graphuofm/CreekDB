# creekdb_test(<name> <sources...>)
creekdb_test(graph_test csr_test.cpp expand_test.cpp cugraph_bridge_test.cu recursive_test.cpp path_probe_test.cpp algorithms_test.cpp vector_index_test.cpp fts_test.cpp ldbc_test.cpp graph_e2e_test.cpp retrieval_test.cpp
    ${PROJECT_SOURCE_DIR}/test/support/graph/cugraph_bridge.cpp)
# cugraph_bridge_test checks the zero-copy cuGraph view directly, so this test links libcugraph itself.
target_include_directories(graph_test PRIVATE ${PROJECT_SOURCE_DIR}/test/support)
target_link_libraries(graph_test PRIVATE cugraph::cugraph)
target_compile_definitions(graph_test PRIVATE GG_GRAPH_TEST_DATA="${CMAKE_CURRENT_SOURCE_DIR}/data")
creekdb_use_ref_corpus(graph_test)
# Our WCC / SCC / BFS / SSSP / triangle / similarity kernels against host references and, when the
# plug-in is built, against cuGraph (through the loader; this test does not link libcugraph).
creekdb_test(own_algorithms_test own_algorithms_test.cpp)
add_dependencies(own_algorithms_test creekdb_cugraph)
# Our HITS / Katz / eigenvector / betweenness / node2vec walks / Leiden against host references and,
# when the plug-in is built, against cuGraph (through the loader; this test does not link libcugraph).
creekdb_test(own_graph2_test own_centrality_walks_test.cpp)
add_dependencies(own_graph2_test creekdb_cugraph)
