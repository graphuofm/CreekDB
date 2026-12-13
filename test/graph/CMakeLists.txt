# creekdb_test(<name> <sources...>)
creekdb_test(graph_test csr_test.cpp expand_test.cpp recursive_test.cpp path_probe_test.cpp algorithms_test.cpp vector_index_test.cpp fts_test.cpp ldbc_test.cpp graph_e2e_test.cpp retrieval_test.cpp)
target_include_directories(graph_test PRIVATE ${PROJECT_SOURCE_DIR}/test/support)
# cugraph_bridge_test checks the zero-copy cuGraph view directly, so with CREEKDB_BUILD_CUGRAPH this test links
# libcugraph itself.
if(CREEKDB_BUILD_CUGRAPH)
    target_sources(graph_test PRIVATE cugraph_bridge_test.cu ${PROJECT_SOURCE_DIR}/test/support/graph/cugraph_bridge.cpp)
    target_link_libraries(graph_test PRIVATE cugraph::cugraph)
endif()
target_compile_definitions(graph_test PRIVATE GG_GRAPH_TEST_DATA="${CMAKE_CURRENT_SOURCE_DIR}/data")
creekdb_use_ref_corpus(graph_test)
# Our WCC / SCC / BFS / SSSP / triangle / similarity kernels against host references and, when the
# plug-in is built (CREEKDB_BUILD_CUGRAPH), against cuGraph (through the loader; this test does not link
# libcugraph). Without it the comparisons skip.
creekdb_test(own_algorithms_test own_algorithms_test.cpp)
if(CREEKDB_BUILD_CUGRAPH)
    add_dependencies(own_algorithms_test creekdb_cugraph)
endif()
# Our HITS / Katz / eigenvector / betweenness / node2vec walks / Leiden against host references and,
# when the plug-in is built, against cuGraph (through the loader; this test does not link libcugraph).
creekdb_test(own_graph2_test own_centrality_walks_test.cpp)
if(CREEKDB_BUILD_CUGRAPH)
    add_dependencies(own_graph2_test creekdb_cugraph)
endif()
# Our brute-force k-NN (vector search without cuVS) against a host reference and, when the cuVS plug-in is
# built, against cuVS's brute force (through the loader; this test does not link libcuvs).
creekdb_test(own_knn_test own_knn_test.cu)
if(TARGET creekdb_cuvs)
    add_dependencies(own_knn_test creekdb_cuvs)
endif()
# Evidence for review ownknn #6, not a test: cuVS's brute force with a sparse bitset filter, called directly.
if(CREEKDB_BUILD_CUVS)
    add_executable(cuvs_filter_repro cuvs_filter_repro.cu)
    target_link_libraries(cuvs_filter_repro PRIVATE cuvs::cuvs rmm::rmm CUDA::cudart)
endif()
