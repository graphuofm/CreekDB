# creekdb_test(<name> <sources...>)
creekdb_test(ml_test sampling_test.cu gnn_sample_e2e_test.cpp retrieval_e2e_test.cpp link_features_e2e_test.cpp embeddings_e2e_test.cpp text_pipeline_e2e_test.cpp community_rag_e2e_test.cpp
    ${PROJECT_SOURCE_DIR}/test/support/graph/cugraph_bridge.cpp)
# sampling_test compares with cuGraph's own sampler, so this test links libcugraph itself.
target_include_directories(ml_test PRIVATE ${PROJECT_SOURCE_DIR}/test/support)
target_link_libraries(ml_test PRIVATE cugraph::cugraph)
