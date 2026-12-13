# creekdb_test(<name> <sources...>)
creekdb_test(ml_test sampling_test.cu gnn_sample_e2e_test.cpp retrieval_e2e_test.cpp link_features_e2e_test.cpp embeddings_e2e_test.cpp text_pipeline_e2e_test.cpp community_rag_e2e_test.cpp)
target_include_directories(ml_test PRIVATE ${PROJECT_SOURCE_DIR}/test/support)
# sampling_test also compares with cuGraph's own sampler when built with CREEKDB_BUILD_CUGRAPH, and then links
# libcugraph itself.
if(CREEKDB_BUILD_CUGRAPH)
    target_sources(ml_test PRIVATE ${PROJECT_SOURCE_DIR}/test/support/graph/cugraph_bridge.cpp)
    target_link_libraries(ml_test PRIVATE cugraph::cugraph)
    target_compile_definitions(ml_test PRIVATE CREEKDB_HAVE_CUGRAPH)
endif()
