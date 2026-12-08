# Temporal module tests.
#
# temporal_reference: CPU-only test oracles. R1 (oracle O4, guide/06 §1) enumerates temporal walks by
# brute force; the frontier reference interprets the frontier algebra of guide/01 §6 row by row; the
# valid-time model checks the snapshot-reducible semantics of guide/10. None of them uses the GPU code
# they check.
add_library(temporal_reference STATIC
    reference/temporal_graph.cpp
    reference/r1.cpp
    reference/valid_time_model.cpp
    reference/frontier_reference.cpp
    reference/pareto_reference.cpp)
target_include_directories(temporal_reference PUBLIC ${CMAKE_CURRENT_SOURCE_DIR} ${PROJECT_SOURCE_DIR}/src)
target_link_libraries(temporal_reference PUBLIC creekdb)

# Fast CPU tier: period algebra, time rules, counter RNG, R1 and the reference models.
creekdb_test(temporal_reference_test
    counter_rng_test.cpp
    period_test.cpp
    time_rule_test.cpp
    r1_query_test.cpp
    valid_time_test.cpp
    frontier_reference_test.cpp
    pareto_reference_test.cpp)
target_link_libraries(temporal_reference_test PRIVATE temporal_reference)
target_compile_options(temporal_reference PRIVATE -Wno-maybe-uninitialized)
target_compile_options(temporal_reference_test PRIVATE -Wno-maybe-uninitialized)

# GPU tier: T-CSR, frontier operators and queries against the CPU oracles.
creekdb_test(temporal_gpu_test
    tcsr_test.cpp
    frontier_gpu_test.cpp
    table_functions_test.cpp
    paths_test.cpp
    period_functions_test.cpp
    valid_time_gpu_test.cpp
    learning_test.cpp
    benchmark_test.cpp
    metamorphic_test.cpp
    period_aggregates_test.cpp
    temporal_paths_test.cpp)
target_link_libraries(temporal_gpu_test PRIVATE temporal_reference)
target_compile_options(temporal_gpu_test PRIVATE -Wno-maybe-uninitialized -Wno-missing-field-initializers)

# End to end through creekdb::Connection.
creekdb_test(temporal_e2e_test
    e2e_calls_test.cpp
    e2e_period_test.cpp
    e2e_valid_time_test.cpp
    e2e_system_time_test.cpp
    e2e_patterns_test.cpp
    e2e_portion_test.cpp
    e2e_analytics_test.cpp)
target_link_libraries(temporal_e2e_test PRIVATE temporal_reference)
target_compile_options(temporal_e2e_test PRIVATE -Wno-maybe-uninitialized -Wno-missing-field-initializers)
