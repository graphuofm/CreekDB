# Benchmarks (owner: testing): data generator and the harness that measures ours against the
# reference shell (see bench.cpp). Results go to build/release/bench/<timestamp>/.
add_executable(datagen datagen.cpp)

add_executable(bench bench.cpp)
target_link_libraries(bench PRIVATE creekdb_check)
creekdb_use_ref_corpus(bench)
target_compile_definitions(bench PRIVATE
    CREEKDB_BUILD_DIR="${PROJECT_BINARY_DIR}"
    CREEKDB_SOURCE_DIR="${PROJECT_SOURCE_DIR}"
    CREEKDB_CUDA_VERSION="${CUDAToolkit_VERSION}"
    CREEKDB_DATAGEN="$<TARGET_FILE:datagen>"
    CREEKDB_ISSUE_LEDGER_PATH="${CREEKDB_ISSUE_LEDGER_PATH}")
if(CREEKDB_ENGINE_TESTS)
    target_link_libraries(bench PRIVATE creekdb_check_engine)
    target_compile_definitions(bench PRIVATE CREEKDB_HAVE_ENGINE)
endif()

# TS-D01: the generator is deterministic (same seed, byte-identical files).
add_test(NAME benchmark.datagen_deterministic
    COMMAND ${CMAKE_COMMAND} -DDATAGEN=$<TARGET_FILE:datagen>
        -DOUT=${CMAKE_CURRENT_BINARY_DIR}/datagen_check -P ${CMAKE_CURRENT_SOURCE_DIR}/datagen_check.cmake)

# The harness end to end on a tiny generated graph, one run per query (reference only without the
# engine; with -DCREEKDB_ENGINE_TESTS=ON it also verifies and times ours). Results are not kept.
add_test(NAME benchmark.smoke
    COMMAND ${PROJECT_SOURCE_DIR}/test/support/need_ref_corpus.sh "kuzu=${CREEKDB_KUZU_SHELL}" --
        $<TARGET_FILE:bench> --runs 1 --warmup 0 --batch-runs 1 --no-ledger --ref-concurrency 2x1
        --dataset "generated persons=2000 degree=5 skew=0.8 seed=1"
        --cache ${CMAKE_CURRENT_BINARY_DIR}/smoke_cache --out ${CMAKE_CURRENT_BINARY_DIR}/smoke
        ${CMAKE_CURRENT_SOURCE_DIR}/queries/social.bench)
set_tests_properties(benchmark.smoke PROPERTIES LABELS "benchmark;reference" TIMEOUT 600 SKIP_RETURN_CODE 77)

# PL-61: measures the GPU cost model's coefficients and prints the table of
# src/planner/cost_calibration.cpp.
add_executable(calibrate_cost calibrate_cost.cpp)
target_include_directories(calibrate_cost PRIVATE ${PROJECT_SOURCE_DIR}/src)
target_link_libraries(calibrate_cost PRIVATE creekdb)

# Small-query latency in one process, by stage (see small_query.cpp).
add_executable(small_query small_query.cpp)
target_include_directories(small_query PRIVATE ${PROJECT_SOURCE_DIR}/src)
target_link_libraries(small_query PRIVATE creekdb dl)

# TS-G05: queries under a device-memory limit, one line per query (see lowmem.cpp).
add_executable(lowmem lowmem.cpp)
target_include_directories(lowmem PRIVATE ${PROJECT_SOURCE_DIR}/src)
target_link_libraries(lowmem PRIVATE creekdb)

# PL-54: replays a workload log (BM-40).
add_executable(replay replay.cpp)
target_link_libraries(replay PRIVATE creekdb)

# BM-07: the same algorithms through libcugraph alone, the baseline for the engine's CALLs (CREEKDB_BUILD_CUGRAPH).
if(CREEKDB_BUILD_CUGRAPH)
    add_executable(cugraph_baseline cugraph_baseline.cpp)
    target_link_libraries(cugraph_baseline PRIVATE cugraph::cugraph rmm::rmm CUDA::cudart)
endif()

# TPC-H on node tables joined by property equality, checked against DuckDB (benchmark/queries/tpch,
# results in benchmark/results/tpch-coverage.md). libduckdb comes with creekdb's duckdb extension.
add_executable(tpch_check tpch_check.cpp)
target_link_libraries(tpch_check PRIVATE creekdb ${CREEKDB_DUCKDB_LIBRARY})
target_include_directories(tpch_check SYSTEM PRIVATE ${CREEKDB_DUCKDB_INCLUDE_DIR})

# BM-08: recall against throughput on an ANN dataset; BM-06: COPY FROM rows per second and peak memory;
# BM-40: agent workload replay, batch scheduling on and off.
if(CREEKDB_ENGINE_TESTS)
    foreach(tool ann_bench import_bench agent_bench)
        add_executable(${tool} ${tool}.cpp)
        target_include_directories(${tool} PRIVATE ${PROJECT_SOURCE_DIR}/src)
        target_link_libraries(${tool} PRIVATE creekdb creekdb_check creekdb_check_engine)
        creekdb_use_ref_corpus(${tool})
    endforeach()
endif()

# Temporal benchmarks (BM-20..22, BM-T).
if(CREEKDB_ENGINE_TESTS)
    add_subdirectory(temporal)
endif()

# CW-06: concurrent read / write test and benchmark with its own correctness checks (see cwrite_bench.cpp).
add_executable(cwrite_bench cwrite_bench.cpp)
target_include_directories(cwrite_bench PRIVATE ${PROJECT_SOURCE_DIR}/src)
target_link_libraries(cwrite_bench PRIVATE creekdb)
add_test(NAME benchmark.cwrite_smoke COMMAND cwrite_bench --smoke --dir ${CMAKE_CURRENT_BINARY_DIR}/cwrite_smoke)
set_tests_properties(benchmark.cwrite_smoke PROPERTIES LABELS "benchmark" TIMEOUT 300
    ENVIRONMENT "CREEKDB_ISSUE_LEDGER=${CREEKDB_ISSUE_LEDGER_PATH}")

# RG-04: GraphRAG retrieval benchmark (latency, throughput, recall, CPU baseline; graphrag/graphrag_bench.cpp).
# The smoke run is small data: exact recall and repeatable answers; final measurements are for the test phase.
add_executable(graphrag_bench graphrag/graphrag_bench.cpp)
target_link_libraries(graphrag_bench PRIVATE creekdb)
add_test(NAME benchmark.graphrag_smoke COMMAND graphrag_bench --smoke)
set_tests_properties(benchmark.graphrag_smoke PROPERTIES LABELS "benchmark" TIMEOUT 600)
