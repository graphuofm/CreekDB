# The test suites of the spec (guide/06 TS-T, TS-D, TS-C, TS-G; guide/10 TS-V). They run through the
# client API with R1, the reference models and the reference shell as oracles. Failing inputs are
# archived under <build>/ts_archive (TS-T02, TS-D03).
if(CREEKDB_ENGINE_TESTS)
    function(tsuite_test name)
        creekdb_test(${name} ${ARGN})
        target_link_libraries(${name} PRIVATE temporal_reference creekdb_check_engine)
        target_include_directories(${name} PRIVATE ${CMAKE_CURRENT_SOURCE_DIR}
            ${PROJECT_SOURCE_DIR}/test/temporal)
        target_compile_options(${name} PRIVATE -Wno-maybe-uninitialized -Wno-missing-field-initializers)
        target_compile_definitions(${name} PRIVATE
            CREEKDB_TS_ARCHIVE_DIR="${CMAKE_BINARY_DIR}/ts_archive"
            CREEKDB_TS_SOURCE_DIR="${PROJECT_SOURCE_DIR}")
        creekdb_use_ref_corpus(${name})
    endfunction()

    tsuite_test(ts_paths_test ts_paths_test.cpp ts_stats_test.cpp ts_rng_device.cu)
endif()
if(CREEKDB_ENGINE_TESTS)
    tsuite_test(ts_diff_test ts_diff_test.cpp diff_harness.cpp cypher_gen.cpp)
endif()
if(CREEKDB_ENGINE_TESTS)
    tsuite_test(ts_snapshot_test ts_snapshot_test.cpp temporal_model.cpp diff_harness.cpp cypher_gen.cpp)
endif()
if(CREEKDB_ENGINE_TESTS)
    tsuite_test(ts_write_test ts_write_test.cpp diff_harness.cpp cypher_gen.cpp)
endif()
if(CREEKDB_ENGINE_TESTS)
    tsuite_test(ts_crash_test ts_crash_test.cpp diff_harness.cpp cypher_gen.cpp)
endif()
if(CREEKDB_ENGINE_TESTS)
    tsuite_test(ts_gpu_test ts_gpu_test.cpp diff_harness.cpp cypher_gen.cpp)
    target_compile_definitions(ts_gpu_test PRIVATE CREEKDB_DATAGEN="$<TARGET_FILE:datagen>")
    add_dependencies(ts_gpu_test datagen)
endif()
