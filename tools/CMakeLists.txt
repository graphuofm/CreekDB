# Testing tools (owner: testing). Everything that needs Database / Connection to be implemented is
# built only with -DCREEKDB_ENGINE_TESTS=ON (option defined in test/e2e/CMakeLists.txt).
add_subdirectory(lib)
add_subdirectory(difftest)

# TS-G01 tooling on the smallest GPU test binary (the full sweep is scripts/gpu_sanitize.sh).
add_test(NAME sanitize.memcheck_common
    COMMAND ${PROJECT_SOURCE_DIR}/scripts/gpu_sanitize.sh --tools memcheck --filter /common_test
        --build ${PROJECT_BINARY_DIR} --out ${PROJECT_BINARY_DIR}/sanitize_ctest --jobs 1 --timeout 600)
set_tests_properties(sanitize.memcheck_common PROPERTIES LABELS "sanitize" TIMEOUT 900)
# Critical GPU errors as they happen, without access to dmesg.
add_executable(xid_watch xid_watch.cpp)
target_link_libraries(xid_watch PRIVATE ${CMAKE_DL_LIBS})
add_subdirectory(shell)
add_subdirectory(python)
add_subdirectory(bindings)
