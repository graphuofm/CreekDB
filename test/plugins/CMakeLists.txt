# light: libcreekdb without its plug-ins (CREEKDB_PLUGIN_PATH at an empty directory). Its own main, so not
# creekdb_test(): the variable must be set before any test of the process could load a plug-in.
add_executable(plugin_absent_test plugin_absent_test.cpp ${PROJECT_SOURCE_DIR}/test/support/ledger_listener.cpp)
target_include_directories(plugin_absent_test PRIVATE ${PROJECT_SOURCE_DIR}/src)
target_link_libraries(plugin_absent_test PRIVATE creekdb GTest::gtest)
add_dependencies(plugin_absent_test creekdb_connectors)
gtest_discover_tests(plugin_absent_test DISCOVERY_TIMEOUT 60
    PROPERTIES ENVIRONMENT "CREEKDB_ISSUE_LEDGER=${CREEKDB_ISSUE_LEDGER_PATH}")

# light: each plug-in through the loader in a process that links only libcreekdb (not libcugraph, libcuvs,
# libduckdb, libpq, libsqlite3), and plug-ins of another release refused (a cuVS and a connector one). Each
# test is its own process.
set(CREEKDB_OTHER_RELEASE_DIR ${CMAKE_CURRENT_BINARY_DIR}/other_release)
foreach(kind cuvs duckdb)
    add_library(creekdb_other_${kind} SHARED other_release_plugin.cpp)
    target_include_directories(creekdb_other_${kind} PRIVATE ${PROJECT_SOURCE_DIR}/src)
    set_target_properties(creekdb_other_${kind} PROPERTIES OUTPUT_NAME creekdb_${kind}
        LIBRARY_OUTPUT_DIRECTORY ${CREEKDB_OTHER_RELEASE_DIR})
endforeach()
target_compile_definitions(creekdb_other_cuvs PRIVATE CREEKDB_OTHER_CUVS)
creekdb_test(plugin_loader_test plugin_loader_test.cpp)
target_compile_definitions(plugin_loader_test PRIVATE CREEKDB_MISMATCH_PLUGIN_DIR="${CREEKDB_OTHER_RELEASE_DIR}")
add_dependencies(plugin_loader_test creekdb_other_cuvs creekdb_other_duckdb)
if(CREEKDB_BUILD_CUGRAPH)
    add_dependencies(plugin_loader_test creekdb_cugraph)
    target_compile_definitions(plugin_loader_test PRIVATE CREEKDB_HAVE_CUGRAPH)
endif()
if(CREEKDB_BUILD_CUVS)
    add_dependencies(plugin_loader_test creekdb_cuvs)
    target_compile_definitions(plugin_loader_test PRIVATE CREEKDB_HAVE_CUVS)
endif()
