# AP-21: runs the examples of docs/*.md and compares them with the output the docs show, and checks
# that docs/api.md names the whole public API. Format and rules: docs_test.cpp. One ctest test per
# document (Docs.cypher, ...); they compile and start processes, so they run one at a time.
add_executable(docs_test docs_test.cpp ${PROJECT_SOURCE_DIR}/test/support/ledger_listener.cpp)
target_link_libraries(docs_test PRIVATE creekdb creekdb_check creekdb_shell_lib GTest::gtest)
add_dependencies(docs_test creekdb_shell)

# Examples in C++ and C are compiled against the build tree. getting-started.md shows the installed
# package instead (find_package(creekdb)), which the test install.find_package covers.
get_filename_component(CREEKDB_DOCS_COMPILER_DIR "${CMAKE_CXX_COMPILER}" DIRECTORY)
get_filename_component(CREEKDB_DOCS_DEP_PREFIX "${cudf_DIR}/../../.." ABSOLUTE)
target_compile_definitions(docs_test PRIVATE
    CREEKDB_DOCS_ROOT="${PROJECT_SOURCE_DIR}"
    CREEKDB_DOCS_CXX="${CMAKE_CXX_COMPILER}"
    CREEKDB_DOCS_CC="${CMAKE_C_COMPILER}"
    CREEKDB_DOCS_COMPILER_DIR="${CREEKDB_DOCS_COMPILER_DIR}"
    CREEKDB_DOCS_LINK_FLAGS="${CMAKE_SHARED_LINKER_FLAGS}"
    CREEKDB_DOCS_DEP_INCLUDES="${CREEKDB_DOCS_DEP_PREFIX}/include/rapids:${CREEKDB_DOCS_DEP_PREFIX}/include:${CREEKDB_DOCS_DEP_PREFIX}/targets/x86_64-linux/include"
    CREEKDB_DOCS_LIB_DIR="$<TARGET_FILE_DIR:creekdb>"
    CREEKDB_DOCS_SHELL_DIR="$<TARGET_FILE_DIR:creekdb_shell>")

# Examples in Python need the binding (tools/python); without it they are reported as skipped.
find_package(Python 3.10 COMPONENTS Interpreter QUIET)
if(TARGET creekdb_python AND Python_FOUND)
    add_dependencies(docs_test creekdb_python)
    target_compile_definitions(docs_test PRIVATE
        CREEKDB_DOCS_PYTHON="${Python_EXECUTABLE}"
        CREEKDB_DOCS_PYTHON_PATH="$<TARGET_FILE_DIR:creekdb_python>/..") # the directory holding the package
endif()

gtest_discover_tests(docs_test DISCOVERY_TIMEOUT 60
    PROPERTIES TIMEOUT 1800 RESOURCE_LOCK docs_test LABELS docs
    ENVIRONMENT "CREEKDB_ISSUE_LEDGER=${CREEKDB_ISSUE_LEDGER_PATH}")
