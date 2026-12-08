# The public C++ API from a client's point of view (rows AP-*). Tests that also look inside include src/
# only to check what a client cannot see, like device pointers and lazy copies.
creekdb_test(api_cpp_test api_cpp_test.cpp)
creekdb_test(api_async_test api_async_test.cpp)

creekdb_test(api_compat_test api_compat_test.cpp)
target_compile_definitions(api_compat_test PRIVATE
    CREEKDB_COMPAT_DIR="${PROJECT_SOURCE_DIR}/test/compat" CREEKDB_SOURCE_DIR="${PROJECT_SOURCE_DIR}"
    CREEKDB_SHELL_PATH="$<TARGET_FILE:creekdb_shell>")
add_dependencies(api_compat_test creekdb_shell)

creekdb_test(api_diagnostics_test api_diagnostics_test.cpp)
target_compile_definitions(api_diagnostics_test PRIVATE
    CREEKDB_SOURCE_DIR="${PROJECT_SOURCE_DIR}" CREEKDB_SHELL_PATH="$<TARGET_FILE:creekdb_shell>"
    CREEKDB_CMAKE_COMMAND="${CMAKE_COMMAND}")
add_dependencies(api_diagnostics_test creekdb_shell)

# AP-26: programs that open a database, run without a GPU.
add_executable(api_nogpu_client nogpu_client.cpp)
target_link_libraries(api_nogpu_client PRIVATE creekdb)
creekdb_test(api_nogpu_test api_nogpu_test.cpp)
target_compile_definitions(api_nogpu_test PRIVATE
    CREEKDB_SHELL_PATH="$<TARGET_FILE:creekdb_shell>" CREEKDB_CLIENT_PATH="$<TARGET_FILE:api_nogpu_client>"
    CREEKDB_LIBRARY_PATH="$<TARGET_FILE:creekdb>")
add_dependencies(api_nogpu_test creekdb_shell api_nogpu_client)
