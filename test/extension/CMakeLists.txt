# The extension framework and the extensions (owner: client).

# Dynamic extensions used by the tests.
add_library(sample_extension SHARED sample_extension.cu)
set_target_properties(sample_extension PROPERTIES PREFIX "lib" OUTPUT_NAME "sample" SUFFIX ".creekdb_extension")
target_include_directories(sample_extension PRIVATE ${PROJECT_SOURCE_DIR}/src)
target_link_libraries(sample_extension PRIVATE creekdb)
add_library(wrong_version_extension SHARED wrong_version_extension.cpp)
set_target_properties(wrong_version_extension PROPERTIES PREFIX "lib" OUTPUT_NAME "wrongversion"
    SUFFIX ".creekdb_extension")

creekdb_test(extension_framework_test framework_test.cpp)
target_compile_definitions(extension_framework_test PRIVATE
    CREEKDB_SAMPLE_EXTENSION="$<TARGET_FILE:sample_extension>"
    CREEKDB_WRONG_VERSION_EXTENSION="$<TARGET_FILE:wrong_version_extension>")
add_dependencies(extension_framework_test sample_extension wrong_version_extension)

creekdb_test(extension_json_test json_test.cpp)

creekdb_test(extension_llm_test llm_test.cpp)

find_package(SQLite3 REQUIRED)
find_package(PostgreSQL REQUIRED)
# These build their fixture databases with the client libraries themselves (libcreekdb does not link them:
# the connectors are plug-ins, src/extension/plugin_extensions.cpp).
creekdb_test(extension_sqlite_test sqlite_test.cpp)
target_link_libraries(extension_sqlite_test PRIVATE SQLite::SQLite3)
creekdb_test(extension_duckdb_test duckdb_test.cpp)
target_link_libraries(extension_duckdb_test PRIVATE ${CREEKDB_DUCKDB_LIBRARY})
creekdb_test(extension_postgres_test postgres_test.cpp)
target_link_libraries(extension_postgres_test PRIVATE PostgreSQL::PostgreSQL)
creekdb_test(extension_httpfs_test httpfs_test.cpp)
creekdb_test(extension_creekdb_attach_test creekdb_attach_test.cpp)
