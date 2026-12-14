# Extension framework and the extensions (owner: client). See extension.h.
target_sources(creekdb PRIVATE
    arrow_import.cpp
    attach.cpp
    builtin_extensions.cpp
    extension_manager.cpp
    creekdb_attach.cpp
    host_columns.cu
    host_table.cpp
    plugin_extensions.cpp
    remote_files.cpp
    json/json_extension.cpp
    json/json_file.cu
    json/json_functions.cu
    json/json_host.cpp)
target_link_libraries(creekdb PRIVATE ${CMAKE_DL_LIBS})

# light: the connectors are plug-ins libcreekdb_<name>.so next to libcreekdb, opened on LOAD
# (plugin_extensions.cpp), so libcreekdb links neither DuckDB, libpq, SQLite (and its ICU) nor libcurl.
# They link libcreekdb (extension ABI of extension.h) and their own client library.
find_package(CURL REQUIRED)
find_package(SQLite3 REQUIRED)
# Client libraries from conda-forge: libduckdb-devel (duckdb), libpq (postgres).
find_library(CREEKDB_DUCKDB_LIBRARY duckdb REQUIRED)
find_package(PostgreSQL REQUIRED)
function(creekdb_extension_plugin name)
    cmake_parse_arguments(ARG "" "" "SOURCES;LIBRARIES" ${ARGN})
    set(target creekdb_${name})
    add_library(${target} SHARED ${ARG_SOURCES})
    target_include_directories(${target} PRIVATE ${PROJECT_SOURCE_DIR}/src)
    target_link_libraries(${target} PRIVATE creekdb ${ARG_LIBRARIES})
    set_target_properties(${target} PROPERTIES LIBRARY_OUTPUT_DIRECTORY ${PROJECT_BINARY_DIR})
    target_link_options(${target} PRIVATE -Wl,--no-undefined)
    creekdb_build_tree_rpath(${target})
endfunction()
creekdb_extension_plugin(duckdb SOURCES duckdb/duckdb_extension.cpp LIBRARIES ${CREEKDB_DUCKDB_LIBRARY})
# duckdb.h is in the conda env's include directory, which libcudf's include path brings along in the default
# build; the self-contained build's libcudf is elsewhere (CREEKDB_STATIC_DEPS).
find_path(CREEKDB_DUCKDB_INCLUDE_DIR duckdb.h REQUIRED)
target_include_directories(creekdb_duckdb SYSTEM PRIVATE ${CREEKDB_DUCKDB_INCLUDE_DIR})
creekdb_extension_plugin(sqlite SOURCES sqlite/sqlite_extension.cpp LIBRARIES SQLite::SQLite3)
creekdb_extension_plugin(postgres SOURCES postgres/postgres_extension.cpp LIBRARIES PostgreSQL::PostgreSQL)
creekdb_extension_plugin(httpfs SOURCES httpfs/httpfs_extension.cpp LIBRARIES CURL::libcurl)
creekdb_extension_plugin(llm SOURCES llm/llm_extension.cpp llm/embedding.cpp LIBRARIES CURL::libcurl)
# They link libcreekdb, so libcreekdb cannot depend on them: the tests, the shell and the Python module depend on
# this target instead, so that a build of any of them has the plug-ins next to libcreekdb.
add_custom_target(creekdb_connectors DEPENDS creekdb_duckdb creekdb_sqlite creekdb_postgres creekdb_httpfs creekdb_llm)
