# creek: the PostgreSQL extension (opt-in: -DCREEKDB_BUILD_PG=ON). Builds creek.so against the
# server headers of CREEKDB_PG_CONFIG and lays out a tree PostgreSQL can load from without installing
# into the server: build/<...>/pg/lib/creek.so and build/<...>/pg/share/extension/creek.*
# (dynamic_library_path and extension_control_path point there).
#
# creek.so links no part of the engine: the worker dlopens libcreekdb (default: the one built here,
# overridable with the creek.engine_library setting).
set(CREEKDB_PG_CONFIG "$ENV{HOME}/miniforge3/envs/creekdb-pg/bin/pg_config" CACHE FILEPATH "pg_config of the PostgreSQL to build creek for")
if(NOT EXISTS "${CREEKDB_PG_CONFIG}")
    message(FATAL_ERROR "CREEKDB_BUILD_PG is on but CREEKDB_PG_CONFIG (${CREEKDB_PG_CONFIG}) does not exist")
endif()
foreach(what includedir-server includedir bindir version)
    execute_process(COMMAND "${CREEKDB_PG_CONFIG}" --${what} OUTPUT_VARIABLE out OUTPUT_STRIP_TRAILING_WHITESPACE
                    COMMAND_ERROR_IS_FATAL ANY)
    string(REPLACE "-" "_" var "${what}")
    set(PG_${var} "${out}")
endforeach()
message(STATUS "creek: building for ${PG_version} (${CREEKDB_PG_CONFIG})")

set(CREEK_OUT "${CMAKE_BINARY_DIR}/pg")
add_library(creek MODULE src/creek.c src/creek_worker.c src/creek_engine.c)
set_target_properties(creek PROPERTIES PREFIX "" C_STANDARD 11 C_EXTENSIONS ON
    LIBRARY_OUTPUT_DIRECTORY "${CREEK_OUT}/lib")
target_include_directories(creek SYSTEM PRIVATE "${PG_includedir_server}" "${PG_includedir}")
target_include_directories(creek PRIVATE "${PROJECT_SOURCE_DIR}/include")
# pg_config.h of the conda server says HAVE_XLOCALE_H; newer glibc has no such header.
target_include_directories(creek SYSTEM PRIVATE "${CMAKE_CURRENT_SOURCE_DIR}/compat")
target_compile_options(creek PRIVATE -fno-strict-aliasing -fwrapv -Wall -Wno-unused-parameter)
# Default of creek.engine_library: the libcreekdb built here. A release build (scripts/make_release.sh)
# sets the bare name instead, so that no path of the build machine is compiled in; the release
# tree's creek.so then finds libcreekdb through its RPATH ($ORIGIN/../../lib).
set(CREEK_DEFAULT_ENGINE "" CACHE STRING "Default of creek.engine_library (empty: the libcreekdb of this build)")
if(CREEK_DEFAULT_ENGINE)
    target_compile_definitions(creek PRIVATE "CREEK_DEFAULT_ENGINE=\"${CREEK_DEFAULT_ENGINE}\"")
else()
    target_compile_definitions(creek PRIVATE "CREEK_DEFAULT_ENGINE=\"$<TARGET_FILE:creekdb>\"")
endif()
# Symbols of the server are resolved when the server loads the module.
target_link_options(creek PRIVATE -Wl,--allow-shlib-undefined)
# The engine must be built for the default creek.engine_library to exist; nothing is linked.
add_dependencies(creek creekdb)

foreach(f creek.control creek--0.1.sql)
    configure_file(${f} "${CREEK_OUT}/share/extension/${f}" COPYONLY)
endforeach()

add_test(NAME creek_pg.end_to_end
    COMMAND bash "${CMAKE_CURRENT_SOURCE_DIR}/test/creek_pg_test.sh" "${PG_bindir}" "${CREEK_OUT}")
set_tests_properties(creek_pg.end_to_end PROPERTIES SKIP_RETURN_CODE 77 TIMEOUT 600 LABELS creek_pg
    RESOURCE_LOCK gpu_creek_pg)
add_test(NAME creek_pg.batch
    COMMAND bash "${CMAKE_CURRENT_SOURCE_DIR}/test/creek_pg_batch_test.sh" "${PG_bindir}" "${CREEK_OUT}")
set_tests_properties(creek_pg.batch PROPERTIES SKIP_RETURN_CODE 77 TIMEOUT 600 LABELS creek_pg
    RESOURCE_LOCK gpu_creek_pg)
add_test(NAME creek_pg.security
    COMMAND bash "${CMAKE_CURRENT_SOURCE_DIR}/test/creek_pg_security_test.sh" "${PG_bindir}" "${CREEK_OUT}")
set_tests_properties(creek_pg.security PROPERTIES SKIP_RETURN_CODE 77 TIMEOUT 600 LABELS creek_pg
    RESOURCE_LOCK gpu_creek_pg)
add_test(NAME creek_pg.temporal
    COMMAND bash "${CMAKE_CURRENT_SOURCE_DIR}/test/creek_pg_temporal_test.sh" "${PG_bindir}" "${CREEK_OUT}")
set_tests_properties(creek_pg.temporal PROPERTIES SKIP_RETURN_CODE 77 TIMEOUT 600 LABELS creek_pg
    RESOURCE_LOCK gpu_creek_pg)
add_test(NAME creek_pg.cookbook
    COMMAND bash "${CMAKE_CURRENT_SOURCE_DIR}/test/creek_pg_cookbook_test.sh" "${PG_bindir}" "${CMAKE_BINARY_DIR}")
set_tests_properties(creek_pg.cookbook PROPERTIES SKIP_RETURN_CODE 77 TIMEOUT 600 LABELS creek_pg
    RESOURCE_LOCK gpu_creek_pg)
