# creek: the PostgreSQL extension (opt-in: -DCREEKDB_BUILD_PG=ON). Builds creek.so against the
# server headers of CREEKDB_PG_CONFIG and lays out a tree PostgreSQL can load from without installing
# into the server: build/<...>/pg/lib/creek.so and build/<...>/pg/share/extension/creek.*
# (dynamic_library_path and extension_control_path point there).
#
# creek.so links no part of the engine: the worker dlopens libcreekdb (default: the one built here,
# overridable with the creek.engine_library setting).
set(CREEKDB_PG_CONFIG "$ENV{HOME}/miniforge3/envs/creekdb-pg/bin/pg_config" CACHE FILEPATH "pg_config of the PostgreSQL to build creek for")
# More PostgreSQL versions (14 to 18), one creek.so each: a list of pg_config paths. Each gives target
# creek_pg<major> -> pg/<major>/lib/creek.so and the tests creek_pg.cookbook_pg<major>, memory_pg<major>. The extension
# files (pg/share/extension) are the same for every version. scripts/make_release.sh sets it
# (-DCREEKDB_PG_CONFIGS_EXTRA=...; set and empty: no further version). Not set, each configure adds the
# conda env creekdb-pg14 when it exists (and the main server is not 14), without caching that, so that
# the tests of an old server's code paths (creek_pg.memory_pg14) run in an ordinary build.
# Default of creek.engine_library: the libcreekdb built here. A release build (scripts/make_release.sh)
# sets the bare name instead, so that no path of the build machine is compiled in; the release
# tree's creek.so then finds libcreekdb through its RPATH (see make_release.sh).
set(CREEK_DEFAULT_ENGINE "" CACHE STRING "Default of creek.engine_library (empty: the libcreekdb of this build)")

# creek_pg_server(<prefix> <pg_config>): <prefix>_includedir_server, _includedir, _bindir, _version, _major.
function(creek_pg_server prefix pg_config)
    if(NOT EXISTS "${pg_config}")
        message(FATAL_ERROR "creek: pg_config ${pg_config} does not exist")
    endif()
    foreach(what includedir-server includedir bindir version)
        execute_process(COMMAND "${pg_config}" --${what} OUTPUT_VARIABLE out OUTPUT_STRIP_TRAILING_WHITESPACE
                        COMMAND_ERROR_IS_FATAL ANY)
        string(REPLACE "-" "_" var "${what}")
        set(${prefix}_${var} "${out}" PARENT_SCOPE)
        if(what STREQUAL "version")
            string(REGEX MATCH "[0-9]+" major "${out}")
            if(major LESS 14)
                message(FATAL_ERROR "creek: ${out} (${pg_config}) is too old; creek needs PostgreSQL 14 or newer")
            endif()
            set(${prefix}_major "${major}" PARENT_SCOPE)
        endif()
    endforeach()
endfunction()

# creek_module(<target> <output dir> <prefix of creek_pg_server>): creek.so for one server version.
function(creek_module target libdir prefix)
    add_library(${target} MODULE src/creek.c src/creek_worker.c src/creek_engine.c)
    set_target_properties(${target} PROPERTIES PREFIX "" OUTPUT_NAME creek C_STANDARD 11 C_EXTENSIONS ON
        LIBRARY_OUTPUT_DIRECTORY "${libdir}")
    target_include_directories(${target} SYSTEM PRIVATE "${${prefix}_includedir_server}" "${${prefix}_includedir}")
    target_include_directories(${target} PRIVATE "${PROJECT_SOURCE_DIR}/include")
    # pg_config.h of the conda server says HAVE_XLOCALE_H; newer glibc has no such header.
    target_include_directories(${target} SYSTEM PRIVATE "${CMAKE_CURRENT_SOURCE_DIR}/compat")
    target_compile_options(${target} PRIVATE -fno-strict-aliasing -fwrapv -Wall -Wno-unused-parameter)
    if(CREEK_DEFAULT_ENGINE)
        target_compile_definitions(${target} PRIVATE "CREEK_DEFAULT_ENGINE=\"${CREEK_DEFAULT_ENGINE}\"")
    else()
        target_compile_definitions(${target} PRIVATE "CREEK_DEFAULT_ENGINE=\"$<TARGET_FILE:creekdb>\"")
    endif()
    # Symbols of the server are resolved when the server loads the module.
    target_link_options(${target} PRIVATE -Wl,--allow-shlib-undefined)
    # Where a release's creek.so finds libcreekdb: in creekdb/ beside it (installed by pg/install.sh; in
    # the unpacked tree a link to lib/). Unused by a build tree's creek.so, whose creek.engine_library is
    # a full path; set here so that scripts/make_release.sh has room to rewrite the RPATH.
    set_target_properties(${target} PROPERTIES BUILD_RPATH "\$ORIGIN/creekdb")
    # The engine must be built for the default creek.engine_library to exist; nothing is linked.
    add_dependencies(${target} creekdb)
endfunction()

creek_pg_server(PG "${CREEKDB_PG_CONFIG}")
if(DEFINED CACHE{CREEKDB_PG_CONFIGS_EXTRA})
    set(creek_extra_configs "${CREEKDB_PG_CONFIGS_EXTRA}")
else()
    set(creek_extra_configs "$ENV{HOME}/miniforge3/envs/creekdb-pg14/bin/pg_config")
    if(DEFINED ENV{CREEKDB_CONDA_ROOT})
        set(creek_extra_configs "$ENV{CREEKDB_CONDA_ROOT}/envs/creekdb-pg14/bin/pg_config")
    endif()
    if(NOT EXISTS "${creek_extra_configs}" OR PG_major EQUAL 14)
        set(creek_extra_configs "")
    endif()
endif()
message(STATUS "creek: building for ${PG_version} (${CREEKDB_PG_CONFIG})")
set(CREEK_OUT "${CMAKE_BINARY_DIR}/pg")
creek_module(creek "${CREEK_OUT}/lib" PG)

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
add_test(NAME creek_pg.try_layout
    COMMAND bash "${CMAKE_CURRENT_SOURCE_DIR}/test/creek_pg_try_layout_test.sh" "${PG_bindir}" "${CMAKE_BINARY_DIR}")
set_tests_properties(creek_pg.try_layout PROPERTIES SKIP_RETURN_CODE 77 TIMEOUT 600 LABELS creek_pg
    RESOURCE_LOCK gpu_creek_pg)
# install.sh over an earlier install (no PostgreSQL, no GPU: stand-ins in a temporary directory).
add_test(NAME creek_pg.install_upgrade
    COMMAND bash "${CMAKE_CURRENT_SOURCE_DIR}/test/creek_install_upgrade_test.sh")
set_tests_properties(creek_pg.install_upgrade PROPERTIES TIMEOUT 120 LABELS creek_pg)
add_test(NAME creek_pg.find_server
    COMMAND bash "${CMAKE_CURRENT_SOURCE_DIR}/test/creek_pg_find_test.sh")
set_tests_properties(creek_pg.find_server PROPERTIES SKIP_RETURN_CODE 77 TIMEOUT 120 LABELS creek_pg)
add_test(NAME creek_pg.memory
    COMMAND bash "${CMAKE_CURRENT_SOURCE_DIR}/test/creek_pg_memory_test.sh" "${PG_bindir}" "${CMAKE_BINARY_DIR}")
set_tests_properties(creek_pg.memory PROPERTIES SKIP_RETURN_CODE 77 TIMEOUT 600 LABELS creek_pg
    RESOURCE_LOCK gpu_creek_pg)

# The further versions: creek_pg<major>, and the cookbook and memory tests (through try.sh) on that
# version's server.
set(creek_majors ${PG_major})
foreach(cfg IN LISTS creek_extra_configs)
    creek_pg_server(X "${cfg}")
    if(X_major IN_LIST creek_majors)
        message(FATAL_ERROR "creek: PostgreSQL ${X_major} is named twice (${cfg})")
    endif()
    list(APPEND creek_majors ${X_major})
    message(STATUS "creek: also building for ${X_version} (${cfg})")
    creek_module(creek_pg${X_major} "${CREEK_OUT}/${X_major}/lib" X)
    add_dependencies(creek creek_pg${X_major})
    foreach(t cookbook memory)
        add_test(NAME creek_pg.${t}_pg${X_major}
            COMMAND bash "${CMAKE_CURRENT_SOURCE_DIR}/test/creek_pg_${t}_test.sh" "${X_bindir}" "${CMAKE_BINARY_DIR}")
        set_tests_properties(creek_pg.${t}_pg${X_major} PROPERTIES SKIP_RETURN_CODE 77 TIMEOUT 600 LABELS creek_pg
            RESOURCE_LOCK gpu_creek_pg)
    endforeach()
endforeach()
