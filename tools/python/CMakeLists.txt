# Python client binding (owner: parser): the package `creekdb` around the extension module `creekdb._creekdb`,
# built with nanobind when the Python development files and nanobind are installed (conda: nanobind).
# Tests: test/python. Data interop needs conda env creekdb-py, see README.md.
find_package(Python 3.10 COMPONENTS Interpreter Development.Module)
if(Python_FOUND)
    execute_process(COMMAND "${Python_EXECUTABLE}" -m nanobind --cmake_dir
        OUTPUT_STRIP_TRAILING_WHITESPACE OUTPUT_VARIABLE nanobind_ROOT RESULT_VARIABLE CREEKDB_NANOBIND_RESULT
        ERROR_QUIET)
endif()
if(NOT Python_FOUND OR NOT CREEKDB_NANOBIND_RESULT EQUAL 0)
    message(STATUS "Python binding not built: needs Python development files and nanobind")
    return()
endif()
find_package(nanobind CONFIG REQUIRED)

set(CREEKDB_PY_DIR ${CMAKE_CURRENT_BINARY_DIR}/creekdb)
nanobind_add_module(creekdb_python NB_STATIC creekdb_python.cpp)
set_target_properties(creekdb_python PROPERTIES OUTPUT_NAME _creekdb LIBRARY_OUTPUT_DIRECTORY ${CREEKDB_PY_DIR})
target_include_directories(creekdb_python PRIVATE ${PROJECT_SOURCE_DIR}/src)
target_link_libraries(creekdb_python PRIVATE creekdb)
add_dependencies(creekdb_python creekdb_connectors)
# The package next to the module, so that PYTHONPATH=<build>/tools/python gives `import creekdb`.
foreach(file __init__.py frames.py graphs.py ml.py)
    configure_file(creekdb/${file} ${CREEKDB_PY_DIR}/${file} COPYONLY)
endforeach()

if(CREEKDB_PACKAGE_ONLY)
    # A wheel or conda package: the library next to the module, RPATHs per package.cmake.
    set_target_properties(creekdb_python PROPERTIES INSTALL_RPATH "${CREEKDB_PYTHON_RPATH}" INSTALL_RPATH_USE_LINK_PATH OFF)
    target_link_options(creekdb_python PRIVATE ${CREEKDB_PYTHON_LINK_OPTIONS})
    install(TARGETS creekdb_python LIBRARY DESTINATION creekdb COMPONENT python)
    install(TARGETS creekdb LIBRARY DESTINATION creekdb COMPONENT python NAMELINK_SKIP)
    # The plug-ins next to libcreekdb, where the loader looks (src/plugins/loader.h). In a wheel the connectors
    # go to creekdb_connectors/, which build_wheel.sh makes a wheel of its own (creekdb[connectors]): they bring
    # DuckDB, libpq, SQLite with ICU and libcurl, which the base wheel then does not carry.
    if(TARGET creekdb_cuvs) # optional (CREEKDB_BUILD_CUVS)
        install(TARGETS creekdb_cuvs LIBRARY DESTINATION creekdb COMPONENT python)
    endif()
    if(CREEKDB_PACKAGE_KIND STREQUAL "wheel")
        set(CREEKDB_CONNECTOR_DIR creekdb_connectors)
    else()
        set(CREEKDB_CONNECTOR_DIR creekdb)
    endif()
    install(TARGETS creekdb_duckdb creekdb_sqlite creekdb_postgres creekdb_httpfs creekdb_llm
        LIBRARY DESTINATION ${CREEKDB_CONNECTOR_DIR} COMPONENT python)
    install(FILES creekdb/__init__.py creekdb/frames.py creekdb/graphs.py creekdb/ml.py DESTINATION creekdb COMPONENT python)
    if(CREEKDB_PACKAGE_KIND STREQUAL "wheel")
        # Conda's compiler adds the env's lib as an RPATH of its own, which install() keeps.
        install(CODE [[
            foreach(library "$<TARGET_FILE_NAME:creekdb>" "$<TARGET_FILE_NAME:creekdb_python>")
                file(RPATH_SET FILE "${CMAKE_INSTALL_PREFIX}/creekdb/${library}" NEW_RPATH "$ORIGIN")
            endforeach()
            foreach(library "$<TARGET_FILE_NAME:creekdb_duckdb>" "$<TARGET_FILE_NAME:creekdb_sqlite>"
                    "$<TARGET_FILE_NAME:creekdb_postgres>" "$<TARGET_FILE_NAME:creekdb_httpfs>" "$<TARGET_FILE_NAME:creekdb_llm>")
                file(RPATH_SET FILE "${CMAKE_INSTALL_PREFIX}/creekdb_connectors/${library}" NEW_RPATH "$ORIGIN")
            endforeach()
        ]] COMPONENT python)
        if(TARGET creekdb_cuvs)
            install(CODE [[
                file(RPATH_SET FILE "${CMAKE_INSTALL_PREFIX}/creekdb/$<TARGET_FILE_NAME:creekdb_cuvs>" NEW_RPATH "$ORIGIN")
            ]] COMPONENT python)
        endif()
    endif()
    return()
endif()

add_test(NAME python.binding
    COMMAND "${Python_EXECUTABLE}" -B -m unittest -v test_creekdb
    WORKING_DIRECTORY ${PROJECT_SOURCE_DIR}/test/python)
set_tests_properties(python.binding PROPERTIES
    ENVIRONMENT "PYTHONPATH=${CMAKE_CURRENT_BINARY_DIR};CREEKDB_ISSUE_LEDGER=${CREEKDB_ISSUE_LEDGER_PATH}")

# AP-06, AP-09, AP-10, AP-22: with cuDF, cuGraph, torch and the rest in one process. They need conda
# env creekdb-py and build/creekdb-py of this checkout, and skip without them.
foreach(interop_test interop:test_interop graph_export:test_graph_export examples:test_examples ml:test_ml)
    string(REPLACE ":" ";" parts ${interop_test})
    list(GET parts 0 test_name)
    list(GET parts 1 test_module)
    add_test(NAME python.${test_name}
        COMMAND ${PROJECT_SOURCE_DIR}/test/python/run_in_py_env.sh ${PROJECT_SOURCE_DIR} ${test_module})
    set_tests_properties(python.${test_name} PROPERTIES SKIP_RETURN_CODE 77 TIMEOUT 900
        ENVIRONMENT "CREEKDB_ISSUE_LEDGER=${CREEKDB_ISSUE_LEDGER_PATH}")
endforeach()

# AP-18: installed packages, in the clean envs tools/python/smoke_test.sh makes.
foreach(kind wheel conda)
    add_test(NAME python.package_${kind}
        COMMAND ${CMAKE_CURRENT_SOURCE_DIR}/smoke_test.sh --existing ${kind})
    set_tests_properties(python.package_${kind} PROPERTIES SKIP_RETURN_CODE 77 TIMEOUT 300)
endforeach()
