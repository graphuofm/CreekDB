# Language bindings and system packages (AP-11 .. AP-15, AP-19). Nothing here is built by a normal
# build. The tests build their binding when they run, with the toolchains of the conda env creekdb-bind
# (or CREEKDB_BIND_ENV), and exit 77 (skipped) where a toolchain is absent. They use one GPU process each,
# one at a time.
foreach(language node java rust go swift)
    add_test(NAME bindings.${language}
        COMMAND ${CMAKE_CURRENT_SOURCE_DIR}/run_driver_test.sh ${language} ${PROJECT_BINARY_DIR})
    set_tests_properties(bindings.${language} PROPERTIES
        SKIP_RETURN_CODE 77 TIMEOUT 900 LABELS "bindings" RESOURCE_LOCK creekdb_bindings_gpu
        ENVIRONMENT "CREEKDB_ISSUE_LEDGER=${CREEKDB_ISSUE_LEDGER_PATH}")
endforeach()

# Builds the deb and rpm and runs the installed files with the conda envs hidden. Needs some 15 GB of
# disk and minutes, so it only runs with CREEKDB_TEST_PACKAGES=1; otherwise skipped.
foreach(format deb rpm)
    add_test(NAME packaging.${format}
        COMMAND ${CMAKE_CURRENT_SOURCE_DIR}/packaging/test_packages.sh ${format} ${PROJECT_BINARY_DIR})
    set_tests_properties(packaging.${format} PROPERTIES
        SKIP_RETURN_CODE 77 TIMEOUT 1800 LABELS "bindings" RESOURCE_LOCK creekdb_bindings_gpu)
endforeach()
