# End-to-end tests (owner: testing). Every "case <name>" of cases/<file>.e2e is one ctest test
# e2e.<file>.<name>, run by e2e_runner through the client API (include/creekdb/creekdb.h).
#
# The runner and the other engine-side tools are built when CREEKDB_ENGINE_TESTS is ON (the default;
# -DCREEKDB_ENGINE_TESTS=OFF builds without them, for checkouts where Database / Connection do not
# link). Without it the tests are still registered (so the master table can name them) but
# disabled. Tests listed in known_failures.txt (engine bugs, with the reason) are registered but
# disabled as well, labelled known_failure. Run them with
#   ctest --test-dir build/release -L e2e            (one process per case)
#   build/release/test/e2e/e2e_runner [--gtest_filter=<file>.<case>]   (all in one process)
option(CREEKDB_ENGINE_TESTS
    "Build the e2e runner and the engine side of difftest and the benchmarks (needs Database/Connection)"
    ON)
# CREEKDB_KUZU_SHELL and CREEKDB_LADYBUG_ROOT (the reference corpus) are set in the top CMakeLists.txt.

file(GLOB E2E_FILES CONFIGURE_DEPENDS ${CMAKE_CURRENT_SOURCE_DIR}/cases/*.e2e)
# Known failures: first word of every non-comment line of known_failures.txt.
set_property(DIRECTORY APPEND PROPERTY CMAKE_CONFIGURE_DEPENDS ${CMAKE_CURRENT_SOURCE_DIR}/known_failures.txt)
file(STRINGS ${CMAKE_CURRENT_SOURCE_DIR}/known_failures.txt knownLines REGEX "^[^#]")
set(E2E_KNOWN_FAILURES "")
foreach(line ${knownLines})
    string(REGEX REPLACE "^([^ \t]+).*" "\\1" t "${line}")
    list(APPEND E2E_KNOWN_FAILURES ${t})
endforeach()
# Disables a test that is a known failure (call after its other properties are set).
function(e2e_known_failure test)
    if(test IN_LIST E2E_KNOWN_FAILURES)
        set_tests_properties(${test} PROPERTIES DISABLED TRUE)
        set_property(TEST ${test} APPEND PROPERTY LABELS known_failure)
    endif()
endfunction()
# TS-G05: these files also run as e2e_lowmem.<file>.<case> with a 32 MiB device memory limit; the
# answers must not change.
set(E2E_LOWMEM_FILES match_basic filter_projection aggregate paths params_batch subquery language quantified_paths)

if(CREEKDB_ENGINE_TESTS)
    add_executable(e2e_runner runner.cpp ${PROJECT_SOURCE_DIR}/test/support/ledger_listener.cpp)
    target_link_libraries(e2e_runner PRIVATE creekdb_check_engine GTest::gtest)
    target_compile_definitions(e2e_runner PRIVATE CREEKDB_E2E_DIR="${CMAKE_CURRENT_SOURCE_DIR}")
    creekdb_use_ref_corpus(e2e_runner)
endif()

foreach(f ${E2E_FILES})
    get_filename_component(suite ${f} NAME_WE)
    set_property(DIRECTORY APPEND PROPERTY CMAKE_CONFIGURE_DEPENDS ${f})
    file(STRINGS ${f} caseLines REGEX "^case[ \t]+[A-Za-z0-9_]+")
    foreach(line ${caseLines})
        string(REGEX REPLACE "^case[ \t]+([A-Za-z0-9_]+).*" "\\1" name "${line}")
        set(test e2e.${suite}.${name})
        if(CREEKDB_ENGINE_TESTS)
            add_test(NAME ${test} COMMAND e2e_runner --gtest_filter=${suite}.${name})
            set_tests_properties(${test} PROPERTIES LABELS e2e SKIP_REGULAR_EXPRESSION "\\[  SKIPPED \\]"
                ENVIRONMENT "CREEKDB_ISSUE_LEDGER=${CREEKDB_ISSUE_LEDGER_PATH}")
            e2e_known_failure(${test})
        else()
            add_test(NAME ${test} COMMAND e2e_runner_needs_CREEKDB_ENGINE_TESTS)
            set_tests_properties(${test} PROPERTIES LABELS e2e DISABLED TRUE)
        endif()
        if(suite IN_LIST E2E_LOWMEM_FILES)
            set(low e2e_lowmem.${suite}.${name})
            if(CREEKDB_ENGINE_TESTS)
                add_test(NAME ${low} COMMAND e2e_runner --gtest_filter=${suite}.${name})
                set_tests_properties(${low} PROPERTIES LABELS "e2e;lowmem" SKIP_REGULAR_EXPRESSION "\\[  SKIPPED \\]"
                    ENVIRONMENT "CREEKDB_TEST_GPU_MEMORY=33554432;CREEKDB_ISSUE_LEDGER=${CREEKDB_ISSUE_LEDGER_PATH}")
                e2e_known_failure(${low})
            else()
                add_test(NAME ${low} COMMAND e2e_runner_needs_CREEKDB_ENGINE_TESTS)
                set_tests_properties(${low} PROPERTIES LABELS "e2e;lowmem" DISABLED TRUE)
            endif()
        endif()
    endforeach()
endforeach()

# TS-C: concurrency and crash tests through the client API (concurrency_test.cpp).
set(CONCURRENCY_TESTS SnapshotReadersOneWriter CheckpointDuringLongQuery BatchSnapshotUnderWrites
    CrashRecoveryPrefix)
if(CREEKDB_ENGINE_TESTS)
    add_executable(concurrency_test concurrency_test.cpp
        ${PROJECT_SOURCE_DIR}/test/support/ledger_listener.cpp)
    target_link_libraries(concurrency_test PRIVATE creekdb_check_engine GTest::gtest GTest::gtest_main)
endif()
foreach(name ${CONCURRENCY_TESTS})
    if(CREEKDB_ENGINE_TESTS)
        add_test(NAME ConcurrencyTest.${name} COMMAND concurrency_test --gtest_filter=ConcurrencyTest.${name})
        set_tests_properties(ConcurrencyTest.${name} PROPERTIES LABELS "e2e;concurrency" TIMEOUT 600
            ENVIRONMENT "CREEKDB_ISSUE_LEDGER=${CREEKDB_ISSUE_LEDGER_PATH}")
        e2e_known_failure(ConcurrencyTest.${name})
    else()
        add_test(NAME ConcurrencyTest.${name} COMMAND concurrency_test_needs_CREEKDB_ENGINE_TESTS)
        set_tests_properties(ConcurrencyTest.${name} PROPERTIES LABELS "e2e;concurrency" DISABLED TRUE)
    endif()
endforeach()
