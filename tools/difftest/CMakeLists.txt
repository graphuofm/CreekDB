# difftest: ours vs the reference shell over LadybugDB's test corpus (see difftest.cpp).
add_executable(difftest difftest.cpp)
target_link_libraries(difftest PRIVATE creekdb_check)
creekdb_use_ref_corpus(difftest)
target_compile_definitions(difftest PRIVATE
    CREEKDB_BUILD_DIR="${PROJECT_BINARY_DIR}"
    CREEKDB_ISSUE_LEDGER_PATH="${CREEKDB_ISSUE_LEDGER_PATH}"
    CREEKDB_DELIBERATE_LIST="${CMAKE_CURRENT_SOURCE_DIR}/deliberate.tsv")
if(CREEKDB_ENGINE_TESTS)
    target_link_libraries(difftest PRIVATE creekdb_check_engine)
    target_compile_definitions(difftest PRIVATE CREEKDB_HAVE_ENGINE)
endif()

# The harness checked against the expected rows of a few test directories (no engine needed).
add_test(NAME difftest.selfcheck
    COMMAND ${PROJECT_SOURCE_DIR}/test/support/need_ref_corpus.sh "kuzu=${CREEKDB_KUZU_SHELL}"
        "ladybug=${CREEKDB_LADYBUG_ROOT}" -- $<TARGET_FILE:difftest> --mode selfcheck --no-cache --jobs 8
    --out ${PROJECT_BINARY_DIR}/difftest/ctest_selfcheck match filter order_by cypherlogic)
set_tests_properties(difftest.selfcheck PROPERTIES LABELS "difftest;reference" TIMEOUT 900 SKIP_RETURN_CODE 77)

# e2e_fill: fills expected rows of .e2e files from the reference shell.
add_executable(e2e_fill e2e_fill.cpp)
target_link_libraries(e2e_fill PRIVATE creekdb_check)
creekdb_use_ref_corpus(e2e_fill)
