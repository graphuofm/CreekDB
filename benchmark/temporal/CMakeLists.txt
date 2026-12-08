# The temporal benchmarks (guide/06 BM-20..22, guide/10 BM-T). tbench.cpp describes the driver and its options.
add_executable(tgen tgen.cpp)

# COST baseline: single-threaded, tuned for this machine.
add_library(tb_cost STATIC cost.cpp)
target_compile_options(tb_cost PRIVATE -O3 -march=native)

add_executable(tbench tbench.cpp tb_common.cpp bm_paths.cpp bm_cypher.cpp bm_sampling.cpp bm_misc.cpp)
target_include_directories(tbench PRIVATE ${PROJECT_SOURCE_DIR}/src)
target_link_libraries(tbench PRIVATE tb_cost creekdb_check_engine creekdb_check creekdb)
creekdb_use_ref_corpus(tbench)
target_compile_definitions(tbench PRIVATE
    CREEKDB_SOURCE_DIR="${PROJECT_SOURCE_DIR}"
    CREEKDB_ISSUE_LEDGER_PATH="${CREEKDB_ISSUE_LEDGER_PATH}")
