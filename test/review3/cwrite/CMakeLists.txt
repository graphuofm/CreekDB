# Review 3 (2026-11-10), CPU write path and gpu::Thread (CW-01..06, EE-35): probes of the review's findings.
# Tests named A_* / C_* assert what the code does today for a defect and flip when it is fixed; the others are
# invariants that hold. Race probes print how often the anomaly was seen (RecordProperty) instead of failing.
creekdb_test(review3_cwrite_test cwrite_probe.cpp)
target_include_directories(review3_cwrite_test PRIVATE ${PROJECT_SOURCE_DIR}/test/query)
# One process per scenario that ends or hangs a process; not a test itself (process_probe.cpp runs it).
add_executable(review3_probe review3_probe.cpp)
target_include_directories(review3_probe PRIVATE ${PROJECT_SOURCE_DIR}/src)
target_link_libraries(review3_probe PRIVATE creekdb)
creekdb_test(review3_process_test process_probe.cpp)
add_dependencies(review3_process_test review3_probe)
target_compile_definitions(review3_process_test PRIVATE REVIEW3_PROBE="$<TARGET_FILE:review3_probe>")
