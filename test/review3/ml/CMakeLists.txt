# Review 3 (2026-11-10), graph learning and GraphRAG (ML-01..06, RG-01..04): probes of the review's findings.
# Each test asserts what the code does today; a test named B_* documents a defect and flips when it is fixed.
# explore_probe.cpp only prints what the functions answer (no assertions).
creekdb_test(review3_ml_test explore_probe.cpp sampling_probe.cpp llm_probe.cpp ml_e2e_probe.cpp)
target_include_directories(review3_ml_test PRIVATE ${PROJECT_SOURCE_DIR}/test/ml ${PROJECT_SOURCE_DIR}/test/extension)
