# creekdb_check: result normalization and comparison, the Kuzu shell driver, parsers for Kuzu's .test
# files and our .e2e files. Needs only the common part of the library (Value, LogicalType).
add_library(creekdb_check STATIC
    cell.cpp
    e2e_file.cpp
    kuzu_shell.cpp
    kuzu_test_file.cpp
    process.cpp
    result.cpp)
target_include_directories(creekdb_check PUBLIC ${CMAKE_CURRENT_SOURCE_DIR} ${PROJECT_SOURCE_DIR}/src)
target_link_libraries(creekdb_check PUBLIC creekdb)

# The engine side (client API sessions).
if(CREEKDB_ENGINE_TESTS)
    add_library(creekdb_check_engine STATIC creekdb_session.cpp)
    target_link_libraries(creekdb_check_engine PUBLIC creekdb_check)
endif()

creekdb_test(check_test test/cell_test.cpp test/files_test.cpp test/shell_test.cpp)
target_link_libraries(check_test PRIVATE creekdb_check)
creekdb_use_ref_corpus(check_test)
