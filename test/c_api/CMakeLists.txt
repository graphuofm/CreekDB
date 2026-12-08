# The C API, include/creekdb/creekdb_c.h (owner: parser).
creekdb_test(c_api_test c_api_test.cpp)
creekdb_test(c_api_restricted_test c_api_restricted_test.cpp)

# A C program: the header must compile as strict C99.
add_executable(c_api_c_test c_api_c_test.c)
# Linked by the C++ driver: libcreekdb needs the C++ runtime.
set_target_properties(c_api_c_test PROPERTIES C_STANDARD 99 C_STANDARD_REQUIRED ON C_EXTENSIONS OFF
    LINKER_LANGUAGE CXX)
target_compile_options(c_api_c_test PRIVATE -Wall -Wextra -pedantic -Werror)
target_link_libraries(c_api_c_test PRIVATE creekdb)
add_test(NAME c_api.c_program COMMAND c_api_c_test)

# AP-04, AP-20: what a program built against an earlier version can call. A symbol in the list that the
# library no longer exports breaks old programs; a new symbol is added to the list in the same commit.
add_test(NAME c_api.abi_symbols
    COMMAND ${CMAKE_CURRENT_SOURCE_DIR}/check_abi_symbols.sh $<TARGET_FILE:creekdb> ${CMAKE_CURRENT_SOURCE_DIR}/abi_symbols.txt)
set_tests_properties(c_api.abi_symbols PROPERTIES PASS_REGULAR_EXPRESSION "abi symbols ok")

# The restricted mode's allow-list of table functions and deny-list of scalar functions, pinned.
creekdb_test(restricted_registry_test restricted_registry_test.cpp)
target_compile_definitions(restricted_registry_test PRIVATE
    CREEKDB_RESTRICTED_TABLE_FUNCTIONS="${CMAKE_CURRENT_SOURCE_DIR}/restricted_table_functions.txt"
    CREEKDB_RESTRICTED_SCALARS="${CMAKE_CURRENT_SOURCE_DIR}/restricted_scalars.txt")
