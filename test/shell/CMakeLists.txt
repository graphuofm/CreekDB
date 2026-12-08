# The `creekdb` shell (owner: parser).
creekdb_test(shell_printer_test printer_test.cpp)
target_link_libraries(shell_printer_test PRIVATE creekdb_shell_lib)
creekdb_test(shell_test shell_test.cpp)
target_link_libraries(shell_test PRIVATE creekdb_shell_lib)

# The binary through a pseudo-terminal.
creekdb_test(shell_interactive_test interactive_test.cpp)
target_compile_definitions(shell_interactive_test PRIVATE CREEKDB_SHELL_PATH="$<TARGET_FILE:creekdb_shell>")
target_link_libraries(shell_interactive_test PRIVATE util)
add_dependencies(shell_interactive_test creekdb_shell)

# The binary in scripts: -c, stdin, exit status.
set(CREEKDB_SHELL_TEST_ARGS --gpu-memory 1GiB --mode csv)
add_test(NAME shell.command
    COMMAND creekdb_shell ${CREEKDB_SHELL_TEST_ARGS} -c "UNWIND [1, 2] AS x RETURN x * 10 AS y")
set_tests_properties(shell.command PROPERTIES PASS_REGULAR_EXPRESSION "^y\n10\n20\n$")
add_test(NAME shell.stdin
    COMMAND sh -c "printf 'CREATE NODE TABLE T(id INT64 PRIMARY KEY);\\nCREATE (:T {id: 7});\\nMATCH (t:T)\\nRETURN t.id AS id;\\n' | $<TARGET_FILE:creekdb_shell> --gpu-memory 1GiB --mode tsv")
set_tests_properties(shell.stdin PROPERTIES PASS_REGULAR_EXPRESSION "id\n7\n")
add_test(NAME shell.failing_statement_exit_status
    COMMAND creekdb_shell ${CREEKDB_SHELL_TEST_ARGS} -c "RETURN missing_variable")
set_tests_properties(shell.failing_statement_exit_status PROPERTIES WILL_FAIL TRUE)
add_test(NAME shell.usage_error COMMAND creekdb_shell --no-such-option)
set_tests_properties(shell.usage_error PROPERTIES WILL_FAIL TRUE)
# A wrong option gets one line and a pointer to --help, not the whole option list.
add_test(NAME shell.usage_error_is_short COMMAND creekdb_shell --no-such-option)
set_tests_properties(shell.usage_error_is_short PROPERTIES
    PASS_REGULAR_EXPRESSION "unknown option --no-such-option\nTry 'creekdb --help'"
    FAIL_REGULAR_EXPRESSION "Options:")
