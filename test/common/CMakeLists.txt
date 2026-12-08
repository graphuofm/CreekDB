creekdb_test(common_test types_test.cpp value_test.cpp gpu_test.cpp fast_column_test.cpp issue_ledger_test.cpp redact_test.cpp)
# The static check for miscompiled deep call chains (scripts/check_device_calls.sh).
add_test(NAME DeviceCallCheck.FlagsOnlyTheSuspectKernel COMMAND bash -c
    "out=$(${CMAKE_SOURCE_DIR}/scripts/check_device_calls.sh --sass ${CMAKE_CURRENT_SOURCE_DIR}/data/device_calls.sass); [ $? = 1 ] && [ \"$(echo \"$out\" | wc -l)\" = 1 ] && echo \"$out\" | grep -q '^suspect_kernel'")
