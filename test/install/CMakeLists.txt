# AP-07: `cmake --install` into a temporary prefix, then an external project outside this tree finds the
# package, compiles and links against it, and runs a query on the GPU.
add_test(NAME install.find_package
    COMMAND ${CMAKE_CURRENT_SOURCE_DIR}/run.sh ${PROJECT_BINARY_DIR} ${CMAKE_CURRENT_SOURCE_DIR}/consumer
        ${CMAKE_C_COMPILER} ${CMAKE_CXX_COMPILER} ${CMAKE_COMMAND} "${CMAKE_PREFIX_PATH}" ${PROJECT_VERSION})
set_tests_properties(install.find_package PROPERTIES TIMEOUT 900 LABELS "install"
    PASS_REGULAR_EXPRESSION "install test ok")
