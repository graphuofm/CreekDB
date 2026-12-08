# An external project that uses an installed creekdb, as a user's would.
cmake_minimum_required(VERSION 3.26)
project(creekdb_consumer LANGUAGES C CXX)

if(DEFINED CREEKDB_REQUIRE_VERSION)
    find_package(creekdb ${CREEKDB_REQUIRE_VERSION} REQUIRED)
else()
    find_package(creekdb REQUIRED)
endif()
if(DEFINED CREEKDB_EXPECTED_VERSION AND NOT creekdb_VERSION VERSION_EQUAL CREEKDB_EXPECTED_VERSION)
    message(FATAL_ERROR "found creekdb ${creekdb_VERSION}, expected ${CREEKDB_EXPECTED_VERSION}")
endif()

add_executable(consumer_cpp consumer.cpp)
target_link_libraries(consumer_cpp PRIVATE creekdb::creekdb)

add_executable(consumer_c consumer.c)
set_target_properties(consumer_c PROPERTIES C_STANDARD 99 C_STANDARD_REQUIRED ON C_EXTENSIONS OFF)
target_compile_options(consumer_c PRIVATE -Wall -Wextra -pedantic -Werror)
target_link_libraries(consumer_c PRIVATE creekdb::creekdb)
