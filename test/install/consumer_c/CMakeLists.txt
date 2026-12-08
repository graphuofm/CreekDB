# An external project in plain C: no C++ compiler enabled in the project at all.
cmake_minimum_required(VERSION 3.26)
project(creekdb_consumer_c LANGUAGES C)
find_package(creekdb REQUIRED)
add_executable(consumer_only_c consumer.c)
target_link_libraries(consumer_only_c PRIVATE creekdb::creekdb)
