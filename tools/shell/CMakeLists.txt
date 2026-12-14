# The `creekdb` command-line client (owner: parser). The logic lives in creekdb_shell_lib so that
# test/shell can drive it.
add_library(creekdb_shell_lib STATIC
    byte_size.cpp
    line_editor.cpp
    result_printer.cpp
    shell.cpp
    statement_splitter.cpp)
target_include_directories(creekdb_shell_lib PUBLIC ${CMAKE_CURRENT_SOURCE_DIR})
target_link_libraries(creekdb_shell_lib PUBLIC creekdb)

# Line editing and history through libedit when available, plain input otherwise.
# Not in the self-contained build: libedit is not part of glibc.
if(NOT CREEKDB_STATIC_DEPS)
    find_path(CREEKDB_LIBEDIT_INCLUDE_DIR histedit.h)
    find_library(CREEKDB_LIBEDIT_LIBRARY edit)
endif()
if(CREEKDB_LIBEDIT_INCLUDE_DIR AND CREEKDB_LIBEDIT_LIBRARY)
    target_compile_definitions(creekdb_shell_lib PRIVATE CREEKDB_HAVE_LIBEDIT)
    target_include_directories(creekdb_shell_lib PRIVATE ${CREEKDB_LIBEDIT_INCLUDE_DIR})
    target_link_libraries(creekdb_shell_lib PRIVATE ${CREEKDB_LIBEDIT_LIBRARY})
else()
    message(WARNING "libedit not found: the shell is built without line editing and history")
endif()

add_executable(creekdb_shell main.cpp)
set_target_properties(creekdb_shell PROPERTIES OUTPUT_NAME creekdb)
# A-1: no padded RPATH; in the build tree libcreekdb is in the top build directory (the entry is
# removed on install, cmake/CMakeLists.txt).
creekdb_build_tree_rpath(creekdb_shell "${PROJECT_BINARY_DIR}")
target_link_libraries(creekdb_shell PRIVATE creekdb_shell_lib)
if(CREEKDB_STATIC_DEPS)
    target_link_options(creekdb_shell PRIVATE -static-libstdc++) # libgcc_s stays shared, as for libcreekdb
endif()
add_dependencies(creekdb_shell creekdb_connectors) # the connector plug-ins next to libcreekdb
