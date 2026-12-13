# AP-07: what `cmake --install` puts where, and the package external projects find with
# find_package(creekdb). The test is test/install/.
include(CMakePackageConfigHelpers)

install(TARGETS creekdb EXPORT creekdbTargets
    LIBRARY DESTINATION ${CMAKE_INSTALL_LIBDIR})
install(TARGETS creekdb_shell RUNTIME DESTINATION ${CMAKE_INSTALL_BINDIR})
# The plug-ins next to libcreekdb, where the loader looks (src/plugins/loader.h). Not the cuGraph one, which only
# the comparison tests use.
set(CREEKDB_PLUGIN_TARGETS creekdb_cuvs creekdb_duckdb creekdb_sqlite creekdb_postgres creekdb_httpfs creekdb_llm)
set(creekdbCuvsInstalled "\"${CMAKE_INSTALL_LIBDIR}/$<TARGET_FILE_NAME:creekdb_cuvs>\"")
if(NOT TARGET creekdb_cuvs) # optional (CREEKDB_BUILD_CUVS)
    list(REMOVE_ITEM CREEKDB_PLUGIN_TARGETS creekdb_cuvs)
    set(creekdbCuvsInstalled "")
endif()
install(TARGETS ${CREEKDB_PLUGIN_TARGETS} LIBRARY DESTINATION ${CMAKE_INSTALL_LIBDIR})
# A-4: the linker flags of the build (scripts/build.sh, and the conda compiler by itself) put the build
# env's lib directory first in the RPATH, also of the relinked files; what is installed keeps only
# the entries chosen in the top-level CMakeLists.txt.
install(CODE "
    foreach(installed \"${CMAKE_INSTALL_LIBDIR}/$<TARGET_FILE_NAME:creekdb>\" \"${CMAKE_INSTALL_BINDIR}/$<TARGET_FILE_NAME:creekdb_shell>\"
            ${creekdbCuvsInstalled}
            \"${CMAKE_INSTALL_LIBDIR}/$<TARGET_FILE_NAME:creekdb_duckdb>\" \"${CMAKE_INSTALL_LIBDIR}/$<TARGET_FILE_NAME:creekdb_sqlite>\"
            \"${CMAKE_INSTALL_LIBDIR}/$<TARGET_FILE_NAME:creekdb_postgres>\" \"${CMAKE_INSTALL_LIBDIR}/$<TARGET_FILE_NAME:creekdb_httpfs>\"
            \"${CMAKE_INSTALL_LIBDIR}/$<TARGET_FILE_NAME:creekdb_llm>\")
        file(RPATH_SET FILE \"\$ENV{DESTDIR}\${CMAKE_INSTALL_PREFIX}/\${installed}\" NEW_RPATH \"${CREEKDB_INSTALL_RPATH}\")
    endforeach()
")
install(DIRECTORY ${PROJECT_SOURCE_DIR}/include/creekdb DESTINATION ${CMAKE_INSTALL_INCLUDEDIR}
    FILES_MATCHING PATTERN "*.h")
install(FILES ${PROJECT_SOURCE_DIR}/CHANGELOG.md
    DESTINATION ${CMAKE_INSTALL_DATADIR}/doc/creekdb)
install(DIRECTORY ${PROJECT_SOURCE_DIR}/docs/ DESTINATION ${CMAKE_INSTALL_DATADIR}/doc/creekdb
    FILES_MATCHING PATTERN "*.md")

# Where libcreekdb's dependencies were when it was built: a program linking the installed libcreekdb needs
# them at link time too (a linker built for conda does not follow rpaths), and it needs the same
# libstdc++ at run time as libcudf, one that may be newer than the system's.
set(CREEKDB_DEPENDENCY_TARGETS cudf::cudf rmm::rmm
    CUDA::cudart CUDA::nvrtc)
set(CREEKDB_DEPENDENCY_LIBRARY_DIRS "")
foreach(dependency ${CREEKDB_DEPENDENCY_TARGETS})
    if(TARGET ${dependency})
        get_target_property(type ${dependency} TYPE)
        if(NOT type STREQUAL "INTERFACE_LIBRARY")
            get_target_property(location ${dependency} LOCATION)
            if(location)
                get_filename_component(directory ${location} DIRECTORY)
                list(APPEND CREEKDB_DEPENDENCY_LIBRARY_DIRS ${directory})
            endif()
        endif()
    endif()
endforeach()
list(REMOVE_DUPLICATES CREEKDB_DEPENDENCY_LIBRARY_DIRS)

set(CREEKDB_PACKAGE_DIR ${CMAKE_INSTALL_LIBDIR}/cmake/creekdb)
install(EXPORT creekdbTargets NAMESPACE creekdb:: DESTINATION ${CREEKDB_PACKAGE_DIR})
configure_package_config_file(creekdbConfig.cmake.in ${CMAKE_CURRENT_BINARY_DIR}/creekdbConfig.cmake
    INSTALL_DESTINATION ${CREEKDB_PACKAGE_DIR}
    PATH_VARS CMAKE_INSTALL_LIBDIR)
# Before 1.0 only the same minor release is compatible, see docs/versioning.md.
if(PROJECT_VERSION_MAJOR EQUAL 0)
    set(CREEKDB_PACKAGE_COMPATIBILITY SameMinorVersion)
else()
    set(CREEKDB_PACKAGE_COMPATIBILITY SameMajorVersion)
endif()
write_basic_package_version_file(${CMAKE_CURRENT_BINARY_DIR}/creekdbConfigVersion.cmake
    VERSION ${PROJECT_VERSION} COMPATIBILITY ${CREEKDB_PACKAGE_COMPATIBILITY})
install(FILES ${CMAKE_CURRENT_BINARY_DIR}/creekdbConfig.cmake ${CMAKE_CURRENT_BINARY_DIR}/creekdbConfigVersion.cmake
    DESTINATION ${CREEKDB_PACKAGE_DIR})
