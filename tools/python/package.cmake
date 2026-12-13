# AP-18: settings of a packaged build (CREEKDB_PACKAGE_ONLY), see tools/python/README.md.
#
# CREEKDB_PACKAGE_KIND = wheel: everything runs from RAPIDS' pip wheels, whose libraries `import creekdb` loads
#   by asking each package for its library (SONAMEs resolve to those already loaded). So: no RPATH into
#   the build env; the CUDA runtime linked statically, as RAPIDS' own wheels do. libstdc++ is shared and
#   ONE copy for libcreekdb, the Python module and every plug-in, which pass std::string, std::function,
#   shared_ptr and exceptions to each other: the build env's libstdc++ (manylinux allows no newer one from
#   the system), which build_wheel.sh puts into the creekdb wheel as libstdc++-creekdb.so.6 and points all of
#   them at. libgcc_s stays the system's: one unwinder for the exceptions that cross into and out of libcudf.
# CREEKDB_PACKAGE_KIND = conda: the env's lib directory has everything.
set(CREEKDB_PACKAGE_KIND "wheel" CACHE STRING "wheel or conda")
set_property(CACHE CREEKDB_PACKAGE_KIND PROPERTY STRINGS wheel conda)

# One file, not a versioned one with links, which a wheel would hold as copies.
set_property(TARGET creekdb PROPERTY VERSION)
set_property(TARGET creekdb PROPERTY SOVERSION)
# The plug-ins (src/plugins) are installed next to libcreekdb and linked the same way. Not the cuGraph one: only
# the comparison tests use it, and a packaged build does not make it (CREEKDB_BUILD_CUGRAPH is OFF).
set(CREEKDB_PACKAGED_LIBRARIES creekdb creekdb_cuvs creekdb_duckdb creekdb_sqlite creekdb_postgres creekdb_httpfs creekdb_llm)
if(NOT TARGET creekdb_cuvs) # optional (CREEKDB_BUILD_CUVS): exact vector search needs no plug-in
    list(REMOVE_ITEM CREEKDB_PACKAGED_LIBRARIES creekdb_cuvs)
endif()
if(CREEKDB_PACKAGE_KIND STREQUAL "wheel")
    # Also not the build env's lib, which the root CMakeLists gives installed programs.
    set(CMAKE_INSTALL_RPATH_USE_LINK_PATH OFF)
    foreach(target ${CREEKDB_PACKAGED_LIBRARIES})
        set_target_properties(${target} PROPERTIES INSTALL_RPATH "$ORIGIN"
            INSTALL_RPATH_USE_LINK_PATH OFF)
        foreach(property LINK_LIBRARIES INTERFACE_LINK_LIBRARIES)
            get_target_property(libraries ${target} ${property})
            if(libraries)
                list(TRANSFORM libraries REPLACE "^CUDA::cudart$" "CUDA::cudart_static")
                set_target_properties(${target} PROPERTIES ${property} "${libraries}")
            endif()
        endforeach()
        # --exclude-libs: what static archives bring (the CUDA runtime) stays private to each library.
        target_link_options(${target} PRIVATE -Wl,--as-needed -Wl,--exclude-libs,ALL)
    endforeach()
    set(CREEKDB_PYTHON_LINK_OPTIONS -Wl,--as-needed)
    set(CREEKDB_PYTHON_RPATH "$ORIGIN")
else()
    # site-packages/creekdb -> the env's lib.
    set(CMAKE_INSTALL_RPATH_USE_LINK_PATH OFF)
    foreach(target ${CREEKDB_PACKAGED_LIBRARIES})
        set_target_properties(${target} PROPERTIES
            INSTALL_RPATH "$ORIGIN:$ORIGIN/../../.." INSTALL_RPATH_USE_LINK_PATH OFF)
        target_link_options(${target} PRIVATE -Wl,--as-needed)
    endforeach()
    set(CREEKDB_PYTHON_LINK_OPTIONS -Wl,--as-needed)
    set(CREEKDB_PYTHON_RPATH "$ORIGIN:$ORIGIN/../../..")
endif()
