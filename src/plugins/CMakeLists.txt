# Plug-ins (plugin_api.h): libcreekdb loads them on first use (loader.cpp), so the base library needs
# neither libcugraph nor libcuvs. They sit next to libcreekdb in the build tree and when installed.
target_sources(creekdb PRIVATE loader.cpp)
target_link_libraries(creekdb PRIVATE ${CMAKE_DL_LIBS})

function(creekdb_plugin target source)
    add_library(${target} SHARED ${source})
    target_include_directories(${target} PRIVATE ${PROJECT_SOURCE_DIR}/src ${PROJECT_SOURCE_DIR}/include)
    # One unversioned file: the loader checks that it comes from the same release.
    set_target_properties(${target} PROPERTIES LIBRARY_OUTPUT_DIRECTORY ${PROJECT_BINARY_DIR}
        CXX_VISIBILITY_PRESET hidden CUDA_VISIBILITY_PRESET hidden)
    target_link_libraries(${target} PRIVATE ${ARGN} rmm::rmm CUDA::cudart)
    target_compile_definitions(${target} PRIVATE CUDA_API_PER_THREAD_DEFAULT_STREAM) # as libcreekdb
    target_link_options(${target} PRIVATE -Wl,--as-needed)
    creekdb_build_tree_rpath(${target})
    # Building libcreekdb builds its plug-ins, so tests and the shell find them.
    add_dependencies(creekdb ${target})
endfunction()

# The cuGraph plug-in serves only the comparison tests (CREEKDB_BUILD_CUGRAPH, top-level CMakeLists.txt); no
# query loads it and it is not installed.
if(CREEKDB_BUILD_CUGRAPH)
    creekdb_plugin(creekdb_cugraph cugraph_plugin.cu cugraph::cugraph)
endif()
# Optional (CREEKDB_BUILD_CUVS): without it vector indexes are exact at every size.
if(CREEKDB_BUILD_CUVS)
    creekdb_plugin(creekdb_cuvs cuvs_plugin.cu cuvs::cuvs)
endif()
