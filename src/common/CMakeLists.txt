target_sources(creekdb PRIVATE
    cuda_driver.cpp
    cudf_types.cpp
    datetime.cpp
    exception.cpp
    fast_column.cu
    gpu.cpp
    gpu_fault.cu
    gpu_neighbours.cpp
    dedup_log.cpp
    redact.cpp
    issue_ledger.cpp
    limits.cpp
    log.cpp
    types.cpp
    value.cpp)

# AP-26: what the GPU check at open compares against. A CUDA binary for sm_XY needs at least that
# architecture (its PTX, compute_XY, too). The guide's floor, sm_70 (D10), is checked in gpu.cpp.
set(CREEKDB_BUILD_MIN_SM 999)
foreach(arch ${CMAKE_CUDA_ARCHITECTURES})
    string(REGEX MATCH "^[0-9]+" number "${arch}")
    if(number AND number LESS CREEKDB_BUILD_MIN_SM)
        set(CREEKDB_BUILD_MIN_SM ${number})
    endif()
endforeach()
if(CREEKDB_BUILD_MIN_SM EQUAL 999)
    set(CREEKDB_BUILD_MIN_SM 70)
endif()
set_source_files_properties(gpu.cpp TARGET_DIRECTORY creekdb PROPERTIES COMPILE_DEFINITIONS "CREEKDB_BUILD_MIN_SM=${CREEKDB_BUILD_MIN_SM}")
