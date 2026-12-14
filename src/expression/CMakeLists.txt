target_sources(creekdb PRIVATE
    aggregate.cu
    cast.cu
    cast_extended.cu
    decimal.cu
    evaluator.cu
    expr.cpp
    function_registry.cpp
    fusion.cu
    nested_compare.cu
    nested_parse.cu
    udf.cpp
    value_conversion.cpp
    functions/arithmetic.cu
    functions/blob_functions.cu
    functions/builtin.cpp
    functions/cast_functions.cpp
    functions/datetime_functions.cu
    functions/graph_functions.cu
    functions/list_functions.cu
    functions/nested_functions.cu
    functions/sequence_functions.cu
    functions/string_functions.cu
    functions/utility.cu)
# EE-12, FN-UDF: NVRTC compiles fused expression kernels and CUDA user functions.
# PUBLIC: the conda linker does not search rpaths, so executables have to name them as well.
# Not CUDA::cuda_driver: libcuda.so.1 comes with the NVIDIA driver and is loaded at run time, see
# src/common/cuda_driver.h (AP-26).
if(CREEKDB_STATIC_DEPS)
    # NVRTC as static libraries: the compiler, its built-in headers and the PTX compiler it makes cubins with.
    target_link_libraries(creekdb PRIVATE CUDA::nvrtc_static CUDA::nvrtc_builtins_static CUDA::nvptxcompiler_static)
else()
    target_link_libraries(creekdb PUBLIC $<BUILD_INTERFACE:CUDA::nvrtc>)
endif()
