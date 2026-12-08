# memaudit: GPU memory audit probes (guide/15 section 4.5). Plain executables, one process per
# measurement; not registered with ctest (they take minutes and measure, they do not assert).
#   build/release/test/memaudit/memprobe <mode> ...   (see memprobe.cpp)
add_executable(memprobe memprobe.cpp)
target_include_directories(memprobe PRIVATE ${PROJECT_SOURCE_DIR}/src)
target_link_libraries(memprobe PRIVATE creekdb dl)
target_compile_options(memprobe PRIVATE -Wno-unused-parameter)

# Stream-ordered frees across host threads (see streamrace.cu).
add_executable(streamrace streamrace.cu)
target_include_directories(streamrace PRIVATE ${PROJECT_SOURCE_DIR}/src)
target_link_libraries(streamrace PRIVATE creekdb)

# Reproduction of audit C-1 (a pinned topology moved); passes since the fix.
add_executable(repro_topology_pin repro_topology_pin.cpp)
target_include_directories(repro_topology_pin PRIVATE ${PROJECT_SOURCE_DIR}/src)
target_link_libraries(repro_topology_pin PRIVATE creekdb dl)
# What the engine does after a lost GPU context (ctxloss_probe.cpp). Needs gpu::injectContextLoss (branch cwrite,
# b596409): built only once src/common/gpu.h has it.
file(STRINGS ${PROJECT_SOURCE_DIR}/src/common/gpu.h MEMAUDIT_HAS_CONTEXT_LOSS_HOOK REGEX "injectContextLoss")
if(MEMAUDIT_HAS_CONTEXT_LOSS_HOOK)
    add_executable(ctxloss_probe ctxloss_probe.cpp throw_trace.c)
    target_include_directories(ctxloss_probe PRIVATE ${PROJECT_SOURCE_DIR}/src)
    target_link_libraries(ctxloss_probe PRIVATE creekdb dl)
    target_link_options(ctxloss_probe PRIVATE -rdynamic)
endif()

# Audit C-3: the NVML watch loop against a stand-in NVML that starts failing (fake_nvml.c). The stand-in is built as
# libnvidia-ml.so.1 in a directory of its own, which the test puts on the library path of a child process.
add_library(fake_nvml SHARED fake_nvml.c)
set_target_properties(fake_nvml PROPERTIES PREFIX "" OUTPUT_NAME "libnvidia-ml" SUFFIX ".so.1"
    LIBRARY_OUTPUT_DIRECTORY ${CMAKE_CURRENT_BINARY_DIR}/fakenvml)
creekdb_test(memaudit_test watch_test.cpp)
add_dependencies(memaudit_test fake_nvml)
target_compile_definitions(memaudit_test PRIVATE CREEKDB_FAKE_NVML_DIR="${CMAKE_CURRENT_BINARY_DIR}/fakenvml")
