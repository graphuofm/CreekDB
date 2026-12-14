cmake_minimum_required(VERSION 3.26)
# AP-25: there is no CUDA in a browser.
if(EMSCRIPTEN OR CMAKE_TOOLCHAIN_FILE MATCHES "Emscripten")
    message(FATAL_ERROR "WebAssembly is not supported: CreekDB runs on an NVIDIA GPU through CUDA. See docs/platforms.md.")
endif()
# Must be set before project(): enabling CUDA defines a default (sm_52) otherwise.
# guide D10: sm_70 (Volta) is the minimum, as for RAPIDS; Pascal and older cannot run RAPIDS.
# The default is machine code for every architecture from Volta to Hopper, plus PTX of compute_90
# that the driver compiles at load on newer GPUs (Blackwell; nvcc 12.6 has no sm_100 target).
# CMAKE_CUDA_ARCHITECTURES=release asks for this list explicitly (scripts/build.sh CUDA_ARCH=release);
# development builds pass one architecture (scripts/build.sh: 86, this machine).
set(CREEKDB_RELEASE_CUDA_ARCHITECTURES 70-real 75-real 80-real 86-real 89-real 90)
# The self-contained build (CREEKDB_STATIC_DEPS below, CUDA 12.9) has machine code for Blackwell too, sm_100
# and sm_120, and its PTX is compute_120; no sm_89 (Ada runs the sm_86 code, as in RAPIDS' own builds).
# The same list as scripts/build_static_deps.sh gives libcudf.
if(CREEKDB_STATIC_DEPS)
    set(CREEKDB_RELEASE_CUDA_ARCHITECTURES 70-real 75-real 80-real 86-real 90-real 100-real 120)
endif()
if(NOT DEFINED CMAKE_CUDA_ARCHITECTURES OR CMAKE_CUDA_ARCHITECTURES STREQUAL "release")
    set(CMAKE_CUDA_ARCHITECTURES ${CREEKDB_RELEASE_CUDA_ARCHITECTURES})
endif()
# AP-07: the version is written in one place, the public header.
file(STRINGS include/creekdb/version.h CREEKDB_VERSION_LINE REGEX "^#define CREEKDB_VERSION \"")
string(REGEX MATCH "[0-9]+\\.[0-9]+\\.[0-9]+" CREEKDB_VERSION_TEXT "${CREEKDB_VERSION_LINE}")
project(creekdb VERSION ${CREEKDB_VERSION_TEXT} LANGUAGES C CXX CUDA)
set_property(DIRECTORY APPEND PROPERTY CMAKE_CONFIGURE_DEPENDS include/creekdb/version.h)
# Six architectures make a fat binary several times the size of one; compress all of it (the
# driver unpacks the one it loads).
option(CREEKDB_COMPRESS_FATBIN "Compress all device code in the fat binaries (-Xfatbin=-compress-all)" ON)
if(CREEKDB_COMPRESS_FATBIN)
    string(APPEND CMAKE_CUDA_FLAGS " -Xfatbin=-compress-all")
endif()

set(CMAKE_CXX_STANDARD 20)
set(CMAKE_CXX_STANDARD_REQUIRED ON)
set(CMAKE_CUDA_STANDARD 20)
set(CMAKE_CUDA_STANDARD_REQUIRED ON)
set(CMAKE_POSITION_INDEPENDENT_CODE ON)
set(CMAKE_EXPORT_COMPILE_COMMANDS ON)
include(GNUInstallDirs)
# Security review 2026-11-17, A-1 and A-4. An installed program or library looks for what it links
# next to itself and in ../lib, nowhere else: no directory of the machine it was built on (whoever
# can write that path would supply libcudf to every user of the installed tree). libcudf, libcugraph
# and the CUDA libraries must be on the loader's path (LD_LIBRARY_PATH, ld.so.conf, an activated
# conda env) or installed next to libcreekdb; CREEKDB_INSTALL_RPATH_EXTRA adds directories for a private
# installation. cmake/CMakeLists.txt removes the entry the conda toolchain adds on its own.
set(CREEKDB_INSTALL_RPATH_EXTRA "" CACHE STRING "More RPATH entries (separated by :) for installed files")
set(CMAKE_INSTALL_RPATH_USE_LINK_PATH OFF)
set(CREEKDB_INSTALL_RPATH "$ORIGIN:$ORIGIN/../${CMAKE_INSTALL_LIBDIR}")
if(CREEKDB_INSTALL_RPATH_EXTRA)
    string(APPEND CREEKDB_INSTALL_RPATH ":${CREEKDB_INSTALL_RPATH_EXTRA}")
endif()
set(CMAKE_INSTALL_RPATH "${CREEKDB_INSTALL_RPATH}")
# CMake's default is to edit the RPATH in place on install, for which it pads the build tree's RPATH
# with ':' to the length of the installed one. An empty entry means the current directory: the
# build-tree shell loaded libm.so.6 from wherever it was started. So the two installed targets are
# linked with their final RPATH from the start (creekdb_build_tree_rpath below, called where they are
# defined), and cmake/CMakeLists.txt sets the installed value after copying.
function(creekdb_build_tree_rpath target)
    # ARGN: what the target needs in the build tree beyond the installed entries.
    set(rpath "${CREEKDB_INSTALL_RPATH}")
    foreach(extra ${ARGN})
        string(APPEND rpath ":${extra}")
    endforeach()
    set_target_properties(${target} PROPERTIES BUILD_WITH_INSTALL_RPATH ON INSTALL_RPATH "${rpath}")
endfunction()
if(NOT CMAKE_BUILD_TYPE)
    set(CMAKE_BUILD_TYPE Release)
endif()

# AP-18: a wheel or conda package holds the library and the Python package only.
option(CREEKDB_PACKAGE_ONLY "Build only libcreekdb and the Python binding, without tests and tools" OFF)

# slim: the self-contained release library. scripts/build_static_deps.sh builds libcudf and what it needs
# as static libraries; with CMAKE_PREFIX_PATH at its prefix, libcreekdb links them, the CUDA runtime, NVRTC
# and libstdc++ statically and needs nothing but glibc and the NVIDIA driver at run time (docs/install.md).
# cuGraph and cuVS are not built: their plug-ins, and the tests and tools that link them, are left out.
option(CREEKDB_STATIC_DEPS "Link libcudf, RMM, kvikio, nvCOMP, the CUDA runtime, NVRTC and libstdc++ statically" OFF)

find_package(CUDAToolkit 12 REQUIRED)
find_package(rmm REQUIRED)
find_package(cudf REQUIRED)
if(CREEKDB_STATIC_DEPS)
    get_target_property(creekdbCudfType cudf::cudf TYPE)
    if(NOT creekdbCudfType STREQUAL "STATIC_LIBRARY")
        message(FATAL_ERROR "CREEKDB_STATIC_DEPS: found a shared libcudf (${cudf_DIR}); put the prefix of "
            "scripts/build_static_deps.sh first in CMAKE_PREFIX_PATH")
    endif()
    # No plug-in linking RAPIDS' shared libraries next to the self-contained engine.
    set(CREEKDB_BUILD_CUVS OFF CACHE BOOL "" FORCE)
    set(CREEKDB_BUILD_CUGRAPH OFF CACHE BOOL "" FORCE)
endif()
# cuVS: optional. Exact vector search is our own kernel (src/graph/own_knn.cu); the libcreekdb_cuvs plug-in adds
# only CAGRA, the approximate index for tables above VectorIndexOptions::exactThreshold. Built when libcuvs is
# found.
find_package(cuvs QUIET)
option(CREEKDB_BUILD_CUVS "Build the cuVS plug-in (CAGRA for large vector indexes; needs libcuvs)" ${cuvs_FOUND})
if(CREEKDB_BUILD_CUVS AND NOT cuvs_FOUND)
    find_package(cuvs REQUIRED)
endif()
# cuGraph: no query uses it (every graph algorithm is our own kernel, src/graph/own_*.cu). Only the comparison
# tests (own_algorithms_test, own_graph2_test, graph_test's cugraph_bridge_test, ml_test's sampling_test) and
# benchmark/cugraph_baseline use it, through the libcreekdb_cugraph plug-in or directly; none of that is
# installed. Built when libcugraph is found (conda install libcugraph=26.10, conda/environment-compare.yml).
if(CREEKDB_PACKAGE_ONLY)
    set(creekdbCugraphDefault OFF)
else()
    find_package(cugraph QUIET)
    set(creekdbCugraphDefault ${cugraph_FOUND})
endif()
option(CREEKDB_BUILD_CUGRAPH "Build the cuGraph plug-in and the tests that compare with cuGraph (needs libcugraph)"
    ${creekdbCugraphDefault})
if(CREEKDB_BUILD_CUGRAPH AND NOT cugraph_FOUND)
    find_package(cugraph REQUIRED)
endif()
if(NOT CREEKDB_PACKAGE_ONLY)
    find_package(GTest REQUIRED)
endif()

# All checkouts (the module worktrees too) append to one issue ledger; see src/common/issue_ledger.h.
# Default: issues/ledger.jsonl of the main checkout (the one that holds .git; a worktree finds it
# through git), if that checkout has an issues/ directory; otherwise empty, which records nothing.
set(creekdbLedgerDefault "")
find_package(Git QUIET)
if(GIT_FOUND)
    execute_process(COMMAND "${GIT_EXECUTABLE}" rev-parse --git-common-dir
        WORKING_DIRECTORY "${PROJECT_SOURCE_DIR}" OUTPUT_VARIABLE creekdbGitCommon
        OUTPUT_STRIP_TRAILING_WHITESPACE ERROR_QUIET RESULT_VARIABLE creekdbGitResult)
    if(creekdbGitResult EQUAL 0 AND NOT creekdbGitCommon STREQUAL "")
        get_filename_component(creekdbGitCommon "${creekdbGitCommon}" ABSOLUTE BASE_DIR "${PROJECT_SOURCE_DIR}")
        get_filename_component(creekdbMainCheckout "${creekdbGitCommon}" DIRECTORY)
        if(IS_DIRECTORY "${creekdbMainCheckout}/issues")
            set(creekdbLedgerDefault "${creekdbMainCheckout}/issues/ledger.jsonl")
        endif()
    endif()
endif()
set(CREEKDB_ISSUE_LEDGER_PATH "${creekdbLedgerDefault}" CACHE FILEPATH
    "Issue ledger that tests append to (empty: no ledger)")

# The reference corpus: what tests, tools and benchmarks read from outside the repository, all in
# one directory: kuzu-ref/ (the reference shell), ladybug/ (LadybugDB checkout: test/test_files and
# dataset/) and bench_data/. Default: $CREEKDB_REF_CORPUS at configure time, else the first of the
# directory above the checkout and the one above that (worktrees in <dir>/wt/<branch>) that holds
# one of them. At run time $CREEKDB_REF_CORPUS points the tests elsewhere (test/support/ref_corpus.h);
# tests that need a part that is not there skip.
if(NOT "$ENV{CREEKDB_REF_CORPUS}" STREQUAL "")
    set(creekdbRefDefault "$ENV{CREEKDB_REF_CORPUS}")
else()
    get_filename_component(creekdbRefDefault "${PROJECT_SOURCE_DIR}/.." ABSOLUTE)
    foreach(candidate "${PROJECT_SOURCE_DIR}/.." "${PROJECT_SOURCE_DIR}/../..")
        get_filename_component(candidate "${candidate}" ABSOLUTE)
        if(EXISTS "${candidate}/ladybug" OR EXISTS "${candidate}/kuzu-ref" OR EXISTS "${candidate}/bench_data")
            set(creekdbRefDefault "${candidate}")
            break()
        endif()
    endforeach()
endif()
set(CREEKDB_REF_CORPUS "${creekdbRefDefault}" CACHE PATH
    "Directory with kuzu-ref/, ladybug/ and bench_data/ (data from outside the repository)")
set(CREEKDB_KUZU_SHELL "${CREEKDB_REF_CORPUS}/kuzu-ref/build/tools/shell/kuzu" CACHE FILEPATH
    "Reference shell (Kuzu 0.11.3) used by difftest and the benchmarks")
set(CREEKDB_LADYBUG_ROOT "${CREEKDB_REF_CORPUS}/ladybug" CACHE PATH
    "LadybugDB checkout whose test/test_files and dataset/ are used as corpus and data")
set(CREEKDB_BENCH_DATA "${CREEKDB_REF_CORPUS}/bench_data" CACHE PATH
    "Benchmark data (benchmark/prepare_data.sh)")
# Gives a target test/support/ref_corpus.h and the defaults it needs.
function(creekdb_use_ref_corpus target)
    target_include_directories(${target} PRIVATE ${PROJECT_SOURCE_DIR}/test/support)
    target_compile_definitions(${target} PRIVATE
        CREEKDB_KUZU_SHELL="${CREEKDB_KUZU_SHELL}"
        CREEKDB_LADYBUG_ROOT="${CREEKDB_LADYBUG_ROOT}"
        CREEKDB_BENCH_DATA="${CREEKDB_BENCH_DATA}")
endfunction()

# Security review 2026-11-17 (API part): hardening of everything this project builds. Stack
# protector, checked libc calls (needs optimisation, so not in Debug), libstdc++ bounds assertions
# (operator[] of vector, string, span and the like abort instead of reading out of bounds), no
# lazy binding and a read-only GOT, position-independent executables.
option(CREEKDB_HARDENING "Build with stack protector, _FORTIFY_SOURCE, libstdc++ assertions, full RELRO and PIE" ON)
if(CREEKDB_HARDENING)
    include(CheckPIESupported)
    check_pie_supported(OUTPUT_VARIABLE CREEKDB_PIE_OUTPUT LANGUAGES C CXX)
    add_compile_options(
        "$<$<COMPILE_LANGUAGE:C,CXX>:-fstack-protector-strong;-D_GLIBCXX_ASSERTIONS>"
        "$<$<AND:$<COMPILE_LANGUAGE:C,CXX>,$<NOT:$<CONFIG:Debug>>>:-U_FORTIFY_SOURCE;-D_FORTIFY_SOURCE=2>"
        # nvcc: the same for the host part of .cu files.
        "$<$<COMPILE_LANGUAGE:CUDA>:-Xcompiler=-fstack-protector-strong;-D_GLIBCXX_ASSERTIONS>"
        "$<$<AND:$<COMPILE_LANGUAGE:CUDA>,$<NOT:$<CONFIG:Debug>>>:-U_FORTIFY_SOURCE;-D_FORTIFY_SOURCE=2>")
    add_link_options(-Wl,-z,relro -Wl,-z,now -Wl,-z,noexecstack)
endif()

add_compile_options(
    "$<$<COMPILE_LANGUAGE:CXX>:-Wall;-Wextra>"
    "$<$<COMPILE_LANGUAGE:CUDA>:--expt-relaxed-constexpr;--extended-lambda;-Xcompiler=-Wall,-Wextra>")

add_library(creekdb SHARED)
# Before 1.0 a minor release may break the ABI, so it is part of the soname; see docs/versioning.md.
if(PROJECT_VERSION_MAJOR EQUAL 0)
    set(CREEKDB_SOVERSION 0.${PROJECT_VERSION_MINOR})
else()
    set(CREEKDB_SOVERSION ${PROJECT_VERSION_MAJOR})
endif()
set_target_properties(creekdb PROPERTIES VERSION ${PROJECT_VERSION} SOVERSION ${CREEKDB_SOVERSION})
creekdb_build_tree_rpath(creekdb)
target_compile_features(creekdb PUBLIC cxx_std_20)
target_include_directories(creekdb
    PUBLIC $<BUILD_INTERFACE:${PROJECT_SOURCE_DIR}/include> $<INSTALL_INTERFACE:${CMAKE_INSTALL_INCLUDEDIR}>
    PRIVATE ${PROJECT_SOURCE_DIR}/src)
# Public headers name cudf::table and RMM types. What else libcreekdb links is its own business: PUBLIC
# only inside this build (the conda linker does not resolve libraries through libcreekdb's RPATH).
# cuGraph and cuVS are not linked: src/plugins/ builds libcreekdb_cuvs (and, for the comparison tests only,
# libcreekdb_cugraph), which libcreekdb loads on first use, so the base library runs without them installed.
if(CREEKDB_STATIC_DEPS)
    # All of it inside libcreekdb, and none of it exported (--exclude-libs for the archives, the version
    # script below for what our own objects instantiate), so a process that also loads RAPIDS' or the
    # system's libstdc++, libcudart or librmm sees no clash. What links
    # libcreekdb in this build (tests, shell) links the static libraries itself if it calls them directly.
    target_link_libraries(creekdb PUBLIC cudf::cudf rmm::rmm CUDA::cudart_static)
    # --gc-sections drops the functions of the archives' objects that nothing calls (libcudf is built with
    # function sections, scripts/build_static_deps.sh). libgcc stays the shared libgcc_s.so.1, which every
    # Linux has: one unwinder for the whole process. With a second, static one inside libcreekdb, an
    # exception thrown in libcreekdb and caught in the program aborts in _Unwind_SetGR (the program's
    # personality routine calls the shared unwinder with the static one's context; seen in expression_test).
    # -Bsymbolic-functions: libcreekdb's calls to functions it defines (the std:: templates it instantiates
    # among them) stay inside it, so a program's or another library's copy of std::call_once & co. never
    # runs against libcreekdb's own libstdc++ state (seen: SIGSEGV in std::promise::set_value of a kvikio
    # thread when expression_e2e_test's instantiation won).
    target_link_options(creekdb PRIVATE -static-libstdc++ -Wl,--exclude-libs,ALL -Wl,--gc-sections
        -Wl,-Bsymbolic-functions)
    # Exports: the C API and creekdb:: only (src/libcreekdb_static.map). Without it libcreekdb exported ~9,700
    # symbols, std::, thrust, cudf and rmm instantiations among them (2,681 of them GNU_UNIQUE), which a C++
    # library loaded later into the global scope could bind to.
    target_link_options(creekdb PRIVATE "-Wl,--version-script=${PROJECT_SOURCE_DIR}/src/libcreekdb_static.map")
    set_property(TARGET creekdb APPEND PROPERTY LINK_DEPENDS "${PROJECT_SOURCE_DIR}/src/libcreekdb_static.map")
    # The plug-in loader opens no RAPIDS plug-in (src/plugins/loader.cpp); tests see the definition too.
    target_compile_definitions(creekdb PUBLIC $<BUILD_INTERFACE:CREEKDB_SELF_CONTAINED>)
else()
    target_link_libraries(creekdb PUBLIC cudf::cudf rmm::rmm CUDA::cudart)
endif()
# Per-thread default stream for every source of libcreekdb and of what links it in this build (tests, shell,
# connector plug-ins): the CUDA runtime calls without a stream
# then do not serialise with other threads' work.
target_compile_definitions(creekdb PUBLIC $<BUILD_INTERFACE:CUDA_API_PER_THREAD_DEFAULT_STREAM>)
add_subdirectory(src)

if(CREEKDB_PACKAGE_ONLY)
    include(tools/python/package.cmake)
    add_subdirectory(tools/python)
    return()
endif()

enable_testing()
add_subdirectory(test)
if(CREEKDB_STATIC_DEPS)
    # The shell, the tests (but test/install), the benchmark tools and creek; no Python binding (it is
    # packaged against RAPIDS' wheels) and no install rules (cmake/, which export the shared dependencies).
    add_subdirectory(tools/shell)
    add_subdirectory(benchmark)
    option(CREEKDB_BUILD_PG "Build the creek PostgreSQL extension (needs pg_config, see pg/CMakeLists.txt)" OFF)
    if(CREEKDB_BUILD_PG)
        add_subdirectory(pg)
    endif()
    return()
endif()
add_subdirectory(tools)
add_subdirectory(test/docs)
add_subdirectory(benchmark)
add_subdirectory(cmake)
# creek: the PostgreSQL extension (pg/). Off by default: the default build needs no PostgreSQL.
option(CREEKDB_BUILD_PG "Build the creek PostgreSQL extension (needs pg_config, see pg/CMakeLists.txt)" OFF)
if(CREEKDB_BUILD_PG)
    add_subdirectory(pg)
endif()
