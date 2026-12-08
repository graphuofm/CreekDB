#pragma once

// The reference corpus: data that tests, tools and benchmarks read from outside the repository.
// One directory holds all of it:
//   <corpus>/kuzu-ref/build/tools/shell/kuzu   the reference shell (Kuzu 0.11.3)
//   <corpus>/ladybug                           LadybugDB checkout: test/test_files, dataset/
//   <corpus>/bench_data                        benchmark data (benchmark/prepare_data.sh)
// The defaults come from CMake (CREEKDB_REF_CORPUS and the cache variables derived from it, passed by
// creekdb_use_ref_corpus); $CREEKDB_REF_CORPUS at run time replaces all three. A test that needs a part
// that is not there skips (CREEKDB_REQUIRE_REF_CORPUS).

#include <cstdlib>
#include <filesystem>
#include <string>
#include <system_error>

namespace creekdb::refcorpus {

inline const char* runtimeRoot() {
    const char* e = std::getenv("CREEKDB_REF_CORPUS");
    return e && *e ? e : nullptr;
}

inline std::string kuzuShell() {
    const char* r = runtimeRoot();
    return r ? std::string(r) + "/kuzu-ref/build/tools/shell/kuzu" : std::string(CREEKDB_KUZU_SHELL);
}

inline std::string ladybugRoot() {
    const char* r = runtimeRoot();
    return r ? std::string(r) + "/ladybug" : std::string(CREEKDB_LADYBUG_ROOT);
}

// LadybugDB's dataset directory, with a trailing '/'.
inline std::string ladybugDataset() {
    return ladybugRoot() + "/dataset/";
}

inline std::string benchData() {
    const char* r = runtimeRoot();
    return r ? std::string(r) + "/bench_data" : std::string(CREEKDB_BENCH_DATA);
}

inline bool present(const std::string& path) {
    std::error_code ec;
    return std::filesystem::exists(path, ec);
}

} // namespace creekdb::refcorpus

// Skips the current gtest test (returns from the enclosing void function) when `path` is absent.
#define CREEKDB_REQUIRE_REF_CORPUS(path)                                                                 \
    do {                                                                                              \
        const std::string creekdbRefPath_ = (path);                                                      \
        if (!::creekdb::refcorpus::present(creekdbRefPath_)) {                                              \
            GTEST_SKIP() << "reference corpus not available: " << creekdbRefPath_                        \
                         << " (set CREEKDB_REF_CORPUS)";                                                 \
        }                                                                                             \
    } while (0)
