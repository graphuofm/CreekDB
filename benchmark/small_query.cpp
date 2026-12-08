// Small-query latency inside one process: first run, second run and repeats of each query, with
// the stages the engine times. With the CUPTI library of tools/cupti_count loaded it also prints the CUDA
// calls of each step: launches and waits do not depend on what else runs on the GPU.
//
//   small_query [repeats] [verbosity] [extra query]...
//   SMALL_QUERY_DB=<dir> small_query ...   only the extra queries, on that database, read-only
//   SMALL_QUERY_GPU_GIB=1 ...              device memory limit in GiB (default 1, 4 with SMALL_QUERY_DB)
#include <dlfcn.h>
#include <unistd.h>

#include <algorithm>
#include <chrono>
#include <cstdio>
#include <memory>
#include <string>
#include <vector>

#include "expression/fusion.h"
#include "creekdb/creekdb.h"
#include "main/query_result_impl.h"

using namespace creekdb;

namespace {

double nowMs() {
    return std::chrono::duration<double, std::milli>(std::chrono::steady_clock::now().time_since_epoch()).count();
}

using MarkFn = void (*)(const char*, int);
void mark(const std::string& label, int verbosity) {
    static auto fn = reinterpret_cast<MarkFn>(dlsym(RTLD_DEFAULT, "cupti_mark"));
    if (fn) {
        fn(label.c_str(), verbosity);
    }
}

struct Times {
    double total = 0, parse = 0, bind = 0, plan = 0, exec = 0, fetch = 0;
};

Times run(Connection& c, const std::string& q, std::string* text = nullptr) {
    Times t;
    const double start = nowMs();
    auto r = c.query(q);
    const double done = nowMs();
    if (!r->isSuccess()) {
        std::fprintf(stderr, "error in %s: %s\n", q.c_str(), r->getErrorMessage().c_str());
        std::exit(1);
    }
    t.parse = r->impl().parseMs;
    t.bind = r->impl().bindMs;
    t.plan = r->impl().planMs;
    t.exec = r->impl().executionMs;
    std::string s;
    for (uint64_t i = 0; i < r->getNumRows(); i++) {
        for (uint64_t j = 0; j < r->getNumColumns(); j++) {
            s += r->getValue(i, j).toString() + " ";
        }
    }
    r.reset();
    t.total = nowMs() - start;
    t.fetch = nowMs() - done;
    if (text) {
        *text = s;
    }
    return t;
}

double median(std::vector<double> v) {
    if (v.empty()) {
        return 0;
    }
    std::sort(v.begin(), v.end());
    return v[v.size() / 2];
}

} // namespace

int main(int argc, char** argv) {
    const auto entered = std::chrono::system_clock::now();
    const int repeats = argc > 1 ? std::atoi(argv[1]) : 100;
    const int verbosity = argc > 2 ? std::atoi(argv[2]) : 0;
    const char* path = std::getenv("SMALL_QUERY_DB");
    std::vector<std::string> ddl = {"CREATE NODE TABLE N(id INT64, PRIMARY KEY(id));",
        "CREATE REL TABLE R(FROM N TO N);", "CREATE (a:N {id:0})-[:R]->(b:N {id:1})-[:R]->(c:N {id:2});"};
    std::vector<std::pair<std::string, std::string>> queries = {{"return1", "RETURN 1;"},
        {"count", "MATCH (a:N)-[:R]->(b:N) RETURN count(*);"},
        {"var12", "MATCH (a:N {id:0})-[:R*1..2]->(b:N) RETURN b.id;"}};
    SystemConfig config;
    config.gpuMemoryLimit = uint64_t{1} << 30; // the development GPU is shared
    if (path) {
        ddl.clear();
        queries.clear();
        config.readOnly = true;
        config.gpuMemoryLimit = uint64_t{4} << 30;
    }
    if (const char* gib = std::getenv("SMALL_QUERY_GPU_GIB")) { // a shared GPU: 1
        config.gpuMemoryLimit = static_cast<uint64_t>(std::atoi(gib)) << 30;
    }
    for (int i = 3; i < argc; i++) {
        queries.emplace_back("q" + std::to_string(i), argv[i]);
    }
    const double start = nowMs();
    mark("before open", 0);
    auto database = std::make_unique<Database>(path ? path : "", config);
    auto connection = std::make_unique<Connection>(database.get());
    std::printf("open %.2f ms\n", nowMs() - start);
    mark("open", verbosity);
    for (const auto& s : ddl) {
        std::printf("%.2f ms: %s\n", run(*connection, s).total, s.c_str());
        mark(s, verbosity);
    }
    std::printf("startup %.2f ms\n", nowMs() - start);
    for (const auto& [name, q] : queries) {
        std::string text;
        auto first = run(*connection, q, &text);
        std::printf("%-8s first %.3f ms, result [%s]\n", name.c_str(), first.total, text.c_str());
        mark(name + " first", verbosity);
        auto second = run(*connection, q);
        std::printf("%-8s second %.3f ms\n", name.c_str(), second.total);
        mark(name + " second", verbosity);
        std::vector<double> total, parse, bind, plan, exec, fetch;
        for (int i = 0; i < repeats; i++) {
            auto t = run(*connection, q);
            total.push_back(t.total);
            parse.push_back(t.parse);
            bind.push_back(t.bind);
            plan.push_back(t.plan);
            exec.push_back(t.exec);
            fetch.push_back(t.fetch);
        }
        mark(name + " x" + std::to_string(repeats), verbosity);
        if (repeats > 0) {
            std::sort(total.begin(), total.end());
            std::printf("%-8s n=%d total min %.3f p50 %.3f p90 %.3f | parse %.3f bind %.3f plan %.3f exec %.3f fetch %.3f ms\n",
                name.c_str(), repeats, total[0], total[static_cast<size_t>(repeats) / 2],
                total[static_cast<size_t>(repeats) * 9 / 10], median(parse), median(bind), median(plan), median(exec), median(fetch));
        }
    }
    const auto jit = fusion::stats();
    std::printf("NVRTC compilations %llu, %.1f ms\n", static_cast<unsigned long long>(jit.compilations), jit.compileMs);
    std::fflush(stdout);
    const double closing = nowMs();
    connection.reset();
    database.reset();
    std::printf("close %.2f ms\n", nowMs() - closing);
    // For the parent to tell how long the process took to start and to exit.
    const auto stamp = [](std::chrono::system_clock::time_point t) {
        return std::chrono::duration<double, std::milli>(t.time_since_epoch()).count();
    };
    std::printf("main from %.3f to %.3f\n", stamp(entered), stamp(std::chrono::system_clock::now()));
    std::fflush(stdout);
    if (std::getenv("SMALL_QUERY_QUICK_EXIT")) {
        _exit(0);
    }
    return 0;
}
