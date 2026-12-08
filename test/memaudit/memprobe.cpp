// memaudit: GPU memory probes (guide/15 section 4.5). One process per measurement.
//
//   memprobe facts                                   streams, context size, what stream 0 means
//   memprobe load   --data DIR --db DB               a benchmark/datagen directory into a database
//   memprobe limit  --db DB --limit-mib N --workload scan|join|recursive|cugraph|cuvs|jit   item 1
//   memprobe frag   [--limit-mib N]                  item 3: fragmentation of the pool
//   memprobe soak   --db COPY --tmp DIR              item 3: mixed workload looped
//   memprobe oom    --db COPY --tmp DIR --case NAME  item 4 (driver: oom_sweep.sh; soak first, it writes the files)
//   memprobe quota  --db COPY --tmp DIR              item 6
//   memprobe multi  --db DB                          item 9
//   memprobe outlive --db DB                         item 2: results read and freed after the database, elsewhere
//   memprobe streams | waits --db DB                 gpu_streams 1 / 2 / 4; CUDA calls (under tools/cupti_count)
//   memprobe q --db DB [--host-limit-mib N] [--compression 0|1] -- 'statement'...
//
// Every mode caps device memory (default 1 GiB, never above 4 GiB).
#include <algorithm>
#include <cmath>
#include <filesystem>
#include <map>
#include <random>

#include <cudf/utilities/default_stream.hpp>
#include <cudf/table/table.hpp>
#include <rmm/device_buffer.hpp>

#include "probe_util.h"

using namespace creekdb;
using namespace probe;

namespace {

uint64_t limitOf(int argc, char** argv, const char* fallback = "1024") {
    const double m = std::stod(arg(argc, argv, "--limit-mib", fallback));
    if (m > 4096) {
        std::cerr << "limit above 4 GiB refused\n";
        std::exit(2);
    }
    return static_cast<uint64_t>(m * (1 << 20));
}

int facts() {
    Nvml nvml;
    std::cout << "nvml_ok=" << nvml.ok() << "\n";
    std::cout << "cudf_ptds_enabled=" << cudf::is_ptds_enabled() << "\n";
    std::cout << "before_init_proc_mib=" << mib(nvml.processBytes()) << "\n";
    gpu::initialize(0, uint64_t{1} << 30);
    cudaDeviceSynchronize();
    std::cout << "after_init_proc_mib=" << mib(nvml.processBytes()) << "\n";
    std::cout << "default_stream_main=" << cudf::get_default_stream().get() << "\n";
    std::thread([] {
        gpu::bindThread();
        std::cout << "default_stream_thread=" << cudf::get_default_stream().get() << "\n";
    }).join();
#ifdef CUDA_API_PER_THREAD_DEFAULT_STREAM
    std::cout << "CUDA_API_PER_THREAD_DEFAULT_STREAM defined in this TU\n";
#else
    std::cout << "CUDA_API_PER_THREAD_DEFAULT_STREAM not defined in this TU\n";
#endif
    size_t freeB = 0, totalB = 0;
    cudaMemGetInfo(&freeB, &totalB);
    std::cout << "device_free_mib=" << mib(freeB) << " total_mib=" << mib(totalB) << "\n";
    // One allocation, to see the pool's first block.
    {
        rmm::device_buffer b(1 << 20, gpu::stream(), gpu::memoryResource());
        cudaDeviceSynchronize();
        std::cout << "after_1mib_alloc_proc_mib=" << mib(nvml.processBytes()) << " used=" << mib(gpu::memoryUsed())
                  << " reserved_peak=" << mib(gpu::memoryReservedPeak()) << "\n";
    }
    return 0;
}

int load(int argc, char** argv) {
    SystemConfig config;
    config.gpuMemoryLimit = limitOf(argc, argv, "4096");
    Database db(arg(argc, argv, "--db"), config);
    Connection c(&db);
    for (const auto& s : loadStatements(arg(argc, argv, "--data"))) {
        must(c, s);
    }
    must(c, "CHECKPOINT");
    return 0;
}

void report(const char* what, Sampler& sampler, uint64_t limit, uint64_t baseline, double ms) {
    cudaDeviceSynchronize();
    const auto host = gpu::hostOverflow();
    std::printf("%-28s ms=%9.1f proc_peak=%8.1f over_limit=%8.1f | pool_used_peak=%8.1f pool_reserved_peak=%8.1f "
                "outside_pool~=%7.1f (baseline %.1f) host_peak=%8.1f proc_now=%8.1f used_now=%7.1f\n",
        what, ms, mib(sampler.peak()), mib(sampler.peak()) - mib(limit), mib(gpu::memoryPeak()), mib(gpu::memoryReservedPeak()),
        mib(sampler.peak()) - mib(gpu::memoryReservedPeak()), mib(baseline), mib(host.peakBytes), mib(sampler.now()),
        mib(gpu::memoryUsed()));
    std::fflush(stdout);
}

int limitMode(int argc, char** argv) {
    const uint64_t limit = limitOf(argc, argv);
    const std::string workload = arg(argc, argv, "--workload", "scan");
    Sampler sampler(300);
    gpu::initialize(0, limit);
    cudaDeviceSynchronize();
    const uint64_t context = sampler.now();
    SystemConfig config;
    config.gpuMemoryLimit = limit;
    auto database = std::make_unique<Database>(arg(argc, argv, "--db"), config);
    auto connection = std::make_unique<Connection>(database.get());
    Connection& c = *connection;
    cudaDeviceSynchronize();
    const uint64_t baseline = sampler.now();
    std::printf("limit=%.0f MiB  context_only=%.1f MiB  after_open=%.1f MiB  workload=%s\n", mib(limit), mib(context), mib(baseline),
        workload.c_str());
    // L-2: what the process holds once it is idle (the pool is trimmed after the idle delay), and with the database closed.
    const auto idle = [&] {
        const auto line = [&](const char* when) {
            std::printf("%-28s proc_now=%8.1f pool_reserved=%8.1f pool_used=%8.1f\n", when, mib(sampler.now()), mib(gpu::memoryReserved()), mib(gpu::memoryUsed()));
            std::fflush(stdout);
        };
        cudaDeviceSynchronize();
        line("workload done");
        std::this_thread::sleep_for(std::chrono::milliseconds(2500));
        line("idle for 2.5 s");
        connection.reset();
        database.reset();
        line("database closed");
    };
    sampler.reset();
    const auto step = [&](const char* name, const std::vector<std::string>& queries) {
        const auto t = Clock::now();
        for (const auto& q : queries) {
            auto o = run(c, q);
            if (!o.ok) {
                std::printf("  FAILED %s: %s\n", q.substr(0, 100).c_str(), o.text.substr(0, 300).c_str());
            }
        }
        report(name, sampler, limit, baseline, msSince(t));
    };
    if (workload == "scan") {
        step("scan+aggregate", {"MATCH (p:Person) RETURN count(*), sum(p.age), min(p.firstName), max(p.lastName), avg(p.score)",
                                   "MATCH (p:Post) RETURN p.language, count(*), sum(p.length)",
                                   "MATCH ()-[k:Knows]->() RETURN count(*), sum(k.weight)",
                                   "MATCH (a:Person) RETURN a.lastName, count(*) ORDER BY count(*) DESC, a.lastName LIMIT 10",
                                   "MATCH (a:Person) RETURN a.gender, a.age, count(*) ORDER BY a.gender, a.age LIMIT 50"});
        step("scan big result", {"MATCH (p:Person) RETURN p.id, p.firstName, p.lastName, p.score ORDER BY p.score LIMIT 100"});
    } else if (workload == "join") {
        // A small operator budget makes the blocking operators partition to host (spill).
        must(c, "CALL gpu_memory_limit=" + std::to_string(limit / 16));
        step("hash join (spill)", {"MATCH (a:Person)-[:Knows]->(b:Person) WHERE a.age > 50 AND b.age < 30 RETURN count(*)",
                                      "MATCH (p:Post)-[:HasCreator]->(a:Person)-[:LivesIn]->(c:City) RETURN c.name, count(*)",
                                      "MATCH (a:Person), (b:Person) WHERE a.score = b.score AND a.id < b.id RETURN count(*)",
                                      "MATCH (a:Person)-[t:Transfer]->(b:Person) RETURN a.lastName, b.lastName, count(*), sum(t.amount) ORDER BY count(*) DESC LIMIT 5",
                                      "MATCH (a:Person)-[:Likes]->(p:Post)-[:HasCreator]->(b:Person) RETURN b.gender, count(*)"});
        step("distinct+sort (spill)", {"MATCH (a:Person)-[k:Knows]->(b:Person) RETURN DISTINCT a.lastName, b.firstName ORDER BY a.lastName DESC, b.firstName LIMIT 5",
                                          "MATCH ()-[k:Knows]->() RETURN k.weight ORDER BY k.weight DESC LIMIT 5"});
    } else if (workload == "recursive") {
        step("recursive extend", {"MATCH (a:Person {id: 77})-[:Knows*1..2]->(b:Person) RETURN count(*)",
                                     "MATCH (a:Person)-[:Knows*1..3]->(b:Person) WHERE a.id < 50 RETURN count(*)",
                                     "MATCH (a:Person {id: 77})-[e:Knows* SHORTEST 1..6]->(b:Person) RETURN length(e), count(*)",
                                     "MATCH (a:Person)-[e:Knows* SHORTEST 1..4]->(b:Person) WHERE a.id < 64 RETURN length(e), count(*)",
                                     "MATCH (a:Person)-[:Knows*2..2]->(b:Person) WHERE a.id < 2000 RETURN count(*)"});
    } else if (workload == "cugraph") {
        must(c, "CALL PROJECT_GRAPH('G', ['Person'], ['Knows'])");
        step("page_rank", {"CALL page_rank('G') RETURN count(*), max(rank)"});
        step("wcc", {"CALL wcc('G') RETURN count(DISTINCT group_id)"});
        step("scc", {"CALL scc('G') RETURN count(DISTINCT group_id)"});
        step("louvain", {"CALL louvain('G') RETURN count(DISTINCT louvain_id)"});
        step("k_core", {"CALL k_core_decomposition('G') RETURN max(k_degree)"});
    } else if (workload == "cuvs") {
        const int64_t rows = std::stoll(arg(argc, argv, "--vec-rows", "200000"));
        const int dim = 96;
        const std::string dir = arg(argc, argv, "--tmp");
        std::filesystem::create_directories(dir);
        {
            std::vector<float> base(static_cast<size_t>(rows) * dim);
            std::mt19937 rng(7);
            std::normal_distribution<float> d;
            for (auto& v : base) {
                v = d(rng);
            }
            std::vector<int64_t> ids(static_cast<size_t>(rows));
            for (int64_t i = 0; i < rows; i++) {
                ids[static_cast<size_t>(i)] = i;
            }
            writeNpy(dir + "/base.npy", "<f4", "(" + std::to_string(rows) + ", " + std::to_string(dim) + ")", base.data(), base.size() * 4);
            writeNpy(dir + "/ids.npy", "<i8", "(" + std::to_string(rows) + ",)", ids.data(), ids.size() * 8);
        }
        step("vector COPY", {"CREATE NODE TABLE vec(id INT64 PRIMARY KEY, emb FLOAT[" + std::to_string(dim) + "])",
                                "COPY vec FROM ('" + dir + "/ids.npy', '" + dir + "/base.npy') BY COLUMN"});
        std::string q = "[";
        for (int i = 0; i < dim; i++) {
            q += (i ? "," : "") + std::to_string(0.01 * i);
        }
        q += "]";
        step("vector index build", {"CALL CREATE_VECTOR_INDEX('vec', 'ix', 'emb', metric := 'l2')", "CALL QUERY_VECTOR_INDEX('vec', 'ix', " + q + ", 10) RETURN node.id, distance"});
        std::vector<std::string> searches;
        for (int i = 0; i < 200; i++) {
            searches.push_back("CALL QUERY_VECTOR_INDEX('vec', 'ix', " + q + ", 100) RETURN count(*)");
        }
        step("vector search x200", searches);
        must(c, "CALL DROP_VECTOR_INDEX('vec', 'ix')");
        report("after drop index", sampler, limit, baseline, 0);
    } else if (workload == "jit") {
        must(c, "CALL gpu_jit_threshold=0");
        std::vector<std::string> queries;
        // Many distinct expression shapes: each compiles one NVRTC module.
        const int shapes = std::stoi(arg(argc, argv, "--shapes", "200"));
        for (int i = 0; i < shapes; i++) {
            std::string e = "p.age";
            for (int k = 0; k <= i % 7; k++) {
                e = "(" + e + (k % 2 ? " * " : " + ") + std::to_string(i + k + 1) + ")";
            }
            if (i % 3 == 0) {
                e = "abs(" + e + " - p.id)";
            }
            queries.push_back("MATCH (p:Person) WHERE " + e + " % " + std::to_string(i + 3) + " < " + std::to_string(i + 2) +
                              " RETURN count(*), sum(" + e + " + p.score * " + std::to_string(i) + ".5)");
        }
        step("jit-fused expressions", queries);
        step("jit again (cached)", queries);
    } else {
        std::cerr << "unknown workload\n";
        return 2;
    }
    idle();
    return 0;
}

double median(std::vector<double> v) {
    std::sort(v.begin(), v.end());
    return v.empty() ? 0 : v[v.size() / 2];
}

// EE-21: the same scan pipelines with gpu_streams 1, 2, 4. Do morsel workers run concurrently?
int streamsMode(int argc, char** argv) {
    SystemConfig config;
    config.gpuMemoryLimit = limitOf(argc, argv, "4096");
    Database db(arg(argc, argv, "--db"), config);
    Connection c(&db);
    const int runs = std::stoi(arg(argc, argv, "--runs", "15"));
    const std::vector<std::string> queries = {
        "MATCH ()-[k:Knows]->() WHERE k.weight * 3.1 + 1.0 > 2.5 RETURN count(*), sum(k.weight)",
        "MATCH (a:Person)-[k:Knows]->(b:Person) WHERE a.age > 50 AND b.age < 30 RETURN count(*)",
        "MATCH (a:Person)-[l:Likes]->(p:Post) WHERE p.length % 7 = 3 AND a.score > 0.25 RETURN count(*), sum(p.length)",
        "MATCH (p:Post) WHERE p.length * 2 + 1 > 100 RETURN p.language, count(*)",
    };
    for (const auto& q : queries) {
        std::string first;
        for (int streams : {1, 2, 4}) {
            must(c, "CALL gpu_streams=" + std::to_string(streams));
            auto plan = run(c, "EXPLAIN " + q);
            const bool driven = plan.text.find("MorselDriver") != std::string::npos;
            std::vector<double> ms;
            std::string answer;
            for (int i = 0; i < runs + 3; i++) {
                const auto t = Clock::now();
                auto o = run(c, q);
                if (i >= 3) {
                    ms.push_back(msSince(t));
                }
                answer = o.ok ? o.text : "ERROR " + o.text;
            }
            if (streams == 1) {
                first = answer;
            }
            std::printf("streams=%d morsel_driver=%d median_ms=%8.2f min_ms=%8.2f same_answer=%d | %s\n", streams, driven, median(ms),
                *std::min_element(ms.begin(), ms.end()), answer == first, q.substr(0, 90).c_str());
        }
    }
    return 0;
}

// CUDA calls of one execution, with tools/cupti_count loaded (tools/cupti_count/run.sh memprobe waits --db DB).
int waitsMode(int argc, char** argv) {
    using MarkFn = void (*)(const char*, int);
    auto mark = reinterpret_cast<MarkFn>(dlsym(RTLD_DEFAULT, "cupti_mark"));
    if (!mark) {
        std::cerr << "run under tools/cupti_count/run.sh\n";
        return 2;
    }
    SystemConfig config;
    config.gpuMemoryLimit = limitOf(argc, argv, "4096");
    Database db(arg(argc, argv, "--db"), config);
    Connection c(&db);
    const std::vector<std::string> queries = {
        "MATCH ()-[k:Knows]->() WHERE k.weight * 3.1 + 1.0 > 2.5 RETURN count(*), sum(k.weight)",
        "MATCH (p:Post) WHERE p.length * 2 + 1 > 100 RETURN p.language, count(*)",
    };
    for (const auto& q : queries) {
        for (int streams : {1, 4}) {
            must(c, "CALL gpu_streams=" + std::to_string(streams));
            for (int i = 0; i < 3; i++) {
                must(c, q);
            }
            mark("warmup", 0);
            must(c, q);
            mark(("gpu_streams=" + std::to_string(streams) + " " + q.substr(0, 60)).c_str(), 0);
        }
    }
    return 0;
}

uint64_t hostRssKb() {
    std::ifstream in("/proc/self/statm");
    uint64_t size = 0, rss = 0;
    in >> size >> rss;
    return rss * 4;
}

// Item 3: a mixed workload looped; device memory in use, the process's device memory and host memory must not grow.
//   memprobe soak --db DB(copy, written to) --tmp DIR [--statements 20000] [--limit-mib 1024]
int soakMode(int argc, char** argv) {
    const uint64_t limit = limitOf(argc, argv, "1024");
    const int64_t target = std::stoll(arg(argc, argv, "--statements", "20000"));
    const std::string tmp = arg(argc, argv, "--tmp");
    std::filesystem::create_directories(tmp);
    {
        std::ofstream csv(tmp + "/soak.csv");
        csv << "id,x,s\n";
        for (int i = 0; i < 2000; i++) {
            csv << i << "," << i * 3 << ",row" << i << "\n";
        }
        const int dim = 16, rows = 4000;
        std::vector<float> base(static_cast<size_t>(rows) * dim);
        std::mt19937 rng(3);
        std::normal_distribution<float> d;
        for (auto& v : base) {
            v = d(rng);
        }
        std::vector<int64_t> ids(rows);
        for (int i = 0; i < rows; i++) {
            ids[static_cast<size_t>(i)] = i;
        }
        writeNpy(tmp + "/base.npy", "<f4", "(4000, 16)", base.data(), base.size() * 4);
        writeNpy(tmp + "/ids.npy", "<i8", "(4000,)", ids.data(), ids.size() * 8);
    }
    Sampler sampler(2000);
    gpu::initialize(0, limit);
    cudaDeviceSynchronize();
    const uint64_t context = sampler.now();
    int64_t statements = 0, failures = 0, unexpected = 0;
    std::map<std::string, int64_t> errors;
    {
        SystemConfig config;
        config.gpuMemoryLimit = limit;
        Database db(arg(argc, argv, "--db"), config);
        Connection c(&db);
        Connection other(&db);
        const auto ok = [&](Connection& conn, const std::string& q) {
            statements++;
            auto o = run(conn, q);
            if (!o.ok) {
                unexpected++;
                errors[o.text.substr(0, 160) + " <= " + q.substr(0, 80)]++;
            }
            return o;
        };
        const auto fails = [&](Connection& conn, const std::string& q) {
            statements++;
            auto o = run(conn, q);
            if (o.ok) {
                unexpected++;
                errors["expected to fail: " + q.substr(0, 100)]++;
            } else {
                failures++;
            }
        };
        ok(c, "CREATE NODE TABLE IF NOT EXISTS S(id INT64, x INT64, s STRING, PRIMARY KEY(id))");
        ok(c, "CREATE NODE TABLE IF NOT EXISTS vec(id INT64 PRIMARY KEY, emb FLOAT[16])");
        ok(c, "COPY vec FROM ('" + tmp + "/ids.npy', '" + tmp + "/base.npy') BY COLUMN");
        std::mt19937_64 rng(42);
        const auto line = [&](const char* label) {
            cudaDeviceSynchronize();
            auto bm = run(c, "CALL BM_INFO() RETURN `gpu cache bytes`, `host cache bytes`, evictions");
            std::replace(bm.text.begin(), bm.text.end(), '\n', ' ');
            std::printf("%-10s statements=%7ld used=%8.2f MiB proc=%7.1f MiB reserved_peak=%7.1f host_overflow=%6.2f MiB rss=%7.1f MiB failures=%ld unexpected=%ld cache/host/evictions=%s\n",
                label, static_cast<long>(statements), mib(gpu::memoryUsed()), mib(sampler.now()), mib(gpu::memoryReservedPeak()),
                mib(gpu::hostOverflowBytes()), hostRssKb() / 1024.0, static_cast<long>(failures), static_cast<long>(unexpected), bm.text.c_str());
            std::fflush(stdout);
        };
        line("start");
        int64_t next = 5000000;
        int64_t round = 0;
        int64_t lastLine = 0;
        while (statements < target) {
            round++;
            // Reads.
            for (int i = 0; i < 12; i++) {
                const auto id = std::to_string(rng() % 200000);
                switch (i % 6) {
                case 0: ok(c, "MATCH (p:Person {id: " + id + "}) RETURN p.firstName, p.age"); break;
                case 1: ok(c, "MATCH (p:Person {id: " + id + "})-[:Knows]->(b:Person) RETURN count(*), max(b.age)"); break;
                case 2: ok(other, "MATCH (p:Person) WHERE p.age = " + std::to_string(rng() % 80) + " RETURN count(*), avg(p.score)"); break;
                case 3: ok(c, "MATCH (p:Person {id: " + id + "})-[:Knows*1..2]->(b:Person) RETURN count(DISTINCT b)"); break;
                case 4: ok(other, "MATCH (c:City) RETURN c.country, count(*) ORDER BY count(*) DESC LIMIT 3"); break;
                default: ok(c, "MATCH (a:Person)-[t:Transfer]->(b:Person) WHERE a.id = " + id + " RETURN sum(t.amount)"); break;
                }
            }
            // Small writes.
            const auto id = std::to_string(next++);
            ok(c, "CREATE (:S {id: " + id + ", x: 1, s: 'w" + id + "'})");
            ok(c, "MATCH (n:S {id: " + id + "}) SET n.x = n.x + 1");
            ok(c, "MATCH (n:S {id: " + id + "}) RETURN n.x, n.s");
            ok(c, "MATCH (n:S {id: " + id + "}) DELETE n");
            // Failing statements: parse, bind, runtime, constraint.
            fails(c, "MATCH (p:Person RETURN p");
            fails(c, "MATCH (p:Nope) RETURN p.id");
            fails(c, "CREATE (:Person {id: 5, firstName: 'dup'})");
            fails(other, "MATCH (p:Person) RETURN to_int64(p.firstName) LIMIT 5");
            if (round % 10 == 0) {
                // COPY and its removal.
                ok(c, "COPY S FROM '" + tmp + "/soak.csv' (header=true)");
                ok(c, "MATCH (n:S) WHERE n.id < 2000 RETURN count(*), sum(n.x)");
                ok(c, "MATCH (n:S) WHERE n.id < 2000 DELETE n");
            }
            if (round % 25 == 0) {
                // A blocking operator past its budget (partitions to host), then the budget back.
                ok(c, "CALL gpu_memory_limit=1048576");
                ok(c, "MATCH (a:Person)-[:Knows]->(b:Person) WHERE a.age > 50 AND b.age < 30 RETURN count(*)");
                ok(c, "MATCH (a:Person)-[k:Knows]->(b:Person) RETURN a.lastName, count(*) ORDER BY count(*) DESC, a.lastName LIMIT 3");
                ok(c, "CALL gpu_memory_limit=0");
                // An interrupted statement: by timeout, and by interrupt() from another thread.
                ok(c, "CALL timeout=2");
                statements++;
                run(c, "MATCH (a:Person)-[:Knows]->(b:Person)-[:Knows]->(c:Person) RETURN count(*), sum(c.age)");
                ok(c, "CALL timeout=0");
                std::thread killer([&] {
                    std::this_thread::sleep_for(std::chrono::milliseconds(3));
                    c.interrupt();
                });
                statements++;
                run(c, "MATCH (a:Person)-[:Knows]->(b:Person)-[:Likes]->(p:Post) RETURN p.language, count(*)");
                killer.join();
            }
            if (round % 50 == 0) {
                ok(c, "CALL CREATE_VECTOR_INDEX('vec', 'ix', 'emb', metric := 'l2')");
                ok(c, "CALL QUERY_VECTOR_INDEX('vec', 'ix', [0.1,0.2,0.3,0.4,0.5,0.6,0.7,0.8,0.9,1.0,1.1,1.2,1.3,1.4,1.5,1.6], 5) RETURN node.id, distance");
                ok(c, "CALL DROP_VECTOR_INDEX('vec', 'ix')");
                ok(c, "CALL PROJECT_GRAPH('G', ['Person'], ['Knows'])");
                ok(c, "CALL page_rank('G') RETURN count(*)");
                ok(c, "CALL DROP_PROJECTED_GRAPH('G')");
                // A result kept past its statement and released by another thread.
                statements++;
                auto kept = c.query("MATCH (p:Person) RETURN p.id, p.score ORDER BY p.score LIMIT 100000");
                ok(c, "MATCH (p:Person) RETURN count(*)");
                std::thread([&] { kept.reset(); }).join();
            }
            if (round % 100 == 0) {
                ok(c, "CHECKPOINT");
            }
            if (statements - lastLine >= 2000) {
                lastLine = statements;
                line("running");
            }
        }
        line("end");
        ok(c, "CHECKPOINT");
        db.impl();
    }
    cudaDeviceSynchronize();
    std::printf("closed     used=%8.2f MiB proc=%7.1f MiB (context %.1f) host_overflow=%.2f MiB rss=%.1f MiB\n", mib(gpu::memoryUsed()), mib(sampler.now()),
        mib(context), mib(gpu::hostOverflowBytes()), hostRssKb() / 1024.0);
    for (const auto& [e, n] : errors) {
        std::printf("  unexpected x%ld: %s\n", static_cast<long>(n), e.c_str());
    }
    // Still usable, and a large block is still there to be had.
    {
        rmm::device_buffer big(limit / 2, gpu::stream(), gpu::memoryResource());
        cudaDeviceSynchronize();
        std::printf("after close: a block of %.0f MiB allocates, host=%d, proc=%.1f MiB\n", mib(limit / 2), gpu::isHostMemory(big.data()), mib(sampler.now()));
    }
    return 0;
}

// Item 3, second half: large and small blocks alternate, the large ones go, then one large block is asked for.
// The limit counts bytes in use; what the pool holds from the driver is what other processes see.
int fragMode(int argc, char** argv) {
    const uint64_t limit = limitOf(argc, argv, "1024");
    const size_t small = std::stoull(arg(argc, argv, "--small-kib", "64")) << 10;
    const size_t large = std::stoull(arg(argc, argv, "--large-mib", "4")) << 20;
    Sampler sampler(1000);
    gpu::initialize(0, limit);
    cudaDeviceSynchronize();
    const uint64_t context = sampler.now();
    auto mr = gpu::memoryResource();
    std::vector<rmm::device_buffer> smalls, larges;
    uint64_t held = 0;
    while (held + large + small <= limit * 9 / 10) {
        larges.emplace_back(large, gpu::stream(), mr);
        smalls.emplace_back(small, gpu::stream(), mr);
        held += large + small;
    }
    cudaDeviceSynchronize();
    std::printf("limit=%.0f MiB context=%.1f | %zu x (%.1f MiB + %.0f KiB) held: used=%.1f proc=%.1f reserved_peak=%.1f host=%.1f\n", mib(limit), mib(context),
        larges.size(), mib(large), small / 1024.0, mib(gpu::memoryUsed()), mib(sampler.now()), mib(gpu::memoryReservedPeak()), mib(gpu::hostOverflowBytes()));
    larges.clear();
    cudaDeviceSynchronize();
    std::printf("large blocks freed: used=%.1f proc=%.1f\n", mib(gpu::memoryUsed()), mib(sampler.now()));
    for (double share : {0.25, 0.5, 0.75}) {
        const auto bytes = static_cast<size_t>(static_cast<double>(limit) * share);
        try {
            const auto t = Clock::now();
            rmm::device_buffer big(bytes, gpu::stream(), mr);
            cudaMemsetAsync(big.data(), 1, bytes, gpu::stream().get());
            cudaDeviceSynchronize();
            std::printf("one block of %.0f MiB: ok in %.1f ms, on_host=%d, used=%.1f proc=%.1f (over limit+context by %.1f) reserved_peak=%.1f\n", mib(bytes), msSince(t),
                gpu::isHostMemory(big.data()), mib(gpu::memoryUsed()), mib(sampler.now()), mib(sampler.now()) - mib(limit) - mib(context), mib(gpu::memoryReservedPeak()));
        } catch (const std::exception& e) {
            std::printf("one block of %.0f MiB: FAILED %s\n", mib(bytes), e.what());
        }
        cudaDeviceSynchronize();
    }
    // Grow the block size step by step: holes of one size do not serve the next.
    std::vector<rmm::device_buffer> keep;
    for (int round = 0; round < 6; round++) {
        std::vector<rmm::device_buffer> wave;
        const size_t size = (size_t{1} << 20) * static_cast<size_t>(3 + 2 * round);
        uint64_t total = 0;
        while (total + size + small <= limit / 2) {
            wave.emplace_back(size, gpu::stream(), mr);
            keep.emplace_back(small, gpu::stream(), mr);
            total += size + small;
        }
        cudaDeviceSynchronize();
        const double peak = mib(sampler.now());
        wave.clear();
        cudaDeviceSynchronize();
        std::printf("wave %d (%2zu MiB blocks): used=%.1f proc_at_peak=%.1f proc_after=%.1f reserved_peak=%.1f over limit+context: %.1f MiB\n", round, size >> 20,
            mib(gpu::memoryUsed()), peak, mib(sampler.now()), mib(gpu::memoryReservedPeak()), peak - mib(limit) - mib(context));
    }
    return 0;
}

// Item 4 (TS-G06 swept): one case per process. For skip = 0..N the case's statements run with allocation failures
// injected after `skip` allocations: one failure (eviction, host memory and the retry alone may answer it) or every
// allocation from there on. Each run must end in a clean error or the right rows; then the same statements run
// without injection and must be right, and device memory must be back where it was.
//   memprobe oom --db DB(copy) --tmp DIR --case NAME [--count 1|all] [--max-skip 400] [--step 1]
struct OomCase {
    std::string name;
    std::vector<std::string> setup;   // once
    std::vector<std::string> under;   // run under injection; the last one's rows are compared
    std::vector<std::string> verify;  // rows compared after every run: the state a failed statement must not change
    std::vector<std::string> undo;    // after a run, with injection off: back to the starting state
    bool write = false;               // `under` changes data: after a success `verify` may differ from the start
};

std::vector<OomCase> oomCases(const std::string& tmp) {
    std::vector<OomCase> cases;
    cases.push_back({"scan_agg", {}, {"MATCH (p:Person) WHERE p.age > 30 RETURN count(*), sum(p.age), min(p.firstName), max(p.lastName), avg(p.score)"}, {}, {}});
    cases.push_back({"group_sort", {}, {"MATCH (a:Person) RETURN a.lastName, count(*) ORDER BY count(*) DESC, a.lastName LIMIT 10"}, {}, {}});
    cases.push_back({"join", {}, {"MATCH (a:Person)-[:Knows]->(b:Person) WHERE a.age > 50 AND b.age < 30 RETURN count(*), sum(b.age)"}, {}, {}});
    cases.push_back({"join3", {}, {"MATCH (p:Post)-[:HasCreator]->(a:Person)-[:LivesIn]->(c:City) RETURN c.country, count(*) ORDER BY c.country"}, {}, {}});
    cases.push_back({"spill_join", {"CALL gpu_memory_limit=1048576"}, {"MATCH (a:Person)-[k:Knows]->(b:Person) RETURN a.gender, b.gender, count(*), sum(k.weight) ORDER BY a.gender, b.gender"}, {}, {}});
    cases.push_back({"recursive", {}, {"MATCH (a:Person {id: 77})-[:Knows*1..3]->(b:Person) RETURN count(*), count(DISTINCT b)"}, {}, {}});
    cases.push_back({"shortest", {}, {"MATCH (a:Person {id: 77})-[e:Knows* SHORTEST 1..5]->(b:Person) RETURN length(e), count(*) ORDER BY length(e)"}, {}, {}});
    cases.push_back({"distinct_sort", {}, {"MATCH (a:Person)-[:Knows]->(b:Person) WHERE a.id < 5000 RETURN DISTINCT b.lastName ORDER BY b.lastName DESC LIMIT 20"}, {}, {}});
    cases.push_back({"optional_collect", {}, {"MATCH (a:Person) WHERE a.id < 300 OPTIONAL MATCH (a)-[:Likes]->(p:Post) WITH a, collect(p.length) AS ls RETURN count(*), sum(size(ls))"}, {}, {}});
    cases.push_back({"unwind", {}, {"UNWIND range(1, 50000) AS i WITH i WHERE i % 7 = 3 RETURN count(*), sum(i)"}, {}, {}});
    cases.push_back({"jit", {"CALL gpu_jit_threshold=0"}, {"MATCH (p:Person) WHERE abs((p.age * 3 + 7) - p.id) % 11 < 4 RETURN count(*), sum(p.score * 2.5 + p.age)"}, {}, {}});
    cases.push_back({"page_rank", {"CALL PROJECT_GRAPH('G', ['Person'], ['Knows'])"}, {"CALL page_rank('G') RETURN count(*), round(sum(rank) * 1000, 0)"}, {}, {}});
    cases.push_back({"wcc", {"CALL PROJECT_GRAPH('G', ['Person'], ['Knows'])"}, {"CALL wcc('G') RETURN count(DISTINCT group_id)"}, {}, {}});
    cases.push_back({"vector", {"CREATE NODE TABLE vec(id INT64 PRIMARY KEY, emb FLOAT[16])", "COPY vec FROM ('" + tmp + "/ids.npy', '" + tmp + "/base.npy') BY COLUMN"},
        {"CALL CREATE_VECTOR_INDEX('vec', 'ix', 'emb', metric := 'l2')",
            "CALL QUERY_VECTOR_INDEX('vec', 'ix', [0.1,0.2,0.3,0.4,0.5,0.6,0.7,0.8,0.9,1.0,1.1,1.2,1.3,1.4,1.5,1.6], 5) RETURN node.id ORDER BY node.id"},
        {"MATCH (v:vec) RETURN count(*)"}, {"CALL DROP_VECTOR_INDEX('vec', 'ix')"}});
    const std::vector<std::string> makeS = {"CREATE NODE TABLE S(id INT64, x INT64, s STRING, PRIMARY KEY(id))",
        "UNWIND range(1, 3000) AS i CREATE (:S {id: i, x: i, s: 'r'})"};
    const std::vector<std::string> stateOfS = {"MATCH (n:S) RETURN count(*), sum(n.x), min(n.id), max(n.id)"};
    cases.push_back({"write_create", makeS, {"UNWIND range(10001, 10400) AS i CREATE (:S {id: i, x: 1, s: 'w'})"}, stateOfS, {"MATCH (n:S) WHERE n.id > 10000 DELETE n"}, true});
    cases.push_back({"write_set", makeS, {"MATCH (n:S) WHERE n.id % 3 = 0 SET n.x = n.x + 1000, n.s = 'changed'"}, stateOfS, {"MATCH (n:S) SET n.x = n.id"}, true});
    cases.push_back({"write_delete", makeS, {"MATCH (n:S) WHERE n.id % 5 = 0 DELETE n"}, stateOfS,
        {"MATCH (n:S) DELETE n", "UNWIND range(1, 3000) AS i CREATE (:S {id: i, x: i, s: 'r'})"}, true});
    cases.push_back({"copy", {"CREATE NODE TABLE S(id INT64, x INT64, s STRING, PRIMARY KEY(id))"}, {"COPY S FROM '" + tmp + "/soak.csv' (header=true)"},
        {"MATCH (n:S) RETURN count(*), sum(n.x)"}, {"MATCH (n:S) DELETE n"}, true});
    cases.push_back({"rel_create", {}, {"MATCH (a:Person {id: 5}), (b:Person) WHERE b.id > 100 AND b.id < 400 CREATE (a)-[:Knows {weight: 0.5}]->(b)"},
        {"MATCH (a:Person {id: 5})-[k:Knows]->() RETURN count(*)", "MATCH ()-[k:Knows]->() RETURN count(*)"},
        {"MATCH (a:Person {id: 5})-[k:Knows]->(b:Person) WHERE b.id > 100 AND b.id < 400 AND k.weight = 0.5 DELETE k"}, true});
    cases.push_back({"checkpoint", {"CREATE NODE TABLE S(id INT64, x INT64, s STRING, PRIMARY KEY(id))"},
        {"UNWIND range(1, 2000) AS i CREATE (:S {id: i, x: i, s: 'c'})", "CHECKPOINT"}, {"MATCH (n:S) RETURN count(*), sum(n.x)"}, {"MATCH (n:S) DELETE n", "CHECKPOINT"}, true});
    return cases;
}

int oomMode(int argc, char** argv) {
    const uint64_t limit = limitOf(argc, argv, "1024");
    const std::string tmp = arg(argc, argv, "--tmp");
    const std::string name = arg(argc, argv, "--case");
    const bool all = arg(argc, argv, "--count", "1") == "all";
    const int64_t maxSkip = std::stoll(arg(argc, argv, "--max-skip", "400"));
    const int64_t stepBy = std::stoll(arg(argc, argv, "--step", "1"));
    const bool showErrors = arg(argc, argv, "--show-errors", "0") == "1";
    OomCase c0;
    bool found = false;
    for (auto& c : oomCases(tmp)) {
        if (c.name == name) {
            c0 = c;
            found = true;
        }
    }
    if (!found) {
        for (auto& c : oomCases(tmp)) {
            std::cout << c.name << "\n";
        }
        return 2;
    }
    SystemConfig config;
    config.gpuMemoryLimit = limit;
    Database db(arg(argc, argv, "--db"), config);
    Connection c(&db);
    must(c, "CALL timeout=60000");
    for (const auto& q : c0.setup) {
        must(c, q);
    }
    const auto rowsOf = [&](const std::vector<std::string>& qs) {
        std::string out;
        for (const auto& q : qs) {
            auto o = run(c, q);
            out += (o.ok ? "" : "ERROR: ") + o.text + "\n--\n";
        }
        return out;
    };
    // The truth: `under` without injection, twice (caches warm), then the state.
    const std::string before = rowsOf(c0.verify);
    std::string truth, after;
    for (int i = 0; i < 2; i++) {
        for (size_t k = 0; k < c0.under.size(); k++) {
            auto o = run(c, c0.under[k]);
            if (!o.ok) {
                std::cout << "case " << name << ": fails without injection: " << o.text.substr(0, 300) << "\n";
                return 1;
            }
            truth = o.text;
        }
        after = rowsOf(c0.verify);
        for (const auto& q : c0.undo) {
            must(c, q);
        }
        if (c0.write && c0.undo.empty() && i == 0) {
            break; // not repeatable: the state moves on (handled below by reopening the truth each run)
        }
    }
    cudaDeviceSynchronize();
    const bool repeatable = !c0.write || !c0.undo.empty() || rowsOf(c0.verify) == before;
    uint64_t baseline = gpu::memoryUsed();
    const uint64_t hostBaseline = gpu::hostOverflowBytes();
    int64_t right = 0, cleanErrors = 0, wrong = 0, dirty = 0, leaks = 0, broken = 0, notResource = 0;
    uint64_t worstLeak = 0;
    std::string state = rowsOf(c0.verify);
    int64_t quiet = 0; // runs in a row that no injected failure reached
    int64_t skip = 0;
    for (; skip <= maxSkip; skip += stepBy) {
        std::printf("skip %ld\r", static_cast<long>(skip));
        std::fflush(stdout);
        const std::string stateBefore = state;
        gpu::injectAllocationFailures(all ? 1000000000 : 1, skip);
        bool ok = true;
        std::string rows, error;
        for (size_t k = 0; k < c0.under.size() && ok; k++) {
            auto o = run(c, c0.under[k]);
            ok = o.ok;
            (ok ? rows : error) = o.text;
        }
        gpu::injectAllocationFailures(0, 0);
        if (gpu::contextLost()) {
            std::printf("case %s count=%s skip=%ld: CONTEXT LOST: %s\n", name.c_str(), all ? "all" : "1", static_cast<long>(skip), gpu::contextLostReason().c_str());
            return 1;
        }
        state = rowsOf(c0.verify);
        if (ok) {
            right++;
            if (rows != truth && repeatable) {
                wrong++;
                std::printf("case %s count=%s skip=%ld: WRONG ANSWER\n  got  %s\n  want %s\n", name.c_str(), all ? "all" : "1", static_cast<long>(skip),
                    rows.substr(0, 300).c_str(), truth.substr(0, 300).c_str());
            }
            if (!c0.verify.empty() && repeatable && state != after) {
                dirty++;
                std::printf("case %s count=%s skip=%ld: STATE AFTER A SUCCESS DIFFERS\n  got  %s\n  want %s\n", name.c_str(), all ? "all" : "1", static_cast<long>(skip),
                    state.substr(0, 300).c_str(), after.substr(0, 300).c_str());
            }
        } else {
            cleanErrors++;
            if (showErrors) {
                std::printf("case %s count=%s skip=%ld: clean error: %s\n", name.c_str(), all ? "all" : "1", static_cast<long>(skip), error.substr(0, 300).c_str());
            }
            const bool resource = error.find("memory") != std::string::npos || error.find("injected") != std::string::npos ||
                                  error.find("bad_alloc") != std::string::npos || error.find("Memory") != std::string::npos;
            if (!resource) {
                notResource++;
                std::printf("case %s count=%s skip=%ld: error is not a memory error: %s\n", name.c_str(), all ? "all" : "1", static_cast<long>(skip), error.substr(0, 400).c_str());
            }
            // A failed statement of several: the earlier ones committed (auto-commit), the state is one of the prefixes.
            if (c0.under.size() == 1 && state != stateBefore) {
                dirty++;
                std::printf("case %s count=%s skip=%ld: A FAILED STATEMENT CHANGED THE DATA (%s)\n  got  %s\n  want %s\n", name.c_str(), all ? "all" : "1",
                    static_cast<long>(skip), error.substr(0, 200).c_str(), state.substr(0, 300).c_str(), stateBefore.substr(0, 300).c_str());
            }
        }
        // Back to the starting state, then the next statement must work and be right.
        for (const auto& q : c0.undo) {
            auto o = run(c, q);
            if (!o.ok && o.text.find("does not exist") == std::string::npos && o.text.find("not exist") == std::string::npos &&
                o.text.find("No ") == std::string::npos) {
                std::printf("case %s count=%s skip=%ld: undo failed: %s <= %s\n", name.c_str(), all ? "all" : "1", static_cast<long>(skip), o.text.substr(0, 300).c_str(), q.c_str());
            }
        }
        if (repeatable) {
            std::string again;
            bool againOk = true;
            for (size_t k = 0; k < c0.under.size() && againOk; k++) {
                auto o = run(c, c0.under[k]);
                againOk = o.ok;
                again = o.text;
            }
            if (!againOk || again != truth) {
                broken++;
                std::printf("case %s count=%s skip=%ld: THE NEXT RUN IS %s: %s\n", name.c_str(), all ? "all" : "1", static_cast<long>(skip), againOk ? "WRONG" : "FAILING",
                    again.substr(0, 400).c_str());
            }
            for (const auto& q : c0.undo) {
                run(c, q);
            }
            state = rowsOf(c0.verify);
        }
        cudaDeviceSynchronize();
        const uint64_t used = gpu::memoryUsed();
        const uint64_t host = gpu::hostOverflowBytes();
        if (used > baseline + (uint64_t{1} << 20) || host > hostBaseline) {
            leaks++;
            worstLeak = std::max(worstLeak, used - baseline);
            std::printf("case %s count=%s skip=%ld: memory after is %.2f MiB above the baseline of %.2f MiB (host overflow %+.2f MiB)%s\n", name.c_str(), all ? "all" : "1",
                static_cast<long>(skip), mib(used - baseline), mib(baseline), mib(host) - mib(hostBaseline), ok ? "" : (" after: " + error.substr(0, 120)).c_str());
            baseline = used; // report growth once
        }
        quiet = ok ? quiet + 1 : 0;
        if (ok && all && quiet >= 3) {
            break; // every allocation of the statements passed before the failures began
        }
    }
    std::printf("case %-16s count=%-3s skips 0..%ld: right=%ld clean_errors=%ld (not memory errors: %ld) wrong=%ld data_changed=%ld next_run_bad=%ld leaks=%ld (worst %.2f MiB) used_now=%.2f MiB\n",
        name.c_str(), all ? "all" : "1", static_cast<long>(skip), static_cast<long>(right), static_cast<long>(cleanErrors), static_cast<long>(notResource),
        static_cast<long>(wrong), static_cast<long>(dirty), static_cast<long>(broken), static_cast<long>(leaks), mib(worstLeak), mib(gpu::memoryUsed()));
    return wrong + dirty + broken > 0 ? 1 : 0;
}

// Item 6 (OPS-06): does a statement's account return to zero, and does it count what the statement allocates?
// The probe puts its own account around Connection::query (query_memory_quota stays 0, so the connection adopts the
// thread's account, as it does for nested statements) and reads it afterwards.
//   memprobe quota --db DB(copy) --tmp DIR
int quotaMode(int argc, char** argv) {
    const uint64_t limit = limitOf(argc, argv, "2048");
    const std::string tmp = arg(argc, argv, "--tmp");
    SystemConfig config;
    config.gpuMemoryLimit = limit;
    Database db(arg(argc, argv, "--db"), config);
    Connection c(&db);
    const auto measure = [&](const char* label, const std::string& q, bool releaseOnOtherThread, bool keep = false) {
        cudaDeviceSynchronize();
        const uint64_t usedBefore = gpu::memoryUsed();
        gpu::resetMemoryPeak();
        auto account = std::make_shared<gpu::QueryMemoryAccount>(uint64_t{1} << 40);
        std::unique_ptr<QueryResult> result;
        {
            gpu::QueryMemoryScope scope(account);
            result = c.query(q);
        }
        cudaDeviceSynchronize();
        const bool ok = result->isSuccess();
        const std::string error = ok ? "" : result->getErrorMessage().substr(0, 120);
        const uint64_t afterStatement = account->used();
        const uint64_t poolPeakDelta = gpu::memoryPeak() - usedBefore;
        const uint64_t poolAfter = gpu::memoryUsed();
        if (releaseOnOtherThread) {
            std::thread([&] { result.reset(); }).join();
        } else {
            result.reset();
        }
        cudaDeviceSynchronize();
        std::printf("%-34s ok=%d account: peak=%10lu after_statement=%10lu after_result_release=%10lu | pool: peak_delta=%10lu growth_after_release=%+ld%s%s\n", label, ok,
            static_cast<unsigned long>(account->peak()), static_cast<unsigned long>(afterStatement), static_cast<unsigned long>(account->used()),
            static_cast<unsigned long>(poolPeakDelta), static_cast<long>(gpu::memoryUsed()) - static_cast<long>(usedBefore), error.empty() ? "" : " ERROR ", error.c_str());
        (void)poolAfter;
        (void)keep;
        std::fflush(stdout);
    };
    const std::string scan = "MATCH (a:Person)-[k:Knows]->(b:Person) WHERE k.weight * 3.1 + 1.0 > 2.5 AND b.age < 60 RETURN a.id, b.id, k.weight ORDER BY k.weight DESC LIMIT 50000";
    measure("cold: first read of the tables", scan, false);
    measure("warm: same read", scan, false);
    measure("warm: result freed on a thread", scan, true);
    must(c, "CALL gpu_streams=4");
    measure("warm: gpu_streams=4", scan, false);
    measure("warm: gpu_streams=4, other thread", scan, true);
    must(c, "CALL gpu_streams=1");
    measure("recursive (first: builds CSR?)", "MATCH (a:Person {id: 77})-[:Knows*1..3]->(b:Person) RETURN count(*)", false);
    measure("recursive again", "MATCH (a:Person {id: 77})-[:Knows*1..3]->(b:Person) RETURN count(*)", false);
    measure("backward extend (first)", "MATCH (a:Person)<-[:Knows]-(b:Person) WHERE a.id < 100 RETURN count(*)", false);
    measure("backward extend again", "MATCH (a:Person)<-[:Knows]-(b:Person) WHERE a.id < 100 RETURN count(*)", false);
    measure("point lookup (first: pk index?)", "MATCH (p:Post {id: 4242}) RETURN p.length", false);
    measure("point lookup again", "MATCH (p:Post {id: 4243}) RETURN p.length", false);
    must(c, "CREATE NODE TABLE S(id INT64, x INT64, s STRING, PRIMARY KEY(id))");
    measure("write: CREATE 20000 rows", "UNWIND range(1, 20000) AS i CREATE (:S {id: i, x: i, s: 'row'})", false);
    measure("write: SET", "MATCH (n:S) SET n.x = n.x + 1", false);
    measure("write: DELETE", "MATCH (n:S) WHERE n.id % 2 = 0 DELETE n", false);
    measure("COPY 2000 rows", "COPY S FROM '" + tmp + "/soak.csv' (header=true, ignore_errors=true)", false);
    measure("CHECKPOINT", "CHECKPOINT", false);
    measure("PROJECT_GRAPH", "CALL PROJECT_GRAPH('G', ['Person'], ['Knows'])", false);
    measure("page_rank", "CALL page_rank('G') RETURN count(*)", false);
    measure("DROP_PROJECTED_GRAPH", "CALL DROP_PROJECTED_GRAPH('G')", false);
    must(c, "CREATE NODE TABLE vec(id INT64 PRIMARY KEY, emb FLOAT[16])");
    measure("COPY vectors", "COPY vec FROM ('" + tmp + "/ids.npy', '" + tmp + "/base.npy') BY COLUMN", false);
    measure("CREATE_VECTOR_INDEX", "CALL CREATE_VECTOR_INDEX('vec', 'ix', 'emb', metric := 'l2')", false);
    measure("QUERY_VECTOR_INDEX", "CALL QUERY_VECTOR_INDEX('vec', 'ix', [0.1,0.2,0.3,0.4,0.5,0.6,0.7,0.8,0.9,1.0,1.1,1.2,1.3,1.4,1.5,1.6], 5) RETURN node.id", false);
    measure("DROP_VECTOR_INDEX", "CALL DROP_VECTOR_INDEX('vec', 'ix')", false);

    // The setting itself, swept: every statement ends right or with the quota's error, and the next statement works.
    const std::vector<std::string> statements = {scan, "MATCH (a:Person {id: 77})-[:Knows*1..3]->(b:Person) RETURN count(*)",
        "MATCH (a:Person) RETURN a.lastName, count(*) ORDER BY count(*) DESC, a.lastName LIMIT 10", "CALL PROJECT_GRAPH('H', ['Person'], ['Knows'])",
        "CALL page_rank('H') RETURN count(*)", "CALL wcc('H') RETURN count(DISTINCT group_id)", "CALL louvain('H') RETURN count(*) > 0",
        "CALL CREATE_VECTOR_INDEX('vec', 'iy', 'emb', metric := 'l2')",
        "CALL QUERY_VECTOR_INDEX('vec', 'iy', [0.1,0.2,0.3,0.4,0.5,0.6,0.7,0.8,0.9,1.0,1.1,1.2,1.3,1.4,1.5,1.6], 5) RETURN count(*)",
        "UNWIND range(100001, 104000) AS i CREATE (:S {id: i, x: i, s: 'q'})", "MATCH (n:S) WHERE n.id > 100000 DELETE n"};
    std::vector<std::string> truth;
    for (const auto& q : statements) {
        auto o = run(c, q);
        truth.push_back(o.ok ? o.text : "ERROR " + o.text);
    }
    run(c, "CALL DROP_PROJECTED_GRAPH('H')");
    run(c, "CALL DROP_VECTOR_INDEX('vec', 'iy')");
    int64_t right = 0, quotaErrors = 0, other = 0, wrong = 0;
    for (uint64_t quota = 4096; quota <= (uint64_t{1} << 30); quota *= 2) {
        must(c, "CALL query_memory_quota=" + std::to_string(quota));
        for (size_t i = 0; i < statements.size(); i++) {
            auto o = run(c, statements[i]);
            if (gpu::contextLost()) {
                std::printf("CONTEXT LOST at quota %lu: %s\n", static_cast<unsigned long>(quota), statements[i].c_str());
                return 1;
            }
            if (o.ok) {
                right++;
                if (o.text != truth[i] && truth[i].rfind("ERROR", 0) != 0) {
                    wrong++;
                    std::printf("quota %lu: WRONG: %s\n  got %s\n  want %s\n", static_cast<unsigned long>(quota), statements[i].substr(0, 80).c_str(), o.text.substr(0, 200).c_str(),
                        truth[i].substr(0, 200).c_str());
                }
            } else if (o.text.find("quota") != std::string::npos) {
                quotaErrors++;
            } else {
                other++;
                std::printf("quota %lu: other error: %s <= %s\n", static_cast<unsigned long>(quota), o.text.substr(0, 300).c_str(), statements[i].substr(0, 80).c_str());
            }
        }
        must(c, "CALL query_memory_quota=0");
        run(c, "CALL DROP_PROJECTED_GRAPH('H')");
        run(c, "CALL DROP_VECTOR_INDEX('vec', 'iy')");
        run(c, "MATCH (n:S) WHERE n.id > 100000 DELETE n");
    }
    auto governor = run(c, "CALL BM_INFO() RETURN `statements running`, `admission waits`, `memory retries`");
    std::printf("quota sweep 4 KiB..1 GiB over %zu statements: right=%ld quota_errors=%ld other_errors=%ld wrong=%ld | running/waits/retries now: %s\n", statements.size(),
        static_cast<long>(right), static_cast<long>(quotaErrors), static_cast<long>(other), static_cast<long>(wrong), governor.text.c_str());
    return 0;
}

// Item 9: several connections on one pool. Small statements on `--small` connections, alone and while one connection
// loops a large statement; latency and failures of the small ones.
//   memprobe multi --db DB1m --limit-mib 1024 [--small 4] [--seconds 8] [--large 'statement']
int multiMode(int argc, char** argv) {
    SystemConfig config;
    config.gpuMemoryLimit = limitOf(argc, argv, "1024");
    Database db(arg(argc, argv, "--db"), config);
    const int smallThreads = std::stoi(arg(argc, argv, "--small", "4"));
    const double seconds = std::stod(arg(argc, argv, "--seconds", "8"));
    const std::string large = arg(argc, argv, "--large",
        "MATCH (a:Person)-[:Knows]->(b:Person)-[:Knows]->(c:Person) WHERE a.id < 60000 RETURN c.gender, count(*), sum(c.age), avg(b.score)");
    {
        Connection warm(&db);
        must(warm, "MATCH (p:Person {id: 5})-[:Knows]->(b:Person) RETURN count(*)");
        must(warm, "MATCH (p:Person {id: 5}) RETURN p.firstName");
        const auto t = Clock::now();
        auto o = run(warm, large);
        std::printf("large statement alone: %.1f ms %s\n", msSince(t), o.ok ? "" : o.text.substr(0, 200).c_str());
    }
    const auto phase = [&](const char* label, bool withLarge) {
        std::atomic<bool> stop{false};
        std::atomic<int64_t> largeRuns{0}, largeFailures{0};
        std::thread big;
        if (withLarge) {
            big = std::thread([&] {
                Connection c(&db);
                while (!stop) {
                    auto o = run(c, large);
                    largeRuns++;
                    largeFailures += o.ok ? 0 : 1;
                }
            });
            std::this_thread::sleep_for(std::chrono::milliseconds(50));
        }
        std::vector<std::vector<double>> latencies(static_cast<size_t>(smallThreads));
        std::atomic<int64_t> failures{0};
        std::mutex errorMutex;
        std::string firstError;
        std::vector<std::thread> threads;
        const auto start = Clock::now();
        for (int t = 0; t < smallThreads; t++) {
            threads.emplace_back([&, t] {
                Connection c(&db);
                std::mt19937_64 rng(static_cast<uint64_t>(t) + 1);
                while (msSince(start) < seconds * 1000) {
                    const auto id = std::to_string(rng() % 1000000);
                    const std::string q = rng() % 2 ? "MATCH (p:Person {id: " + id + "}) RETURN p.firstName, p.age"
                                                    : "MATCH (p:Person {id: " + id + "})-[:Knows]->(b:Person) RETURN count(*), max(b.age)";
                    const auto t0 = Clock::now();
                    auto o = run(c, q);
                    latencies[static_cast<size_t>(t)].push_back(msSince(t0));
                    if (!o.ok) {
                        failures++;
                        std::lock_guard lock(errorMutex);
                        if (firstError.empty()) {
                            firstError = o.text.substr(0, 300);
                        }
                    }
                }
            });
        }
        for (auto& t : threads) {
            t.join();
        }
        stop = true;
        if (big.joinable()) {
            big.join();
        }
        std::vector<double> all;
        for (auto& l : latencies) {
            all.insert(all.end(), l.begin(), l.end());
        }
        std::sort(all.begin(), all.end());
        const auto pct = [&](double p) { return all.empty() ? 0.0 : all[std::min(all.size() - 1, static_cast<size_t>(p * static_cast<double>(all.size())))]; };
        const auto host = gpu::hostOverflow();
        std::printf("%-22s small statements=%6zu p50=%8.2f ms p95=%8.2f ms p99=%8.2f ms max=%9.2f ms failures=%ld | large runs=%ld failures=%ld | host overflow peak %.1f MiB %s\n",
            label, all.size(), pct(0.5), pct(0.95), pct(0.99), all.empty() ? 0.0 : all.back(), static_cast<long>(failures.load()),
            static_cast<long>(largeRuns.load()), static_cast<long>(largeFailures.load()), mib(host.peakBytes), firstError.c_str());
        std::fflush(stdout);
    };
    phase("small alone", false);
    phase("small + one large", true);
    phase("small alone again", false);
    Connection c(&db);
    auto governor = run(c, "CALL BM_INFO() RETURN `statements running`, `admission waits`, `memory retries`, `allocation reliefs`");
    std::printf("running/admission waits/retries alone/reliefs: %s\n", governor.text.c_str());
    return 0;
}

// Item 2: results that outlive what produced them. A result is read (first read copies to the host) and released
// after its connection and database are gone, on another thread; its rows must be those of the same statement read
// at once, and device memory must end at zero.
//   memprobe outlive --db DB
int outliveMode(int argc, char** argv) {
    SystemConfig config;
    config.gpuMemoryLimit = limitOf(argc, argv, "1024");
    const std::vector<std::string> queries = {
        "MATCH (p:Person) RETURN p.id, p.firstName, p.score",                                  // whole columns of a table
        "MATCH (p:Person) WHERE p.age > 40 RETURN p.id, p.lastName ORDER BY p.id LIMIT 50000", // computed
        "MATCH (a:Person)-[k:Knows]->(b:Person) WHERE a.id < 2000 RETURN a.id, b.id, k.weight",
        "MATCH (c:City) RETURN c",
    };
    std::vector<std::string> truth;
    std::vector<std::unique_ptr<QueryResult>> kept;
    std::vector<std::unique_ptr<cudf::table>> tables;
    std::vector<uint64_t> tableRows;
    {
        auto db = std::make_unique<Database>(arg(argc, argv, "--db"), config);
        auto c = std::make_unique<Connection>(db.get());
        for (const auto& q : queries) {
            auto now = c->query(q);
            truth.push_back(now->isSuccess() ? now->toString() : "ERROR " + now->getErrorMessage());
            kept.push_back(c->query(q)); // not read yet: still on the device
            auto third = c->query(q);
            tableRows.push_back(third->getNumRows());
            tables.push_back(third->releaseDeviceTable());
        }
        c.reset();
        db.reset();
    }
    cudaDeviceSynchronize();
    std::printf("database and connection closed: device memory in use %.2f MiB (held by %zu unread results and %zu released tables)\n", mib(gpu::memoryUsed()),
        kept.size(), tables.size());
    int bad = 0;
    std::thread([&] {
        gpu::bindThread();
        for (size_t i = 0; i < kept.size(); i++) {
            std::string late;
            try {
                late = kept[i]->toString();
            } catch (const std::exception& e) {
                late = std::string("EXCEPTION ") + e.what();
            }
            const bool same = late == truth[i];
            bad += same ? 0 : 1;
            std::printf("result %zu read after close on another thread: %s (%zu bytes of rows)%s\n", i, same ? "same rows" : "DIFFERENT", late.size(),
                same ? "" : (" got: " + late.substr(0, 200)).c_str());
            const bool rows = static_cast<uint64_t>(tables[i]->num_rows()) == tableRows[i];
            bad += rows ? 0 : 1;
            std::printf("released table %zu: %d rows, %s\n", i, tables[i]->num_rows(), rows ? "as counted" : "ROW COUNT DIFFERS");
        }
        kept.clear();
        tables.clear();
    }).join();
    cudaDeviceSynchronize();
    std::printf("everything released: device memory in use %.2f MiB, host overflow %.2f MiB\n", mib(gpu::memoryUsed()), mib(gpu::hostOverflowBytes()));
    return bad == 0 && gpu::memoryUsed() == 0 ? 0 : 1;
}

// memprobe q --db DB [--limit-mib N] -- 'statement' ...: runs the statements and prints their rows.
int queryMode(int argc, char** argv) {
    SystemConfig config;
    config.gpuMemoryLimit = limitOf(argc, argv, "1024");
    config.hostMemoryLimit = std::stoull(arg(argc, argv, "--host-limit-mib", "0")) << 20;
    config.enableCompression = arg(argc, argv, "--compression", "1") != "0"; // X-3: what a checkpoint's ZSTD takes
    Database db(arg(argc, argv, "--db"), config);
    Connection c(&db);
    bool on = false;
    for (int i = 2; i < argc; i++) {
        if (std::string(argv[i]) == "--") {
            on = true;
            continue;
        }
        if (!on) {
            continue;
        }
        gpu::resetMemoryPeak();
        const auto t = Clock::now();
        auto o = run(c, argv[i]);
        const auto host = gpu::hostOverflow();
        std::cout << "> " << argv[i] << "\n" << (o.ok ? "" : "ERROR: ") << o.text.substr(0, 4000) << "\n(" << msSince(t) << " ms; device used " << mib(gpu::memoryUsed())
                  << " MiB, peak " << mib(gpu::memoryPeak()) << " MiB, host overflow " << mib(host.bytes) << " of " << mib(host.limit) << " MiB, peak " << mib(host.peakBytes) << ")\n";
    }
    return 0;
}

} // namespace

int main(int argc, char** argv) {
    if (argc < 2) {
        std::cerr << "usage: memprobe <mode> ...\n";
        return 2;
    }
    const std::string mode = argv[1];
    try {
        if (mode == "facts") {
            return facts();
        }
        if (mode == "load") {
            return load(argc, argv);
        }
        if (mode == "limit") {
            return limitMode(argc, argv);
        }
        if (mode == "oom") {
            return oomMode(argc, argv);
        }
        if (mode == "quota") {
            return quotaMode(argc, argv);
        }
        if (mode == "multi") {
            return multiMode(argc, argv);
        }
        if (mode == "outlive") {
            return outliveMode(argc, argv);
        }
        if (mode == "soak") {
            return soakMode(argc, argv);
        }
        if (mode == "frag") {
            return fragMode(argc, argv);
        }
        if (mode == "q") {
            return queryMode(argc, argv);
        }
        if (mode == "waits") {
            return waitsMode(argc, argv);
        }
        if (mode == "streams") {
            return streamsMode(argc, argv);
        }
    } catch (const std::exception& e) {
        std::cerr << "memprobe: " << e.what() << "\n";
        return 1;
    }
    std::cerr << "unknown mode " << mode << "\n";
    return 2;
}
