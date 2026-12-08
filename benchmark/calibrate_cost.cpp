// PL-61: measures the coefficients of the GPU cost model: runs operators at growing sizes under
// PROFILE, fits per operator class
//     self time = bytes * nsPerByte + kernels * usPerKernel
// and prints the table for
// src/planner/cost_calibration.cpp. The transfer coefficient comes from reading a cold column of a
// reopened on-disk database.
//
//   build/release/benchmark/calibrate_cost [max rows, default 2000000] [directory for the on-disk run]

#include <algorithm>
#include <chrono>
#include <cstdio>
#include <filesystem>
#include <map>
#include <string>
#include <vector>

#include "creekdb/creekdb.h"
#include "main/query_result_impl.h"

using namespace creekdb;

namespace {

struct Sample {
    double bytes, kernels, ms;
};

void check(const std::unique_ptr<QueryResult>& r, const std::string& text) {
    if (!r->isSuccess()) {
        std::fprintf(stderr, "failed: %s\n%s\n", text.c_str(), r->getErrorMessage().c_str());
        std::exit(1);
    }
}

// Noise on a shared GPU only adds time, so each operator instance keeps its fastest of several runs
// (see main). The fit then takes the median over instances: a low quantile would describe the cheapest
// form of an operator (a global count for HashAggregate) instead of a typical one.
double middle(std::vector<double> v) {
    if (v.empty()) {
        return 0;
    }
    std::nth_element(v.begin(), v.begin() + static_cast<long>(v.size() / 2), v.end());
    return v[v.size() / 2];
}

// Two stages: small inputs give the time per kernel, large ones the time per byte beyond their
// kernels.
void fit(const std::vector<Sample>& samples, double& nsPerByte, double& usPerKernel) {
    std::vector<double> perKernel, perByte;
    for (const auto& s : samples) {
        if (s.bytes < 256 * 1024 && s.kernels > 0) {
            perKernel.push_back(s.ms * 1e3 / s.kernels);
        }
    }
    usPerKernel = middle(perKernel);
    for (const auto& s : samples) {
        if (s.bytes >= 1024 * 1024) {
            perByte.push_back(std::max(0.0, s.ms - s.kernels * usPerKernel / 1e3) * 1e6 / s.bytes);
        }
    }
    nsPerByte = middle(perByte);
}

} // namespace

int main(int argc, char** argv) {
    const int64_t maxRows = argc > 1 ? std::stoll(argv[1]) : 2000000;
    SystemConfig config;
    config.gpuMemoryLimit = uint64_t{3} << 30;
    Database db(":memory:", config);
    Connection conn(&db);
    auto run = [&](const std::string& text) {
        auto r = conn.query(text);
        check(r, text);
        return r;
    };
    run("CREATE NODE TABLE T(id INT64, k INT64, g INT64, v DOUBLE, s STRING, PRIMARY KEY(id))");
    run("CREATE REL TABLE R(FROM T TO T)");
    std::map<std::string, std::vector<Sample>> samples;
    int64_t have = 0;
    for (int64_t n = maxRows / 256; n <= maxRows; n *= 4) {
        run("UNWIND range(" + std::to_string(have) + ", " + std::to_string(n - 1) +
            ") AS i CREATE (:T {id: i, k: i % 1000, g: i % 10, v: CAST(i AS DOUBLE) / 7, s: 'v' + CAST(i % 5000 AS STRING)})");
        run("MATCH (a:T), (b:T) WHERE a.id >= " + std::to_string(have) + " AND b.id = (a.id * 7 + 1) % " + std::to_string(n) +
            " CREATE (a)-[:R]->(b)");
        have = n;
        const std::vector<std::string> queries = {
            "MATCH (a:T) RETURN count(a.k)",
            "MATCH (a:T) WHERE a.k < 500 RETURN count(*)",
            "MATCH (a:T) RETURN a.k + 1 AS x, a.v * 2 AS y LIMIT 1000000000",
            "MATCH (a:T)-[:R]->(b:T) RETURN count(*)",
            "MATCH (a:T)-[:R]->(b:T)-[:R]->(c:T) WHERE a.k < 500 RETURN sum(c.k)",
            "MATCH (a:T)-[:R]->(b:T) WHERE b.k < 100 RETURN a.s, b.s",
            "MATCH (a:T) RETURN a.k, count(*), sum(a.v)",
            "MATCH (a:T) RETURN a.s, count(*)",
            "MATCH (a:T) RETURN DISTINCT a.g, a.k",
            "MATCH (a:T) RETURN a.v ORDER BY a.v DESC",
            "MATCH (a:T) RETURN a.id, a.k ORDER BY a.k LIMIT 100",
            "MATCH (a:T), (b:T) WHERE a.k = b.id AND a.id < " + std::to_string(n / 2) + " RETURN count(*)",
            "MATCH (a:T), (b:T) WHERE a.k = b.k AND a.id < 100 AND b.id < " + std::to_string(n / 2) + " RETURN count(*)",
            "MATCH (a:T) OPTIONAL MATCH (a)-[:R]->(b:T) WHERE b.k < 10 RETURN count(b.id)",
            "UNWIND range(1, " + std::to_string(n) + ") AS x RETURN sum(x)",
            "MATCH (a:T)-[:R*1..3]->(b:T) WHERE a.k = 1 RETURN count(*)",
            "MATCH (a:T)-[:R]->(b:T)-[:R]->(c:T)-[:R]->(a) RETURN count(*)",
        };
        for (const auto& text : queries) {
            run("PROFILE " + text); // this run also loads what the query needs
            std::vector<main::OperatorProfile> best;
            for (int repeat = 0; repeat < 5; repeat++) {
                auto r = run("PROFILE " + text);
                const auto& profile = r->impl().profile;
                if (best.empty()) {
                    best = profile;
                }
                for (size_t i = 0; i < best.size() && i < profile.size(); i++) {
                    best[i].selfMs = std::min(best[i].selfMs, profile[i].selfMs);
                }
            }
            for (const auto& op : best) {
                if (op.estimatedBytes >= 0 && op.selfMs > 0) {
                    samples[op.name].push_back({op.estimatedBytes, op.estimatedKernels, op.selfMs});
                }
            }
        }
        std::fprintf(stderr, "%lld rows done\n", static_cast<long long>(n));
    }
    // Transfer: a cold column of a reopened on-disk database, minus the same read once it is hot.
    double transfer = 0.5;
    {
        auto dir = std::filesystem::temp_directory_path() / "creekdb_calibrate_cost";
        std::filesystem::remove_all(dir);
        const int64_t n = std::min<int64_t>(maxRows, 4000000);
        {
            Database disk(dir.string(), config);
            Connection c(&disk);
            check(c.query("CREATE NODE TABLE C(id INT64, x INT64, PRIMARY KEY(id))"), "create");
            check(c.query("UNWIND range(1, " + std::to_string(n) + ") AS i CREATE (:C {id: i, x: i * 3})"), "insert");
            check(c.query("CHECKPOINT"), "checkpoint");
        }
        // The process keeps one GPU pool; a second database object on the same directory reads
        // its columns from the files.
        Database disk(dir.string(), config);
        Connection c(&disk);
        const std::string read = "MATCH (a:C) RETURN sum(a.x)";
        auto cold = c.query(read);
        check(cold, read);
        auto hot = c.query(read);
        check(hot, read);
        const double bytes = static_cast<double>(n) * 8;
        transfer = std::max(0.0, cold->getExecutionTimeMs() - hot->getExecutionTimeMs()) * 1e6 / bytes;
        std::filesystem::remove_all(dir);
    }
    std::printf("        c.other = {0.5, 50};\n");
    std::printf("        c.transferNsPerByte = %.3f;\n", transfer);
    std::printf("        c.perOperator = {\n");
    for (const auto& [name, list] : samples) {
        double a = 0, b = 0;
        fit(list, a, b);
        std::printf("            {\"%s\", {%.4f, %.2f}}, // %zu samples\n", name.c_str(), a, b, list.size());
    }
    std::printf("        };\n");
    return 0;
}
