// BM-40: replays an agent workload log (PL-54, benchmark/tools/gen_agent_log.py) at growing rates, with
// the batch scheduler off and with windows of a few milliseconds: the latency / throughput curve. Open
// loop. The answers of the batched run are checked against the reference, request by request, before
// anything is timed; a mismatch stops the benchmark.
//
//   agent_bench --dataset csv-dir --log FILE --out DIR [--work-dir DIR] [--speeds 1,2,4,...] [--windows 0,1,2,5]
//               [--reps 3] [--connections 64] [--gpu-memory BYTES] [--reference-db PATH]
#include <algorithm>
#include <chrono>
#include <cstdio>
#include <filesystem>
#include <fstream>
#include <iostream>
#include <mutex>
#include <regex>
#include <sstream>

#include "e2e_file.h"
#include "creekdb/workload_replay.h"
#include "creekdb_session.h"
#include "kuzu_shell.h"
#include "kuzu_test_file.h"
#include "process.h"

using namespace creekdb;
using namespace creekdb::check;
namespace fs = std::filesystem;

namespace {

std::string command(const std::string& cmd) {
    std::string out;
    FILE* p = popen((cmd + " 2>/dev/null").c_str(), "r");
    if (!p) {
        return "";
    }
    char buf[512];
    while (std::fgets(buf, sizeof(buf), p)) {
        out += buf;
    }
    pclose(p);
    while (!out.empty() && (out.back() == '\n' || out.back() == ' ')) {
        out.pop_back();
    }
    return out;
}

std::string gpuState() {
    return command("nvidia-smi --query-gpu=utilization.gpu,memory.used --format=csv,noheader,nounits | tr -d ' ' | tr ',' '/'") + " " +
           command("nvidia-smi --query-compute-apps=pid --format=csv,noheader | wc -l") + "p load " +
           command("cut -d' ' -f1 /proc/loadavg");
}

std::string literal(const Value& v) {
    if (v.isNull()) {
        return "NULL";
    }
    if (v.type().id() == TypeID::STRING) {
        return "'" + v.str() + "'";
    }
    return v.toString();
}

std::string substitute(const std::string& text, const Parameters& params) {
    std::string out;
    for (size_t i = 0; i < text.size(); i++) {
        if (text[i] == '$') {
            size_t j = i + 1;
            while (j < text.size() && (std::isalnum(static_cast<unsigned char>(text[j])) || text[j] == '_')) {
                j++;
            }
            auto it = params.find(text.substr(i + 1, j - i - 1));
            if (it != params.end()) {
                out += literal(it->second);
                i = j - 1;
                continue;
            }
        }
        out += text[i];
    }
    return out;
}

std::vector<double> parseList(const std::string& text) {
    std::vector<double> out;
    std::stringstream ss(text);
    for (std::string w; std::getline(ss, w, ',');) {
        out.push_back(std::stod(w));
    }
    return out;
}

} // namespace

int main(int argc, char** argv) {
    std::string dataset, logPath, out, work, kuzu = CREEKDB_KUZU_SHELL, refDb, ladybug = CREEKDB_LADYBUG_ROOT;
    std::vector<double> speeds = {1, 2, 4, 8, 16, 32}, windows = {0, 1, 2, 5};
    int reps = 3;
    size_t connections = 64;
    uint64_t gpuMemory = uint64_t{2} << 30;
    for (int i = 1; i < argc; i++) {
        std::string a = argv[i];
        auto value = [&]() { return std::string(argv[++i]); };
        if (a == "--dataset") dataset = value();
        else if (a == "--log") logPath = value();
        else if (a == "--out") out = value();
        else if (a == "--work-dir") work = value();
        else if (a == "--speeds") speeds = parseList(value());
        else if (a == "--windows") windows = parseList(value());
        else if (a == "--reps") reps = std::stoi(value());
        else if (a == "--connections") connections = std::stoull(value());
        else if (a == "--gpu-memory") gpuMemory = std::stoull(value());
        else if (a == "--reference-db") refDb = value();
        else {
            std::cerr << "unknown option " << a << "\n";
            return 2;
        }
    }
    if (dataset.empty() || logPath.empty() || out.empty() || refDb.empty()) {
        std::cerr << "usage: agent_bench --dataset CSV_DIR --log FILE --out DIR --reference-db PATH ...\n";
        return 2;
    }
    if (work.empty()) work = out;
    fs::create_directories(out);
    fs::create_directories(work);
    auto entries = readWorkloadLog(logPath);
    SystemConfig config;
    config.gpuMemoryLimit = gpuMemory;
    const std::string dbDir = work + "/agent_db";
    removeAll(dbDir);
    Database database(dbDir, config);
    {
        Connection conn(&database);
        std::istringstream in(readFile(ladybug + "/benchmark/serialize.cypher"));
        for (std::string line; std::getline(in, line);) {
            if (line.find_first_not_of(" \t\r") == std::string::npos) {
                continue;
            }
            auto r = conn.query(replaceAll(line, "{}", dataset));
            if (!r->isSuccess()) {
                std::cerr << "load: " << line << ": " << r->getErrorMessage() << "\n";
                return 1;
            }
        }
    }
    std::ofstream report(out + "/agent_replay.tsv");
    // Check: every request's answer under the scheduler against the reference's.
    {
        std::vector<ResultTable> mine(entries.size());
        std::mutex lock;
        ReplayOptions check;
        check.batchWindowMs = 2;
        check.connections = connections;
        check.speed = 4;
        check.onResult = [&](size_t i, QueryResult& r) {
            ResultTable t = toResultTable(r);
            std::lock_guard g(lock);
            mine[i] = std::move(t);
        };
        auto first = replayWorkload(database, entries, check);
        std::vector<std::string> statements;
        for (const auto& e : entries) {
            statements.push_back(substitute(e.statement, e.parameters));
        }
        KuzuShell shell(kuzu, work + "/scratch");
        auto ref = shell.run(refDb, statements, 3600, true);
        size_t wrong = 0, checked = 0;
        std::string firstDiff;
        for (size_t i = 0; i < entries.size(); i++) {
            if (i >= ref.results.size() || !ref.results[i].ok) {
                continue;
            }
            checked++;
            auto c = compareRows(ref.results[i].rows, mine[i].rows, {}, "reference", "ours");
            if (!c.equal) {
                wrong++;
                if (firstDiff.empty()) {
                    firstDiff = statements[i] + "\n" + c.diff;
                }
            }
        }
        report << "# verified " << checked - wrong << " of " << entries.size() << " requests against the reference, window 2 ms; "
               << first.failed << " failed; " << first.batches << " batches, largest " << first.largestBatch << "\n";
        report.flush();
        std::cerr << checked - wrong << " of " << entries.size() << " requests verified\n";
        if (wrong > 0 || first.failed > 0) {
            report << "# MISMATCH, not timed: " << firstDiff.substr(0, 3000) << "\n";
            if (first.failed) {
                for (const auto& r : first.requests) {
                    if (!r.success) {
                        report << "# first failure: " << r.error.substr(0, 500) << "\n";
                        break;
                    }
                }
            }
            return 1;
        }
    }
    report << "window_ms\tspeed\trep\trequests\tfailed\tduration_ms\tthroughput_rps\tmean_ms\tp50_ms\tp90_ms\tp99_ms\tmax_ms\tbatches\tgpu_before\tgpu_after\n";
    for (double window : windows) {
        for (double speed : speeds) {
            for (int rep = 0; rep < reps; rep++) {
                ReplayOptions o;
                o.batchWindowMs = static_cast<int64_t>(window);
                o.connections = connections;
                o.speed = speed;
                std::string before = gpuState();
                auto r = replayWorkload(database, entries, o);
                report << window << "\t" << speed << "\t" << rep << "\t" << r.requests.size() << "\t" << r.failed << "\t" << r.durationMs << "\t" << r.throughput << "\t"
                       << r.meanMs << "\t" << r.p50Ms << "\t" << r.p90Ms << "\t" << r.p99Ms << "\t" << r.maxMs << "\t" << r.batches << "\t" << before << "\t" << gpuState() << "\n";
                report.flush();
                std::cerr << "window " << window << " speed " << speed << ": " << r.toString() << "\n";
            }
        }
    }
    removeAll(dbDir);
    removeAll(work + "/scratch");
    return 0;
}
