// Queries under a device-memory limit (TS-G05): one line per query with the outcome, the time, the
// peak device memory and a hash of the sorted rows, so that runs at different limits can be compared.
//
//   lowmem load --data DIR --db PATH              loads a datagen directory (scale in the directory)
//   lowmem run --db PATH --limit-mib N [--file QUERIES] [--only I] [--repeat R] [--stats]
//
// The default query list is the social queries of TS-G05. A query file has one query per line. Each run
// is one process, because a process has one device limit.
#include <algorithm>
#include <chrono>
#include <cstdint>
#include <cstdio>
#include <cstring>
#include <fstream>
#include <functional>
#include <iostream>
#include <memory>
#include <sstream>
#include <string>
#include <vector>

#include "common/gpu.h"
#include "creekdb/creekdb.h"
#include "main/database_impl.h"
#include "storage/buffer_manager.h"
#include "storage/memory_governor.h"
#include "storage/storage_manager.h"

using namespace creekdb;

namespace {

const std::vector<std::string> SOCIAL = {
    "MATCH (p:Person) RETURN count(*), sum(p.age), min(p.firstName), max(p.lastName), avg(p.score)",
    "MATCH (c:City) RETURN count(*), sum(c.population)",
    "MATCH (p:Post) RETURN p.language, count(*), sum(p.length) ",
    "MATCH ()-[k:Knows]->() RETURN count(*), sum(k.weight)",
    "MATCH ()-[l:Likes]->() RETURN count(*)",
    "MATCH (a:Person)-[t:Transfer]->(b:Person) RETURN count(*), sum(t.amount)",
    "MATCH (p:Person)-[:LivesIn]->(c:City) RETURN c.country, count(*), avg(p.age)",
    "MATCH (a:Person)-[:Knows]->(b:Person) WHERE a.age > 50 AND b.age < 30 RETURN count(*)",
    "MATCH (a:Person)-[:Knows]->(b:Person)-[:Knows]->(c:Person) WHERE a.id < 200 RETURN count(*)",
    "MATCH (a:Person)-[:Knows]->(b:Person)-[:Knows]->(c:Person)-[:Knows]->(a) WHERE a.id < 200 RETURN count(*)",
    "MATCH (p:Post)-[:HasCreator]->(a:Person)-[:LivesIn]->(c:City) RETURN c.name, count(*) ",
    "MATCH (a:Person) RETURN a.gender, a.age, count(*) ORDER BY a.gender, a.age LIMIT 50",
    "MATCH (a:Person {id: 77})-[:Knows*1..2]->(b:Person) RETURN count(*)",
    "MATCH (a:Person {id: 77})-[e:Knows* SHORTEST 1..4]->(b:Person) RETURN length(e), count(*)",
    "MATCH (a:Person) OPTIONAL MATCH (a)-[:Likes]->(p:Post) WHERE a.id < 1000 RETURN count(*), count(p)",
    "MATCH (a:Person) WHERE a.id < 500 WITH a ORDER BY a.score DESC, a.id LIMIT 20 RETURN a.id",
    "MATCH (a:Person) RETURN a.lastName, count(*) ORDER BY count(*) DESC, a.lastName LIMIT 10",
};

std::string arg(int argc, char** argv, const char* name, const std::string& fallback = "") {
    for (int i = 2; i + 1 < argc; i++) {
        if (std::strcmp(argv[i], name) == 0) {
            return argv[i + 1];
        }
    }
    return fallback;
}

bool flag(int argc, char** argv, const char* name) {
    for (int i = 2; i < argc; i++) {
        if (std::strcmp(argv[i], name) == 0) {
            return true;
        }
    }
    return false;
}

std::string readFile(const std::string& path) {
    std::ifstream in(path);
    std::stringstream s;
    s << in.rdbuf();
    return s.str();
}

std::vector<std::string> loadStatements(const std::string& dir) {
    std::vector<std::string> out;
    for (const char* file : {"schema.cypher", "copy.cypher"}) {
        std::string text = readFile(dir + "/" + file);
        const std::string key = "${DATASET_DIR}";
        for (auto at = text.find(key); at != std::string::npos; at = text.find(key, at + dir.size())) {
            text.replace(at, key.size(), dir);
        }
        std::stringstream lines(text);
        std::string statement;
        for (std::string line; std::getline(lines, line);) {
            if (line.empty() || line.rfind("//", 0) == 0) {
                continue;
            }
            statement += line + " ";
            if (line.find(';') != std::string::npos) {
                out.push_back(statement.substr(0, statement.find_last_of(';')));
                statement.clear();
            }
        }
    }
    return out;
}

int load(int argc, char** argv) {
    SystemConfig config;
    config.gpuMemoryLimit = uint64_t{std::stoull(arg(argc, argv, "--limit-mib", "4096"))} << 20;
    Database db(arg(argc, argv, "--db"), config);
    Connection c(&db);
    for (const auto& s : loadStatements(arg(argc, argv, "--data"))) {
        auto r = c.query(s);
        if (!r->isSuccess()) {
            std::cerr << s << "\n" << r->getErrorMessage() << "\n";
            return 1;
        }
    }
    c.query("CHECKPOINT");
    return 0;
}

int run(int argc, char** argv) {
    SystemConfig config;
    config.gpuMemoryLimit = static_cast<uint64_t>(std::stod(arg(argc, argv, "--limit-mib")) * (1 << 20));
    config.enableCompression = !flag(argc, argv, "--no-compression");
    Database db(arg(argc, argv, "--db"), config);
    Connection c(&db);
    c.query("CALL timeout=" + arg(argc, argv, "--timeout-ms", "300000"));
    std::vector<std::string> queries = SOCIAL;
    if (!arg(argc, argv, "--file").empty()) {
        queries.clear();
        std::stringstream lines(readFile(arg(argc, argv, "--file")));
        for (std::string line; std::getline(lines, line);) {
            if (!line.empty()) {
                queries.push_back(line);
            }
        }
    }
    const int only = std::stoi(arg(argc, argv, "--only", "-1"));
    const int repeat = std::stoi(arg(argc, argv, "--repeat", "1"));
    const bool stats = flag(argc, argv, "--stats");
    int answered = 0, asked = 0;
    for (size_t i = 0; i < queries.size(); i++) {
        if (only >= 0 && static_cast<size_t>(only) != i) {
            continue;
        }
        asked++;
        bool ok = true;
        for (int round = 0; round < repeat; round++) {
            gpu::resetMemoryPeak();
            const auto start = std::chrono::steady_clock::now();
            auto r = c.query(queries[i]);
            std::vector<std::string> rows;
            if (r->isSuccess()) {
                for (uint64_t y = 0; y < r->getNumRows(); y++) {
                    std::string row;
                    for (uint64_t x = 0; x < r->getNumColumns(); x++) {
                        row += r->getValue(y, x).toString() + "|";
                    }
                    rows.push_back(std::move(row));
                }
            }
            const double ms = std::chrono::duration<double, std::milli>(std::chrono::steady_clock::now() - start).count();
            std::sort(rows.begin(), rows.end());
            std::string all;
            for (const auto& row : rows) {
                all += row + "\n";
            }
            std::printf("q%-2zu %-4s %10.1f ms device %7.1f host %8.1f MiB rows %-6zu hash %016zx %s\n", i, r->isSuccess() ? "ok" : "FAIL",
                ms, static_cast<double>(gpu::memoryPeak()) / (1 << 20), static_cast<double>(gpu::hostOverflow().peakBytes) / (1 << 20),
                rows.size(), std::hash<std::string>{}(all),
                r->isSuccess() ? (rows.size() == 1 ? rows[0].c_str() : "") : r->getErrorMessage().substr(0, 160).c_str());
            std::fflush(stdout);
            ok = ok && r->isSuccess();
        }
        answered += ok;
    }
    if (stats) {
        const auto s = db.impl().storage().bufferManager().stats();
        std::printf("cache: %.1f MiB of %.1f, %llu misses, %llu evictions, %llu decodes, retries alone %llu\n",
            static_cast<double>(s.deviceBytes) / (1 << 20), static_cast<double>(s.deviceLimit) / (1 << 20),
            static_cast<unsigned long long>(s.misses), static_cast<unsigned long long>(s.evictions),
            static_cast<unsigned long long>(s.decodes),
            static_cast<unsigned long long>(storage::MemoryGovernor::instance().stats().retries));
        std::printf("device pool from the driver at most %.1f MiB; host holds %.1f MiB at the end\n",
            static_cast<double>(gpu::memoryReservedPeak()) / (1 << 20), static_cast<double>(gpu::hostOverflow().bytes) / (1 << 20));
    }
    std::printf("limit %s MiB: %d of %d answered\n", arg(argc, argv, "--limit-mib").c_str(), answered, asked);
    return answered == asked ? 0 : 1;
}

} // namespace

int main(int argc, char** argv) {
    if (argc >= 2 && std::strcmp(argv[1], "load") == 0) {
        return load(argc, argv);
    }
    if (argc >= 2 && std::strcmp(argv[1], "run") == 0) {
        return run(argc, argv);
    }
    std::cerr << "lowmem load --data DIR --db PATH | lowmem run --db PATH --limit-mib N [--file F] [--only I] [--repeat R] [--stats]\n";
    return 2;
}
