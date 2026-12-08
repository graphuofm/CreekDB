// Referential integrity under concurrent writers, through the public API only: connections create and delete
// nodes and the edges between them at the same time. No edge may outlive one of its nodes: in every snapshot
// the edges listed forward and backward are the same and their end nodes exist, and at the end, once every
// volatile node went with DETACH DELETE, the hubs have no edge left and can be deleted without DETACH.
//
//   acid_refint --dir D [--threads N] [--seconds S] [--seed S] [--cpu-threshold T]
//
// Exit status 0: every check held. 1: a violation, printed.
#include <creekdb/creekdb.h>

#include "temp_dir.h"

#include <atomic>
#include <chrono>
#include <cstdint>
#include <iostream>
#include <map>
#include <memory>
#include <mutex>
#include <random>
#include <set>
#include <string>
#include <thread>
#include <vector>

namespace {

constexpr int64_t HUBS = 4;
constexpr int64_t FIRST_KEY = 100;
constexpr int64_t KEYS = 24;

std::mutex reportMutex;
std::atomic<int> violations{0};
void violation(const std::string& what) {
    std::lock_guard lock(reportMutex);
    if (violations++ < 20) {
        std::cout << "VIOLATION: " << what << std::endl;
    }
}

std::map<std::string, int64_t> outcomes;
void outcome(const std::string& e) {
    std::lock_guard lock(reportMutex);
    std::string text;
    for (char ch : e.substr(0, 100)) {
        text += ch >= '0' && ch <= '9' ? '#' : ch;
    }
    outcomes[text]++;
}

std::vector<std::string> rows(creekdb::Connection& c, const std::string& text, bool& ok) {
    std::vector<std::string> out;
    auto r = c.query(text);
    if (!r->isSuccess()) {
        ok = false;
        outcome("read failed: " + r->getErrorMessage());
        return out;
    }
    for (uint64_t i = 0; i < r->getNumRows(); i++) {
        std::string s;
        for (uint64_t col = 0; col < r->getNumColumns(); col++) {
            creekdb::Value v = r->getValue(i, col);
            s += (col ? "|" : "") + (v.isNull() ? std::string("NULL") : v.toString());
        }
        out.push_back(std::move(s));
    }
    return out;
}

// The invariants of one snapshot (call inside a READ ONLY transaction, or on a database at rest).
void checkSnapshot(creekdb::Connection& c, const std::string& when) {
    bool ok = true;
    auto nodes = rows(c, "MATCH (n:N) RETURN n.id ORDER BY n.id", ok);
    auto fwd = rows(c, "MATCH (a:N)-[e:E]->(b:N) RETURN a.id, b.id, e.w ORDER BY a.id, b.id, e.w", ok);
    auto bwd = rows(c, "MATCH (b:N)<-[e:E]-(a:N) RETURN a.id, b.id, e.w ORDER BY a.id, b.id, e.w", ok);
    auto count = rows(c, "MATCH ()-[e:E]->() RETURN count(*)", ok);
    if (!ok) {
        return;
    }
    std::set<std::string> ids(nodes.begin(), nodes.end());
    if (ids.size() != nodes.size()) {
        violation(when + ": a node id is listed twice");
    }
    if (fwd != bwd) {
        violation(when + ": " + std::to_string(fwd.size()) + " edges forward, " + std::to_string(bwd.size()) +
                  " backward, or different ones");
    }
    if (count.size() != 1 || count[0] != std::to_string(fwd.size())) {
        violation(when + ": count(*) of the edges is " + (count.empty() ? "?" : count[0]) + ", the listing has " +
                  std::to_string(fwd.size()));
    }
    for (const auto& e : fwd) {
        auto p1 = e.find('|'), p2 = e.find('|', p1 + 1);
        std::string a = e.substr(0, p1), b = e.substr(p1 + 1, p2 - p1 - 1);
        if (!ids.count(a) || !ids.count(b)) {
            violation(when + ": the edge " + e + " has an end that is not a node");
            break;
        }
    }
}

} // namespace

int main(int argc, char** argv) {
    std::string dir;
    int threads = 8;
    double seconds = 10;
    uint64_t seed = 1;
    int64_t cpuThreshold = -1;
    for (int i = 1; i + 1 < argc; i += 2) {
        std::string a = argv[i], v = argv[i + 1];
        if (a == "--dir") {
            dir = v;
        } else if (a == "--threads") {
            threads = std::stoi(v);
        } else if (a == "--seconds") {
            seconds = std::stod(v);
        } else if (a == "--seed") {
            seed = std::stoull(v);
        } else if (a == "--cpu-threshold") {
            cpuThreshold = std::stoll(v);
        }
    }
    if (dir.empty()) {
        std::cerr << "usage: acid_refint --dir D [--threads N] [--seconds S] [--seed S] [--cpu-threshold T]\n";
        return 2;
    }
    acid::TempDir temp(dir);
    creekdb::SystemConfig config;
    config.gpuMemoryLimit = 1ull << 30;
    auto db = std::make_unique<creekdb::Database>(dir, config);
    {
        creekdb::Connection c(db.get());
        for (std::string text : {std::string("CREATE NODE TABLE N(id INT64 PRIMARY KEY, v INT64)"),
                 std::string("CREATE REL TABLE E(FROM N TO N, w INT64)"),
                 "UNWIND range(0, " + std::to_string(HUBS - 1) + ") AS x CREATE (:N {id: x, v: 0})"}) {
            auto r = c.query(text);
            if (!r->isSuccess()) {
                std::cout << text << ": " << r->getErrorMessage() << std::endl;
                return 1;
            }
        }
    }
    std::atomic<bool> stop{false};
    std::vector<std::thread> pool;
    for (int t = 0; t < threads; t++) {
        pool.emplace_back([&, t] {
            creekdb::Connection c(db.get());
            if (cpuThreshold >= 0) {
                c.query("CALL cpu_write_threshold = " + std::to_string(cpuThreshold));
            }
            std::mt19937_64 rng(seed * 1000 + static_cast<uint64_t>(t));
            auto pick = [&](int64_t lo, int64_t hi) { return std::uniform_int_distribution<int64_t>(lo, hi)(rng); };
            while (!stop.load()) {
                std::string k = std::to_string(FIRST_KEY + pick(0, KEYS - 1)), hub = std::to_string(pick(0, HUBS - 1));
                std::string text;
                switch (pick(0, 9)) {
                case 0:
                case 1:
                    text = "CREATE (:N {id: " + k + ", v: 0})";
                    break;
                case 2:
                case 3:
                    text = "MATCH (a:N), (b:N) WHERE a.id = " + k + " AND b.id = " + hub + " CREATE (a)-[:E {w: 1}]->(b)";
                    break;
                case 4:
                case 5:
                    text = "MATCH (a:N), (b:N) WHERE a.id = " + hub + " AND b.id = " + k + " CREATE (a)-[:E {w: 2}]->(b)";
                    break;
                case 6:
                case 7:
                    text = "MATCH (n:N) WHERE n.id = " + k + " DELETE n";
                    break;
                case 8:
                    text = "MATCH (n:N) WHERE n.id = " + k + " DETACH DELETE n";
                    break;
                default:
                    text = "MATCH (a:N)-[e:E]->(b:N) WHERE a.id = " + k + " DELETE e";
                }
                auto r = c.query(text);
                outcome(r->isSuccess() ? "ok: " + text.substr(0, 22) + (text.find("DETACH") != std::string::npos ? " detach" : "")
                                       : r->getErrorMessage());
            }
        });
    }
    std::thread checker([&] {
        creekdb::Connection c(db.get());
        while (!stop.load()) {
            if (c.query("BEGIN TRANSACTION READ ONLY")->isSuccess()) {
                checkSnapshot(c, "in a read-only transaction during the run");
                c.query("COMMIT");
            }
            std::this_thread::sleep_for(std::chrono::milliseconds(5));
        }
    });
    std::this_thread::sleep_for(std::chrono::duration<double>(seconds));
    stop = true;
    for (auto& t : pool) {
        t.join();
    }
    checker.join();
    for (const auto& [e, n] : outcomes) {
        std::cout << "  x" << n << "  " << e << std::endl;
    }
    auto finalChecks = [&](const std::string& when) {
        creekdb::Connection c(db.get());
        checkSnapshot(c, when);
    };
    finalChecks("after the run");
    db.reset();
    db = std::make_unique<creekdb::Database>(dir, config);
    finalChecks("after closing and reopening");
    {
        // Every volatile node goes with its edges; then nothing may hold on to a hub.
        creekdb::Connection c(db.get());
        auto r = c.query("MATCH (n:N) WHERE n.id >= " + std::to_string(FIRST_KEY) + " DETACH DELETE n");
        if (!r->isSuccess()) {
            violation("DETACH DELETE of the volatile nodes failed: " + r->getErrorMessage());
        }
        checkSnapshot(c, "after deleting the volatile nodes");
        bool ok = true;
        auto left = rows(c, "MATCH ()-[e:E]->() RETURN count(*)", ok);
        if (ok && left[0] != "0") {
            violation(left[0] + " edges are left after every volatile node was deleted with DETACH");
        }
        r = c.query("MATCH (n:N) DELETE n");
        if (!r->isSuccess()) {
            violation("the hubs cannot be deleted although every edge had a volatile end: " + r->getErrorMessage());
        }
    }
    db.reset();
    std::cout << (violations.load() ? "FAILED" : "ok") << std::endl;
    return temp.finish(violations.load() ? 1 : 0);
}
