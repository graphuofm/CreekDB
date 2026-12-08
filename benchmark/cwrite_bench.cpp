// CW-06: concurrent read / write test and benchmark (guide/14). Many connections mix point reads, point
// writes and scans on one database; every run checks its own correctness:
//   no double success: a seat is sold at most once (SET guarded by a WHERE, plus a UNIQUE ticket);
//   no lost update: the sum of the counters equals the number of acknowledged increments;
//   snapshot reads: a transfer keeps the sum of two accounts, and every reader sees that sum.
// Then an update stream in the style of LDBC SNB Interactive (adds of persons, posts, comments, likes
// and knows, in id order, each a small transaction), with throughput by thread count.
//
//   cwrite_bench [--smoke] [--threads n] [--seconds s] [--persons n] [--dir path] [--gpu-only]
//
// --smoke: small data, a few seconds, exit code 1 on any check that fails. Final measurements wait for
// the test phase (SPEC_DECISIONS CW5).
#include <algorithm>
#include <atomic>
#include <chrono>
#include <cstdio>
#include <cstdlib>
#include <cstring>
#include <filesystem>
#include <mutex>
#include <random>
#include <string>
#include <thread>
#include <vector>

#include "creekdb/creekdb.h"
#include "main/database_impl.h"
#include "storage/delta_store.h"
#include "storage/storage_manager.h"

using namespace creekdb;
using Clock = std::chrono::steady_clock;

namespace {

struct Options {
    bool smoke = false;
    bool gpuOnly = false;
    int threads = 8;
    double seconds = 10;
    int persons = 20000;
    std::string dir;
};

int failures = 0;
bool gpuOnly = false;

// Every connection of the run: settings are per connection, so --gpu-only applies here.
std::unique_ptr<Connection> open(Database& db) {
    auto c = std::make_unique<Connection>(&db);
    if (gpuOnly) {
        // GPU writers are one at a time (TR-03): they wait for each other instead of failing at once.
        for (const char* q : {"CALL cpu_write_threshold = 0", "CALL debug_enable_multi_writes = true"}) {
            auto r = c->query(q);
            if (!r->isSuccess()) {
                std::fprintf(stderr, "%s\n", r->getErrorMessage().c_str());
                std::exit(2);
            }
        }
    }
    return c;
}

void check(bool ok, const std::string& what) {
    if (!ok) {
        failures++;
        std::fprintf(stderr, "CHECK FAILED: %s\n", what.c_str());
    }
}

std::string one(Connection& c, const std::string& q) {
    auto r = c.query(q);
    if (!r->isSuccess()) {
        check(false, q + ": " + r->getErrorMessage());
        return "";
    }
    return r->getNumRows() ? r->getValue(0, 0).toString() : "";
}

void must(Connection& c, const std::string& q) {
    auto r = c.query(q);
    if (!r->isSuccess()) {
        std::fprintf(stderr, "%s\n%s\n", q.c_str(), r->getErrorMessage().c_str());
        std::exit(2);
    }
}

bool retryable(const QueryResult& r) {
    return r.getErrorMessage().find("Retry the transaction") != std::string::npos;
}

double secondsSince(Clock::time_point t) {
    return std::chrono::duration<double>(Clock::now() - t).count();
}

struct Counts {
    std::atomic<uint64_t> ok{0}, conflicts{0}, reads{0}, errors{0};
};

// ---- mixed workload: seats, counters, accounts, scans

void mixedWorkload(Database& db, const Options& o) {
    constexpr int SEATS = 64, COUNTERS = 16, ACCOUNTS = 32;
    {
        auto cp = open(db);
        auto& c = *cp;
        must(c, "CREATE NODE TABLE Seat(id INT64, owner INT64, PRIMARY KEY(id))");
        must(c, "CREATE NODE TABLE Ticket(id INT64, seat INT64, PRIMARY KEY(id))");
        must(c, "CREATE CONSTRAINT ticket_seat FOR (t:Ticket) REQUIRE t.seat IS UNIQUE");
        must(c, "CREATE NODE TABLE Counter(id INT64, n INT64, PRIMARY KEY(id))");
        must(c, "CREATE NODE TABLE Account(id INT64, balance INT64, PRIMARY KEY(id))");
        for (int i = 0; i < SEATS; i++) {
            must(c, "CREATE (:Seat {id: " + std::to_string(i) + "})");
        }
        for (int i = 0; i < COUNTERS; i++) {
            must(c, "CREATE (:Counter {id: " + std::to_string(i) + ", n: 0})");
        }
        for (int i = 0; i < ACCOUNTS; i++) {
            must(c, "CREATE (:Account {id: " + std::to_string(i) + ", balance: 1000})");
        }
    }
    Counts counts;
    std::atomic<uint64_t> sales{0}, increments{0};
    std::atomic<bool> stop{false};
    std::atomic<uint64_t> nextTicket{0};
    const auto start = Clock::now();
    std::vector<std::thread> workers;
    for (int t = 0; t < o.threads; t++) {
        workers.emplace_back([&, t] {
            auto cp = open(db);
        auto& c = *cp;
            std::mt19937_64 rng(static_cast<uint64_t>(t) * 7919 + 1);
            while (!stop) {
                const auto kind = rng() % 10;
                std::unique_ptr<QueryResult> r;
                if (kind < 2) {
                    // Sell a seat: guarded SET plus a UNIQUE ticket.
                    const auto seat = std::to_string(rng() % SEATS);
                    const auto ticket = std::to_string(nextTicket++);
                    r = c.query("MATCH (s:Seat {id: " + seat + "}) WHERE s.owner IS NULL SET s.owner = " +
                                std::to_string(t) + " CREATE (:Ticket {id: " + ticket + ", seat: " + seat + "}) RETURN s.id");
                    if (r->isSuccess() && r->getNumRows() > 0) {
                        sales++;
                    }
                } else if (kind < 5) {
                    r = c.query("MATCH (x:Counter {id: " + std::to_string(rng() % COUNTERS) + "}) SET x.n = x.n + 1 RETURN x.id");
                    if (r->isSuccess() && r->getNumRows() > 0) {
                        increments++;
                    }
                } else if (kind < 7) {
                    const auto a = rng() % ACCOUNTS;
                    auto b = rng() % ACCOUNTS;
                    if (b == a) {
                        b = (a + 1) % ACCOUNTS;
                    }
                    r = c.query("MATCH (a:Account {id: " + std::to_string(a) + "}), (b:Account {id: " + std::to_string(b) +
                                "}) WHERE a.balance >= 10 SET a.balance = a.balance - 10, b.balance = b.balance + 10");
                } else if (kind < 9) {
                    // Point read of one account pair: the sum of every pair's balances only changes by transfers
                    // between the two, so a snapshot read of all accounts sees the invariant.
                    r = c.query("MATCH (a:Account) RETURN sum(a.balance)");
                    counts.reads++;
                    if (r->isSuccess()) {
                        check(r->getValue(0, 0).toString() == std::to_string(ACCOUNTS * 1000),
                            "snapshot read saw balance sum " + r->getValue(0, 0).toString());
                    }
                } else {
                    r = c.query("MATCH (s:Seat) WHERE s.owner IS NOT NULL RETURN count(*)");
                    counts.reads++;
                }
                if (r->isSuccess()) {
                    counts.ok++;
                } else if (retryable(*r)) {
                    counts.conflicts++;
                } else if (r->getErrorMessage().find("uniqueness") != std::string::npos) {
                    counts.conflicts++; // the ticket's UNIQUE caught a second sale
                } else {
                    counts.errors++;
                    check(false, r->getErrorMessage());
                }
            }
        });
    }
    while (secondsSince(start) < o.seconds) {
        std::this_thread::sleep_for(std::chrono::milliseconds(50));
    }
    stop = true;
    for (auto& w : workers) {
        w.join();
    }
    const double elapsed = secondsSince(start);
    auto cp = open(db);
        auto& c = *cp;
    const auto owned = one(c, "MATCH (s:Seat) WHERE s.owner IS NOT NULL RETURN count(*)");
    const auto tickets = one(c, "MATCH (t:Ticket) RETURN count(*)");
    const auto distinctSeats = one(c, "MATCH (t:Ticket) RETURN count(DISTINCT t.seat)");
    const auto sum = one(c, "MATCH (x:Counter) RETURN sum(x.n)");
    const auto balance = one(c, "MATCH (a:Account) RETURN sum(a.balance)");
    check(owned == tickets && tickets == distinctSeats, "double sale: owned " + owned + ", tickets " + tickets +
                                                           ", distinct seats " + distinctSeats);
    check(std::to_string(sales.load()) == tickets, "sales acknowledged " + std::to_string(sales.load()) + ", tickets " + tickets);
    check(sum == std::to_string(increments.load()), "lost update: sum " + sum + ", increments " + std::to_string(increments.load()));
    check(balance == std::to_string(ACCOUNTS * 1000), "transfer broke the total: " + balance);
    std::printf("mixed: %d threads, %.1f s: %.0f statements/s, %llu ok, %llu conflicts (retryable), %llu reads, %llu errors; "
                "%s seats sold once, counters %s\n",
        o.threads, elapsed, static_cast<double>(counts.ok + counts.conflicts) / elapsed,
        static_cast<unsigned long long>(counts.ok.load()), static_cast<unsigned long long>(counts.conflicts.load()),
        static_cast<unsigned long long>(counts.reads.load()), static_cast<unsigned long long>(counts.errors.load()),
        tickets.c_str(), sum.c_str());
}

// ---- update stream in the style of LDBC SNB Interactive

void updateStream(Database& db, const Options& o) {
    {
        auto cp = open(db);
        auto& c = *cp;
        must(c, "CREATE NODE TABLE Person(id INT64, firstName STRING, lastName STRING, birthday INT64, PRIMARY KEY(id))");
        must(c, "CREATE NODE TABLE Post(id INT64, creator INT64, content STRING, length INT64, PRIMARY KEY(id))");
        must(c, "CREATE NODE TABLE Comment(id INT64, creator INT64, replyOf INT64, content STRING, PRIMARY KEY(id))");
        must(c, "CREATE REL TABLE Knows(FROM Person TO Person, creationDate INT64)");
        must(c, "CREATE REL TABLE Likes(FROM Person TO Post, creationDate INT64)");
        must(c, "CREATE REL TABLE HasCreator(FROM Post TO Person)");
    }
    // Phase 1: persons; phase 2: posts and comments by existing persons; phase 3: likes of existing posts and
    // knows between existing persons. Within a phase the updates are independent, so threads share them.
    for (int phase = 0; phase < 3; phase++) {
        std::atomic<int64_t> next{0};
        Counts counts;
        const int64_t total = phase == 0 ? o.persons : o.persons * 2;
        const auto start = Clock::now();
        std::vector<std::thread> workers;
        for (int t = 0; t < o.threads; t++) {
            workers.emplace_back([&, t] {
                auto cp = open(db);
        auto& c = *cp;
                std::mt19937_64 rng(static_cast<uint64_t>(t) * 104729 + 7);
                for (int64_t i = next++; i < total; i = next++) {
                    const auto id = std::to_string(i);
                    std::string q;
                    if (phase == 0) {
                        q = "CREATE (:Person {id: " + id + ", firstName: 'p" + id + "', lastName: 'l" + std::to_string(i % 97) +
                            "', birthday: " + std::to_string(19700101 + i % 20000) + "})";
                    } else {
                        const auto who = std::to_string(rng() % o.persons);
                        switch (phase * 2 + static_cast<int>(i % 2)) {
                        case 2: // INS 6: post with creator
                            q = "MATCH (p:Person {id: " + who + "}) CREATE (o:Post {id: " + id + ", creator: " + who +
                                ", content: 'post " + id + "', length: " + std::to_string(5 + i % 100) + "}), (o)-[:HasCreator]->(p)";
                            break;
                        case 3: // INS 7: comment replying to a post
                            q = "MATCH (p:Person {id: " + who + "}) CREATE (:Comment {id: " + id + ", creator: " + who +
                                ", replyOf: " + std::to_string(i - 1) + ", content: 'c" + id + "'})";
                            break;
                        case 4: { // INS 2: likes post
                            q = "MATCH (p:Person {id: " + who + "}), (o:Post {id: " + std::to_string(i) + // even: a post
                                "}) CREATE (p)-[:Likes {creationDate: " + id + "}]->(o)";
                            break;
                        }
                        default: { // INS 8: knows
                            auto other = std::to_string(rng() % o.persons);
                            q = "MATCH (a:Person {id: " + who + "}), (b:Person {id: " + other +
                                "}) WHERE a.id <> b.id CREATE (a)-[:Knows {creationDate: " + id + "}]->(b)";
                        }
                        }
                    }
                    auto r = c.query(q);
                    if (r->isSuccess()) {
                        counts.ok++;
                    } else if (retryable(*r)) {
                        counts.conflicts++;
                    } else {
                        counts.errors++;
                        check(false, r->getErrorMessage());
                    }
                }
            });
        }
        for (auto& w : workers) {
            w.join();
        }
        const double elapsed = secondsSince(start);
        static const char* names[] = {"persons", "posts, comments", "likes, knows"};
        std::printf("update stream phase %d (%s): %d threads, %lld updates in %.2f s: %.0f updates/s, %llu conflicts, %llu errors\n",
            phase + 1, names[phase], o.threads, static_cast<long long>(total),
            elapsed, static_cast<double>(total) / elapsed, static_cast<unsigned long long>(counts.conflicts.load()),
            static_cast<unsigned long long>(counts.errors.load()));
    }
    auto cp = open(db);
        auto& c = *cp;
    check(one(c, "MATCH (p:Person) RETURN count(*)") == std::to_string(o.persons), "persons missing");
    check(one(c, "MATCH (o:Post) RETURN count(*)") == std::to_string(o.persons), "posts missing");
    check(one(c, "MATCH (o:Post)-[:HasCreator]->(p:Person) RETURN count(*)") == std::to_string(o.persons),
        "post creators missing");
    check(one(c, "MATCH (p:Person)-[:Likes]->(o:Post) RETURN count(*)") == std::to_string(o.persons), "likes missing");
    check(one(c, "MATCH (c:Comment) RETURN count(*)") == std::to_string(o.persons), "comments missing");
    auto& storage = db.impl().storage();
    if (auto* delta = storage.delta()) {
        const auto s = delta->stats();
        std::printf("delta: %llu CPU commits, %llu WAL batches (%llu syncs), %llu conflicts, %llu merges of %llu rows, "
                    "%llu base fetches, %llu index loads\n",
            static_cast<unsigned long long>(s.commits), static_cast<unsigned long long>(s.walBatches),
            static_cast<unsigned long long>(storage.walSyncs()), static_cast<unsigned long long>(s.conflicts),
            static_cast<unsigned long long>(s.merges), static_cast<unsigned long long>(s.mergedRows),
            static_cast<unsigned long long>(s.baseFetches), static_cast<unsigned long long>(s.indexLoads));
    }
}

} // namespace

int main(int argc, char** argv) {
    Options o;
    for (int i = 1; i < argc; i++) {
        const std::string a = argv[i];
        auto value = [&] { return i + 1 < argc ? std::string(argv[++i]) : std::string(); };
        if (a == "--smoke") {
            o.smoke = true;
            o.threads = 4;
            o.seconds = 2;
            o.persons = 500;
        } else if (a == "--gpu-only") {
            o.gpuOnly = true;
        } else if (a == "--threads") {
            o.threads = std::atoi(value().c_str());
        } else if (a == "--seconds") {
            o.seconds = std::atof(value().c_str());
        } else if (a == "--persons") {
            o.persons = std::atoi(value().c_str());
        } else if (a == "--dir") {
            o.dir = value();
        } else {
            std::fprintf(stderr, "unknown option %s\n", a.c_str());
            return 2;
        }
    }
    if (o.dir.empty()) {
        o.dir = (std::filesystem::temp_directory_path() / ("creekdb_cwrite_bench_" + std::to_string(::getpid()))).string();
    }
    std::filesystem::remove_all(o.dir);
    SystemConfig config;
    config.gpuMemoryLimit = uint64_t{1} << 30;
    {
        Database db(o.dir, config);
        gpuOnly = o.gpuOnly;
        std::printf("cwrite_bench: %s path, %d threads, %s\n", o.gpuOnly ? "GPU" : "CPU", o.threads, o.dir.c_str());
        mixedWorkload(db, o);
        updateStream(db, o);
    }
    std::filesystem::remove_all(o.dir);
    std::printf("%s\n", failures ? "FAILED" : "all checks passed");
    return failures ? 1 : 0;
}
