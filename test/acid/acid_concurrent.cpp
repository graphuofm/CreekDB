// Concurrent writers and readers on one database, through the public API only, with invariants that hold in
// every snapshot and after a crash:
//
//   - Accounts: transfers move money between accounts and write one Log row each, in one transaction (explicit,
//     three statements) or in one statement. In every snapshot the balances sum to the starting total, and each
//     balance is the starting balance plus what the Log rows say went in and out.
//   - Counters: `SET c.n = c.n + 1`; at the end each counter equals the number of increments that reported
//     success (no lost update, none applied twice).
//   - Claims: several connections create the same primary key; at most one reports success, and the row is
//     there exactly when one did.
//   - Durability: every transfer a thread saw committed is written to an ack file first; after a restart (or a
//     kill, with --check) each acknowledged Log row is there.
//
//   acid_concurrent --dir D [--threads N] [--readers N] [--seconds S] [--seed S] [--ack-dir A]
//   acid_concurrent --dir D --ack-dir A --check        only checks a database an earlier run (killed or not) left
//
// Exit status 0: every check held. 1: a violation, printed. 2: usage.
#include <creekdb/creekdb.h>

#include "temp_dir.h"

#include <atomic>
#include <chrono>
#include <cstdint>
#include <cstdio>
#include <filesystem>
#include <fstream>
#include <iostream>
#include <map>
#include <memory>
#include <mutex>
#include <random>
#include <set>
#include <sstream>
#include <string>
#include <thread>
#include <vector>

#include <fcntl.h>
#include <unistd.h>

namespace {

constexpr int64_t ACCOUNTS = 40;
constexpr int64_t START_BALANCE = 1000;
constexpr int64_t COUNTERS = 8;
constexpr int64_t CLAIM_ROUNDS_BASE = 1'000'000'000;

struct Options {
    std::string dir;
    std::string ackDir;
    int threads = 6;
    int readers = 2;
    double seconds = 10;
    uint64_t seed = 1;
    bool checkOnly = false;
};

std::mutex reportMutex;
std::atomic<int> violations{0};
void violation(const std::string& what) {
    std::lock_guard lock(reportMutex);
    if (violations++ < 30) {
        std::cout << "VIOLATION: " << what << std::endl;
    }
}

// Errors a concurrent writer may legitimately get; anything else is counted and shown.
bool isConflict(const std::string& e) {
    return e.find("Retry the transaction") != std::string::npos || e.find("write transaction") != std::string::npos ||
           e.find("imeout") != std::string::npos;
}

struct Totals {
    std::mutex mutex;
    std::map<std::string, int64_t> errors;
    std::map<std::string, int64_t> conflicts; // refusals a concurrent writer may get, by text
    std::atomic<int64_t> transfersOk{0}, transfersFailed{0}, incrementsOk{0}, incrementsFailed{0}, reads{0};
    std::vector<std::atomic<int64_t>> counterOk = std::vector<std::atomic<int64_t>>(COUNTERS);
    std::mutex claimMutex;
    std::map<int64_t, int> claimWinners; // claim key -> connections that reported success
    void error(const std::string& e) {
        std::lock_guard lock(mutex);
        errors[e.substr(0, 110)]++;
    }
    void conflict(const std::string& e) {
        std::lock_guard lock(mutex);
        // Without the numbers, so that one kind of refusal is one line.
        std::string text;
        for (char ch : e.substr(0, 110)) {
            text += ch >= '0' && ch <= '9' ? '#' : ch;
        }
        conflicts[text]++;
    }
};

struct Snapshot {
    std::map<int64_t, int64_t> balance;
    std::map<int64_t, int64_t> fromLog; // net effect of the Log rows per account
    std::set<int64_t> logIds;
    bool ok = true;
    std::string error;
};

// Reads accounts and log with the connection's current snapshot (call inside a READ ONLY transaction to get both
// from one snapshot).
Snapshot readSnapshot(creekdb::Connection& c) {
    Snapshot s;
    auto a = c.query("MATCH (a:Account) RETURN a.id, a.bal");
    if (!a->isSuccess()) {
        s.ok = false;
        s.error = a->getErrorMessage();
        return s;
    }
    for (uint64_t i = 0; i < a->getNumRows(); i++) {
        s.balance[a->getValue(i, 0).get<int64_t>()] = a->getValue(i, 1).get<int64_t>();
    }
    auto l = c.query("MATCH (l:Log) RETURN l.id, l.src, l.dst, l.amt");
    if (!l->isSuccess()) {
        s.ok = false;
        s.error = l->getErrorMessage();
        return s;
    }
    for (uint64_t i = 0; i < l->getNumRows(); i++) {
        int64_t id = l->getValue(i, 0).get<int64_t>();
        if (!s.logIds.insert(id).second) {
            violation("Log id " + std::to_string(id) + " is listed twice");
        }
        if (l->getValue(i, 3).isNull()) {
            continue; // a claim row
        }
        int64_t src = l->getValue(i, 1).get<int64_t>(), dst = l->getValue(i, 2).get<int64_t>();
        int64_t amt = l->getValue(i, 3).get<int64_t>();
        s.fromLog[src] -= amt;
        s.fromLog[dst] += amt;
    }
    return s;
}

// The invariants of one snapshot. Returns a description of the first one broken, or "".
std::string checkSnapshot(const Snapshot& s) {
    if (static_cast<int64_t>(s.balance.size()) != ACCOUNTS) {
        return "there are " + std::to_string(s.balance.size()) + " accounts, not " + std::to_string(ACCOUNTS);
    }
    int64_t total = 0;
    for (const auto& [id, bal] : s.balance) {
        total += bal;
    }
    if (total != ACCOUNTS * START_BALANCE) {
        return "balances sum to " + std::to_string(total) + ", not " + std::to_string(ACCOUNTS * START_BALANCE);
    }
    for (const auto& [id, bal] : s.balance) {
        auto it = s.fromLog.find(id);
        int64_t expected = START_BALANCE + (it == s.fromLog.end() ? 0 : it->second);
        if (bal != expected) {
            return "account " + std::to_string(id) + " holds " + std::to_string(bal) + " but its Log rows say " +
                   std::to_string(expected);
        }
    }
    return "";
}

void writer(creekdb::Database& db, const Options& opt, int index, std::atomic<bool>& stop, Totals& totals) {
    creekdb::Connection c(&db);
    std::mt19937_64 rng(opt.seed * 7919 + static_cast<uint64_t>(index));
    auto pick = [&](int64_t lo, int64_t hi) { return std::uniform_int_distribution<int64_t>(lo, hi)(rng); };
    int ackFd = -1;
    int64_t nextLog = static_cast<int64_t>(index + 1) * 10'000'000;
    if (!opt.ackDir.empty()) {
        std::string path = opt.ackDir + "/acked." + std::to_string(index);
        // Go on after the ids an earlier run of this thread used.
        std::ifstream in(path);
        int64_t x;
        while (in >> x) {
            nextLog = std::max(nextLog, x + 1);
        }
        nextLog += 1000; // ids of transfers that were in flight when that run was killed
        ackFd = ::open(path.c_str(), O_WRONLY | O_CREAT | O_APPEND, 0644);
    }
    auto run = [&](const std::string& text, bool mayBeDuplicate = false) {
        auto r = c.query(text);
        if (r->isSuccess()) {
            return true;
        }
        const std::string& e = r->getErrorMessage();
        if (isConflict(e) || (mayBeDuplicate && e.find("duplicated primary key") != std::string::npos)) {
            totals.conflict(e);
        } else {
            totals.error(e);
        }
        return false;
    };
    int64_t claimRound = 0;
    while (!stop.load()) {
        int kind = static_cast<int>(pick(0, 99));
        if (kind < 55) { // a transfer
            int64_t src = pick(0, ACCOUNTS - 1), dst = pick(0, ACCOUNTS - 1), amt = pick(1, 20), id = nextLog++;
            std::ostringstream row;
            row << "{id: " << id << ", src: " << src << ", dst: " << dst << ", amt: " << amt << "}";
            bool ok;
            if (kind < 25) { // three statements in a transaction
                ok = run("BEGIN TRANSACTION");
                if (ok) {
                    ok = run("MATCH (a:Account) WHERE a.id = " + std::to_string(src) + " SET a.bal = a.bal - " +
                             std::to_string(amt)) &&
                         run("MATCH (a:Account) WHERE a.id = " + std::to_string(dst) + " SET a.bal = a.bal + " +
                             std::to_string(amt)) &&
                         run("CREATE (:Log " + row.str() + ")");
                    if (ok && pick(0, 9) == 0) {
                        run("ROLLBACK");
                        ok = false;
                    } else if (ok) {
                        ok = run("COMMIT");
                    } else if (c.query("ROLLBACK")->isSuccess()) {
                        // A failed statement ends the transaction (TR-02); a ROLLBACK that still finds one is
                        // harmless, but the transaction must not have survived half-done either way.
                    }
                }
            } else if (src != dst) { // one statement
                ok = run("MATCH (a:Account), (b:Account) WHERE a.id = " + std::to_string(src) + " AND b.id = " +
                         std::to_string(dst) + " SET a.bal = a.bal - " + std::to_string(amt) + ", b.bal = b.bal + " +
                         std::to_string(amt) + " CREATE (:Log " + row.str() + ")");
            } else {
                continue;
            }
            if (ok) {
                totals.transfersOk++;
                if (ackFd >= 0) {
                    std::string line = std::to_string(id) + "\n";
                    if (::write(ackFd, line.data(), line.size()) < 0) {
                        std::perror("ack");
                    }
                }
            } else {
                totals.transfersFailed++;
            }
        } else if (kind < 85) { // an increment
            int64_t k = pick(0, COUNTERS - 1);
            if (run("MATCH (c:Counter) WHERE c.id = " + std::to_string(k) + " SET c.n = c.n + 1")) {
                totals.incrementsOk++;
                totals.counterOk[static_cast<size_t>(k)]++;
            } else {
                totals.incrementsFailed++;
            }
        } else if (opt.ackDir.empty()) { // a claim: every thread tries the same keys in the same order
            int64_t key = CLAIM_ROUNDS_BASE + claimRound++;
            if (run("CREATE (:Log {id: " + std::to_string(key) + "})", true)) {
                std::lock_guard lock(totals.claimMutex);
                totals.claimWinners[key]++;
            }
        }
    }
}

void reader(creekdb::Database& db, std::atomic<bool>& stop, Totals& totals) {
    creekdb::Connection c(&db);
    while (!stop.load()) {
        // One statement is one snapshot.
        auto r = c.query("MATCH (a:Account) RETURN sum(a.bal), count(*)");
        if (!r->isSuccess()) {
            totals.error("reader: " + r->getErrorMessage());
        } else if (r->getValue(0, 0).get<int64_t>() != ACCOUNTS * START_BALANCE || r->getValue(0, 1).get<int64_t>() != ACCOUNTS) {
            violation("a reader saw " + r->toString() + " for sum(bal), count(*)");
        }
        // A read-only transaction is one snapshot over several statements.
        if (!c.query("BEGIN TRANSACTION READ ONLY")->isSuccess()) {
            totals.error("reader: BEGIN TRANSACTION READ ONLY failed");
            continue;
        }
        Snapshot first = readSnapshot(c);
        std::this_thread::sleep_for(std::chrono::milliseconds(3));
        Snapshot second = readSnapshot(c);
        c.query("COMMIT");
        if (!first.ok || !second.ok) {
            totals.error("reader: " + (first.ok ? second.error : first.error));
            continue;
        }
        if (std::string broken = checkSnapshot(first); !broken.empty()) {
            violation("in a read-only transaction: " + broken);
        }
        if (first.balance != second.balance || first.logIds != second.logIds) {
            violation("a read-only transaction saw two different states");
        }
        totals.reads++;
    }
}

std::set<int64_t> ackedIds(const std::string& dir) {
    std::set<int64_t> ids;
    if (dir.empty() || !std::filesystem::exists(dir)) {
        return ids;
    }
    for (const auto& entry : std::filesystem::directory_iterator(dir)) {
        std::ifstream in(entry.path());
        int64_t x;
        while (in >> x) {
            ids.insert(x);
        }
    }
    return ids;
}

// The checks of a database at rest.
void checkAtRest(creekdb::Database& db, const Options& opt, const std::string& when) {
    creekdb::Connection c(&db);
    Snapshot s = readSnapshot(c);
    if (!s.ok) {
        violation(when + ": reading failed: " + s.error);
        return;
    }
    if (std::string broken = checkSnapshot(s); !broken.empty()) {
        violation(when + ": " + broken);
    }
    int64_t missing = 0;
    for (int64_t id : ackedIds(opt.ackDir)) {
        if (!s.logIds.count(id) && missing++ < 3) {
            violation(when + ": the acknowledged transfer " + std::to_string(id) + " is not in the Log");
        }
    }
    std::cout << when << ": " << s.logIds.size() << " Log rows, " << ackedIds(opt.ackDir).size() << " acknowledged"
              << std::endl;
}

} // namespace

int main(int argc, char** argv) {
    Options opt;
    for (int i = 1; i < argc; i++) {
        std::string a = argv[i];
        auto value = [&]() -> std::string {
            if (i + 1 >= argc) {
                std::cerr << "missing value of " << a << "\n";
                std::exit(2);
            }
            return argv[++i];
        };
        if (a == "--dir") {
            opt.dir = value();
        } else if (a == "--ack-dir") {
            opt.ackDir = value();
        } else if (a == "--threads") {
            opt.threads = std::stoi(value());
        } else if (a == "--readers") {
            opt.readers = std::stoi(value());
        } else if (a == "--seconds") {
            opt.seconds = std::stod(value());
        } else if (a == "--seed") {
            opt.seed = std::stoull(value());
        } else if (a == "--check") {
            opt.checkOnly = true;
        } else {
            std::cerr << "unknown option " << a << "\n";
            return 2;
        }
    }
    if (opt.dir.empty()) {
        std::cerr << "usage: acid_concurrent --dir D [--threads N] [--readers N] [--seconds S] [--ack-dir A] [--check]\n";
        return 2;
    }
    if (!opt.ackDir.empty()) {
        std::filesystem::create_directories(opt.ackDir);
    }
    acid::TempDir temp(opt.dir);
    creekdb::SystemConfig config;
    config.gpuMemoryLimit = 1ull << 30;
    auto db = std::make_unique<creekdb::Database>(opt.dir, config);
    {
        creekdb::Connection c(db.get());
        if (!c.query("MATCH (a:Account) RETURN count(*)")->isSuccess()) {
            for (const char* ddl : {"CREATE NODE TABLE Account(id INT64 PRIMARY KEY, bal INT64)",
                     "CREATE NODE TABLE Counter(id INT64 PRIMARY KEY, n INT64)",
                     "CREATE NODE TABLE Log(id INT64 PRIMARY KEY, src INT64, dst INT64, amt INT64)"}) {
                auto r = c.query(ddl);
                if (!r->isSuccess()) {
                    std::cout << ddl << ": " << r->getErrorMessage() << std::endl;
                    return 1;
                }
            }
            c.query("UNWIND range(0, " + std::to_string(ACCOUNTS - 1) + ") AS x CREATE (:Account {id: x, bal: " +
                    std::to_string(START_BALANCE) + "})");
            c.query("UNWIND range(0, " + std::to_string(COUNTERS - 1) + ") AS x CREATE (:Counter {id: x, n: 0})");
        }
    }
    checkAtRest(*db, opt, "at the start");
    if (opt.checkOnly) {
        return violations.load() ? 1 : 0;
    }

    std::vector<int64_t> countersBefore(COUNTERS);
    {
        creekdb::Connection c(db.get());
        auto r = c.query("MATCH (c:Counter) RETURN c.id, c.n");
        for (uint64_t i = 0; i < r->getNumRows(); i++) {
            countersBefore[static_cast<size_t>(r->getValue(i, 0).get<int64_t>())] = r->getValue(i, 1).get<int64_t>();
        }
    }
    Totals totals;
    std::atomic<bool> stop{false};
    std::vector<std::thread> threads;
    for (int i = 0; i < opt.threads; i++) {
        threads.emplace_back(writer, std::ref(*db), std::cref(opt), i, std::ref(stop), std::ref(totals));
    }
    for (int i = 0; i < opt.readers; i++) {
        threads.emplace_back(reader, std::ref(*db), std::ref(stop), std::ref(totals));
    }
    std::this_thread::sleep_for(std::chrono::duration<double>(opt.seconds));
    stop = true;
    for (auto& t : threads) {
        t.join();
    }

    std::cout << "transfers " << totals.transfersOk << " ok / " << totals.transfersFailed << " refused, increments "
              << totals.incrementsOk << " ok / " << totals.incrementsFailed << " refused, read-only transactions "
              << totals.reads << std::endl;
    for (const auto& [e, n] : totals.conflicts) {
        std::cout << "refused x" << n << ": " << e << std::endl;
    }
    for (const auto& [e, n] : totals.errors) {
        std::cout << "unexpected error x" << n << ": " << e << std::endl;
    }
    auto finalChecks = [&](const std::string& when) {
        checkAtRest(*db, opt, when);
        creekdb::Connection c(db.get());
        auto r = c.query("MATCH (c:Counter) RETURN c.id, c.n ORDER BY c.id");
        for (uint64_t i = 0; r->isSuccess() && i < r->getNumRows(); i++) {
            auto k = static_cast<size_t>(r->getValue(i, 0).get<int64_t>());
            int64_t expected = countersBefore[k] + totals.counterOk[k].load();
            if (r->getValue(i, 1).get<int64_t>() != expected) {
                violation(when + ": counter " + std::to_string(k) + " is " + r->getValue(i, 1).toString() + " after " +
                          std::to_string(expected) + " successful increments");
            }
        }
        std::set<int64_t> claimed;
        auto l = c.query("MATCH (l:Log) WHERE l.id >= " + std::to_string(CLAIM_ROUNDS_BASE) + " RETURN l.id");
        for (uint64_t i = 0; l->isSuccess() && i < l->getNumRows(); i++) {
            claimed.insert(l->getValue(i, 0).get<int64_t>());
        }
        for (const auto& [key, winners] : totals.claimWinners) {
            if (winners != 1) {
                violation(when + ": " + std::to_string(winners) + " connections created the primary key " +
                          std::to_string(key));
            }
            if (!claimed.count(key)) {
                violation(when + ": the claimed key " + std::to_string(key) + " is not there");
            }
        }
        if (opt.ackDir.empty() && claimed.size() != totals.claimWinners.size()) {
            violation(when + ": " + std::to_string(claimed.size()) + " claim rows but " +
                      std::to_string(totals.claimWinners.size()) + " successful claims");
        }
    };
    finalChecks("after the run");
    db.reset();
    db = std::make_unique<creekdb::Database>(opt.dir, config);
    finalChecks("after closing and reopening");
    db.reset();
    if (violations.load() || !totals.errors.empty()) {
        std::cout << "FAILED: " << violations.load() << " violations, " << totals.errors.size() << " kinds of unexpected error"
                  << std::endl;
        return temp.finish(1);
    }
    std::cout << "ok" << std::endl;
    return temp.finish(0);
}
