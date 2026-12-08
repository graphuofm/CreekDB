// Review 3 (2026-11-10): one process per scenario, for outcomes that end or hang a process (driven by
// process_probe.cpp, which asserts what happens today). Usage: review3_probe <mode> <directory>
// The GPU context is never faulted: gpu::injectContextLoss marks it lost.
#include <atomic>
#include <chrono>
#include <condition_variable>
#include <cstdio>
#include <cstdlib>
#include <filesystem>
#include <fstream>
#include <functional>
#include <set>
#include <iostream>
#include <mutex>
#include <string>
#include <thread>
#include <vector>

#include <malloc.h>
#include <pthread.h>
#include <signal.h>
#include <sys/wait.h>
#include <execinfo.h>
#include <unistd.h>

#include "common/gpu.h"
#include "creekdb/creekdb.h"
#include "main/database_impl.h"
#include "storage/delta_store.h"
#include "storage/storage_manager.h"

using namespace creekdb;

namespace {

SystemConfig config() {
    SystemConfig c;
    c.gpuMemoryLimit = uint64_t{1} << 30;
    return c;
}

void must(Connection& c, const std::string& text) {
    auto r = c.query(text);
    if (!r->isSuccess()) {
        std::cout << "FAILED: " << text << ": " << r->getErrorMessage() << std::endl;
        std::_Exit(90);
    }
}

void say(const std::string& s) {
    std::cout << s << std::endl; // flushed: the process may not end normally
}

// A table, some CPU-path commits merged by the merge thread, and a read: every engine thread has used the GPU.
void warmUp(Database& db, Connection& c) {
    must(c, "CREATE NODE TABLE T(id INT64 PRIMARY KEY, v INT64)");
    must(c, "CALL delta_merge_interval_ms = 1");
    must(c, "CALL force_checkpoint_on_close = false");
    for (int i = 0; i < 5; i++) {
        must(c, "CREATE (:T {id: " + std::to_string(i) + ", v: 1})");
    }
    for (int i = 0; i < 300 && db.impl().storage().delta()->stats().merges == 0; i++) {
        std::this_thread::sleep_for(std::chrono::milliseconds(10));
    }
    must(c, "MATCH (t:T) RETURN sum(t.v)");
}

} // namespace

int main(int argc, char** argv) {
    if (argc < 3) {
        std::cerr << "usage: review3_probe <mode> <directory>\n";
        return 2;
    }
    const std::string mode = argv[1], dir = argv[2];
    if (mode == "ack-check") {
        // After "ack-order" was killed at a crash point (CREEKDB_STORAGE_CRASH_AT): every acknowledged marker (the lines of
        // the file given as the third argument) is in the reopened database, and nothing else but commits in flight.
        Database db(dir, config());
        Connection c(&db);
        auto r = c.query("MATCH (a:A) RETURN a.tag");
        if (!r->isSuccess()) {
            say("FAILED: " + r->getErrorMessage());
            return 90;
        }
        std::set<std::string> present, acked;
        for (uint64_t i = 0; i < r->getNumRows(); i++) {
            present.insert(r->getValue(i, 0).toString());
        }
        std::ifstream in(argv[3]);
        for (std::string line; std::getline(in, line);) {
            if (line.rfind("ACK ", 0) == 0) {
                acked.insert(line.substr(4));
            }
        }
        size_t missing = 0;
        for (const auto& a : acked) {
            missing += present.count(a) ? 0 : 1;
        }
        say("acknowledged " + std::to_string(acked.size()) + ", rows after recovery " + std::to_string(present.size()) +
            ", acknowledged but missing " + std::to_string(missing) + ", present but not acknowledged " +
            std::to_string(present.size() - (acked.size() - missing)));
        return missing == 0 && present.size() <= acked.size() + 4 ? 0 : 5;
    }
    std::filesystem::remove_all(dir);

    if (mode == "fts-empty") {
        // CALL CREATE_FTS_INDEX on a table without rows.
        Database db(dir, config());
        Connection c(&db);
        must(c, "CREATE NODE TABLE D(id INT64 PRIMARY KEY, body STRING)");
        say("creating the index");
        auto r = c.query("CALL CREATE_FTS_INDEX('D', 'words', ['body'])");
        say(r->isSuccess() ? "CREATED" : "ERROR " + r->getErrorMessage());
        return 0;
    }
    if (mode == "exit-after-loss" || mode == "return-after-loss" || mode == "quick-exit-after-loss") {
        // The process leaves through exit() (or by returning from main) after the context was lost, with the
        // database still open (exit) or closed on the way out (return).
        auto* db = new Database(dir, config());
        auto* c = new Connection(db);
        warmUp(*db, *c);
        std::thread worker([&] {
            Connection w(db);
            must(w, "MATCH (t:T) RETURN count(*)");
        });
        worker.join();
        gpu::injectContextLoss(true);
        auto r = c->query("MATCH (t:T) RETURN count(*)");
        say(std::string("statement after the loss: ") + (r->isSuccess() ? "ok" : r->getErrorMessage()));
        r.reset();
        if (mode == "exit-after-loss") {
            say("calling exit");
            std::exit(0);
        }
        if (mode == "quick-exit-after-loss") {
            say("calling _Exit");
            std::_Exit(0);
        }
        delete c;
        delete db;
        say("closed; returning from main");
        return 0;
    }
    if (mode == "join-parked") {
        // A client thread ran a statement; the context is lost before the thread ends; the client joins it.
        Database db(dir, config());
        Connection c(&db);
        warmUp(db, c);
        std::mutex m;
        std::condition_variable cv;
        bool ran = false, go = false;
        std::atomic<bool> bodyReturned{false};
        // A plain pthread: joined with a deadline below, which std::thread cannot do.
        std::function<void()> body = [&] {
            {
                Connection w(&db);
                must(w, "MATCH (t:T) RETURN count(*)");
            }
            std::unique_lock lock(m);
            ran = true;
            cv.notify_all();
            cv.wait(lock, [&] { return go; });
            bodyReturned = true;
        };
        pthread_t worker{};
        if (pthread_create(&worker, nullptr, [](void* f) -> void* {
                (*static_cast<std::function<void()>*>(f))();
                return nullptr;
            }, &body) != 0) {
            return 2;
        }
        {
            std::unique_lock lock(m);
            cv.wait(lock, [&] { return ran; });
        }
        gpu::injectContextLoss(true);
        {
            std::lock_guard lock(m);
            go = true;
        }
        cv.notify_all();
        timespec deadline{};
        clock_gettime(CLOCK_REALTIME, &deadline);
        deadline.tv_sec += 5;
        const int rc = pthread_timedjoin_np(worker, nullptr, &deadline);
        say(std::string("body returned: ") + (bodyReturned ? "yes" : "no") + ", join after 5 s: " +
            (rc == 0 ? "JOINED" : "TIMED OUT") + ", parked threads: " + std::to_string(gpu::parkedThreads()) +
            ", threads ended without clean-up: " + std::to_string(gpu::threadsEndedWithoutCleanup()));
        std::cout.flush();
        if (rc != 0) {
            std::_Exit(3); // the thread can never be joined: no normal way out
        }
        // The process goes on: statements fail with the reason while the context is lost...
        auto r = c.query("MATCH (t:T) RETURN count(*)");
        say(std::string("statement after the loss: ") + (r->isSuccess() ? "ok" : r->getErrorMessage()));
        // ...and (the loss was only injected, CUDA is healthy) work again afterwards: a thread that ended without
        // the runtime's per-thread clean-up leaves the process's CUDA state usable.
        gpu::injectContextLoss(false);
        must(c, "CREATE (:T {id: 424242, v: 1})");
        must(c, "MATCH (t:T) WHERE t.v >= 0 SET t.v = t.v + 1");
        r = c.query("MATCH (t:T {id: 424242}) RETURN t.v");
        say("after the loss was taken back: " + (r->isSuccess() ? "v = " + r->getValue(0, 0).toString() : r->getErrorMessage()));
        return r->isSuccess() ? 0 : 5; // the database closes, static destructors and exit handlers run
    }
    if (mode == "exit-from-thread-after-loss") {
        // exit() called on a client thread that ran a statement, after the loss: exit() runs that thread's
        // thread_local destructors first. The thread must neither be parked there nor ended on its own: the
        // process has to leave with the status given.
        auto* db = new Database(dir, config());
        auto* c = new Connection(db);
        warmUp(*db, *c);
        std::thread worker([&] {
            Connection w(db);
            must(w, "MATCH (t:T) RETURN count(*)");
            gpu::injectContextLoss(true);
            say("calling exit(7) on the worker thread");
            std::exit(7);
        });
        worker.join();
        say("the worker's exit() did not end the process");
        std::_Exit(3);
    }
    if (mode == "fork-close") {
        // A forked child destroys its copy of the database object: it must not wait for threads it does not have,
        // nor checkpoint or unlock the parent's database.
        auto* db = new Database(dir, config());
        auto* c = new Connection(db);
        warmUp(*db, *c);
        must(*c, "CREATE (:T {id: 515151, v: 1})"); // in the WAL: a child that checkpointed would truncate it
        const auto walBefore = db->impl().storage().walBytes();
        std::cout.flush();
        const pid_t child = fork();
        if (child == 0) {
            delete c;
            delete db;
            _exit(0);
        }
        int status = 0;
        double waited = 0;
        pid_t done = 0;
        for (; waited < 15 && done == 0; waited += 0.1) {
            done = waitpid(child, &status, WNOHANG);
            if (done == 0) {
                usleep(100000);
            }
        }
        if (done != child) {
            say("the child is still closing its copy after 15 s: killed");
            kill(child, SIGKILL);
            waitpid(child, &status, 0);
            return 4;
        }
        say("the child ended after " + std::to_string(waited) + " s" +
            (WIFEXITED(status) ? " with exit code " + std::to_string(WEXITSTATUS(status))
                               : " by signal " + std::to_string(WTERMSIG(status))));
        // The parent's database is as it was: same log, still locked, still writable.
        say("WAL bytes " + std::to_string(walBefore) + " -> " + std::to_string(db->impl().storage().walBytes()));
        must(*c, "MATCH (t:T {id: 515151}) SET t.v = 2");
        bool locked = false;
        try {
            Database second(dir, config());
        } catch (const std::exception&) {
            locked = true;
        }
        say(std::string("the parent still holds the lock: ") + (locked ? "yes" : "NO"));
        delete c;
        delete db;
        return locked ? 0 : 6;
    }
    if (mode == "close-with-stuck-reader") {
        // A statement thread is stuck in a GPU call (the merge hook stands for it) when the context is lost; another
        // thread closes the connection it does not use, then the database.
        auto* db = new Database(dir, config());
        auto* c = new Connection(db);
        warmUp(*db, *c);
        must(*c, "CALL delta_merge_interval_ms = 0"); // the reader runs the merge itself
        struct Stuck {
            std::mutex m;
            std::condition_variable cv;
            bool entered = false;
        };
        auto stuck = std::make_shared<Stuck>();
        db->impl().storage().setMergeHookForTests([stuck] {
            std::unique_lock lock(stuck->m);
            stuck->entered = true;
            stuck->cv.notify_all();
            stuck->cv.wait(lock, [] { return false; }); // never returns
        });
        must(*c, "CREATE (:T {id: 100, v: 1})");
        auto* readerConnection = new Connection(db);
        std::thread reader([&] { (void)readerConnection->query("MATCH (t:T) RETURN count(*)"); });
        reader.detach();
        {
            std::unique_lock lock(stuck->m);
            if (!stuck->cv.wait_for(lock, std::chrono::seconds(20), [&] { return stuck->entered; })) {
                say("the reader never reached the merge");
                std::_Exit(91);
            }
        }
        gpu::injectContextLoss(true);
        const auto start = std::chrono::steady_clock::now();
        const auto seconds = [&] { return std::chrono::duration<double>(std::chrono::steady_clock::now() - start).count(); };
        auto r = c->query("MATCH (t:T) RETURN count(*)");
        say("another statement: " + (r->isSuccess() ? std::string("ok") : r->getErrorMessage().substr(0, 60)) + " after " +
            std::to_string(seconds()) + " s");
        r.reset();
        auto w = c->query("CREATE (:T {id: 101, v: 1})");
        say("a CPU-path write: " + (w->isSuccess() ? std::string("ok") : w->getErrorMessage().substr(0, 60)) + " after " +
            std::to_string(seconds()) + " s");
        w.reset();
        delete c;
        say("closed the idle connection after " + std::to_string(seconds()) + " s");
        delete db;
        say("closed the database after " + std::to_string(seconds()) + " s");
        std::cout.flush();
        std::_Exit(0);
    }
    if (mode == "index-reload") {
        // CW5: after every GPU write to a table the host key index is dropped and loaded again, whole, by the next
        // CPU write that needs it, under the delta's one mutex. What that costs the other CPU writers.
        const int64_t rows = argc > 3 ? std::atoll(argv[3]) : 2000000;
        Database db(dir, config());
        Connection c(&db);
        must(c, "CREATE NODE TABLE Big(id INT64 PRIMARY KEY, v INT64)");
        must(c, "CREATE NODE TABLE Small(id INT64 PRIMARY KEY, v INT64)");
        must(c, "UNWIND range(0, " + std::to_string(rows - 1) + ") AS i CREATE (:Big {id: i, v: 0})");
        must(c, "CREATE (:Small {id: 0, v: 0})");
        const auto rss = [] {
            long pages = 0, resident = 0;
            if (FILE* f = std::fopen("/proc/self/statm", "r")) {
                if (std::fscanf(f, "%ld %ld", &pages, &resident) != 2) {
                    resident = 0;
                }
                std::fclose(f);
            }
            return resident * sysconf(_SC_PAGESIZE) / (1 << 20);
        };
        const auto ms = [](std::chrono::steady_clock::time_point t) {
            return std::chrono::duration<double, std::milli>(std::chrono::steady_clock::now() - t).count();
        };
        std::atomic<bool> stop{false};
        std::atomic<double> worst{0};
        std::atomic<int> smallWrites{0};
        std::thread small([&] {
            Connection w(&db);
            while (!stop) {
                const auto t = std::chrono::steady_clock::now();
                if (!w.query("MATCH (s:Small {id: 0}) SET s.v = s.v + 1")->isSuccess()) {
                    continue; // a GPU writer holds the gate: the statement fails at once
                }
                const double took = ms(t);
                smallWrites++;
                if (took > worst) {
                    worst = took;
                }
            }
        });
        std::this_thread::sleep_for(std::chrono::seconds(1));
        say("Small writes alone: worst " + std::to_string(worst.load()) + " ms over " + std::to_string(smallWrites.load()) + " writes, RSS " +
            std::to_string(rss()) + " MiB");
        for (int round = 0; round < 3; round++) {
            // A GPU-path write to Big (retried while Small's writer holds a CPU transaction open), then one CPU write.
            for (int i = 0; i < 2000; i++) {
                if (c.query("MATCH (b:Big) WHERE b.id < 10 SET b.v = b.v + 1")->isSuccess()) {
                    break;
                }
            }
            worst = 0;
            const auto before = rss();
            const auto loads = db.impl().storage().delta()->stats().indexLoads;
            const auto t = std::chrono::steady_clock::now();
            int attempts = 1;
            std::string firstError;
            for (;;) {
                auto r = c.query("MATCH (b:Big {id: 5}) SET b.v = b.v + 1");
                if (r->isSuccess() || attempts >= 100000) {
                    break;
                }
                if (firstError.empty()) {
                    firstError = r->getErrorMessage();
                }
                attempts++;
            }
            if (!firstError.empty()) {
                say("  first failed attempt: " + firstError);
            }
            const double took = ms(t);
            std::this_thread::sleep_for(std::chrono::milliseconds(200));
            say("round " + std::to_string(round) + ": the first CPU write to Big after a GPU write took " + std::to_string(took) +
                " ms in " + std::to_string(attempts) + " attempt(s) (index loads +" + std::to_string(db.impl().storage().delta()->stats().indexLoads - loads) +
                "); worst Small write meanwhile " + std::to_string(worst.load()) + " ms; RSS " + std::to_string(before) + " -> " +
                std::to_string(rss()) + " MiB");
        }
        stop = true;
        small.join();
        return 0;
    }
    if (mode == "convoy") {
        // CW4: while a GPU writer holds the gate, a small write takes the GPU path "without waiting". It then fails
        // (writer busy) or, if the writer has just ended, becomes a GPU writer itself and closes the gate for the
        // next small write. How long does a busy small-write load stay off the CPU path after ONE GPU write?
        const int threads = argc > 3 ? std::atoi(argv[3]) : 4;
        Database db(dir, config());
        Connection c(&db);
        must(c, "CREATE NODE TABLE K(id INT64 PRIMARY KEY, v INT64)");
        for (int i = 0; i < 64; i++) {
            must(c, "CREATE (:K {id: " + std::to_string(i) + ", v: 0})");
        }
        std::atomic<bool> stop{false};
        std::atomic<int64_t> ok{0}, busy{0}, other{0};
        std::vector<std::thread> writers;
        for (int t = 0; t < threads; t++) {
            writers.emplace_back([&, t] {
                Connection w(&db);
                for (int i = 0; !stop; i++) {
                    auto r = w.query("MATCH (k:K {id: " + std::to_string(t * 8 + i % 8) + "}) SET k.v = k.v + 1");
                    if (r->isSuccess()) {
                        ok++;
                    } else if (r->getErrorMessage().find("Only one write transaction") != std::string::npos) {
                        busy++;
                    } else {
                        other++;
                    }
                }
            });
        }
        const auto phase = [&](const char* name, int seconds) {
            const auto ok0 = ok.load(), busy0 = busy.load(), other0 = other.load();
            const auto cpu0 = db.impl().storage().delta()->stats().commits;
            std::this_thread::sleep_for(std::chrono::seconds(seconds));
            const auto done = ok.load() - ok0;
            const auto cpu = static_cast<int64_t>(db.impl().storage().delta()->stats().commits - cpu0);
            say(std::string(name) + ": " + std::to_string(done / seconds) + " writes/s (" + std::to_string(cpu / seconds) +
                " on the CPU path, " + std::to_string((done - cpu) / seconds) + " on the GPU path), " +
                std::to_string((busy.load() - busy0) / seconds) + " 'only one write transaction' errors/s, other errors " +
                std::to_string(other.load() - other0));
        };
        phase("before any GPU write", 3);
        int tries = 0;
        for (; tries < 100000; tries++) {
            if (c.query("MATCH (k:K) WHERE k.id >= 60 SET k.v = k.v + 1")->isSuccess()) { // not by key: the GPU path
                break;
            }
        }
        say("one GPU-path write (succeeded at attempt " + std::to_string(tries + 1) + ")");
        phase("after it, seconds 0-3", 3);
        phase("after it, seconds 3-6", 3);
        phase("after it, seconds 6-9", 3);
        stop = true;
        for (auto& w : writers) {
            w.join();
        }
        return 0;
    }
    if (mode == "fork-exit" || mode == "fork-exit-closed") {
        // A forked child leaves through exit(): the atexit handler that stops merge threads runs in a process that
        // has no such thread. (The idle trimmer's handler checks the pid; memory audit L-2.)
        auto* db = new Database(dir, config());
        auto* c = new Connection(db);
        warmUp(*db, *c);
        if (mode == "fork-exit-closed") {
            // The control: no database is open at the fork (the GPU is initialized, the idle trimmer runs).
            delete c;
            delete db;
        }
        std::cout.flush();
        const pid_t child = fork();
        if (child == 0) {
            if (std::getenv("REVIEW3_CHILD_BACKTRACE")) {
                // Where a child that dies in exit() dies (gdb cannot attach here: ptrace_scope).
                signal(SIGSEGV, [](int) {
                    void* frames[48];
                    const int n = backtrace(frames, 48);
                    backtrace_symbols_fd(frames, n, 2);
                    _exit(139);
                });
            }
            std::exit(0);
        }
        int status = 0;
        double waited = 0;
        pid_t done = 0;
        for (; waited < 15 && done == 0; waited += 0.1) {
            done = waitpid(child, &status, WNOHANG);
            if (done == 0) {
                usleep(100000);
            }
        }
        if (done == child) {
            say("the child ended after " + std::to_string(waited) + " s" +
                (WIFEXITED(status) ? " with exit code " + std::to_string(WEXITSTATUS(status))
                                   : " by signal " + std::to_string(WTERMSIG(status))));
            return 0;
        }
        say("the child is still in exit() after 15 s: killed");
        kill(child, SIGKILL);
        waitpid(child, &status, 0);
        return 4;
    }
    if (mode == "drop-leak") {
        // DeltaStore::tables_ keeps the host state of a table (its whole key index) after DROP TABLE.
        const int64_t rows = argc > 3 ? std::atoll(argv[3]) : 1000000;
        Database db(dir, config());
        Connection c(&db);
        const auto inUse = [] { return static_cast<long>(mallinfo2().uordblks >> 20); };
        must(c, "CREATE NODE TABLE Keep(id INT64 PRIMARY KEY, v INT64)");
        must(c, "CREATE (:Keep {id: 0, v: 0})");
        for (int round = 0; round < 3; round++) {
            const auto name = "Big" + std::to_string(round);
            must(c, "CREATE NODE TABLE " + name + "(id INT64 PRIMARY KEY, v INT64)");
            must(c, "UNWIND range(0, " + std::to_string(rows - 1) + ") AS i CREATE (:" + name + " {id: i, v: 0})");
            const auto before = inUse();
            must(c, "MATCH (b:" + name + " {id: 5}) SET b.v = 1"); // CPU path: loads the host key index
            const auto loaded = inUse();
            must(c, "DROP TABLE " + name);
            must(c, "MATCH (k:Keep {id: 0}) SET k.v = k.v + 1");
            must(c, "CHECKPOINT");
            must(c, "MATCH (k:Keep {id: 0}) SET k.v = k.v + 1");
            say("round " + std::to_string(round) + ": host heap in use " + std::to_string(before) + " MiB before the first CPU write, " +
                std::to_string(loaded) + " MiB after it, " + std::to_string(inUse()) + " MiB after DROP TABLE, a checkpoint and more writes");
        }
        return 0;
    }
    if (mode == "ack-order") {
        // CW-03 "acknowledged after the sync": run under strace; every "ACK <marker>" line must come after an
        // fdatasync that follows the WAL write carrying that marker (scratch script ack_order.py checks the trace).
        Database db(dir, config());
        {
            Connection c(&db);
            must(c, "CREATE NODE TABLE A(id INT64 PRIMARY KEY, tag STRING)");
        }
        std::vector<std::thread> writers;
        for (int t = 0; t < 4; t++) {
            writers.emplace_back([&, t] {
                Connection w(&db);
                for (int i = 0; i < 40; i++) {
                    char marker[32];
                    std::snprintf(marker, sizeof(marker), "MARK%02d%04d", t, i);
                    auto r = w.query("CREATE (:A {id: " + std::to_string(t * 10000 + i) + ", tag: '" + marker + "'})");
                    if (r->isSuccess()) {
                        const std::string line = std::string("ACK ") + marker + "\n";
                        if (::write(1, line.data(), line.size()) < 0) {
                            std::_Exit(92);
                        }
                    }
                }
            });
        }
        for (auto& w : writers) {
            w.join();
        }
        return 0;
    }
    std::cerr << "unknown mode " << mode << "\n";
    return 2;
}
