// Review 3 (2026-11-10): scenarios that end or hang a process, each run in its own process (review3_probe).
// This binary makes no GPU call itself. C_* tests assert what happens today for a defect and flip when it is fixed.
#include <gtest/gtest.h>

#include <cstdlib>
#include <filesystem>
#include <fstream>
#include <sstream>
#include <string>

#include <sys/wait.h>
#include <unistd.h>

namespace {

struct Outcome {
    int code = -1;      // exit code, or 128 + signal (as `timeout` reports a child killed by a signal)
    std::string output;
};

Outcome probe(const std::string& mode, int seconds = 90) {
    namespace fs = std::filesystem;
    const auto base = fs::temp_directory_path() / ("creekdb_review3_probe_" + std::to_string(getpid()) + "_" + mode);
    fs::remove_all(base);
    fs::create_directories(base);
    const auto log = (base / "out.txt").string();
    const std::string command = "timeout " + std::to_string(seconds) + " " + REVIEW3_PROBE + " " + mode + " " +
                                (base / "db").string() + " > " + log + " 2>&1";
    const int status = std::system(command.c_str());
    Outcome o;
    o.code = WIFEXITED(status) ? WEXITSTATUS(status) : 128 + WTERMSIG(status);
    std::ifstream in(log);
    std::stringstream text;
    text << in.rdbuf();
    o.output = text.str();
    fs::remove_all(base);
    return o;
}

// X-C1, fixed: CALL CREATE_FTS_INDEX on a table without rows ended the process with SIGSEGV (graph/fts.cu
// normalize(): an empty strings column has no offsets child). Schema first, data later is the usual order.
TEST(Review3Process, FtsIndexOnEmptyTable) {
    const auto o = probe("fts-empty");
    EXPECT_EQ(o.code, 0) << o.output;
    EXPECT_NE(o.output.find("CREATED"), std::string::npos) << o.output;
}

// EE-35, the author's second open case (C-H1, fixed): a client thread that ran a statement was parked by its
// thread-exit hook when the context was lost, so the client's join() of that thread never returned. It now ends
// with the exit system call, without the CUDA runtime's per-thread clean-up; the join returns, and the process goes
// on (with the injected loss taken back, statements work again and the process exits normally).
TEST(Review3Process, C_ClientJoinOfThreadAfterContextLossNeverReturns) {
    const auto o = probe("join-parked");
    EXPECT_EQ(o.code, 0) << o.output;
    EXPECT_NE(o.output.find("body returned: yes, join after 5 s: JOINED, parked threads: 0, threads ended without clean-up: 1"),
        std::string::npos) << o.output;
    EXPECT_NE(o.output.find("statement after the loss: The GPU context of this process was lost"), std::string::npos)
        << o.output;
    EXPECT_NE(o.output.find("after the loss was taken back: v = 2"), std::string::npos) << o.output;
}

// exit() on a client thread after the loss: the process leaves with the status (the thread used to be parked inside
// exit(), which runs the calling thread's thread_local destructors first: the process never ended).
TEST(Review3Process, ExitFromAThreadAfterContextLossEnds) {
    const auto o = probe("exit-from-thread-after-loss", 60);
    EXPECT_EQ(o.code, 7) << o.output;
}

// EE-35, the third open case, as far as an injected loss can show it: exit(), _Exit() and a return from main after
// the loss all end the process (the CUDA runtime's own teardown on a context that is really dead is not covered).
TEST(Review3Process, ExitAfterContextLossEnds) {
    for (const char* mode : {"exit-after-loss", "return-after-loss", "quick-exit-after-loss"}) {
        const auto o = probe(mode, 60);
        EXPECT_EQ(o.code, 0) << mode << "\n" << o.output;
    }
}

// EE-35, the first open case, where a hook can stand for the stuck call: a statement thread stuck in a merge on a
// lost context does not block other statements (they fail at once), nor closing the database.
TEST(Review3Process, StuckReaderDoesNotBlockClosing) {
    const auto o = probe("close-with-stuck-reader", 120);
    EXPECT_EQ(o.code, 0) << o.output;
    EXPECT_NE(o.output.find("closed the database after"), std::string::npos) << o.output;
}

// C-H2 (fixed): a forked child that leaves through exit() while the parent has a database open never ended: the
// atexit handler that stops merge threads waited for a thread the child does not have. The child now gets past the
// engine's handlers. It still does not leave cleanly: kvikio's thread pool (a static object of libkvikio) joins its
// threads in its destructor, which do not exist in the child either (SIGSEGV; REVIEW3_CHILD_BACKTRACE=1 prints
// where). A forked child should leave with _exit(), as docs/api.md says.
TEST(Review3Process, C_ForkedChildHangsInExit) {
    const auto o = probe("fork-exit", 60);
    EXPECT_EQ(o.code, 0) << o.output;
    EXPECT_NE(o.output.find("the child ended after"), std::string::npos) << o.output;
}

// A forked child that destroys its copy of the database neither waits for the parent's threads nor checkpoints or
// unlocks the parent's database.
TEST(Review3Process, ForkedChildClosingItsCopyLeavesTheParentAlone) {
    const auto o = probe("fork-close", 60);
    EXPECT_EQ(o.code, 0) << o.output;
    EXPECT_NE(o.output.find("the parent still holds the lock: yes"), std::string::npos) << o.output;
}

} // namespace
