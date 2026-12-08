#pragma once
// Shared by the temporal benchmarks (guide/06 BM-20..22, guide/10 BM-T01..T09): load sampling of the
// shared GPU, result rows, concurrent and interactive drivers of the reference shell, engine helpers.
#include <atomic>
#include <cstdint>
#include <cstdio>
#include <fstream>
#include <functional>
#include <map>
#include <memory>
#include <mutex>
#include <string>
#include <thread>
#include <vector>

#include "creekdb/creekdb.h"
#include "kuzu_shell.h"
#include "result.h"
#include "ref_corpus.h"

namespace tbench {

using creekdb::check::KuzuShell;
using creekdb::check::ResultTable;
using creekdb::check::Row;

struct Options {
    std::string phase = "smoke"; // smoke: timings are not results; final: GPU reserved
    std::string out;
    std::string data = creekdb::refcorpus::benchData() + "/temporal";
    std::string kuzu = creekdb::refcorpus::kuzuShell();
    std::string tools; // directory holding tgen
    uint64_t gpuMemory = uint64_t{2} << 30;
    uint64_t externalGpuMemory = uint64_t{2} << 30; // device memory an external baseline's pool may hold (cuGraph)
    bool ledger = true;
    double budgetSeconds = 60; // time limit of one measured cell
    std::string filter;
    bool quick = false; // smaller grids, for testing the harness itself
    std::vector<std::string> args;
};

double nowMs();
std::string run(const std::string& cmd); // stdout of a shell command, trimmed
std::string fmt(double v, int digits = 2);

struct Stats {
    double median = -1, p5 = -1, p50 = -1, p95 = -1, p99 = -1, min = -1;
    size_t n = 0;
};
Stats stats(std::vector<double> v);

// What the shared GPU and the CPUs were doing: sampled every second in the background, plus one
// sample around each measurement.
struct LoadSample {
    double ms = 0;
    int util = -1, memMiB = -1, procs = -1;
    double cpuLoad = -1;
    std::string otherProcs;
};
LoadSample sampleLoad();
class LoadMonitor {
public:
    LoadMonitor();
    ~LoadMonitor();
    std::vector<LoadSample> between(double fromMs, double toMs) const;

private:
    mutable std::mutex mu_;
    std::vector<LoadSample> samples_;
    std::atomic<bool> stop_{false};
    std::thread thread_;
};

// One measured line of the results table. A line is one system on one case.
struct Line {
    std::string row, experiment, dataset, caseName;
    int64_t n = 1;
    std::string verdict; // verified / MISMATCH / failed / not verified: why / not comparable: why
    int64_t rows = -1;
    std::string system;
    Stats ms;
    double qps = -1;
    double vsOurs = -1; // this system's time / ours (1.0 for ours)
    std::string note;
};

// Appends to <out>/<row-family>.tsv; every line carries the load around its measurement.
class Report {
public:
    Report(const Options& o, const std::string& name);
    ~Report();
    // Call before a measurement; add() takes the state since then.
    void begin();
    void add(const Line& l);
    int mismatches() const { return mismatches_; }
    void note(const std::string& text);

private:
    Options opt_;
    std::ofstream tsv_;
    std::ofstream notes_;
    LoadSample before_;
    double beginMs_ = 0;
    int mismatches_ = 0;
    std::unique_ptr<LoadMonitor> monitor_;
};

// Issue ledger entries: every query where the GPU is slower than the reference, and every result mismatch.
void ledgerSlower(const Options& o, const std::string& where, const std::string& query, const std::string& data,
    double oursMs, double refMs, const std::string& oursProfile, const std::string& refProfile);
void ledgerMismatch(const Options& o, const std::string& where, const std::string& query, const std::string& data,
    const std::string& reason, const std::string& diff);

// ---- Reference ----------------------------------------------------------------------------------

// The batch of statements on P read-only shell processes at once, each with `CALL threads=T`, round
// robin; each process runs its statements twice, the second pass is timed: batch time = the slowest
// process's sum of compile + execute (process start, database open and printing excluded).
struct RefBatch {
    std::vector<ResultTable> results; // first pass, in statement order
    int procs = 1, threads = 32;
    double batchMs = -1, serialMs = -1; // serialMs: sum over all processes
    double wallMs = -1;
    std::vector<double> perStatementMs;
    std::string problem;
};
RefBatch refConcurrent(const Options& o, const std::string& db, const std::vector<std::string>& statements, int procs,
    int threads, double timeoutSeconds);
// The fastest of the (P, T) splits of the 32 logical CPUs, tried on this batch.
RefBatch refBest(const Options& o, const std::string& db, const std::vector<std::string>& statements, double timeoutSeconds,
    std::string* tried = nullptr, const std::vector<std::pair<int, int>>& splits = {{1, 32}, {4, 8}, {8, 4}, {16, 2}, {32, 1}});

// A long-lived read-only shell for iterative drivers (frontier loops, walks). Not thread safe; one
// per thread.
class RefSession {
public:
    // bufferPoolMiB: the shells of a pool share the host's memory.
    RefSession(const Options& o, const std::string& db, int threads, bool readOnly = true, int bufferPoolMiB = 4096);
    ~RefSession();
    RefSession(const RefSession&) = delete;
    // Shell-reported compile + execute in ms is in compileMs + executeMs of the result.
    ResultTable exec(const std::string& statement);

private:
    int in_ = -1, out_ = -1;
    pid_t pid_ = -1;
    std::string historyDir_;
    std::string buffer_;
};

// The reference's buffer pool defaults to 80% of the machine, which next to our process could wake the OOM killer: shell arguments
// that share a fixed amount among `procs` processes.
std::vector<std::string> refMemoryArgs(int procs = 1);
inline constexpr int REF_POOL_MIB = 32000;

// Runs load statements once and keeps the database under <data>/dbs/<name> (marker file load.ok).
void refLoad(const Options& o, const std::string& name, const std::vector<std::string>& statements);
std::string refDbPath(const Options& o, const std::string& name);
// Phase final: the database is reproducible and the disk is shared, so a row drops it when done.
void refDrop(const Options& o, const std::string& name);

// ---- Ours ---------------------------------------------------------------------------------------

struct OurRun {
    std::unique_ptr<creekdb::QueryResult> result;
    bool ok = false;
    std::string error;
    double wallMs = 0;   // statement + copying the result to the host
    double engineMs = 0; // compile + execute as the engine reports
};

class Engine {
public:
    explicit Engine(const Options& o, const std::string& path = "");
    creekdb::Connection& conn() { return *conn_; }
    creekdb::Database& db() { return *db_; }
    // Runs and forces the result to the host. Throws on failures when `must`.
    OurRun run(const std::string& text, bool must = false);
    ResultTable table(const std::string& text);
    void reopen();

private:
    Options opt_;
    std::string path_;
    std::unique_ptr<creekdb::Database> db_;
    std::unique_ptr<creekdb::Connection> conn_;
};

std::string profileText(Engine& e, const std::string& text);

// True and empty diff when equal, by the same comparison the general harness uses.
bool sameRows(const std::vector<Row>& refRows, const std::vector<Row>& ours, bool ordered, std::string* diff);
int64_t cellInt(const creekdb::check::Cell& c);
double cellDouble(const creekdb::check::Cell& c);

// Schema of a plain temporal edge list in both systems; returns statements.
std::vector<std::string> edgeTableOurs(const std::string& dir);
std::vector<std::string> edgeTableRef(const std::string& dir);
// edge.csv with an explicit eid column for the reference (T_WALK order), once.
std::string edgeFileWithEid(const std::string& dir);

} // namespace tbench
