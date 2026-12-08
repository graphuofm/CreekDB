// bench: measures our engine against the reference (Kuzu 0.11.3's shell, called LadybugDB in
// reports) on the same data and queries, following guide/06 §4.3:
//   1. verify first: every query's answer is compared with the reference's before it is timed; a
//      wrong answer is reported as a mismatch and never timed against the reference;
//   2. same machine (both systems run here; the reference is told CALL threads=N, all cores);
//   3. cold and warm reported separately;
//   4. warm-up runs, then measured runs; median, p5 and p95;
//   5. the environment (GPU, driver, CUDA, CPU, memory, load, code version, configuration) is
//      recorded with the results.
//
//   bench [options] <file.bench>...
//
// File format (benchmark/queries/*.bench):
//   dataset generated persons=100000 degree=10 skew=0.8 seed=42   (benchmark/datagen, cached)
//   dataset ladybug:ldbc-1                                         (LadybugDB's dataset directory)
//   dataset dir:/abs/path                                          (schema.cypher + copy.cypher)
//   dataset kuzu-benchmark:ldbc-1                                  (LadybugDB's benchmark schema on
//                                                                   dataset/ldbc-1/csv)
//   dataset kuzu-benchmark-dir:/abs/path                           (the same schema on the CSV files
//                                                                   in that directory)
//   setup <statement>                                              (run once after the load, on both)
//   session <statement>                                            (run in every new session, on both:
//                                                                   each reference process, each reopen)
// ${BENCH_DATA} in a file stands for --bench-data.
// A directory instead of a file is read as LadybugDB's benchmark suite (*.benchmark: -NAME,
// -QUERY) on dataset kuzu-benchmark:ldbc-1 (BM-04), e.g. ladybug/benchmark/queries/ldbc-sf100.
//
//   query <name> [ordered]          one query; parameters may be given with 'param x = literal'
//   param id = 42
//   MATCH ... $id ...               (text up to a blank line)
//
//   query options: tol=0.001 (relative tolerance when comparing floats), nocompare
//   batch options: as query, and singles (ours runs the statements one by one: the statement has
//   no parameter form, e.g. a table function's constant arguments)
//   batch <name> sizes=1,64,4096    the same query for many parameter sets: the sets come from
//   params-from <cypher>            a query run on the reference (column names = parameter names);
//   MATCH ... $id ...               ours runs them with executeBatch and one by one; the reference
//                                   has no batch interface, it runs them one by one and also
//                                   concurrently (read-only shell processes, --ref-concurrency),
//                                   and the speedup is against its best configuration.
//
// Times: the reference reports compile + execute per statement (process start, database open and
// printing excluded; the rows are materialized in memory). Ours is wall time from Connection::query
// until every column is on the host, which is what a client waits for; engine-reported compile +
// execute (result still on the device) is in its own column and is not the headline. The conversion
// to comparison cells is not timed on either side.
// Cold: the first run in a fresh reference process (buffer pool empty; the OS page cache is not
// dropped), and for ours the first run after reopening the database.
//
// A query that crashes or hangs our engine costs that query only: each file runs in a child process,
// the parent records the query as failed (never counted) and continues with the rest. Results go to
// <out>/<name>.tsv and <name>.batch.tsv as they are measured and <name>.md is written from them;
// --resume continues an interrupted run.
#include <algorithm>
#include <chrono>
#include <cmath>
#include <cstdio>
#include <ctime>
#include <filesystem>
#include <fstream>
#include <iostream>
#include <map>
#include <optional>
#include <regex>
#include <set>
#include <sstream>
#include <thread>
#include <atomic>
#include <sys/wait.h>
#include <unistd.h>

#include "common/issue_ledger.h"
#include "e2e_file.h"
#include "kuzu_shell.h"
#include "kuzu_test_file.h"
#include "process.h"
#include "ref_corpus.h"
#include "result.h"
#ifdef CREEKDB_HAVE_ENGINE
#include "creekdb_session.h"
#include "main/query_result_impl.h"
#endif

namespace fs = std::filesystem;
using namespace creekdb;
using namespace creekdb::check;

namespace {

struct Options {
    std::string kuzu = creekdb::refcorpus::kuzuShell();
    std::string ladybug = creekdb::refcorpus::ladybugRoot();
    std::string datagen = CREEKDB_DATAGEN;
    std::string out;
    std::string cache = std::string(CREEKDB_BUILD_DIR) + "/bench_cache";
    std::string benchData = creekdb::refcorpus::benchData();
    std::string workDir; // scratch files and our database; default <out>
    int warmup = 3;
    int runs = 10;
    int batchRuns = 3;
    // Reference: threads of a single process (guide/06 4.3: all cores) and the concurrent
    // configurations for batches, processes x threads.
    int refThreads = 32;
    std::vector<std::pair<int, int>> refConcurrency = {{32, 1}, {8, 4}};
    uint64_t refConcurrentBpMiB = 24576; // shared by the processes of one configuration
    // A query slower than this gets 1 warm-up + 3 measured runs (the report says how many).
    double slowMs = 20000;
    double oursTimeout = 1800; // one statement of ours; 0 = no limit
    bool resume = false;
    std::string skip;
    bool ref = true;
    bool ours = false;
    bool ledger = true;
    double timeout = 3600;
    // Device memory for our engine; 0 = the test default (1 GiB, CREEKDB_TEST_GPU_MEMORY, at most 2 GiB).
    // Larger values are for benchmark runs on a quiet GPU and are recorded in the report.
    uint64_t gpuMemory = 0;
    std::string dataset; // overrides the files' dataset lines
    std::string filter;
    std::vector<std::string> files;
};

struct BenchQuery {
    std::string name;
    int line = 0;
    bool batch = false;
    bool ordered = false;
    // The answer is implementation-defined (Louvain's partition): timed, never counted as verified.
    bool nocompare = false;
    bool singles = false;
    double tolerance = 0;
    std::string text;
    ParameterMap params;
    std::string paramsFrom;
    std::vector<size_t> sizes;
};

struct BenchFile {
    std::string path, name, dataset;
    std::vector<std::string> setup;   // once, after the load
    std::vector<std::string> session; // in every new session
    std::vector<BenchQuery> queries;
};

std::string trim(const std::string& s) {
    size_t a = s.find_first_not_of(" \t\r");
    if (a == std::string::npos) {
        return "";
    }
    return s.substr(a, s.find_last_not_of(" \t\r") - a + 1);
}

BenchFile parseBenchFile(const std::string& path, const std::string& benchData) {
    BenchFile f;
    f.path = path;
    f.name = fs::path(path).stem().string();
    if (fs::is_directory(path)) {
        // A directory of LadybugDB benchmark files (-NAME, -QUERY, expected rows ignored), run on
        // its LDBC schema (BM-04).
        f.dataset = "kuzu-benchmark:ldbc-1";
        std::vector<std::string> files;
        for (auto& e : fs::recursive_directory_iterator(path)) {
            if (e.path().extension() == ".benchmark") {
                files.push_back(e.path().string());
            }
        }
        std::sort(files.begin(), files.end());
        for (const auto& file : files) {
            BenchQuery q;
            q.name = fs::relative(file, path).replace_extension("").string();
            std::istringstream in(readFile(file));
            bool inQuery = false;
            for (std::string l; std::getline(in, l);) {
                if (l.rfind("-QUERY", 0) == 0) {
                    q.text = trim(l.substr(6));
                    inQuery = true;
                } else if (l.rfind("----", 0) == 0 || (l.rfind("-", 0) == 0 && l.size() > 1 && std::isupper(static_cast<unsigned char>(l[1])))) {
                    inQuery = false;
                } else if (inQuery && !trim(l).empty()) {
                    q.text += "\n" + l;
                }
            }
            if (!q.text.empty()) {
                f.queries.push_back(std::move(q));
            }
        }
        return f;
    }
    std::istringstream in(replaceAll(readFile(path), "${BENCH_DATA}", benchData));
    std::vector<std::string> lines;
    for (std::string l; std::getline(in, l);) {
        lines.push_back(l);
    }
    ParameterMap pending;
    for (size_t i = 0; i < lines.size(); i++) {
        std::string t = trim(lines[i]);
        if (t.empty() || t[0] == '#') {
            continue;
        }
        std::istringstream ws(t);
        std::string kw;
        ws >> kw;
        if (kw == "dataset") {
            f.dataset = trim(t.substr(7));
        } else if (kw == "setup") {
            f.setup.push_back(trim(t.substr(5)));
        } else if (kw == "session") {
            f.session.push_back(trim(t.substr(7)));
        } else if (kw == "param") {
            auto p = parseParameterList(t.substr(5));
            pending.insert(p.begin(), p.end());
        } else if (kw == "query" || kw == "batch") {
            BenchQuery q;
            q.line = static_cast<int>(i + 1);
            q.batch = kw == "batch";
            ws >> q.name;
            for (std::string w; ws >> w;) {
                if (w == "ordered") {
                    q.ordered = true;
                } else if (w == "nocompare") {
                    q.nocompare = true;
                } else if (w == "singles") {
                    q.singles = true;
                } else if (w.rfind("tol=", 0) == 0) {
                    q.tolerance = std::stod(w.substr(4));
                } else if (w.rfind("sizes=", 0) == 0) {
                    std::stringstream ss(w.substr(6));
                    for (std::string n; std::getline(ss, n, ',');) {
                        q.sizes.push_back(std::stoul(n));
                    }
                } else {
                    throw std::runtime_error(path + ":" + std::to_string(i + 1) + ": unknown option " + w);
                }
            }
            q.params = std::move(pending);
            pending.clear();
            for (i++; i < lines.size() && !trim(lines[i]).empty(); i++) {
                std::string l = trim(lines[i]);
                if (l.rfind("params-from ", 0) == 0) {
                    q.paramsFrom = l.substr(12);
                } else if (l.rfind("param ", 0) == 0) {
                    auto p = parseParameterList(l.substr(6));
                    q.params.insert(p.begin(), p.end());
                } else if (l[0] != '#') {
                    q.text += (q.text.empty() ? "" : "\n") + lines[i];
                }
            }
            if (q.batch && (q.paramsFrom.empty() || q.sizes.empty())) {
                throw std::runtime_error(path + ": batch " + q.name + " needs params-from and sizes=");
            }
            f.queries.push_back(std::move(q));
        } else {
            throw std::runtime_error(path + ":" + std::to_string(i + 1) + ": unknown keyword " + kw);
        }
    }
    if (f.dataset.empty()) {
        throw std::runtime_error(path + ": no dataset line");
    }
    return f;
}

std::string literal(const Value& v) {
    if (v.isNull()) {
        return "NULL";
    }
    if (v.type().id() == TypeID::STRING) {
        std::string s = "'";
        for (char c : v.str()) {
            if (c == '\'' || c == '\\') {
                s += '\\';
            }
            s += c;
        }
        return s + "'";
    }
    if (v.type().id() == TypeID::DATE) {
        return "date('" + v.toString() + "')";
    }
    if (v.type().id() == TypeID::TIMESTAMP) {
        return "timestamp('" + v.toString() + "')";
    }
    return v.toString();
}

std::string substitute(const std::string& text, const ParameterMap& params) {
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

// A reference output cell as a parameter value.
Value valueFromText(const Cell& c) {
    __int128 i;
    double d;
    int64_t t;
    if (c.kind == Cell::Kind::NUL) {
        return Value();
    }
    if (parseInteger(c.raw, i)) {
        return Value(static_cast<int64_t>(i));
    }
    if (parseDouble(c.raw, d)) {
        return Value(d);
    }
    if (parseDate(c.raw, t)) {
        return Value::fixed(LogicalType(TypeID::DATE), static_cast<int32_t>(t));
    }
    if (parseTimestamp(c.raw, t)) {
        return Value::fixed(LogicalType(TypeID::TIMESTAMP), t);
    }
    return Value(c.raw);
}

struct Stats {
    double median = -1, p5 = -1, p95 = -1, min = -1;
    size_t n = 0;
};

Stats stats(std::vector<double> v) {
    Stats s;
    v.erase(std::remove_if(v.begin(), v.end(), [](double x) { return x < 0; }), v.end());
    if (v.empty()) {
        return s;
    }
    std::sort(v.begin(), v.end());
    auto q = [&](double p) {
        double pos = p * static_cast<double>(v.size() - 1);
        size_t lo = static_cast<size_t>(std::floor(pos)), hi = static_cast<size_t>(std::ceil(pos));
        return v[lo] + (v[hi] - v[lo]) * (pos - static_cast<double>(lo));
    };
    s.median = q(0.5);
    s.p5 = q(0.05);
    s.p95 = q(0.95);
    s.min = v.front();
    s.n = v.size();
    return s;
}

std::string fmt(double v, int digits = 2) {
    if (v < 0) {
        return "n/a";
    }
    char buf[64];
    std::snprintf(buf, sizeof(buf), "%.*f", digits, v);
    return buf;
}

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

// GPU load right now, all processes: "util% / used MiB / processes" (the GPU is shared; a busy
// GPU slows our measurements down, so every measurement carries the state around it).
std::string gpuState() {
    std::string s = command("nvidia-smi --query-gpu=utilization.gpu,memory.used --format=csv,noheader,nounits");
    std::string procs = command("nvidia-smi --query-compute-apps=pid --format=csv,noheader | wc -l");
    auto comma = s.find(',');
    if (comma == std::string::npos) {
        return "?";
    }
    return trim(s.substr(0, comma)) + "% " + trim(s.substr(comma + 1)) + "MiB " + procs + "p load " +
           command("cut -d' ' -f1 /proc/loadavg");
}

// Processes on the GPU, one per line: pid, name, memory.
std::string gpuProcesses() {
    return command("nvidia-smi --query-compute-apps=pid,process_name,used_gpu_memory --format=csv,noheader");
}

uint64_t fnv(const std::string& s) {
    uint64_t h = 1469598103934665603ULL;
    for (unsigned char c : s) {
        h = (h ^ c) * 1099511628211ULL;
    }
    return h;
}

double nowMs() {
    return std::chrono::duration<double, std::milli>(
        std::chrono::steady_clock::now().time_since_epoch()).count();
}

// PROFILE of the reference: one line per operator box ("NAME[id] time=... rows=...").
std::string summarizeProfile(const std::string& text) {
    static const std::regex header(R"(([A-Z_]+)\[(\d+)\])");
    static const std::regex timeRe(R"(ExecutionTime: ([0-9.]+))");
    static const std::regex tuplesRe(R"(NumOutputTuples: (\d+))");
    // Attribute values to boxes by the column (in code points) of the nearest box border.
    std::map<size_t, size_t> boxOp;
    std::vector<std::array<std::string, 3>> ops;
    std::istringstream in(text);
    for (std::string line; std::getline(in, line);) {
        std::vector<std::pair<size_t, size_t>> borders;
        size_t col = 0;
        for (size_t i = 0; i < line.size(); i++) {
            if ((static_cast<unsigned char>(line[i]) & 0xC0) == 0x80) {
                continue;
            }
            if (line.compare(i, 3, "\xe2\x94\x82") == 0) {
                borders.emplace_back(i, col);
            }
            col++;
        }
        auto box = [&](size_t byte) -> long {
            long b = -1;
            for (auto& [pos, c] : borders) {
                if (pos < byte) {
                    b = static_cast<long>(c);
                }
            }
            return b;
        };
        for (std::sregex_iterator it(line.begin(), line.end(), header), end; it != end; ++it) {
            long b = box(static_cast<size_t>(it->position(0)));
            if (b >= 0) {
                ops.push_back({(*it)[0].str(), "", ""});
                boxOp[static_cast<size_t>(b)] = ops.size() - 1;
            }
        }
        auto attach = [&](const std::regex& re, int field) {
            for (std::sregex_iterator it(line.begin(), line.end(), re), end; it != end; ++it) {
                long b = box(static_cast<size_t>(it->position(0)));
                if (b >= 0 && boxOp.count(static_cast<size_t>(b))) {
                    ops[boxOp[static_cast<size_t>(b)]][static_cast<size_t>(field)] = (*it)[1].str();
                }
            }
        };
        attach(timeRe, 1);
        attach(tuplesRe, 2);
    }
    std::string s;
    for (const auto& op : ops) {
        s += op[0] + " time=" + op[1] + "ms rows=" + op[2] + "\n";
    }
    return s;
}

#ifdef CREEKDB_HAVE_ENGINE
// What a client waits for: every column of the result on the host (the copy is lazy, by block).
void fetchAll(const QueryResult& result) {
    const uint64_t rows = result.getNumRows(), columns = result.getNumColumns();
    for (uint64_t r = 0; r < rows; r += main::QueryResultImpl::HOST_BLOCK_ROWS) {
        for (uint64_t c = 0; c < columns; c++) {
            (void)result.getValue(r, c);
        }
    }
}
#endif

// Watches the statement in progress: a hang of ours costs one query, not the whole run. The parent
// process finds the query's name in <out>/<file>.current and goes on without it.
class Watchdog {
public:
    explicit Watchdog(double seconds) : seconds_(seconds) {
        if (seconds_ > 0) {
            thread_ = std::thread([this] {
                while (!stop_.load()) {
                    std::this_thread::sleep_for(std::chrono::milliseconds(200));
                    const double since = since_.load();
                    if (since > 0 && nowMs() - since > seconds_ * 1000) {
                        std::cerr << "statement exceeds " << seconds_ << " s, ending this process\n";
                        _exit(124);
                    }
                }
            });
        }
    }
    ~Watchdog() {
        stop_.store(true);
        if (thread_.joinable()) {
            thread_.join();
        }
    }
    void arm() { since_.store(nowMs()); }
    void disarm() { since_.store(0); }

private:
    double seconds_;
    std::atomic<double> since_{0};
    std::atomic<bool> stop_{false};
    std::thread thread_;
};

class Bench {
public:
    explicit Bench(Options o) : opt_(std::move(o)), shell_(opt_.kuzu, opt_.workDir + "/scratch"), watchdog_(opt_.oursTimeout) {}
    int run(const BenchFile& file);

private:
    std::string datasetDir(const std::string& spec);
    void loadReference(const BenchFile& file);
    void environment(std::ostream& md);
    void runQuery(const BenchQuery& q);
    void runBatch(const BenchQuery& q);
    // The reference's answer with one thread: it has given wrong, unstable answers with many threads
    // (IC10, parallel SCC), so a difference is checked against this before it is called ours.
    std::optional<ResultTable> refAnswerOneThread(const std::string& statement);
    void writeCurrent(const std::string& name);
    void openOurs(const BenchFile& file);
    void writeReport(const BenchFile& file);
    // Arguments for a reference shell with the given thread count and buffer pool (0: default).
    std::vector<std::string> refArgs(int threads, uint64_t bpMiB);
    ShellRun refRun(const std::vector<std::string>& statements) {
        // Projected graphs (session statements) count as writes in the reference: no read-only mode.
        return shell_.run(refDb_, statements, opt_.timeout, sessionStatements_.empty(), refArgs(opt_.refThreads, 0));
    }
    [[maybe_unused]] void recordSlower(const BenchQuery& q, const std::string& query, double ourMs,
        double refMs, const std::string& refProfile, const std::string& ourProfile);
    [[maybe_unused]] void recordMismatch(const BenchQuery& q, const std::string& query,
        const std::string& reason, const std::string& diff);

    uint64_t ourMemory() const {
#ifdef CREEKDB_HAVE_ENGINE
        return opt_.gpuMemory ? opt_.gpuMemory : testGpuMemoryLimit();
#else
        return opt_.gpuMemory;
#endif
    }
    Options opt_;
    KuzuShell shell_;
    std::string dataset_, datasetPath_, refDb_;
    std::vector<std::string> loadStatements_, sessionStatements_;
    std::string loadReport_, fileName_;
    std::map<std::string, std::string> initFiles_;
    std::ofstream tsv_, btsv_, optsv_;
    std::set<std::string> done_;
    int mismatches_ = 0;
    Watchdog watchdog_;
#ifdef CREEKDB_HAVE_ENGINE
    std::unique_ptr<CreekdbSession> session_;
    std::string ourDbDir_;
    bool ourDisk_ = false;
    void startSession() {
        for (const auto& s : sessionStatements_) {
            ResultTable r = session_->query(s);
            if (!r.ok) {
                throw std::runtime_error("session statement fails on ours: " + s + ": " + r.errorMessage);
            }
        }
    }
#endif
};

std::string Bench::datasetDir(const std::string& spec) {
    if (spec.rfind("ladybug:", 0) == 0) {
        return opt_.ladybug + "/dataset/" + spec.substr(8);
    }
    if (spec.rfind("kuzu-benchmark:", 0) == 0) {
        return opt_.ladybug + "/dataset/" + spec.substr(15) + "/csv";
    }
    if (spec.rfind("dir:", 0) == 0) {
        return spec.substr(4);
    }
    if (spec.rfind("kuzu-benchmark-dir:", 0) == 0) {
        return spec.substr(19);
    }
    if (spec.rfind("generated", 0) == 0) {
        std::map<std::string, std::string> kv{
            {"persons", "10000"}, {"degree", "10"}, {"skew", "0.8"}, {"seed", "42"}};
        std::istringstream ss(spec.substr(9));
        for (std::string w; ss >> w;) {
            auto eq = w.find('=');
            if (eq == std::string::npos || !kv.count(w.substr(0, eq))) {
                throw std::runtime_error("bad dataset option " + w);
            }
            kv[w.substr(0, eq)] = w.substr(eq + 1);
        }
        std::string dir = opt_.cache + "/gen_p" + kv["persons"] + "_d" + kv["degree"] + "_s" +
                          kv["skew"] + "_seed" + kv["seed"];
        if (!fileExists(dir + "/DATASET.txt")) {
            std::cerr << "generating " << dir << "\n";
            ProcessResult p = runProcess({opt_.datagen, "--out", dir, "--persons", kv["persons"],
                                             "--degree", kv["degree"], "--skew", kv["skew"], "--seed",
                                             kv["seed"]},
                "", dir + ".gen.log", dir + ".gen.log", opt_.timeout);
            if (!p.succeeded()) {
                throw std::runtime_error("datagen failed: " + p.describe());
            }
        }
        return dir;
    }
    throw std::runtime_error("unknown dataset " + spec);
}

std::vector<std::string> Bench::refArgs(int threads, uint64_t bpMiB) {
    const std::string key = std::to_string(threads);
    auto it = initFiles_.find(key);
    if (it == initFiles_.end()) {
        std::string init = "CALL threads=" + key + ";\n";
        for (const auto& s : sessionStatements_) {
            init += KuzuShell::toShellLine(s) + "\n";
        }
        std::string path = opt_.workDir + "/scratch/init_" + key + ".cypher";
        writeFile(path, init);
        it = initFiles_.emplace(key, path).first;
    }
    std::vector<std::string> args{"-i", it->second};
    if (bpMiB > 0) {
        args.push_back("-d");
        args.push_back(std::to_string(bpMiB));
    }
    return args;
}

void Bench::loadReference(const BenchFile& file) {
    std::error_code ec;
    std::string key = file.dataset + "|" + opt_.kuzu + "|" +
                      std::to_string(fs::last_write_time(opt_.kuzu, ec).time_since_epoch().count());
    for (const auto& s : file.setup) {
        key += "|" + s;
    }
    char hash[20];
    std::snprintf(hash, sizeof(hash), "%016llx", static_cast<unsigned long long>(fnv(key)));
    std::string refDir = opt_.cache + "/ref_" + hash;
    refDb_ = refDir + "/db";
    if (fileExists(refDir + "/load.md")) {
        loadReport_ = readFile(refDir + "/load.md");
        return;
    }
    removeAll(refDir);
    makeDirectories(refDir);
    std::cerr << "loading the reference database (" << file.dataset << ")\n";
    double start = nowMs();
    ShellRun run = shell_.run(refDb_, loadStatements_, opt_.timeout, false, refArgs(opt_.refThreads, 0));
    double wall = nowMs() - start;
    std::ostringstream r;
    r << "| statement | reference compile+execute ms |\n|---|---|\n";
    for (size_t i = 0; i < run.results.size(); i++) {
        const auto& res = run.results[i];
        if (!res.ok) {
            throw std::runtime_error("reference cannot load: " + loadStatements_[i] + ": " + res.errorMessage);
        }
        r << "| `" << loadStatements_[i] << "` | " << fmt(res.compileMs + res.executeMs, 1) << " |\n";
    }
    if (!run.problem.empty()) {
        throw std::runtime_error("reference load: " + run.problem);
    }
    r << "\nReference load wall time (one shell process, schema + all COPY): " << fmt(wall / 1000, 1)
      << " s, peak RSS " << run.process.maxRssKiB / 1024 << " MiB.\n";
    // Table sizes.
    ShellRun tables = shell_.run(refDb_, {"CALL show_tables() RETURN name, type"}, opt_.timeout, true);
    if (!tables.results.empty() && tables.results[0].ok) {
        std::vector<std::string> counts, names;
        for (const auto& row : tables.results[0].rows) {
            std::string n = row[0].raw, t = row[1].raw;
            names.push_back(n);
            counts.push_back(t == "NODE" ? "MATCH (n:" + n + ") RETURN count(*)" :
                                           "MATCH ()-[r:" + n + "]->() RETURN count(*)");
        }
        ShellRun c = shell_.run(refDb_, counts, opt_.timeout, true);
        r << "\n| table | rows |\n|---|---|\n";
        for (size_t i = 0; i < names.size() && i < c.results.size(); i++) {
            r << "| " << names[i] << " | "
              << (c.results[i].ok && !c.results[i].rows.empty() ? c.results[i].rows[0][0].raw : "?")
              << " |\n";
        }
    }
    r << "\nReference database file: " << fs::file_size(refDb_, ec) / (1 << 20) << " MiB.\n";
    loadReport_ = r.str();
    writeFile(refDir + "/load.md", loadReport_);
}

void Bench::environment(std::ostream& md) {
    md << "## Environment\n\n";
    md << "- GPU: " << command("nvidia-smi --query-gpu=name,memory.total,driver_version --format=csv,noheader") << "\n";
    md << "- GPU memory in use by all processes at start: "
       << command("nvidia-smi --query-gpu=memory.used,utilization.gpu --format=csv,noheader") << " (shared GPU)\n";
    md << "- Processes on the GPU at start (pid, name, memory):\n```\n" << gpuProcesses() << "\n```\n";
    md << "- CUDA: toolkit " CREEKDB_CUDA_VERSION " (build), driver supports "
       << command("nvidia-smi | sed -n 's/.*CUDA Version: *\\([0-9.]*\\).*/\\1/p'") << "\n";
    md << "- CPU: " << command("lscpu | sed -n 's/^Model name: *//p'") << ", " << command("nproc")
       << " logical cores\n";
    md << "- Memory: " << command("sed -n 's/^MemTotal: *//p' /proc/meminfo") << "\n";
    md << "- Load average at start: " << command("cut -d' ' -f1-3 /proc/loadavg") << "\n";
    md << "- Code: " << command("git -C " CREEKDB_SOURCE_DIR " rev-parse --short HEAD")
       << (command("git -C " CREEKDB_SOURCE_DIR " status --porcelain").empty() ? "" : " (with local changes)")
       << " (" CREEKDB_SOURCE_DIR ")\n";
    md << "- Reference: " << command(opt_.kuzu + " --version") << " shell, CALL threads=" << opt_.refThreads
       << ", default buffer pool; batches also run concurrently:";
    for (auto [p, t] : opt_.refConcurrency) {
        md << " " << p << " read-only processes x " << t << " threads,";
    }
    md << " sharing " << opt_.refConcurrentBpMiB << " MiB of buffer pool\n";
#ifdef CREEKDB_HAVE_ENGINE
    md << "- Ours: device memory limit " << (ourMemory() >> 20) << " MiB, database "
       << (ourDisk_ ? "on disk" : "in memory") << "\n";
#else
    md << "- Ours: not measured (built without -DCREEKDB_ENGINE_TESTS=ON: Database/Connection not "
          "implemented yet)\n";
#endif
    md << "- Protocol: " << opt_.warmup << " warm-up + " << opt_.runs
       << " measured runs per query (a query slower than " << opt_.slowMs / 1000
       << " s: 1 + 3, slower than " << 6 * opt_.slowMs / 1000 << " s: 0 + 1, column n; batches: 1 + " << opt_.batchRuns
       << "); median, p5, p95 in ms; answers verified against the reference before timing\n\n";
}

void Bench::recordMismatch(const BenchQuery& q, const std::string& query, const std::string& reason,
    const std::string& diff) {
    mismatches_++;
    {
        std::ofstream m(opt_.out + "/" + fileName_ + ".mismatches.txt", std::ios::app);
        m << "== " << q.name << ": " << reason << "\n" << query << "\n" << diff.substr(0, 4000) << "\n\n";
    }
    if (!opt_.ledger) {
        return;
    }
    ledger::Issue issue;
    issue.kind = ledger::IssueKind::RESULT_MISMATCH;
    issue.where = "bench " + q.name;
    issue.reason = reason;
    issue.query = query;
    issue.data = dataset_ + ": " + datasetPath_;
    issue.detail = {{"diff", diff.substr(0, 2000)}};
    ledger::record(issue);
}

void Bench::recordSlower(const BenchQuery& q, const std::string& query, double ourMs, double refMs,
    const std::string& refProfile, const std::string& ourProfile) {
    if (!opt_.ledger) {
        return;
    }
    ledger::Issue issue;
    issue.kind = ledger::IssueKind::GPU_SLOWER;
    issue.where = "bench " + q.name;
    char buf[200];
    std::snprintf(buf, sizeof(buf), "ours %.3f ms vs LadybugDB %.3f ms (warm median; ours until the result is on the host)",
        ourMs, refMs);
    issue.reason = buf;
    issue.query = query;
    issue.data = dataset_ + ": " + datasetPath_;
    issue.detail = {{"ours_ms", fmt(ourMs, 3)}, {"reference_ms", fmt(refMs, 3)},
        {"reference_profile", summarizeProfile(refProfile)},
        {"reference_profile_raw", refProfile.substr(0, 20000)}, {"ours_profile", ourProfile.substr(0, 20000)}};
    ledger::record(issue);
}

std::optional<ResultTable> Bench::refAnswerOneThread(const std::string& statement) {
    ShellRun run = shell_.run(refDb_, {statement}, opt_.timeout, sessionStatements_.empty(), refArgs(1, 0));
    if (run.results.empty() || !run.results[0].ok) {
        return std::nullopt;
    }
    return run.results[0];
}

void Bench::writeCurrent(const std::string& name) {
    writeFile(opt_.out + "/" + fileName_ + ".current", name);
}

void Bench::runQuery(const BenchQuery& q) {
    const std::string text = substitute(q.text, q.params);
    std::cerr << "  " << q.name << "\n";
    // Reference: the cold run in a fresh process decides how many warm runs a slow query gets, then
    // warm runs and a PROFILE in one process.
    ShellRun cold = refRun({text});
    double refCold = !cold.results.empty() && cold.results[0].ok ?
                         cold.results[0].compileMs + cold.results[0].executeMs : -1;
    std::string refProblem = cold.problem;
    if (refProblem.empty() && !cold.results.empty() && !cold.results[0].ok) {
        const auto& m = cold.results[0].errorMessage;
        refProblem = "reference fails: " + m.substr(0, m.find('\n'));
    }
    if (refProblem.empty() && cold.results.empty()) {
        refProblem = "reference produced no result";
    }
    std::vector<double> refTimes;
    std::optional<ResultTable> refAnswer;
    std::string refProfile;
    // Slow queries get fewer runs (column n says how many): over slowMs 1 + 3, over 6 x slowMs one
    // measured run without PROFILE. --timeout bounds each run.
    const bool refSlow = refCold > opt_.slowMs, refVerySlow = refCold > 6 * opt_.slowMs;
    const int refWarmup = refVerySlow ? 0 : refSlow ? 1 : opt_.warmup, refMeasured = refVerySlow ? 1 : refSlow ? 3 : opt_.runs;
    if (refProblem.empty()) {
        std::vector<std::string> script(static_cast<size_t>(refWarmup + refMeasured), text);
        if (!refVerySlow) {
            script.push_back("PROFILE " + text);
        }
        ShellRun warm = shell_.run(refDb_, script, opt_.timeout * static_cast<double>(script.size()), sessionStatements_.empty(), refArgs(opt_.refThreads, 0));
        if (!warm.problem.empty()) {
            refProblem = warm.problem;
        }
        for (size_t i = 0; i < warm.results.size() && i < static_cast<size_t>(refWarmup + refMeasured); i++) {
            const auto& r = warm.results[i];
            if (!r.ok) {
                refProblem = "reference fails: " + r.errorMessage.substr(0, r.errorMessage.find('\n'));
                break;
            }
            if (i == 0) {
                refAnswer = r;
            }
            if (static_cast<int>(i) >= refWarmup) {
                refTimes.push_back(r.compileMs + r.executeMs);
            }
        }
        std::string a = "__creekdbmark" + std::to_string(script.size() - 1) + "\n0\n";
        std::string b = "__creekdbmark" + std::to_string(script.size()) + "\n0\n";
        size_t pa = warm.rawOutput.find(a), pb = warm.rawOutput.find(b);
        if (!refVerySlow && pa != std::string::npos && pb != std::string::npos) {
            size_t start = warm.rawOutput.find("Time: ", pa);
            start = start == std::string::npos ? pa : warm.rawOutput.find('\n', start) + 1;
            refProfile = warm.rawOutput.substr(start, pb - start);
        }
    }
    Stats rs = stats(refTimes);
    std::string verdict = refProblem.empty() ? "reference only" : refProblem;
    Stats oe, ow;
    double ourCold = -1, ourOnce = -1;
    std::string gpuBefore = gpuState(), gpuAfter;
    size_t rows = refAnswer ? refAnswer->rows.size() : 0;
#ifdef CREEKDB_HAVE_ENGINE
    if (opt_.ours && session_) {
        watchdog_.arm();
        std::string wrongRows;
        // One timed execution: the time until the rows are on the host, or a failure.
        auto once = [&](double& engineMs, std::string& error) {
            double t0 = nowMs();
            auto r = session_->connection().query(text);
            if (r->isSuccess()) {
                fetchAll(*r);
                engineMs = r->getCompileTimeMs() + r->getExecutionTimeMs();
                // A timed run must be the run that was verified.
                if (refAnswer && !q.nocompare && r->getNumRows() != refAnswer->rows.size() && wrongRows.empty()) {
                    wrongRows = "timed run returned " + std::to_string(r->getNumRows()) + " rows, reference " +
                                std::to_string(refAnswer->rows.size());
                }
            } else {
                const auto& m = r->getErrorMessage();
                error = m.substr(0, m.find('\n'));
            }
            return nowMs() - t0;
        };
        std::string error;
        double engine = -1;
        try {
            if (ourDisk_) {
                session_->reopen();
                startSession();
                double ms = once(engine, error);
                ourCold = error.empty() ? ms : -1;
            } else {
                ourCold = -1;
            }
            std::optional<ResultTable> answer;
            if (error.empty()) {
                ResultTable a = session_->query(text); // not timed: cells for the comparison
                if (a.ok) {
                    answer = std::move(a);
                } else {
                    error = a.errorMessage.substr(0, a.errorMessage.find('\n'));
                }
            }
            if (!error.empty()) {
                verdict = "ours fails: " + error;
            } else if (answer && refAnswer) {
                CompareOptions copt;
                copt.ordered = q.ordered;
                if (q.tolerance > 0) {
                    copt.tolerance.relative = q.tolerance;
                }
                auto c = compareRows(refAnswer->rows, answer->rows, copt, "reference", "ours");
                bool refUnstable = false;
                if (!c.equal && !q.nocompare) {
                    auto one = refAnswerOneThread(text);
                    if (one && compareRows(one->rows, answer->rows, copt, "reference", "ours").equal) {
                        refUnstable = true;
                        std::ofstream m(opt_.out + "/" + fileName_ + ".reference_differs.txt", std::ios::app);
                        m << "== " << q.name << ": the reference with " << opt_.refThreads << " threads answers differently from itself with one thread, ours agrees with one thread\n"
                          << text << "\n" << c.diff.substr(0, 2000) << "\n\n";
                        c.equal = true;
                    }
                }
                if (!c.equal && !q.nocompare) {
                    verdict = "MISMATCH (not timed)";
                    recordMismatch(q, text,
                        std::to_string(answer->rows.size()) + " rows vs reference " +
                            std::to_string(refAnswer->rows.size()) + " rows",
                        c.diff);
                } else {
                    const bool slow = ourCold > opt_.slowMs, verySlow = ourCold > 6 * opt_.slowMs;
                    const int warmup = verySlow ? 0 : slow ? 1 : opt_.warmup, measured = verySlow ? 1 : slow ? 3 : opt_.runs;
                    std::vector<double> engines, walls;
                    for (int i = 0; i < warmup + measured && error.empty(); i++) {
                        watchdog_.arm();
                        double ms = once(engine, error);
                        if (i >= warmup) {
                            walls.push_back(ms);
                            engines.push_back(engine);
                        }
                    }
                    if (!error.empty()) {
                        verdict = "ours fails: " + error;
                    } else if (!wrongRows.empty()) {
                        verdict = "MISMATCH (" + wrongRows + ")";
                        recordMismatch(q, text, wrongRows, "");
                    } else {
                        verdict = q.nocompare ? "not comparable (timed, not counted as verified)" :
                                  refUnstable ? "verified against the reference with one thread (its answer with all threads differs)" :
                                  rows == 0 ? "verified (empty result)" : "verified";
                        oe = stats(engines);
                        ow = stats(walls);
                        // BM-30, BM-10: the plan with estimates, actual rows, self time and device.
                        auto profile = session_->connection().query("PROFILE " + text);
                        if (profile->isSuccess()) {
                            for (const auto& op : profile->impl().profile) {
                                optsv_ << q.name << "\t" << op.id << "\t" << op.depth << "\t" << op.name << "\t" << op.device << "\t"
                                       << fmt(op.estimatedRows, 1) << "\t" << op.rows << "\t" << fmt(op.estimatedMs, 4) << "\t"
                                       << fmt(op.selfMs, 4) << "\t" << fmt(op.inclusiveMs, 4) << "\t" << op.memoryPeak << "\t"
                                       << op.transferBytes << "\n";
                            }
                            optsv_.flush();
                        }
                        if (ow.median > rs.median && rs.median >= 0) {
                            ResultTable p = session_->query("PROFILE " + text);
                            std::string ourProfile;
                            for (const auto& row : p.rows) {
                                ourProfile += renderRow(row) + "\n";
                            }
                            recordSlower(q, text, ow.median, rs.median, refProfile,
                                p.ok ? ourProfile : "PROFILE failed: " + p.errorMessage);
                        }
                    }
                }
            } else if (answer) {
                // The reference could not answer: nothing to verify against. One time is kept as
                // information; it never counts.
                ourOnce = ourCold;
                verdict += " (unverified: not counted)";
            }
        } catch (const std::exception& e) {
            verdict = "ours fails: " + std::string(e.what()).substr(0, 300);
        }
        watchdog_.disarm();
    }
#endif
    gpuAfter = gpuState();
    double speedup = ow.median > 0 && rs.median > 0 ? rs.median / ow.median : -1;
    double speedupEngine = oe.median > 0 && rs.median > 0 ? rs.median / oe.median : -1;
    tsv_ << q.name << "\t" << rows << "\t" << verdict << "\t" << fmt(refCold, 3) << "\t"
         << fmt(rs.median, 3) << "\t" << fmt(rs.p5, 3) << "\t" << fmt(rs.p95, 3) << "\t" << rs.n << "\t"
         << fmt(ourCold, 3) << "\t" << fmt(ow.median, 3) << "\t" << fmt(ow.p5, 3) << "\t"
         << fmt(ow.p95, 3) << "\t" << ow.n << "\t" << fmt(oe.median, 3) << "\t" << fmt(speedup, 3) << "\t"
         << fmt(speedupEngine, 3) << "\t" << fmt(ourOnce, 3) << "\t" << gpuBefore << "\t" << gpuAfter << "\n";
    tsv_.flush();
}

void Bench::runBatch(const BenchQuery& q) {
    std::cerr << "  " << q.name << " (batch)\n";
    ShellRun pr = refRun({q.paramsFrom});
    if (pr.results.empty() || !pr.results[0].ok) {
        btsv_ << q.name << "\t\tparameter query fails in the reference\n";
        btsv_.flush();
        return;
    }
    std::vector<ParameterMap> sets;
    for (const auto& row : pr.results[0].rows) {
        ParameterMap p;
        for (size_t c = 0; c < row.size() && c < pr.results[0].columns.size(); c++) {
            p[pr.results[0].columns[c]] = valueFromText(row[c]);
        }
        sets.push_back(std::move(p));
    }
    for (size_t n : q.sizes) {
        if (sets.empty()) {
            continue;
        }
        const std::string point = q.name + "@" + std::to_string(n);
        if (done_.count(point)) {
            continue;
        }
        writeCurrent(point);
        // More sets than distinct values: cycle through them (noted in the verdict).
        std::vector<ParameterMap> batch;
        std::vector<std::string> statements;
        for (size_t k = 0; k < n; k++) {
            batch.push_back(sets[k % sets.size()]);
            statements.push_back(substitute(q.text, batch.back()));
        }
        const std::string cycled =
            n > sets.size() ? " (" + std::to_string(sets.size()) + " distinct sets, cycled)" : "";
        // Reference, sequentially: the n statements one by one, (1 + batchRuns) times in one process
        // with all threads.
        std::vector<std::string> script;
        for (int rep = 0; rep < 1 + opt_.batchRuns; rep++) {
            script.insert(script.end(), statements.begin(), statements.end());
        }
        ShellRun run = refRun(script);
        std::vector<double> totals;
        std::vector<std::vector<Row>> refRows(n);
        std::string verdict = run.problem.empty() ? "reference only" : run.problem;
        for (int rep = 0; rep < 1 + opt_.batchRuns; rep++) {
            double total = 0;
            for (size_t k = 0; k < n; k++) {
                size_t idx = static_cast<size_t>(rep) * n + k;
                if (idx >= run.results.size() || !run.results[idx].ok) {
                    total = -1;
                    verdict = "reference fails";
                    break;
                }
                total += run.results[idx].compileMs + run.results[idx].executeMs;
                if (rep == 0) {
                    refRows[k] = run.results[idx].rows;
                }
            }
            if (rep > 0 && total >= 0) {
                totals.push_back(total);
            }
        }
        Stats rs = stats(totals);
        // Reference, concurrently: read-only shell processes that split the statements, each
        // repeats its share. The makespan of a round is the largest process's sum of compile +
        // execute: start-up and printing are left out, in the reference's favour. Each
        // configuration's processes run at the same time and contend for the CPU.
        double bestConcurrent = -1;
        std::string bestConfig, concurrentNote;
        for (auto [processes, threads] : opt_.refConcurrency) {
            const size_t procs = std::min<size_t>(static_cast<size_t>(processes), n);
            if (procs < 2) {
                continue;
            }
            std::vector<std::vector<std::string>> shares(procs);
            for (int rep = 0; rep < 1 + opt_.batchRuns; rep++) {
                for (size_t k = 0; k < n; k++) {
                    shares[k % procs].push_back(statements[k]);
                }
            }
            const uint64_t bp = opt_.refConcurrentBpMiB / procs;
            auto args = refArgs(threads, bp);
            std::vector<ShellRun> runs(procs);
            std::vector<std::thread> workers;
            for (size_t p = 0; p < procs; p++) {
                workers.emplace_back([&, p] {
                    runs[p] = shell_.run(refDb_, shares[p], opt_.timeout, true, args);
                });
            }
            for (auto& w : workers) {
                w.join();
            }
            bool ok = true;
            std::vector<double> makespans;
            for (int rep = 1; rep < 1 + opt_.batchRuns && ok; rep++) {
                double makespan = 0;
                for (size_t p = 0; p < procs && ok; p++) {
                    const size_t share = shares[p].size() / static_cast<size_t>(1 + opt_.batchRuns);
                    double sum = 0;
                    for (size_t k = 0; k < share; k++) {
                        const size_t idx = static_cast<size_t>(rep) * share + k;
                        if (idx >= runs[p].results.size() || !runs[p].results[idx].ok) {
                            ok = false;
                            if (idx < runs[p].results.size()) {
                                const auto& m = runs[p].results[idx].errorMessage;
                                concurrentNote = m.substr(0, m.find('\n'));
                            } else {
                                concurrentNote = runs[p].problem;
                            }
                            break;
                        }
                        sum += runs[p].results[idx].compileMs + runs[p].results[idx].executeMs;
                    }
                    makespan = std::max(makespan, sum);
                }
                makespans.push_back(makespan);
            }
            if (ok) {
                const double median = stats(makespans).median;
                if (bestConcurrent < 0 || median < bestConcurrent) {
                    bestConcurrent = median;
                    bestConfig = std::to_string(procs) + "x" + std::to_string(threads);
                }
            }
        }
        // The fairest comparison is the reference's best configuration, sequential included.
        double refBest = rs.median;
        std::string refBestConfig = "1x" + std::to_string(opt_.refThreads);
        if (bestConcurrent > 0 && (refBest <= 0 || bestConcurrent < refBest)) {
            refBest = bestConcurrent;
            refBestConfig = bestConfig;
        }
        Stats ob, osg;
        std::string gpuBefore = gpuState();
#ifdef CREEKDB_HAVE_ENGINE
        if (opt_.ours && session_) {
            std::vector<double> batchTimes, singleTimes;
            bool ok = true;
            size_t refUnstableSets = 0;
            watchdog_.arm();
            try {
                // Verify once per parameter set, not timed.
                ResultTable r = q.singles ? ResultTable{} : session_->executeBatch(q.text, batch);
                if (!r.ok) {
                    verdict = "ours fails: " + r.errorMessage.substr(0, r.errorMessage.find('\n'));
                    ok = false;
                } else {
                    std::vector<std::vector<Row>> mine(n);
                    if (q.singles) {
                        for (size_t k = 0; k < n && ok; k++) {
                            ResultTable one = session_->query(statements[k]);
                            if (!one.ok) {
                                verdict = "ours fails: " + one.errorMessage.substr(0, one.errorMessage.find('\n'));
                                ok = false;
                            }
                            mine[k] = std::move(one.rows);
                        }
                    }
                    for (const auto& row : r.rows) {
                        __int128 qi;
                        if (!row.empty() && parseInteger(row[0].text, qi) && qi >= 0 &&
                            qi < static_cast<__int128>(n)) {
                            mine[static_cast<size_t>(qi)].emplace_back(row.begin() + 1, row.end());
                        }
                    }
                    for (size_t k = 0; k < n && ok; k++) {
                        CompareOptions copt;
                        copt.ordered = q.ordered;
                        if (q.tolerance > 0) {
                            copt.tolerance.relative = q.tolerance;
                        }
                        auto c = compareRows(refRows[k], mine[k], copt, "reference", "ours");
                        if (!c.equal) {
                            auto one = refAnswerOneThread(statements[k]);
                            if (one && compareRows(one->rows, mine[k], copt, "reference", "ours").equal) {
                                c.equal = true;
                                refUnstableSets++;
                            }
                        }
                        if (!c.equal) {
                            ok = false;
                            verdict = "MISMATCH (not timed)";
                            recordMismatch(q, substitute(q.text, batch[k]),
                                "batch of " + std::to_string(n) + ", parameter set " + std::to_string(k),
                                c.diff);
                        }
                    }
                }
                std::vector<Parameters> parameters;
                for (const auto& s : batch) {
                    parameters.emplace_back(s.begin(), s.end());
                }
                for (int rep = 0; rep < 1 + opt_.batchRuns && ok && q.singles; rep++) {
                    double t0 = nowMs();
                    for (const auto& statement : statements) {
                        watchdog_.arm();
                        auto result = session_->connection().query(statement);
                        if (!result->isSuccess()) {
                            const auto& m = result->getErrorMessage();
                            verdict = "ours fails: " + m.substr(0, m.find('\n'));
                            ok = false;
                            break;
                        }
                        fetchAll(*result);
                    }
                    if (rep > 0) {
                        batchTimes.push_back(nowMs() - t0);
                    }
                }
                for (int rep = 0; rep < 1 + opt_.batchRuns && ok && !q.singles; rep++) {
                    watchdog_.arm();
                    double t0 = nowMs();
                    auto prepared = session_->connection().prepare(q.text);
                    auto result = session_->connection().executeBatch(prepared.get(), parameters);
                    if (!result->isSuccess()) {
                        const auto& m = result->getErrorMessage();
                        verdict = "ours fails: " + m.substr(0, m.find('\n'));
                        ok = false;
                        break;
                    }
                    fetchAll(*result);
                    const double batchMs = nowMs() - t0;
                    // A timed run must be the run that was verified.
                    if (result->getNumRows() != r.rows.size()) {
                        verdict = "MISMATCH (timed run returned " + std::to_string(result->getNumRows()) + " rows, verified run " +
                                  std::to_string(r.rows.size()) + ")";
                        recordMismatch(q, statements[0], verdict, "");
                        ok = false;
                        break;
                    }
                    if (rep > 0) {
                        batchTimes.push_back(batchMs);
                    }
                }
                if (ok) {
                    // Ours one by one, prepared once per statement like the reference's plans; not
                    // at the largest sizes, where it would only cost time (column stays n/a).
                    const int singleReps = n <= 1000 && !q.singles ? 1 + std::min(opt_.batchRuns, 1) : 0;
                    for (int rep = 0; rep < singleReps; rep++) {
                        double t0 = nowMs();
                        for (const auto& p : parameters) {
                            watchdog_.arm();
                            auto prepared = session_->connection().prepare(q.text);
                            auto result = session_->connection().execute(prepared.get(), p);
                            if (result->isSuccess()) {
                                fetchAll(*result);
                            }
                        }
                        if (rep > 0) {
                            singleTimes.push_back(nowMs() - t0);
                        }
                    }
                    verdict = "verified";
                    if (refUnstableSets > 0) {
                        verdict += " (" + std::to_string(refUnstableSets) + " sets against the reference with one thread)";
                    }
                    if (q.singles) {
                        verdict += " (ours one by one: no parameter form)";
                    }
                    ob = stats(batchTimes);
                    osg = stats(singleTimes);
                    if (ob.median > refBest && refBest > 0) {
                        recordSlower(q, statements[0], ob.median, refBest, "",
                            "executeBatch of " + std::to_string(n) + " against the reference's " + refBestConfig);
                    }
                }
            } catch (const std::exception& e) {
                verdict = "ours fails: " + std::string(e.what()).substr(0, 300);
            }
            watchdog_.disarm();
        }
#endif
        std::string gpuAfter = gpuState();
        verdict += cycled;
        double speedup = ob.median > 0 && refBest > 0 ? refBest / ob.median : -1;
        double speedupSeq = ob.median > 0 && rs.median > 0 ? rs.median / ob.median : -1;
        btsv_ << q.name << "\t" << n << "\t" << verdict << "\t" << fmt(rs.median, 3) << "\t"
              << fmt(bestConcurrent, 3) << "\t" << bestConfig << "\t" << fmt(refBest, 3) << "\t" << refBestConfig << "\t"
              << fmt(ob.median, 3) << "\t" << fmt(ob.p5, 3) << "\t" << fmt(ob.p95, 3) << "\t" << fmt(osg.median, 3) << "\t"
              << fmt(speedup, 3) << "\t" << fmt(speedupSeq, 3) << "\t" << concurrentNote << "\t"
              << gpuBefore << "\t" << gpuAfter << "\n";
        btsv_.flush();
    }
}

void Bench::openOurs(const BenchFile& file) {
#ifdef CREEKDB_HAVE_ENGINE
    (void)file;
    std::string data = dataset_ + ": " + datasetPath_;
    setenv("CREEKDB_LEDGER_DATA", data.c_str(), 1);
    std::string source = "bench " + file.name;
    setenv("CREEKDB_LEDGER_SOURCE", source.c_str(), 1);
    ourDbDir_ = opt_.workDir + "/ours_db_" + file.name;
    const std::string report = opt_.out + "/" + file.name + ".ours_load.md";
    const std::string loaded = opt_.workDir + "/ours_db_" + file.name + ".loaded";
    const bool reuse = opt_.resume && fileExists(loaded);
    if (!reuse) {
        removeAll(ourDbDir_);
        removeAll(loaded);
    }
    try {
        session_ = std::make_unique<CreekdbSession>(ourDbDir_, ourMemory());
        ourDisk_ = true;
    } catch (const std::exception& e) {
        std::cerr << "on-disk database failed (" << e.what() << "); using an in-memory one\n";
        session_ = std::make_unique<CreekdbSession>("", ourMemory());
        ourDisk_ = false;
    }
    if (reuse) {
        startSession();
        return;
    }
    std::ostringstream r;
    r << "| statement | ours wall ms |\n|---|---|\n";
    double total = 0;
    bool ok = true;
    for (const auto& s : loadStatements_) {
        writeCurrent("__load: " + s);
        watchdog_.arm();
        double t0 = nowMs();
        ResultTable res = session_->query(s);
        double ms = nowMs() - t0;
        watchdog_.disarm();
        total += ms;
        r << "| `" << s << "` | " << (res.ok ? fmt(ms, 1) : "fails: " + res.errorMessage.substr(0, 120)) << " |\n";
        if (!res.ok) {
            std::cerr << "ours cannot load the dataset: " << s << ": " << res.errorMessage << "\n";
            r << "\nOurs cannot load this dataset.\n";
            session_.reset();
            ok = false;
            break;
        }
    }
    if (ok) {
        r << "\nOurs: load total " << fmt(total / 1000, 1) << " s.\n";
        writeFile(loaded, "");
    }
    writeFile(report, r.str());
    if (session_) {
        startSession();
    }
#else
    (void)file;
#endif
}

void Bench::writeReport(const BenchFile& file) {
    std::ofstream md(opt_.out + "/" + file.name + ".md");
    md << "# Benchmark " << file.name << "\n\n";
    md << "Dataset: `" << dataset_ << "` (" << datasetPath_ << "). Query file: `" << file.path << "`.\n\n";
    if (fileExists(opt_.out + "/" + file.name + ".environment.md")) {
        md << readFile(opt_.out + "/" + file.name + ".environment.md");
    }
    md << "## Load\n\n" << loadReport_ << "\n";
    if (fileExists(opt_.out + "/" + file.name + ".ours_load.md")) {
        md << readFile(opt_.out + "/" + file.name + ".ours_load.md");
    }
    md << "\n## Queries (ms; warm = median [p5, p95]; ours = until the result is on the host)\n\n";
    md << "| query | rows | verdict | reference cold | reference warm | n | ours cold | ours warm | n | ours engine | speedup | GPU before / after (util, used, processes, load) |\n";
    md << "|---|---|---|---|---|---|---|---|---|---|---|---|\n";
    auto splitLine = [](const std::string& line) {
        std::vector<std::string> f;
        std::stringstream ss(line);
        for (std::string x; std::getline(ss, x, '\t');) {
            f.push_back(x);
        }
        return f;
    };
    if (fileExists(opt_.out + "/" + file.name + ".tsv")) {
        std::istringstream in(readFile(opt_.out + "/" + file.name + ".tsv"));
        std::string line;
        std::getline(in, line);
        while (std::getline(in, line)) {
            auto f = splitLine(line);
            f.resize(19);
            md << "| " << f[0] << " | " << f[1] << " | " << f[2] << " | " << f[3] << " | " << f[4] << " [" << f[5] << ", " << f[6] << "] | " << f[7] << " | "
               << f[8] << " | " << f[9] << " [" << f[10] << ", " << f[11] << "] | " << f[12] << " | " << f[13] << " | " << f[14] << " | " << f[17] << " / " << f[18] << " |\n";
        }
    }
    if (fileExists(opt_.out + "/" + file.name + ".batch.tsv")) {
        md << "\n## Batches (ms for the whole batch, median; speedup against the reference's best configuration)\n\n";
        md << "| batch | n | verdict | reference 1 process | reference concurrent | config | ours executeBatch | ours one by one | speedup (best) | speedup (sequential) | GPU before / after |\n";
        md << "|---|---|---|---|---|---|---|---|---|---|---|\n";
        std::istringstream in(readFile(opt_.out + "/" + file.name + ".batch.tsv"));
        std::string line;
        std::getline(in, line);
        while (std::getline(in, line)) {
            auto f = splitLine(line);
            f.resize(17);
            md << "| " << f[0] << " | " << f[1] << " | " << f[2] << " | " << f[3] << " | " << f[4] << " | " << f[5] << " | "
               << f[8] << " | " << f[11] << " | " << f[12] << " | " << f[13] << " | " << f[15] << " / " << f[16] << " |\n";
        }
    }
    md << "\nLoad average at end: " << command("cut -d' ' -f1-3 /proc/loadavg") << ".\n";
    md << "\nProcesses on the GPU at end:\n```\n" << gpuProcesses() << "\n```\n";
}

int Bench::run(const BenchFile& file) {
    dataset_ = file.dataset;
    fileName_ = file.name;
    makeDirectories(opt_.out);
    makeDirectories(opt_.cache);
    makeDirectories(opt_.workDir);
    datasetPath_ = datasetDir(file.dataset);
    if (file.dataset.rfind("kuzu-benchmark", 0) == 0) {
        // LadybugDB's benchmark schema (benchmark/serialize.cypher), "{}" = the CSV directory.
        loadStatements_.clear();
        for (const auto& s : readStatementLines(opt_.ladybug + "/benchmark/serialize.cypher")) {
            loadStatements_.push_back(replaceAll(s, "{}", datasetPath_));
        }
    } else {
        loadStatements_ = datasetStatements(datasetPath_, opt_.ladybug);
    }
    loadStatements_.insert(loadStatements_.end(), file.setup.begin(), file.setup.end());
    sessionStatements_ = file.session;
    std::cerr << "bench " << file.name << " on " << dataset_ << " (" << datasetPath_ << ")\n";
    if (opt_.ref) {
        // The load itself must not run the session statements (the tables do not exist yet).
        auto session = std::move(sessionStatements_);
        sessionStatements_.clear();
        initFiles_.clear();
        loadReference(file);
        sessionStatements_ = std::move(session);
        initFiles_.clear();
    }
    if (opt_.ours) {
        openOurs(file);
    }
    const std::string tsvPath = opt_.out + "/" + file.name + ".tsv";
    const std::string btsvPath = opt_.out + "/" + file.name + ".batch.tsv";
    const bool anyBatch = std::any_of(file.queries.begin(), file.queries.end(), [](const BenchQuery& q) { return q.batch; });
    if (opt_.resume && fileExists(tsvPath)) {
        std::istringstream in(readFile(tsvPath));
        std::string line;
        std::getline(in, line);
        while (std::getline(in, line)) {
            done_.insert(line.substr(0, line.find('\t')));
        }
        if (fileExists(btsvPath)) {
            std::istringstream b(readFile(btsvPath));
            std::getline(b, line);
            while (std::getline(b, line)) {
                auto a = line.find('\t');
                auto e = line.find('\t', a + 1);
                done_.insert(line.substr(0, a) + "@" + line.substr(a + 1, e - a - 1));
            }
        }
    } else {
        std::ostringstream env;
        environment(env);
        writeFile(opt_.out + "/" + file.name + ".environment.md", env.str());
        writeFile(tsvPath,
            "name\trows\tverdict\tref_cold_ms\tref_warm_ms\tref_p5\tref_p95\tref_n\tours_cold_ms"
            "\tours_warm_ms\tours_p5\tours_p95\tours_n\tours_engine_ms\tspeedup\tspeedup_engine\tours_unverified_ms\tgpu_before\tgpu_after\n");
        if (anyBatch) {
            writeFile(btsvPath,
                "name\tn\tverdict\tref_seq_ms\tref_conc_ms\tref_conc_config\tref_best_ms\tref_best_config"
                "\tours_batch_ms\tours_batch_p5\tours_batch_p95\tours_single_ms\tspeedup_best\tspeedup_seq\tref_conc_note\tgpu_before\tgpu_after\n");
        }
    }
    tsv_.open(tsvPath, std::ios::app);
    btsv_.open(btsvPath, std::ios::app);
    {
        const std::string opPath = opt_.out + "/" + file.name + ".operators.tsv";
        if (!fileExists(opPath)) {
            writeFile(opPath, "query\top\tdepth\tname\tdevice\test_rows\trows\test_ms\tself_ms\tinclusive_ms\tmem_peak\ttransfer_bytes\n");
        }
        optsv_.open(opPath, std::ios::app);
    }
    std::regex filter(opt_.filter.empty() ? ".*" : opt_.filter);
    for (const auto& q : file.queries) {
        if (!std::regex_search(q.name, filter)) {
            continue;
        }
        if (!q.batch && done_.count(q.name)) {
            continue;
        }
        writeCurrent(q.name);
        try {
            q.batch ? runBatch(q) : runQuery(q);
        } catch (const std::exception& e) {
            tsv_ << q.name << "\t\tharness error: " << e.what() << "\n";
            tsv_.flush();
        }
    }
    writeCurrent("");
    tsv_.close();
    btsv_.close();
    optsv_.close();
    if (!anyBatch) {
        removeAll(btsvPath);
    }
    writeReport(file);
    std::cerr << "report: " << opt_.out << "/" << file.name << ".md\n";
#ifdef CREEKDB_HAVE_ENGINE
    session_.reset();
    removeAll(ourDbDir_);
    removeAll(ourDbDir_ + ".loaded");
#endif
    removeAll(opt_.workDir + "/scratch");
    return mismatches_ ? 1 : 0;
}

// Runs one file in a child process so that a crash or hang of the engine costs one query. The parent
// holds no GPU state.
int runSupervised(const std::string& path, Options opt) {
    BenchFile f = parseBenchFile(path, opt.benchData);
    if (!opt.dataset.empty()) {
        f.dataset = opt.dataset;
    }
    int failures = 0;
    const std::string current = opt.out + "/" + f.name + ".current";
    makeDirectories(opt.out);
    while (true) {
        std::cout.flush();
        std::cerr.flush();
        pid_t pid = fork();
        if (pid < 0) {
            throw std::runtime_error("fork failed");
        }
        if (pid == 0) {
            int rc = 2;
            try {
                rc = Bench(opt).run(f);
            } catch (const std::exception& e) {
                std::cerr << path << ": " << e.what() << "\n";
                rc = 3;
            }
            _exit(rc);
        }
        int status = 0;
        waitpid(pid, &status, 0);
        if (WIFEXITED(status) && (WEXITSTATUS(status) == 0 || WEXITSTATUS(status) == 1)) {
            return WEXITSTATUS(status);
        }
        // The child died: note the query it was on, then continue after it.
        std::string name = fileExists(current) ? readFile(current) : "";
        std::string what = WIFSIGNALED(status) ? "ours crashes: signal " + std::to_string(WTERMSIG(status)) :
                           WEXITSTATUS(status) == 124 ? "ours times out" : "harness exit " + std::to_string(WEXITSTATUS(status));
        std::cerr << f.name << ": " << what << " during " << name << "\n";
        if (name.empty() || name.rfind("__load", 0) == 0 || ++failures > 20) {
            // Nothing to skip: the engine cannot load the data. The rest runs on the reference alone.
            if (opt.ours) {
                opt.ours = false;
                opt.resume = true;
                writeFile(opt.out + "/" + f.name + ".ours_load.md", "Ours fails during the load (" + what + "): " + name + "\n");
                continue;
            }
            return 1;
        }
        const std::string tsv = opt.out + "/" + f.name + ".tsv";
        const std::string btsv = opt.out + "/" + f.name + ".batch.tsv";
        auto at = name.find('@');
        if (at == std::string::npos) {
            std::ofstream(tsv, std::ios::app) << name << "\t\t" << what << "\n";
        } else {
            std::ofstream(btsv, std::ios::app) << name.substr(0, at) << "\t" << name.substr(at + 1) << "\t" << what << "\n";
        }
        opt.resume = true;
    }
}

} // namespace

int main(int argc, char** argv) {
    Options opt;
#ifdef CREEKDB_HAVE_ENGINE
    opt.ours = true;
#endif
    for (int i = 1; i < argc; i++) {
        std::string a = argv[i];
        auto value = [&]() -> std::string {
            if (i + 1 >= argc) {
                std::cerr << "missing value for " << a << "\n";
                std::exit(2);
            }
            return argv[++i];
        };
        if (a == "--out") {
            opt.out = value();
        } else if (a == "--cache") {
            opt.cache = value();
        } else if (a == "--work-dir") {
            opt.workDir = value();
        } else if (a == "--bench-data") {
            opt.benchData = value();
        } else if (a == "--warmup") {
            opt.warmup = std::stoi(value());
        } else if (a == "--runs") {
            opt.runs = std::max(1, std::stoi(value()));
        } else if (a == "--batch-runs") {
            opt.batchRuns = std::max(1, std::stoi(value()));
        } else if (a == "--dataset") {
            opt.dataset = value();
        } else if (a == "--filter") {
            opt.filter = value();
        } else if (a == "--gpu-memory") {
            opt.gpuMemory = std::stoull(value());
        } else if (a == "--timeout") {
            opt.timeout = std::stod(value());
        } else if (a == "--ours-timeout") {
            opt.oursTimeout = std::stod(value());
        } else if (a == "--slow-ms") {
            opt.slowMs = std::stod(value());
        } else if (a == "--ref-threads") {
            opt.refThreads = std::stoi(value());
        } else if (a == "--ref-concurrency") {
            // "32x1,8x4": processes x threads; empty: sequential only.
            opt.refConcurrency.clear();
            std::stringstream ss(value());
            for (std::string w; std::getline(ss, w, ',');) {
                auto x = w.find('x');
                opt.refConcurrency.emplace_back(std::stoi(w.substr(0, x)), std::stoi(w.substr(x + 1)));
            }
        } else if (a == "--ref-bp-mib") {
            opt.refConcurrentBpMiB = std::stoull(value());
        } else if (a == "--resume") {
            opt.resume = true;
        } else if (a == "--reference-only") {
            opt.ours = false;
        } else if (a == "--no-ledger") {
            opt.ledger = false;
        } else if (a == "--kuzu") {
            opt.kuzu = value();
        } else if (a == "--ladybug") {
            opt.ladybug = value();
        } else if (!a.empty() && a[0] == '-') {
            std::cerr << "usage: bench [--out DIR] [--cache DIR] [--work-dir DIR] [--bench-data DIR] [--warmup N] [--runs N] [--batch-runs N]\n"
                         "             [--dataset SPEC] [--filter REGEX] [--timeout S] [--ours-timeout S] [--slow-ms MS] [--gpu-memory BYTES]\n"
                         "             [--ref-threads N] [--ref-concurrency PxT,PxT] [--ref-bp-mib N] [--resume] [--reference-only] [--no-ledger]\n"
                         "             [--kuzu PATH] [--ladybug DIR] <file.bench>...\n";
            return 2;
        } else {
            opt.files.push_back(fs::absolute(a).string());
        }
    }
    if (opt.files.empty()) {
        std::cerr << "no .bench files given\n";
        return 2;
    }
    if (opt.ledger) {
        setenv("CREEKDB_ISSUE_LEDGER", CREEKDB_ISSUE_LEDGER_PATH, 0);
    } else {
        unsetenv("CREEKDB_ISSUE_LEDGER");
    }
    char stamp[32];
    std::time_t now = std::time(nullptr);
    std::strftime(stamp, sizeof(stamp), "%Y%m%d-%H%M%S", std::localtime(&now));
    std::string base = fs::absolute(opt.out.empty() ? std::string(CREEKDB_BUILD_DIR) + "/bench/" + stamp : opt.out).string();
    opt.cache = fs::absolute(opt.cache).string();
    opt.out = base;
    opt.workDir = fs::absolute(opt.workDir.empty() ? base : opt.workDir).string();
    if (chdir(opt.ladybug.c_str()) != 0) {
        std::cerr << "cannot enter " << opt.ladybug << "\n";
        return 2;
    }
    int rc = 0;
    for (const auto& path : opt.files) {
        try {
            rc |= runSupervised(path, opt);
        } catch (const std::exception& e) {
            std::cerr << path << ": " << e.what() << "\n";
            rc = 1;
        }
    }
    return rc;
}
