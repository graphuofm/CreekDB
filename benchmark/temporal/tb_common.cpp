#include "tb_common.h"

#include <fcntl.h>
#include <poll.h>
#include <signal.h>
#include <sys/wait.h>
#include <unistd.h>

#include <algorithm>
#include <chrono>
#include <cmath>
#include <filesystem>
#include <sstream>

#include "common/issue_ledger.h"
#include "creekdb_session.h"
#include "process.h"

namespace fs = std::filesystem;

namespace tbench {

double nowMs() {
    return std::chrono::duration<double, std::milli>(std::chrono::steady_clock::now().time_since_epoch()).count();
}

std::string run(const std::string& cmd) {
    std::string out;
    FILE* p = popen((cmd + " 2>/dev/null").c_str(), "r");
    if (!p) {
        return "";
    }
    char buf[4096];
    while (std::fgets(buf, sizeof(buf), p)) {
        out += buf;
    }
    pclose(p);
    while (!out.empty() && (out.back() == '\n' || out.back() == ' ')) {
        out.pop_back();
    }
    return out;
}

std::string fmt(double v, int digits) {
    if (v < 0) {
        return "";
    }
    char buf[64];
    std::snprintf(buf, sizeof(buf), "%.*f", digits, v);
    return buf;
}

Stats stats(std::vector<double> v) {
    Stats s;
    v.erase(std::remove_if(v.begin(), v.end(), [](double x) { return x < 0; }), v.end());
    if (v.empty()) {
        return s;
    }
    std::sort(v.begin(), v.end());
    auto q = [&](double p) {
        double pos = p * static_cast<double>(v.size() - 1);
        auto lo = static_cast<size_t>(std::floor(pos)), hi = static_cast<size_t>(std::ceil(pos));
        return v[lo] + (v[hi] - v[lo]) * (pos - static_cast<double>(lo));
    };
    s.median = s.p50 = q(0.5);
    s.p5 = q(0.05);
    s.p95 = q(0.95);
    s.p99 = q(0.99);
    s.min = v.front();
    s.n = v.size();
    return s;
}

LoadSample sampleLoad() {
    LoadSample s;
    s.ms = nowMs();
    std::istringstream u(run("nvidia-smi --query-gpu=utilization.gpu,memory.used --format=csv,noheader,nounits"));
    char comma;
    u >> s.util >> comma >> s.memMiB;
    std::istringstream p(run("nvidia-smi --query-compute-apps=pid,used_memory --format=csv,noheader,nounits"));
    int count = 0;
    std::string line;
    const std::string self = std::to_string(getpid());
    while (std::getline(p, line)) {
        count++;
        if (line.rfind(self + ",", 0) != 0) {
            s.otherProcs += (s.otherProcs.empty() ? "" : ";") + line;
        }
    }
    s.procs = count;
    std::ifstream la("/proc/loadavg");
    la >> s.cpuLoad;
    return s;
}

LoadMonitor::LoadMonitor() {
    thread_ = std::thread([this] {
        while (!stop_) {
            LoadSample s = sampleLoad();
            {
                std::lock_guard<std::mutex> lock(mu_);
                samples_.push_back(std::move(s));
            }
            for (int i = 0; i < 10 && !stop_; i++) {
                std::this_thread::sleep_for(std::chrono::milliseconds(100));
            }
        }
    });
}

LoadMonitor::~LoadMonitor() {
    stop_ = true;
    thread_.join();
}

std::vector<LoadSample> LoadMonitor::between(double fromMs, double toMs) const {
    std::vector<LoadSample> r;
    std::lock_guard<std::mutex> lock(mu_);
    for (const auto& s : samples_) {
        if (s.ms >= fromMs && s.ms <= toMs) {
            r.push_back(s);
        }
    }
    return r;
}

Report::Report(const Options& o, const std::string& name) : opt_(o) {
    creekdb::check::makeDirectories(o.out);
    const std::string path = o.out + "/" + name + ".tsv";
    const bool exists = fs::exists(path) && fs::file_size(path) > 0;
    tsv_.open(path, std::ios::app);
    if (!exists) {
        tsv_ << "phase\trow\texperiment\tdataset\tcase\tn\tverdict\trows\tsystem\tmedian_ms\tp5_ms\tp50_ms\tp95_ms\tp99_ms\t"
                "samples\tqps\tvs_ours\tgpu_util_before\tgpu_util_mean\tgpu_util_max\tgpu_mem_max_mib\tgpu_procs\t"
                "other_gpu_procs\tcpu_load\tnote\n";
    }
    notes_.open(o.out + "/" + name + ".notes.md", std::ios::app);
    monitor_ = std::make_unique<LoadMonitor>();
}

Report::~Report() = default;

void Report::begin() {
    before_ = sampleLoad();
    beginMs_ = nowMs();
}

static std::string oneLine(std::string s) {
    for (auto& c : s) {
        if (c == '\t' || c == '\n' || c == '\r') {
            c = ' ';
        }
    }
    return s;
}

void Report::add(const Line& l) {
    const double end = nowMs();
    auto samples = monitor_->between(beginMs_, end);
    LoadSample after = sampleLoad();
    samples.push_back(after);
    double sum = 0;
    int mx = before_.util, mem = before_.memMiB, procs = before_.procs;
    std::string others = before_.otherProcs;
    double load = before_.cpuLoad;
    for (const auto& s : samples) {
        sum += s.util;
        mx = std::max(mx, s.util);
        mem = std::max(mem, s.memMiB);
        procs = std::max(procs, s.procs);
        load = std::max(load, s.cpuLoad);
        if (s.otherProcs.size() > others.size()) {
            others = s.otherProcs;
        }
    }
    tsv_ << opt_.phase << "\t" << l.row << "\t" << l.experiment << "\t" << l.dataset << "\t" << l.caseName << "\t" << l.n
         << "\t" << oneLine(l.verdict) << "\t" << l.rows << "\t" << l.system << "\t" << fmt(l.ms.median, 6) << "\t"
         << fmt(l.ms.p5, 6) << "\t" << fmt(l.ms.p50, 6) << "\t" << fmt(l.ms.p95, 6) << "\t" << fmt(l.ms.p99, 6) << "\t"
         << l.ms.n << "\t" << fmt(l.qps, 2) << "\t" << fmt(l.vsOurs, 3) << "\t" << before_.util << "\t"
         << fmt(sum / static_cast<double>(samples.size()), 1) << "\t" << mx << "\t" << mem << "\t" << procs << "\t" << others
         << "\t" << fmt(load, 1) << "\t" << oneLine(l.note) << "\n";
    tsv_.flush();
    if (l.verdict.rfind("MISMATCH", 0) == 0) {
        mismatches_++;
    }
    std::fprintf(stderr, "  [%s] %s %s %s n=%lld %s: %s ms qps=%s (%s)\n", l.row.c_str(), l.dataset.c_str(), l.caseName.c_str(),
        l.system.c_str(), static_cast<long long>(l.n), l.verdict.c_str(), fmt(l.ms.median, 3).c_str(), fmt(l.qps, 1).c_str(),
        opt_.phase.c_str());
}

void Report::note(const std::string& text) {
    notes_ << text << "\n";
    notes_.flush();
}

static void withLedger(const Options& o, const std::function<void()>& f) {
    if (o.ledger) {
        setenv("CREEKDB_ISSUE_LEDGER", CREEKDB_ISSUE_LEDGER_PATH, 1);
        f();
    }
}

void ledgerSlower(const Options& o, const std::string& where, const std::string& query, const std::string& data,
    double oursMs, double refMs, const std::string& oursProfile, const std::string& refProfile) {
    withLedger(o, [&] {
        creekdb::ledger::Issue issue;
        issue.kind = creekdb::ledger::IssueKind::GPU_SLOWER;
        issue.where = "tbench " + where;
        char buf[200];
        std::snprintf(buf, sizeof(buf), "ours %.3f ms vs baseline %.3f ms (%s)", oursMs, refMs, o.phase.c_str());
        issue.reason = buf;
        issue.query = query.substr(0, 4000);
        issue.data = data;
        issue.detail = {{"ours_ms", fmt(oursMs, 3)}, {"reference_ms", fmt(refMs, 3)}, {"phase", o.phase},
            {"reference_profile_raw", refProfile.substr(0, 20000)}, {"ours_profile", oursProfile.substr(0, 20000)}};
        creekdb::ledger::record(issue);
    });
}

void ledgerMismatch(const Options& o, const std::string& where, const std::string& query, const std::string& data,
    const std::string& reason, const std::string& diff) {
    withLedger(o, [&] {
        creekdb::ledger::Issue issue;
        issue.kind = creekdb::ledger::IssueKind::RESULT_MISMATCH;
        issue.where = "tbench " + where;
        issue.reason = reason;
        issue.query = query.substr(0, 4000);
        issue.data = data;
        issue.detail = {{"diff", diff.substr(0, 2000)}};
        creekdb::ledger::record(issue);
    });
}

RefBatch refConcurrent(const Options& o, const std::string& db, const std::vector<std::string>& statements, int procs,
    int threads, double timeoutSeconds) {
    RefBatch b;
    b.procs = procs;
    b.threads = threads;
    b.results.resize(statements.size());
    b.perStatementMs.assign(statements.size(), -1);
    std::vector<std::vector<size_t>> parts(static_cast<size_t>(procs));
    for (size_t i = 0; i < statements.size(); i++) {
        parts[i % static_cast<size_t>(procs)].push_back(i);
    }
    std::vector<double> sums(static_cast<size_t>(procs), 0);
    std::vector<std::string> problems(static_cast<size_t>(procs));
    const std::string scratch = o.data + "/dbs/scratch";
    creekdb::check::makeDirectories(scratch);
    std::vector<std::thread> pool;
    const auto memoryArgs = refMemoryArgs(procs);
    const double t0 = nowMs();
    for (int p = 0; p < procs; p++) {
        pool.emplace_back([&, p] {
            auto up = static_cast<size_t>(p);
            KuzuShell shell(o.kuzu, scratch);
            std::vector<std::string> script{"CALL threads=" + std::to_string(threads)};
            const size_t count = parts[up].size();
            for (int pass = 0; pass < 2; pass++) {
                for (size_t i : parts[up]) {
                    script.push_back(statements[i]);
                }
            }
            auto r = shell.run(db, script, timeoutSeconds, true, memoryArgs);
            problems[up] = r.problem;
            double sum = 0;
            for (size_t k = 0; k < count; k++) {
                size_t first = 1 + k, second = 1 + count + k;
                if (first < r.results.size()) {
                    b.results[parts[up][k]] = std::move(r.results[first]);
                }
                if (second < r.results.size() && r.results[second].ok) {
                    const double ms = r.results[second].compileMs + r.results[second].executeMs;
                    b.perStatementMs[parts[up][k]] = ms;
                    sum += ms;
                } else {
                    problems[up] = problems[up].empty() ? "statement failed in the second pass" : problems[up];
                }
            }
            sums[up] = sum;
        });
    }
    for (auto& t : pool) {
        t.join();
    }
    b.wallMs = nowMs() - t0;
    b.batchMs = *std::max_element(sums.begin(), sums.end());
    b.serialMs = 0;
    for (double s : sums) {
        b.serialMs += s;
    }
    for (const auto& p : problems) {
        if (!p.empty()) {
            b.problem = p;
        }
    }
    return b;
}

RefBatch refBest(const Options& o, const std::string& db, const std::vector<std::string>& statements, double timeoutSeconds,
    std::string* tried, const std::vector<std::pair<int, int>>& splits) {
    RefBatch best;
    for (auto [p, t] : splits) {
        if (statements.size() < static_cast<size_t>(p)) {
            continue;
        }
        RefBatch r = refConcurrent(o, db, statements, p, t, timeoutSeconds);
        if (tried) {
            *tried += std::to_string(p) + "x" + std::to_string(t) + ":" +
                      (r.problem.empty() ? fmt(r.batchMs, 1) + "ms" : std::string("failed")) + " ";
        }
        if (r.problem.empty() && (best.batchMs < 0 || r.batchMs < best.batchMs)) {
            best = std::move(r);
        } else if (best.batchMs < 0 && best.problem.empty()) {
            best.problem = r.problem;
            best.results = r.results;
        }
    }
    return best;
}

std::vector<std::string> refMemoryArgs(int procs) {
    return {"-d", std::to_string(std::max(1024, REF_POOL_MIB / std::max(1, procs)))};
}

RefSession::RefSession(const Options& o, const std::string& db, int threads, bool readOnly, int bufferPoolMiB) {
    int toChild[2], fromChild[2];
    if (pipe(toChild) != 0 || pipe(fromChild) != 0) {
        throw std::runtime_error("pipe failed");
    }
    historyDir_ = creekdb::check::uniquePath(o.data + "/dbs/scratch", "hist_", "");
    creekdb::check::makeDirectories(historyDir_);
    const std::string bp = std::to_string(bufferPoolMiB);
    pid_ = fork();
    if (pid_ == 0) {
        dup2(toChild[0], 0);
        dup2(fromChild[1], 1);
        dup2(fromChild[1], 2);
        close(toChild[1]);
        close(fromChild[0]);
        std::vector<std::string> args{"stdbuf", "-oL", o.kuzu, "-m", "csv", "-b", "-p", historyDir_, "-d", bp};
        if (readOnly) {
            args.push_back("-r");
        }
        args.push_back(db);
        std::vector<char*> argv;
        for (auto& a : args) {
            argv.push_back(a.data());
        }
        argv.push_back(nullptr);
        execvp("stdbuf", argv.data());
        _exit(127);
    }
    close(toChild[0]);
    close(fromChild[1]);
    in_ = toChild[1];
    out_ = fromChild[0];
    signal(SIGPIPE, SIG_IGN);
    exec("CALL threads=" + std::to_string(threads));
}

RefSession::~RefSession() {
    if (in_ >= 0) {
        close(in_);
    }
    if (out_ >= 0) {
        close(out_);
    }
    if (pid_ > 0) {
        kill(pid_, SIGTERM);
        int st;
        waitpid(pid_, &st, 0);
    }
    creekdb::check::removeAll(historyDir_);
}

ResultTable RefSession::exec(const std::string& statement) {
    std::string script = "RETURN 0 AS __creekdbmark0;\n" + KuzuShell::toShellLine(statement) + "\nRETURN 0 AS __creekdbmark1;\n";
    size_t off = 0;
    while (off < script.size()) {
        ssize_t w = write(in_, script.data() + off, script.size() - off);
        if (w <= 0) {
            return ResultTable::error("Runtime", "reference shell is gone");
        }
        off += static_cast<size_t>(w);
    }
    // Read until the second marker's output has ended with its Time line.
    char buf[1 << 16];
    buffer_.clear();
    const std::string end = "__creekdbmark1\n";
    for (;;) {
        const size_t p = buffer_.find(end);
        if (p != std::string::npos && buffer_.find("Time: ", p) != std::string::npos &&
            buffer_.find('\n', buffer_.find("Time: ", p)) != std::string::npos) {
            break;
        }
        ssize_t r = read(out_, buf, sizeof(buf));
        if (r <= 0) {
            return ResultTable::error("Runtime", "reference shell ended: " + buffer_.substr(0, 400));
        }
        buffer_.append(buf, static_cast<size_t>(r));
    }
    auto parsed = KuzuShell::parseOutput(buffer_, 1);
    if (parsed.results.empty()) {
        return ResultTable::error("Runtime", "cannot parse reference output: " + parsed.problem);
    }
    return std::move(parsed.results[0]);
}

std::string refDbPath(const Options& o, const std::string& name) {
    return o.data + "/dbs/" + name + "/db";
}

void refDrop(const Options& o, const std::string& name) {
    if (o.phase == "final") {
        creekdb::check::removeAll(o.data + "/dbs/" + name);
    }
}

void refLoad(const Options& o, const std::string& name, const std::vector<std::string>& statements) {
    const std::string dir = o.data + "/dbs/" + name;
    if (creekdb::check::fileExists(dir + "/load.ok")) {
        return;
    }
    creekdb::check::removeAll(dir);
    creekdb::check::makeDirectories(dir);
    creekdb::check::makeDirectories(o.data + "/dbs/scratch");
    KuzuShell shell(o.kuzu, o.data + "/dbs/scratch");
    const double t0 = nowMs();
    auto r = shell.run(dir + "/db", statements, 7200, false, refMemoryArgs());
    for (size_t i = 0; i < statements.size(); i++) {
        if (i >= r.results.size() || !r.results[i].ok) {
            throw std::runtime_error("reference cannot load: " + statements[i] + ": " +
                                     (i < r.results.size() ? r.results[i].errorMessage : r.problem));
        }
    }
    creekdb::check::writeFile(dir + "/load.ok", fmt(nowMs() - t0, 0) + " ms\n");
}

Engine::Engine(const Options& o, const std::string& path) : opt_(o), path_(path) {
    if (opt_.ledger) {
        setenv("CREEKDB_ISSUE_LEDGER", CREEKDB_ISSUE_LEDGER_PATH, 1);
    }
    reopen();
}

void Engine::reopen() {
    conn_.reset();
    db_.reset();
    creekdb::SystemConfig config;
    config.gpuMemoryLimit = opt_.gpuMemory;
    db_ = std::make_unique<creekdb::Database>(path_.empty() ? ":memory:" : path_, config);
    conn_ = std::make_unique<creekdb::Connection>(db_.get());
}

OurRun Engine::run(const std::string& text, bool must) {
    OurRun r;
    const double t0 = nowMs();
    try {
        r.result = conn_->query(text);
        r.ok = r.result->isSuccess();
        if (!r.ok) {
            r.error = r.result->getErrorMessage();
        } else {
            r.engineMs = r.result->getCompileTimeMs() + r.result->getExecutionTimeMs();
            if (r.result->getNumRows() > 0) {
                (void)r.result->getValue(0, 0); // copies to the host
            }
        }
    } catch (const std::exception& e) {
        r.ok = false;
        r.error = e.what();
    }
    r.wallMs = nowMs() - t0;
    if (!r.ok && must) {
        throw std::runtime_error("ours fails: " + text.substr(0, 300) + ": " + r.error);
    }
    return r;
}

ResultTable Engine::table(const std::string& text) {
    OurRun r = run(text);
    if (!r.ok) {
        return ResultTable::error("", r.error);
    }
    ResultTable t = creekdb::check::toResultTable(*r.result);
    t.compileMs = r.result->getCompileTimeMs();
    t.executeMs = r.result->getExecutionTimeMs();
    return t;
}

std::string profileText(Engine& e, const std::string& text) {
    try {
        ResultTable p = e.table("PROFILE " + text);
        std::string s;
        for (const auto& row : p.rows) {
            s += creekdb::check::renderRow(row) + "\n";
        }
        return p.ok ? s : "PROFILE failed: " + p.errorMessage;
    } catch (const std::exception& ex) {
        return std::string("PROFILE failed: ") + ex.what();
    }
}

bool sameRows(const std::vector<Row>& refRows, const std::vector<Row>& ours, bool ordered, std::string* diff) {
    creekdb::check::CompareOptions opt;
    opt.ordered = ordered;
    auto c = creekdb::check::compareRows(refRows, ours, opt, "baseline", "ours");
    if (diff) {
        *diff = c.diff;
    }
    return c.equal;
}

// Engine cells hold their value in text, parsed reference cells also in raw; NULL has neither.
int64_t cellInt(const creekdb::check::Cell& c) {
    return c.text.empty() ? 0 : std::stoll(c.text);
}

double cellDouble(const creekdb::check::Cell& c) {
    return c.text.empty() ? 0 : std::stod(c.text);
}

std::vector<std::string> edgeTableOurs(const std::string& dir) {
    return {"CREATE NODE TABLE V(id INT64 PRIMARY KEY)", "CREATE REL TABLE E(FROM V TO V, ts INT64, EVENT TIME (ts))",
        "COPY V FROM '" + dir + "/node.csv' (HEADER=true)", "COPY E FROM '" + dir + "/edge.csv' (HEADER=true)"};
}

std::string edgeFileWithEid(const std::string& dir) {
    const std::string out = dir + "/edge_eid.csv";
    if (!creekdb::check::fileExists(out)) {
        std::ifstream in(dir + "/edge.csv");
        std::ofstream o(out);
        std::string line;
        std::getline(in, line);
        o << "from,to,ts,eid\n";
        int64_t i = 0;
        while (std::getline(in, line)) {
            o << line << "," << i++ << "\n";
        }
    }
    return out;
}

std::vector<std::string> edgeTableRef(const std::string& dir) {
    return {"CREATE NODE TABLE V(id INT64 PRIMARY KEY)", "CREATE REL TABLE E(FROM V TO V, ts INT64, eid INT64)",
        "COPY V FROM '" + dir + "/node.csv' (HEADER=true)", "COPY E FROM '" + edgeFileWithEid(dir) + "' (HEADER=true)"};
}

} // namespace tbench
