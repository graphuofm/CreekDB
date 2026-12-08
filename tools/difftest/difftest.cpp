// difftest: differential testing of our engine against the reference system (Kuzu 0.11.3's shell,
// called LadybugDB in reports) over the queries and datasets of LadybugDB's test suite.
//
//   difftest [options] <dir-or-.test-file>...
//
// Paths are files or directories below ladybug/test/test_files (relative paths are looked up
// there). Every case of every .test file starts from a fresh database loaded with the file's
// dataset; its statements run in order on both systems and each result is compared semantically
// (cell.h): multiset of rows unless the test says -CHECK_ORDER, floats with a tolerance, nodes and
// relationships by label and properties.
//
// Modes:
//   creekdb       ours vs the reference shell (needs -DCREEKDB_ENGINE_TESTS=ON)
//   selfcheck  the reference shell vs the expected rows written in the .test files; checks the
//              harness itself (statement extraction, output parsing, comparison)
//
// Statuses per statement: pass; explained (a difference listed in deliberate.tsv: a deliberate
// project decision, or a case where the reference is wrong); fail (different rows, or one side
// failed where the other did not); unsupported (ours failed with a parser or not-implemented error, or could not load the
// dataset; also any difference after a write that succeeded on one side only: "state
// diverged"); skip (the harness cannot reproduce the case, e.g. several connections, or the
// reference itself failed to run). Status messages of writes ("Table T has been created.") are
// not compared (output text has no compatibility requirement), catalog listings
// (CALL show_tables() ...) only by row count, EXPLAIN and PROFILE only by success.
//
// Our engine runs in a worker process (this program re-executed with --worker-from); when it
// crashes or exceeds --timeout on a case, that case's statements fail ("ours crashed"), one
// result_mismatch entry is recorded for the case, and a new worker continues with the next case.
// After a sticky CUDA error (illegal address, launch failure) the worker finishes the case and is
// replaced as well, so one faulting kernel does not fail every later case.
//
// Output (in --out): results.tsv (one line per statement), summary.tsv (counts per test
// directory), failures.txt (query, reason and row diff of every failure). In creekdb mode every
// failure is also recorded in the issue ledger as result_mismatch, and with --timing-runs N every
// passing read-only statement on which we are slower than the reference (median of N warm runs)
// as gpu_slower, with both PROFILE outputs.
#include <algorithm>
#include <array>
#include <atomic>
#include <chrono>
#include <condition_variable>
#include <cstring>
#include <fcntl.h>
#include <sys/wait.h>
#include <cstdio>
#include <cstdlib>
#include <filesystem>
#include <functional>
#include <iostream>
#include <map>
#include <mutex>
#include <optional>
#include <regex>
#include <sstream>
#include <thread>
#include <unistd.h>

#include "common/issue_ledger.h"
#include "kuzu_shell.h"
#include "kuzu_test_file.h"
#include "process.h"
#include "ref_corpus.h"
#include "result.h"
#ifdef CREEKDB_HAVE_ENGINE
#include "creekdb_session.h"
#endif

namespace fs = std::filesystem;
using namespace creekdb;
using namespace creekdb::check;

namespace {

struct Options {
    std::string mode;
    std::string kuzu = creekdb::refcorpus::kuzuShell();
    std::string ladybug = creekdb::refcorpus::ladybugRoot();
    std::string out;
    std::string cache;
    std::string scratch;
    int jobs = 8;
    double timeout = 300;
    int timingRuns = 0;
    double slowerMarginMs = 0.1;
    bool ledger = true;
    bool keepGoing = true;
    std::vector<std::string> paths;
    // Our engine runs in a worker process (this program re-executed with --worker-from), so a
    // crash or hang of the engine costs one case, not the run.
    std::vector<std::string> argv;
    long workerFrom = -1;
    std::string workerDir;
    std::string deliberate = CREEKDB_DELIBERATE_LIST;
};

// One line of deliberate.tsv: a known difference that is not a bug. The rule applies when the
// outcome is of its kind and both regular expressions match.
struct DeliberateRule {
    std::string decision; // number of the project decision, or REF-WRONG / HARNESS with the note saying why
    std::string when;     // ref_fails, ours_fails, differ, any
    std::regex file;      // path below test_files
    std::regex statement;
    std::string note;
    size_t hits = 0;
};

[[noreturn]] void usage(const char* why = nullptr) {
    if (why) {
        std::cerr << "difftest: " << why << "\n";
    }
    std::cerr <<
        R"(usage: difftest [options] <dir-or-file>...
  --mode creekdb|selfcheck   ours vs the reference shell (default when built with the engine), or the
                          reference shell vs the expected rows of the .test files
  --out DIR               where results.tsv, summary.tsv, failures.txt go (default build/difftest/<mode>)
  --jobs N                reference shells run in parallel (default 8)
  --timeout SECONDS       per reference shell process (default 300)
  --timing-runs N         creekdb mode: time passing read-only statements N warm times on both sides
                          and record gpu_slower issues (default 0: off)
  --cache DIR             reuse reference outputs across runs (default: <out>/../reference_cache)
  --no-cache              always run the reference shell
  --no-ledger             do not write issue-ledger entries
  --deliberate FILE       list of deliberate differences (default )" CREEKDB_DELIBERATE_LIST R"()
  --kuzu PATH             reference shell (default )" CREEKDB_KUZU_SHELL R"()
  --ladybug DIR           LadybugDB checkout with test/test_files and dataset (default )" CREEKDB_LADYBUG_ROOT R"()
)";
    std::exit(2);
}

enum class Status { PASS, FAIL, UNSUPPORTED, SKIP, EXPLAINED };

const char* statusName(Status s) {
    switch (s) {
    case Status::PASS: return "pass";
    case Status::FAIL: return "fail";
    case Status::UNSUPPORTED: return "unsupported";
    case Status::SKIP: return "skip";
    case Status::EXPLAINED: return "explained";
    }
    return "?";
}

struct StatementOutcome {
    Status status = Status::SKIP;
    std::string reason;
    std::string diff;
};

// One statement as run: text for the reference and for us (they differ only in temp paths).
struct Statement {
    const KuzuStep* step = nullptr;
    size_t segment = 0; // index of the database session (a reload starts a new one)
    std::string refText;
    std::string ourText;
    bool readOnly = false;
};

struct CaseJob {
    const KuzuTestFile* file = nullptr;
    const KuzuCase* kcase = nullptr;
    std::string relFile; // path below test_files
    std::string topDir;  // first directory below test_files
    std::string skip;
    std::vector<Statement> statements;
    size_t segments = 1;
    // Reference results, filled by a worker.
    std::vector<std::optional<ResultTable>> ref;
    // Timing / profile output of the reference for read-only statements (timing mode).
    std::vector<std::vector<double>> refTimes;
    std::vector<std::string> refProfile;
    std::string refProblem;
    bool refDone = false;
};

std::string oneLine(std::string s, size_t max = 400) {
    for (auto& c : s) {
        if (c == '\t' || c == '\n' || c == '\r') {
            c = ' ';
        }
    }
    if (s.size() > max) {
        s = s.substr(0, max) + "...";
    }
    return s;
}

bool isReadOnly(const std::string& text) {
    // Without string literals: a path like load-from-test/copy.csv is not a clause.
    std::string u;
    char quote = 0;
    for (char c : text) {
        if (quote) {
            quote = c == quote ? 0 : quote;
        } else if (c == '\'' || c == '"') {
            quote = c;
        } else {
            u += static_cast<char>(std::toupper(static_cast<unsigned char>(c)));
        }
    }
    // LOAD FROM and table functions with a result read; LOAD <extension> and CALL x=1 do not.
    static const std::regex scan(R"(^\s*(LOAD\s+(WITH\s+HEADERS\s*\(.*\)\s*)?FROM|CALL\s+\w+\s*\(.*\)\s*(RETURN|YIELD|WHERE|WITH))\b)");
    if (std::regex_search(u, scan)) {
        u = std::regex_replace(u, std::regex(R"(^\s*LOAD\b)"), " ");
        u = std::regex_replace(u, std::regex(R"(^\s*CALL\b)"), " ");
        u = "RETURN" + u;
    }
    static const std::regex start(R"(^\s*(MATCH|OPTIONAL|RETURN|UNWIND|WITH)\b)");
    static const std::regex writes(
        R"(\b(CREATE|SET|DELETE|DETACH|MERGE|REMOVE|COPY|DROP|ALTER|LOAD|INSTALL|CALL|EXPORT|IMPORT|ATTACH|CHECKPOINT|BEGIN|COMMIT|ROLLBACK)\b)");
    return std::regex_search(u, start) && !std::regex_search(u, writes);
}

std::string sanitize(const std::string& s) {
    std::string r;
    for (char c : s) {
        r += std::isalnum(static_cast<unsigned char>(c)) ? c : '_';
    }
    return r;
}

uint64_t fnv(const std::string& s, uint64_t h = 1469598103934665603ULL) {
    for (unsigned char c : s) {
        h = (h ^ c) * 1099511628211ULL;
    }
    return h;
}

std::string hex(uint64_t v) {
    char buf[20];
    std::snprintf(buf, sizeof(buf), "%016llx", static_cast<unsigned long long>(v));
    return buf;
}

double median(std::vector<double> v) {
    if (v.empty()) {
        return -1;
    }
    std::sort(v.begin(), v.end());
    size_t n = v.size();
    return n % 2 ? v[n / 2] : (v[n / 2 - 1] + v[n / 2]) / 2;
}

// PROFILE output of the reference is a box drawing; this extracts "OPERATOR[id] time ms, rows"
// per box by attributing each line fragment to the box whose left border is closest on its left.
std::string summarizeReferenceProfile(const std::string& text) {
    struct Op {
        std::string name, time, tuples;
    };
    std::map<size_t, Op*> byColumn;
    std::vector<std::unique_ptr<Op>> ops;
    static const std::regex header(R"(([A-Z_]+\[\d+\]))");
    static const std::regex timeRe(R"(ExecutionTime: ([0-9.]+))");
    static const std::regex tuplesRe(R"(NumOutputTuples: (\d+))");
    std::istringstream in(text);
    std::string line;
    while (std::getline(in, line)) {
        // Code-point columns of the box borders on this line.
        std::vector<std::pair<size_t, size_t>> borders; // (byte offset, column)
        size_t col = 0;
        for (size_t i = 0; i < line.size(); i++) {
            unsigned char c = line[i];
            if ((c & 0xC0) == 0x80) {
                continue;
            }
            if (line.compare(i, 3, "\xe2\x94\x82") == 0) { // │
                borders.emplace_back(i, col);
            }
            col++;
        }
        auto boxOf = [&](size_t byte) -> std::optional<size_t> {
            std::optional<size_t> best;
            for (auto& [b, c] : borders) {
                if (b < byte) {
                    best = c;
                }
            }
            return best;
        };
        auto scan = [&](const std::regex& re, auto&& apply) {
            for (std::sregex_iterator it(line.begin(), line.end(), re), end; it != end; ++it) {
                auto box = boxOf(static_cast<size_t>(it->position(0)));
                if (box) {
                    apply(*box, (*it)[1].str());
                }
            }
        };
        scan(header, [&](size_t box, const std::string& name) {
            if (name == "Physical") {
                return;
            }
            ops.push_back(std::make_unique<Op>(Op{name, "", ""}));
            byColumn[box] = ops.back().get();
        });
        scan(timeRe, [&](size_t box, const std::string& v) {
            if (byColumn.count(box)) {
                byColumn[box]->time = v;
            }
        });
        scan(tuplesRe, [&](size_t box, const std::string& v) {
            if (byColumn.count(box)) {
                byColumn[box]->tuples = v;
            }
        });
    }
    std::string s;
    for (const auto& op : ops) {
        s += op->name + " time=" + op->time + "ms rows=" + op->tuples + "\n";
    }
    return s;
}

class Difftest {
public:
    explicit Difftest(Options o) : opt_(std::move(o)), shell_(opt_.kuzu, opt_.scratch + "/shell") {}

    int run();
    // Worker mode: runs our side of every case from opt_.workerFrom on and writes the results.
    int runWorker();

private:
    void collect();
    void prepareCase(CaseJob& job);
    // Reference side.
    std::string referenceTemplate(const std::string& dataset, std::string& problem);
    void runReference(CaseJob& job);
    // Our side and comparison.
    void runOurs(CaseJob& job, std::vector<std::optional<ResultTable>>& ours,
        std::vector<std::vector<double>>& ourTimes, std::vector<std::string>& ourProfiles,
        std::string& setupProblem);
    StatementOutcome compareWithReference(const Statement& st, const std::optional<ResultTable>& ref,
        const std::optional<ResultTable>& ours, const std::string& refProblem);
    StatementOutcome compareWithExpected(const Statement& st, const std::optional<ResultTable>& ref,
        const std::string& refProblem);
    void report(const CaseJob& job, size_t i, const StatementOutcome& o);
    void loadDeliberate();
    // Turns a failure listed in deliberate.tsv into EXPLAINED.
    void applyDeliberate(const CaseJob& job, const Statement& st,
        const std::optional<ResultTable>& ref, const std::optional<ResultTable>& ours,
        StatementOutcome& o);
    std::vector<DeliberateRule> rules_;
    // Our results of case `index`, from the worker process (started or restarted as needed).
    void fetchOurs(size_t index, std::vector<std::optional<ResultTable>>& ours,
        std::vector<std::vector<double>>& ourTimes, std::vector<std::string>& ourProfiles,
        std::string& problem);
    void startWorker(size_t from);
    pid_t workerPid_ = -1;
    std::string workerLog_;
    size_t ourCrashes_ = 0;
    void writeSummary();

    std::string datasetDir(const std::string& dataset) const {
        return opt_.ladybug + "/dataset/" + dataset;
    }

    Options opt_;
    KuzuShell shell_;
    std::vector<std::unique_ptr<KuzuTestFile>> files_;
    std::vector<CaseJob> jobs_;
    std::mutex templateMutex_;
    std::map<std::string, std::pair<std::string, std::string>> templates_; // dataset -> (path, problem)
    std::mutex doneMutex_;
    std::condition_variable doneCv_;
    // Output.
    FILE* results_ = nullptr;
    FILE* failures_ = nullptr;
    std::map<std::string, std::array<size_t, 5>> counts_;
};

void Difftest::collect() {
    std::string root = opt_.ladybug + "/test/test_files";
    std::vector<std::string> testFiles;
    for (auto p : opt_.paths) {
        if (!fs::exists(p) && fs::exists(root + "/" + p)) {
            p = root + "/" + p;
        }
        if (fs::is_directory(p)) {
            for (auto& e : fs::recursive_directory_iterator(p)) {
                if (e.is_regular_file() && e.path().extension() == ".test") {
                    testFiles.push_back(fs::absolute(e.path()).lexically_normal().string());
                }
            }
        } else if (fs::exists(p)) {
            testFiles.push_back(fs::absolute(p).lexically_normal().string());
        } else {
            usage(("no such test file or directory: " + p).c_str());
        }
    }
    std::sort(testFiles.begin(), testFiles.end());
    testFiles.erase(std::unique(testFiles.begin(), testFiles.end()), testFiles.end());
    for (const auto& path : testFiles) {
        auto f = std::make_unique<KuzuTestFile>(parseKuzuTestFile(path));
        std::string rel = path.rfind(root + "/", 0) == 0 ? path.substr(root.size() + 1) : path;
        std::string top = rel.find('/') == std::string::npos ? "." : rel.substr(0, rel.find('/'));
        for (const auto& c : f->cases) {
            CaseJob job;
            job.file = f.get();
            job.kcase = &c;
            job.relFile = rel;
            job.topDir = top;
            jobs_.push_back(std::move(job));
        }
        files_.push_back(std::move(f));
    }
    for (size_t i = 0; i < jobs_.size(); i++) {
        prepareCase(jobs_[i]);
    }
}

void Difftest::prepareCase(CaseJob& job) {
    job.skip = !job.file->skip.empty() ? job.file->skip : job.kcase->skip;
    if (job.skip.empty() && !job.file->dataset.empty() &&
        !fs::exists(datasetDir(job.file->dataset) + "/schema.cypher")) {
        job.skip = "dataset has no schema.cypher";
    }
    if (job.skip.empty() && opt_.mode == "creekdb") {
        // The case is about the reference's buffer pool running out; here neither side has that
        // limit, and both would return a few GB of rows for nothing.
        for (const auto& step : job.kcase->steps) {
            for (const auto& line : step.expected) {
                if (line.find("Buffer manager exception") != std::string::npos) {
                    job.skip = "tests the buffer pool limit of the reference";
                }
            }
        }
    }
    std::string caseId = hex(fnv(job.relFile + ":" + job.kcase->name)).substr(0, 10);
    size_t segment = 0;
    for (const auto& step : job.kcase->steps) {
        if (step.kind == KuzuStep::Kind::RELOAD) {
            segment++;
            continue;
        }
        Statement st;
        st.step = &step;
        st.segment = segment;
        auto substitute = [&](const std::string& side) {
            std::string t = replaceAll(step.text, "${KUZU_ROOT_DIRECTORY}", opt_.ladybug);
            return replaceAll(t, "${KUZU_EXPORT_DB_DIRECTORY}",
                opt_.scratch + "/export_" + side + "_" + caseId);
        };
        st.refText = substitute("ref");
        st.ourText = substitute("ours");
        st.readOnly = isReadOnly(step.text);
        job.statements.push_back(std::move(st));
    }
    job.segments = segment + 1;
    job.ref.resize(job.statements.size());
    job.refTimes.resize(job.statements.size());
    job.refProfile.resize(job.statements.size());
}

// Builds (once per dataset) a reference database file loaded with the dataset.
std::string Difftest::referenceTemplate(const std::string& dataset, std::string& problem) {
    std::lock_guard lock(templateMutex_);
    auto it = templates_.find(dataset);
    if (it != templates_.end()) {
        problem = it->second.second;
        return it->second.first;
    }
    std::string dir = opt_.scratch + "/templates/" + sanitize(dataset);
    removeAll(dir);
    makeDirectories(dir);
    std::string db = dir + "/db";
    std::vector<std::string> statements;
    for (const char* f : {"schema.cypher", "copy.cypher"}) {
        std::string path = datasetDir(dataset) + "/" + f;
        if (fileExists(path)) {
            for (auto& s : readStatementLines(path)) {
                statements.push_back(s);
            }
        }
    }
    ShellRun run = shell_.run(db, statements, opt_.timeout);
    problem = run.problem;
    for (size_t i = 0; i < run.results.size() && problem.empty(); i++) {
        if (!run.results[i].ok) {
            problem = "reference cannot load dataset " + dataset + ": " + statements[i] + ": " +
                      oneLine(run.results[i].errorMessage);
        }
    }
    templates_[dataset] = {db, problem};
    return db;
}

void Difftest::runReference(CaseJob& job) {
    if (!job.skip.empty() || job.statements.empty()) {
        return;
    }
    std::string problem;
    std::string templ;
    if (!job.file->dataset.empty()) {
        templ = referenceTemplate(job.file->dataset, problem);
        if (!problem.empty()) {
            job.refProblem = problem;
            return;
        }
    }
    const bool timing = opt_.mode == "creekdb" && opt_.timingRuns > 0;
    // Statements sent per segment; each original statement is followed in timing mode by its
    // warm repetitions and a PROFILE.
    struct Sent {
        size_t statement;
        int kind; // 0 = the statement, 1 = timing repetition, 2 = profile
    };
    std::vector<std::vector<std::string>> segText(job.segments);
    std::vector<std::vector<Sent>> segSent(job.segments);
    for (size_t i = 0; i < job.statements.size(); i++) {
        const auto& st = job.statements[i];
        segText[st.segment].push_back(st.refText);
        segSent[st.segment].push_back({i, 0});
        if (timing && st.readOnly) {
            for (int r = 0; r < opt_.timingRuns; r++) {
                segText[st.segment].push_back(st.refText);
                segSent[st.segment].push_back({i, 1});
            }
            segText[st.segment].push_back("PROFILE " + st.refText);
            segSent[st.segment].push_back({i, 2});
        }
    }
    // Cache key: reference binary, dataset, statements.
    std::string key;
    std::error_code ec;
    key += opt_.kuzu + std::to_string(fs::file_size(opt_.kuzu, ec)) +
           std::to_string(fs::last_write_time(opt_.kuzu, ec).time_since_epoch().count());
    key += "|" + job.file->dataset + "|" + job.relFile + "|" + job.kcase->name;
    if (opt_.mode == "selfcheck") {
        key += "|bp" + std::to_string(job.file->bufferPoolBytes);
    }
    for (const auto& seg : segText) {
        key += "|SEG";
        for (const auto& s : seg) {
            key += "|" + replaceAll(s, opt_.scratch, "<scratch>");
        }
    }
    std::string cacheFile = opt_.cache.empty() ? "" : opt_.cache + "/" + hex(fnv(key)) + ".out";
    std::vector<std::string> outputs(job.segments);
    bool cached = false;
    if (!cacheFile.empty() && fileExists(cacheFile)) {
        std::string all = readFile(cacheFile);
        // Segments are separated by a line "\x1e<n>".
        std::vector<std::string> parts;
        size_t pos = 0;
        while (pos < all.size()) {
            size_t nl = all.find('\n', pos);
            if (all[pos] != '\x1e' || nl == std::string::npos) {
                break;
            }
            size_t len = std::stoul(all.substr(pos + 1, nl - pos - 1));
            parts.push_back(all.substr(nl + 1, len));
            pos = nl + 1 + len;
        }
        if (parts.size() == job.segments) {
            outputs = parts;
            cached = true;
        }
    }
    bool cacheable = true;
    if (!cached) {
        std::string caseDir = uniquePath(opt_.scratch + "/cases", "c", "");
        makeDirectories(caseDir);
        std::string db = caseDir + "/db";
        if (!templ.empty()) {
            fs::copy_file(templ, db, fs::copy_options::overwrite_existing, ec);
        }
        std::vector<std::string> extra;
        if (opt_.mode == "selfcheck" && job.file->bufferPoolBytes > 0) {
            // The test expects the errors of a small buffer pool (in MB for the shell).
            extra = {"-d", std::to_string(std::max(1L, job.file->bufferPoolBytes >> 20))};
        }
        for (size_t s = 0; s < job.segments; s++) {
            ShellRun run = shell_.run(db, segText[s], opt_.timeout, false, extra);
            outputs[s] = run.rawOutput;
            if (!run.problem.empty() && run.process.timedOut) {
                cacheable = false;
            }
        }
        removeAll(caseDir);
        if (!cacheFile.empty() && cacheable) {
            std::string all;
            for (const auto& o : outputs) {
                all += "\x1e" + std::to_string(o.size()) + "\n" + o;
            }
            writeFile(cacheFile, all);
        }
    }
    for (size_t s = 0; s < job.segments; s++) {
        ShellRun run = KuzuShell::parseOutput(outputs[s], segText[s].size());
        if (!run.problem.empty() && job.refProblem.empty()) {
            job.refProblem = run.problem;
        }
        // Raw text of PROFILE outputs is needed; re-cut the output by markers.
        for (size_t k = 0; k < run.results.size(); k++) {
            const Sent& sent = segSent[s][k];
            if (sent.kind == 0) {
                job.ref[sent.statement] = std::move(run.results[k]);
            } else if (sent.kind == 1) {
                const auto& r = run.results[k];
                if (r.ok && r.executeMs >= 0) {
                    job.refTimes[sent.statement].push_back(r.compileMs + r.executeMs);
                }
            }
        }
        if (timing) {
            // PROFILE output is not CSV; take the raw text between the markers.
            const std::string& out = outputs[s];
            for (size_t k = 0; k < segSent[s].size(); k++) {
                if (segSent[s][k].kind != 2) {
                    continue;
                }
                std::string a = "__creekdbmark" + std::to_string(k) + "\n0\n";
                std::string b = "__creekdbmark" + std::to_string(k + 1) + "\n0\n";
                size_t pa = out.find(a), pb = out.find(b);
                if (pa != std::string::npos && pb != std::string::npos && pb > pa) {
                    size_t start = out.find("Time: ", pa);
                    start = start == std::string::npos ? pa : out.find('\n', start) + 1;
                    job.refProfile[segSent[s][k].statement] = out.substr(start, pb - start);
                }
            }
        }
    }
}

StatementOutcome Difftest::compareWithExpected(const Statement& st,
    const std::optional<ResultTable>& ref, const std::string& refProblem) {
    StatementOutcome o;
    const KuzuStep& step = *st.step;
    if (!ref) {
        o.status = Status::SKIP;
        o.reason = refProblem.empty() ? "no reference result" : refProblem;
        return o;
    }
    switch (step.expect) {
    case KuzuStep::Expect::OK:
        o.status = ref->ok ? Status::PASS : Status::FAIL;
        if (!ref->ok) {
            o.reason = "reference failed: " + oneLine(ref->errorMessage, 200);
        }
        return o;
    case KuzuStep::Expect::ERROR:
    case KuzuStep::Expect::ERROR_REGEX:
        o.status = ref->ok ? Status::FAIL : Status::PASS;
        if (ref->ok) {
            o.reason = "reference succeeded where the test expects an error";
        }
        return o;
    case KuzuStep::Expect::ROWS: {
        if (!ref->ok) {
            o.status = Status::FAIL;
            o.reason = "reference failed: " + oneLine(ref->errorMessage, 200);
            return o;
        }
        size_t ncols = ref->columns.size();
        std::vector<Row> expected;
        size_t first = 0;
        if (step.checkColumnNames && !step.expected.empty()) {
            first = 1;
            std::string names;
            for (size_t i = 0; i < ncols; i++) {
                names += (i ? "|" : "") + ref->columns[i];
            }
            if (names != step.expected[0]) {
                o.status = Status::FAIL;
                o.reason = "column names: test " + step.expected[0] + ", reference " + names;
                return o;
            }
        }
        for (size_t i = first; i < step.expected.size(); i++) {
            Row row;
            std::string line = replaceAll(step.expected[i], "${KUZU_ROOT_DIRECTORY}", opt_.ladybug);
            for (const auto& cell : splitRow(line, ncols)) {
                row.push_back(parseCell(cell));
            }
            expected.push_back(std::move(row));
        }
        CompareOptions copt;
        copt.ordered = step.checkOrder;
        auto c = compareRows(expected, ref->rows, copt, "test file", "reference");
        o.status = c.equal ? Status::PASS : Status::FAIL;
        if (!c.equal) {
            o.reason = "rows differ (" + std::to_string(expected.size()) + " expected, " +
                       std::to_string(ref->rows.size()) + " from reference)";
            o.diff = c.diff;
        }
        return o;
    }
    case KuzuStep::Expect::HASH: o.reason = "test expects a result hash"; break;
    case KuzuStep::Expect::FILE: o.reason = "test expects rows from a file"; break;
    case KuzuStep::Expect::NONE: o.reason = "test states no result"; break;
    }
    o.status = Status::SKIP;
    return o;
}

StatementOutcome Difftest::compareWithReference(const Statement& st,
    const std::optional<ResultTable>& ref, const std::optional<ResultTable>& ours,
    const std::string& refProblem) {
    StatementOutcome o;
    if (!ref) {
        o.status = Status::SKIP;
        o.reason = refProblem.empty() ? "no reference result" : refProblem;
        return o;
    }
    if (!ours) {
        o.status = Status::UNSUPPORTED;
        o.reason = "not run";
        return o;
    }
    if (!ref->ok && !ours->ok) {
        o.status = Status::PASS;
        o.reason = "both fail (" + ref->errorKind + " / " + ours->errorKind + ")";
        return o;
    }
    if (!ref->ok) {
        o.status = Status::FAIL;
        o.reason = "reference fails (" + oneLine(ref->errorMessage, 200) + ") but ours returned " +
                   std::to_string(ours->rows.size()) + " rows";
        return o;
    }
    if (!ours->ok) {
        std::string k = normalizeErrorKind(ours->errorKind);
        o.status = (k == "parser" || k == "notimplemented") ? Status::UNSUPPORTED : Status::FAIL;
        o.reason = "ours fails: " + oneLine(ours->errorMessage, 300);
        return o;
    }
    // Plans are output text of each system.
    static const std::regex planStatement(R"(^\s*(EXPLAIN|PROFILE)\b)", std::regex::icase);
    if (std::regex_search(st.ourText, planStatement)) {
        o.status = Status::PASS;
        o.reason = "plan text not compared";
        return o;
    }
    // Status messages of DDL, COPY and other writes ("Table T has been created.") are output
    // text, which has no compatibility requirement: only success is compared.
    if (!st.readOnly && ref->columns.size() == 1 && ref->columns[0] == "result") {
        o.status = Status::PASS;
        o.reason = "status message not compared";
        return o;
    }
    // Catalog and system listings hold system-specific ids and names: compare the row count.
    static const std::regex systemCall(
        R"(CALL\s+(show_\w+|table_info|db_version|catalog_version|current_setting|storage_info|fsm_info|stats_info|bm_info)\s*\()",
        std::regex::icase);
    if (std::regex_search(st.ourText, systemCall)) {
        o.status = ref->rows.size() == ours->rows.size() ? Status::PASS : Status::FAIL;
        o.reason = "system listing: row count " + std::to_string(ours->rows.size()) +
                   " vs reference " + std::to_string(ref->rows.size());
        return o;
    }
    if (ref->columns.size() != ours->columns.size() && !(ref->rows.empty() && ours->rows.empty())) {
        o.status = Status::FAIL;
        o.reason = "column count: reference " + std::to_string(ref->columns.size()) + ", ours " +
                   std::to_string(ours->columns.size());
        return o;
    }
    CompareOptions copt;
    copt.ordered = st.step->checkOrder;
    // Text made from values: bool, float and nested values print differently here (SPEC_DECISIONS
    // D1); the value they read as must be the same.
    static const std::regex valueText(
        R"(\b(string|to_string|cast|list_to_string|concat|concat_ws|left|right)\s*\()", std::regex::icase);
    copt.tolerance.textOfValues = std::regex_search(st.ourText, valueText);
    auto c = compareRows(ref->rows, ours->rows, copt, "reference", "ours");
    if (c.equal) {
        o.status = Status::PASS;
        return o;
    }
    o.status = Status::FAIL;
    o.reason = std::to_string(ours->rows.size()) + " rows vs reference " +
               std::to_string(ref->rows.size()) + " rows" + (copt.ordered ? " (ordered)" : "");
    o.diff = c.diff;
    return o;
}

void Difftest::runOurs(CaseJob& job, std::vector<std::optional<ResultTable>>& ours,
    std::vector<std::vector<double>>& ourTimes, std::vector<std::string>& ourProfiles,
    std::string& setupProblem) {
    ours.assign(job.statements.size(), std::nullopt);
    ourTimes.assign(job.statements.size(), {});
    ourProfiles.assign(job.statements.size(), "");
#ifdef CREEKDB_HAVE_ENGINE
    const std::string& dataset = job.file->dataset;
    std::string data = dataset.empty() ? "empty database" : dataset + ": " + datasetDir(dataset);
    setenv("CREEKDB_LEDGER_DATA", data.c_str(), 1);
    std::string source = "difftest " + job.relFile + ":" + job.kcase->name;
    setenv("CREEKDB_LEDGER_SOURCE", source.c_str(), 1);
    std::string dir;
    if (job.segments > 1) {
        dir = uniquePath(opt_.scratch + "/ours", "db", "");
        makeDirectories(opt_.scratch + "/ours");
    }
    try {
        CreekdbSession session(dir);
        if (!dataset.empty()) {
            for (const auto& s : datasetStatements(datasetDir(dataset), opt_.ladybug)) {
                ResultTable r = session.query(s);
                if (!r.ok) {
                    setupProblem = "ours cannot load dataset " + dataset + ": " + oneLine(s, 150) +
                                   ": " + oneLine(r.errorMessage, 200);
                    break;
                }
            }
        }
        if (setupProblem.empty()) {
            size_t segment = 0;
            for (size_t i = 0; i < job.statements.size(); i++) {
                const auto& st = job.statements[i];
                if (st.segment != segment) {
                    session.reopen();
                    segment = st.segment;
                }
                ours[i] = session.query(st.ourText);
                if (opt_.timingRuns > 0 && st.readOnly && ours[i]->ok) {
                    for (int r = 0; r < opt_.timingRuns; r++) {
                        ResultTable t = session.query(st.ourText);
                        if (t.ok && t.executeMs >= 0) {
                            ourTimes[i].push_back(t.compileMs + t.executeMs);
                        }
                    }
                    ResultTable p = session.query("PROFILE " + st.ourText);
                    if (p.ok) {
                        for (const auto& row : p.rows) {
                            ourProfiles[i] += renderRow(row) + "\n";
                        }
                    } else {
                        ourProfiles[i] = "PROFILE failed: " + p.errorMessage;
                    }
                }
            }
        }
    } catch (const std::exception& e) {
        setupProblem = std::string("ours crashed: ") + e.what();
    }
    if (!dir.empty()) {
        removeAll(dir);
    }
#else
    (void)job;
    setupProblem = "built without the engine (-DCREEKDB_ENGINE_TESTS=OFF)";
#endif
}

void Difftest::report(const CaseJob& job, size_t i, const StatementOutcome& o) {
    const Statement& st = job.statements[i];
    std::fprintf(results_, "%s\t%s\t%s\t%zu\t%d\t%s\t%s\t%s\n", job.topDir.c_str(),
        job.relFile.c_str(), job.kcase->name.c_str(), i, st.step->line, statusName(o.status),
        oneLine(o.reason, 300).c_str(), oneLine(st.step->text).c_str());
    auto& c = counts_[job.topDir];
    c[static_cast<int>(o.status)]++;
    if (o.status == Status::FAIL) {
        std::fprintf(failures_, "=== %s:%d  case %s  statement %zu\n%s\n--- %s\n%s\n",
            job.relFile.c_str(), st.step->line, job.kcase->name.c_str(), i, st.step->text.c_str(),
            o.reason.c_str(), o.diff.c_str());
    }
}

void Difftest::loadDeliberate() {
    if (opt_.deliberate.empty() || opt_.mode != "creekdb" || !fileExists(opt_.deliberate)) {
        return;
    }
    std::istringstream in(readFile(opt_.deliberate));
    std::string line;
    while (std::getline(in, line)) {
        if (line.empty() || line[0] == '#') {
            continue;
        }
        std::vector<std::string> f;
        size_t pos = 0;
        while (true) {
            size_t tab = line.find('\t', pos);
            f.push_back(line.substr(pos, tab == std::string::npos ? tab : tab - pos));
            if (tab == std::string::npos) {
                break;
            }
            pos = tab + 1;
        }
        if (f.size() < 5 || f[0] == "decision") {
            continue;
        }
        try {
            rules_.push_back({f[0], f[1], std::regex(f[2]), std::regex(f[3], std::regex::icase), f[4]});
        } catch (const std::regex_error& e) {
            usage(("bad regular expression in " + opt_.deliberate + ": " + line).c_str());
        }
    }
}

void Difftest::applyDeliberate(const CaseJob& job, const Statement& st,
    const std::optional<ResultTable>& ref, const std::optional<ResultTable>& ours,
    StatementOutcome& o) {
    if (o.status != Status::FAIL || !ref || !ours) {
        return;
    }
    const bool refFails = !ref->ok && ours->ok, oursFails = ref->ok && !ours->ok;
    for (auto& r : rules_) {
        const bool kind = r.when == "any" || (r.when == "ref_fails" && refFails) ||
                          (r.when == "ours_fails" && oursFails) ||
                          (r.when == "differ" && ref->ok && ours->ok);
        if (kind && std::regex_search(job.relFile, r.file) &&
            std::regex_search(st.step->text, r.statement)) {
            r.hits++;
            o.status = Status::EXPLAINED;
            o.reason = r.decision + ": " + r.note + " (" + o.reason + ")";
            o.diff.clear();
            return;
        }
    }
}

void Difftest::writeSummary() {
    FILE* f = std::fopen((opt_.out + "/summary.tsv").c_str(), "w");
    std::fprintf(f, "dir\tpass\tfail\tunsupported\tskip\ttotal\texplained\n");
    std::array<size_t, 5> all{};
    std::printf("%-22s %7s %9s %7s %11s %7s %7s\n", "dir", "pass", "explained", "fail", "unsupported",
        "skip", "total");
    for (const auto& [dir, c] : counts_) {
        size_t total = c[0] + c[1] + c[2] + c[3] + c[4];
        std::fprintf(f, "%s\t%zu\t%zu\t%zu\t%zu\t%zu\t%zu\n", dir.c_str(), c[0], c[1], c[2], c[3], total, c[4]);
        std::printf("%-22s %7zu %9zu %7zu %11zu %7zu %7zu\n", dir.c_str(), c[0], c[4], c[1], c[2], c[3], total);
        for (int k = 0; k < 5; k++) {
            all[k] += c[k];
        }
    }
    size_t total = all[0] + all[1] + all[2] + all[3] + all[4];
    std::fprintf(f, "ALL\t%zu\t%zu\t%zu\t%zu\t%zu\t%zu\n", all[0], all[1], all[2], all[3], total, all[4]);
    std::printf("%-22s %7zu %9zu %7zu %11zu %7zu %7zu\n", "ALL", all[0], all[4], all[1], all[2], all[3], total);
    std::fclose(f);
    // Rules that no longer match anything should be deleted from the list.
    for (const auto& r : rules_) {
        if (r.hits == 0 && opt_.paths.size() == 1 && fs::is_directory(opt_.paths[0])) {
            std::fprintf(stderr, "deliberate rule never matched: %s %s\n", r.decision.c_str(), r.note.c_str());
        }
    }
}

// ---------------------------------------------------------------------------------------------
// Our side in a worker process. The worker writes one file per case (<index>.res, renamed into
// place when complete); the parent waits for it and restarts the worker after a crash or hang.

namespace serial {

void putU64(std::string& out, uint64_t v) {
    out.append(reinterpret_cast<const char*>(&v), sizeof(v));
}
void putStr(std::string& out, const std::string& s) {
    putU64(out, s.size());
    out += s;
}
void putF64(std::string& out, double v) {
    out.append(reinterpret_cast<const char*>(&v), sizeof(v));
}
void putCell(std::string& out, const Cell& c) {
    out += static_cast<char>(c.kind);
    out += static_cast<char>(c.type);
    putStr(out, c.text);
    putStr(out, c.raw);
    putU64(out, c.names.size());
    for (const auto& n : c.names) {
        putStr(out, n);
    }
    putU64(out, c.children.size());
    for (const auto& ch : c.children) {
        putCell(out, ch);
    }
}

struct Reader {
    const std::string& s;
    size_t pos = 0;
    uint64_t u64() {
        uint64_t v;
        if (pos + sizeof(v) > s.size()) {
            throw std::runtime_error("truncated worker result");
        }
        std::memcpy(&v, s.data() + pos, sizeof(v));
        pos += sizeof(v);
        return v;
    }
    double f64() {
        double v;
        if (pos + sizeof(v) > s.size()) {
            throw std::runtime_error("truncated worker result");
        }
        std::memcpy(&v, s.data() + pos, sizeof(v));
        pos += sizeof(v);
        return v;
    }
    char byte() {
        if (pos >= s.size()) {
            throw std::runtime_error("truncated worker result");
        }
        return s[pos++];
    }
    std::string str() {
        uint64_t n = u64();
        if (pos + n > s.size()) {
            throw std::runtime_error("truncated worker result");
        }
        std::string r = s.substr(pos, n);
        pos += n;
        return r;
    }
    Cell cell() {
        Cell c;
        c.kind = static_cast<Cell::Kind>(byte());
        c.type = static_cast<TypeID>(byte());
        c.text = str();
        c.raw = str();
        for (uint64_t n = u64(), i = 0; i < n; i++) {
            c.names.push_back(str());
        }
        for (uint64_t n = u64(), i = 0; i < n; i++) {
            c.children.push_back(cell());
        }
        return c;
    }
};

std::string encode(const std::vector<std::optional<ResultTable>>& ours,
    const std::vector<std::vector<double>>& times, const std::vector<std::string>& profiles,
    const std::string& problem) {
    std::string out;
    putStr(out, problem);
    putU64(out, ours.size());
    for (size_t i = 0; i < ours.size(); i++) {
        const auto& r = ours[i];
        out += r ? '\1' : '\0';
        if (r) {
            out += r->ok ? '\1' : '\0';
            putStr(out, r->errorKind);
            putStr(out, r->errorMessage);
            putU64(out, r->columns.size());
            for (const auto& c : r->columns) {
                putStr(out, c);
            }
            putU64(out, r->rows.size());
            for (const auto& row : r->rows) {
                putU64(out, row.size());
                for (const auto& c : row) {
                    putCell(out, c);
                }
            }
            putF64(out, r->compileMs);
            putF64(out, r->executeMs);
        }
        putU64(out, i < times.size() ? times[i].size() : 0);
        if (i < times.size()) {
            for (double t : times[i]) {
                putF64(out, t);
            }
        }
        putStr(out, i < profiles.size() ? profiles[i] : "");
    }
    return out;
}

void decode(const std::string& data, std::vector<std::optional<ResultTable>>& ours,
    std::vector<std::vector<double>>& times, std::vector<std::string>& profiles,
    std::string& problem) {
    Reader r{data};
    problem = r.str();
    uint64_t n = r.u64();
    ours.assign(n, std::nullopt);
    times.assign(n, {});
    profiles.assign(n, "");
    for (uint64_t i = 0; i < n; i++) {
        if (r.byte()) {
            ResultTable t;
            t.ok = r.byte() != 0;
            t.errorKind = r.str();
            t.errorMessage = r.str();
            for (uint64_t k = 0, nc = r.u64(); k < nc; k++) {
                t.columns.push_back(r.str());
            }
            for (uint64_t k = 0, nr = r.u64(); k < nr; k++) {
                Row row;
                for (uint64_t j = 0, nc = r.u64(); j < nc; j++) {
                    row.push_back(r.cell());
                }
                t.rows.push_back(std::move(row));
            }
            t.compileMs = r.f64();
            t.executeMs = r.f64();
            ours[i] = std::move(t);
        }
        for (uint64_t k = 0, nt = r.u64(); k < nt; k++) {
            times[i].push_back(r.f64());
        }
        profiles[i] = r.str();
    }
}

} // namespace serial

// CUDA errors that poison the context of the process: every later call fails too.
bool stickyCudaError(const std::string& message) {
    static const char* signatures[] = {"GPU context of this process was lost", "cudaErrorIllegalAddress", "illegal memory access",
        "cudaErrorLaunchFailure", "unspecified launch failure", "cudaErrorMisalignedAddress",
        "misaligned address", "cudaErrorIllegalInstruction", "cudaErrorAssert", "device-side assert"};
    for (const char* s : signatures) {
        if (message.find(s) != std::string::npos) {
            return true;
        }
    }
    return false;
}

int Difftest::runWorker() {
    collect();
    for (size_t i = static_cast<size_t>(opt_.workerFrom); i < jobs_.size(); i++) {
        CaseJob& job = jobs_[i];
        if (!job.skip.empty()) {
            continue;
        }
        std::vector<std::optional<ResultTable>> ours;
        std::vector<std::vector<double>> times;
        std::vector<std::string> profiles;
        std::string problem;
        runOurs(job, ours, times, profiles, problem);
        std::string file = opt_.workerDir + "/" + std::to_string(i) + ".res";
        writeFile(file + ".tmp", serial::encode(ours, times, profiles, problem));
        std::rename((file + ".tmp").c_str(), file.c_str());
        // After a sticky CUDA error this process cannot run anything on the GPU any more: stop, the
        // parent starts a fresh worker for the next case.
        if (stickyCudaError(problem)) {
            std::fprintf(stderr, "worker: sticky CUDA error setting up case %zu (%s:%s), exiting\n", i,
                job.relFile.c_str(), job.kcase->name.c_str());
            std::fflush(stderr);
            _exit(3);
        }
        for (const auto& r : ours) {
            if (r && !r->ok && stickyCudaError(r->errorMessage)) {
                std::fprintf(stderr, "worker: sticky CUDA error in case %zu (%s:%s), exiting\n", i,
                    job.relFile.c_str(), job.kcase->name.c_str());
                std::fflush(stderr);
                _exit(3);
            }
        }
    }
    return 0;
}

void Difftest::startWorker(size_t from) {
    // Resolved options (the parent has changed directory, so the original argv may not apply).
    std::vector<std::string> args{opt_.argv.empty() ? "difftest" : opt_.argv[0], "--mode", opt_.mode,
        "--out", opt_.out, "--timeout", std::to_string(opt_.timeout), "--timing-runs",
        std::to_string(opt_.timingRuns), "--kuzu", opt_.kuzu, "--ladybug", opt_.ladybug};
    if (opt_.cache.empty()) {
        args.push_back("--no-cache");
    } else {
        args.push_back("--cache");
        args.push_back(opt_.cache);
    }
    if (!opt_.ledger) {
        args.push_back("--no-ledger");
    }
    args.push_back("--deliberate");
    args.push_back(opt_.deliberate);
    args.insert(args.end(), opt_.paths.begin(), opt_.paths.end());
    args.push_back("--worker-from");
    args.push_back(std::to_string(from));
    args.push_back("--worker-dir");
    args.push_back(opt_.workerDir);
    std::vector<char*> cargs;
    for (auto& a : args) {
        cargs.push_back(a.data());
    }
    cargs.push_back(nullptr);
    std::string self = fs::read_symlink("/proc/self/exe").string();
    workerLog_ = opt_.out + "/worker.log";
    pid_t pid = fork();
    if (pid == 0) {
        int fd = open(workerLog_.c_str(), O_WRONLY | O_CREAT | O_APPEND, 0644);
        if (fd >= 0) {
            dup2(fd, 1);
            dup2(fd, 2);
        }
        execv(self.c_str(), cargs.data());
        _exit(127);
    }
    workerPid_ = pid;
}

void Difftest::fetchOurs(size_t index, std::vector<std::optional<ResultTable>>& ours,
    std::vector<std::vector<double>>& ourTimes, std::vector<std::string>& ourProfiles,
    std::string& problem) {
    const std::string file = opt_.workerDir + "/" + std::to_string(index) + ".res";
    auto started = std::chrono::steady_clock::now();
    while (true) {
        if (fileExists(file)) {
            try {
                serial::decode(readFile(file), ours, ourTimes, ourProfiles, problem);
            } catch (const std::exception& e) {
                problem = std::string("bad worker result: ") + e.what();
            }
            removeAll(file);
            return;
        }
        if (workerPid_ <= 0) {
            startWorker(index);
            started = std::chrono::steady_clock::now();
        }
        int status = 0;
        if (waitpid(workerPid_, &status, WNOHANG) == workerPid_) {
            workerPid_ = -1;
            if (fileExists(file)) {
                continue;
            }
            if (WIFEXITED(status) && WEXITSTATUS(status) == 3) {
                // The worker stopped after a sticky CUDA error in an earlier case (whose results it
                // wrote); this case gets a fresh worker.
                continue;
            }
            problem = WIFSIGNALED(status) ?
                          std::string("ours crashed (signal ") + std::to_string(WTERMSIG(status)) +
                              ", " + strsignal(WTERMSIG(status)) + ")" :
                          "ours exited with code " + std::to_string(WEXITSTATUS(status));
            ours.assign(jobs_[index].statements.size(), std::nullopt);
            ourCrashes_++;
            return;
        }
        double waited = std::chrono::duration<double>(std::chrono::steady_clock::now() - started).count();
        if (waited > opt_.timeout) {
            kill(workerPid_, SIGKILL);
            waitpid(workerPid_, &status, 0);
            workerPid_ = -1;
            problem = "ours timed out after " + std::to_string(static_cast<int>(opt_.timeout)) + " s";
            ours.assign(jobs_[index].statements.size(), std::nullopt);
            ourCrashes_++;
            return;
        }
        std::this_thread::sleep_for(std::chrono::milliseconds(2));
    }
}

int Difftest::run() {
    collect();
    loadDeliberate();
    if (opt_.mode == "creekdb") {
        opt_.workerDir = opt_.scratch + "/ours";
        makeDirectories(opt_.workerDir);
    }
    makeDirectories(opt_.out);
    makeDirectories(opt_.scratch);
    if (!opt_.cache.empty()) {
        makeDirectories(opt_.cache);
    }
    results_ = std::fopen((opt_.out + "/results.tsv").c_str(), "w");
    failures_ = std::fopen((opt_.out + "/failures.txt").c_str(), "w");
    if (!results_ || !failures_) {
        usage(("cannot write to " + opt_.out).c_str());
    }
    std::fprintf(results_, "dir\tfile\tcase\tstatement\tline\tstatus\treason\tquery\n");
    std::fprintf(stderr, "difftest (%s): %zu cases in %zu files\n", opt_.mode.c_str(), jobs_.size(),
        files_.size());

    // Reference shells run on worker threads; the main thread runs our engine (one GPU process)
    // and compares cases in order as their reference results arrive.
    std::atomic<size_t> next{0};
    std::vector<std::thread> workers;
    for (int w = 0; w < std::max(1, opt_.jobs); w++) {
        workers.emplace_back([&] {
            while (true) {
                size_t i = next++;
                if (i >= jobs_.size()) {
                    return;
                }
                try {
                    runReference(jobs_[i]);
                } catch (const std::exception& e) {
                    jobs_[i].refProblem = std::string("harness error: ") + e.what();
                }
                {
                    std::lock_guard lock(doneMutex_);
                    jobs_[i].refDone = true;
                }
                doneCv_.notify_all();
            }
        });
    }
    size_t failures = 0, done = 0;
    for (auto& job : jobs_) {
        std::vector<std::optional<ResultTable>> ours;
        std::vector<std::vector<double>> ourTimes;
        std::vector<std::string> ourProfiles;
        std::string ourProblem;
        if (job.skip.empty() && opt_.mode == "creekdb") {
            fetchOurs(static_cast<size_t>(&job - jobs_.data()), ours, ourTimes, ourProfiles, ourProblem);
        }
        {
            std::unique_lock lock(doneMutex_);
            doneCv_.wait(lock, [&] { return job.refDone; });
        }
        // Once a statement that may write succeeded on one side only, the two databases differ and
        // later differences are consequences, not separate findings.
        std::string diverged;
        for (size_t i = 0; i < job.statements.size(); i++) {
            StatementOutcome o;
            if (!job.skip.empty()) {
                o.status = Status::SKIP;
                o.reason = job.skip;
            } else if (opt_.mode == "selfcheck") {
                o = compareWithExpected(job.statements[i], job.ref[i], job.refProblem);
            } else if (!ourProblem.empty() && job.ref[i]) {
                // A crash or hang of our engine is a failure; a dataset we cannot load is not.
                const bool crashed = ourProblem.rfind("ours crashed", 0) == 0 ||
                                     ourProblem.rfind("ours timed out", 0) == 0 ||
                                     ourProblem.rfind("ours exited", 0) == 0;
                o.status = crashed ? Status::FAIL : Status::UNSUPPORTED;
                o.reason = ourProblem;
                if (crashed && i == 0 && opt_.ledger) {
                    // One entry per case: the statement that crashed is not known.
                    ledger::Issue issue;
                    issue.kind = ledger::IssueKind::RESULT_MISMATCH;
                    issue.where = "difftest " + job.relFile + ":" + job.kcase->name;
                    issue.reason = ourProblem + " while running the case";
                    for (const auto& s : job.statements) {
                        issue.query += s.ourText + ";\n";
                    }
                    issue.data = job.file->dataset.empty() ? "empty database" :
                                     job.file->dataset + ": " + datasetDir(job.file->dataset);
                    issue.detail = {{"test", job.relFile + ":" + std::to_string(job.kcase->line)},
                        {"reproduce", "run the statements in order on a fresh database with the dataset"}};
                    ledger::record(issue);
                }
            } else {
                o = compareWithReference(job.statements[i], job.ref[i], ours[i], job.refProblem);
                applyDeliberate(job, job.statements[i], job.ref[i], ours[i], o);
                if (!diverged.empty() && o.status == Status::FAIL) {
                    o.status = Status::UNSUPPORTED;
                    o.reason = "state diverged " + diverged + "; then: " + o.reason;
                    o.diff.clear();
                }
                const bool refOk = job.ref[i] && job.ref[i]->ok;
                const bool ourOk = ours[i] && ours[i]->ok;
                if (diverged.empty() && !job.statements[i].readOnly && refOk != ourOk) {
                    diverged = "after statement " + std::to_string(i) + " (line " +
                               std::to_string(job.statements[i].step->line) + ", " +
                               (ourOk ? "only ours succeeded" : "ours failed") + ")";
                }
            }
            report(job, i, o);
            failures += o.status == Status::FAIL;
            const auto& st = job.statements[i];
            if (opt_.mode == "creekdb" && opt_.ledger && o.status == Status::FAIL &&
                (ourProblem.empty() || !job.ref[i])) {
                ledger::Issue issue;
                issue.kind = ledger::IssueKind::RESULT_MISMATCH;
                issue.where = "difftest " + job.relFile + ":" + job.kcase->name;
                issue.reason = oneLine(o.reason, 300);
                issue.query = st.ourText;
                issue.data = job.file->dataset.empty() ?
                                 "empty database (statements of the case before this one: see " +
                                     job.relFile + ")" :
                                 job.file->dataset + ": " + datasetDir(job.file->dataset);
                auto rowsOf = [](const std::optional<ResultTable>& r) -> std::string {
                    if (!r) {
                        return "(none)";
                    }
                    if (!r->ok) {
                        return "error: " + oneLine(r->errorMessage, 300);
                    }
                    std::string s = std::to_string(r->rows.size()) + " rows";
                    for (size_t k = 0; k < r->rows.size() && k < 5; k++) {
                        s += "\n" + renderRow(r->rows[k]);
                    }
                    return s;
                };
                issue.detail = {{"ours", rowsOf(ours.empty() ? std::nullopt : ours[i])},
                    {"reference", rowsOf(job.ref[i])}, {"diff", o.diff.substr(0, 2000)},
                    {"test", job.relFile + ":" + std::to_string(st.step->line)},
                    {"statement_in_case", std::to_string(i)}};
                ledger::record(issue);
            }
            if (opt_.mode == "creekdb" && opt_.ledger && o.status == Status::PASS &&
                opt_.timingRuns > 0 && !ourTimes.empty() && !ourTimes[i].empty() &&
                !job.refTimes[i].empty()) {
                double ourMs = median(ourTimes[i]), refMs = median(job.refTimes[i]);
                if (ourMs > refMs && ourMs - refMs >= opt_.slowerMarginMs) {
                    const std::string& ourProfile = ourProfiles[i];
                    ledger::Issue issue;
                    issue.kind = ledger::IssueKind::GPU_SLOWER;
                    issue.where = "difftest " + job.relFile + ":" + job.kcase->name;
                    char buf[160];
                    std::snprintf(buf, sizeof(buf),
                        "ours %.3f ms vs LadybugDB %.3f ms (median of %d warm runs, compile + execute)",
                        ourMs, refMs, opt_.timingRuns);
                    issue.reason = buf;
                    issue.query = st.ourText;
                    issue.data = job.file->dataset.empty() ? "empty database" :
                                     job.file->dataset + ": " + datasetDir(job.file->dataset);
                    issue.detail = {{"ours_ms", std::to_string(ourMs)},
                        {"reference_ms", std::to_string(refMs)},
                        {"reference_profile", summarizeReferenceProfile(job.refProfile[i])},
                        {"reference_profile_raw", job.refProfile[i].substr(0, 20000)},
                        {"ours_profile", ourProfile.substr(0, 20000)}};
                    ledger::record(issue);
                }
            }
        }
        std::fflush(results_);
        std::fflush(failures_);
        // Free memory early.
        job.ref.clear();
        job.ref.resize(job.statements.size());
        if (++done % 100 == 0) {
            std::fprintf(stderr, "  %zu / %zu cases\n", done, jobs_.size());
        }
    }
    if (workerPid_ > 0) {
        int status = 0;
        waitpid(workerPid_, &status, 0);
        workerPid_ = -1;
    }
    if (ourCrashes_) {
        std::fprintf(stderr, "our engine crashed or hung in %zu cases (see reasons in results.tsv, worker log %s)\n",
            ourCrashes_, workerLog_.c_str());
    }
    for (auto& w : workers) {
        w.join();
    }
    std::fclose(results_);
    std::fclose(failures_);
    writeSummary();
    std::fprintf(stderr, "results in %s\n", opt_.out.c_str());
    return failures ? 1 : 0;
}

} // namespace

int main(int argc, char** argv) {
    Options opt;
    opt.argv.assign(argv, argv + argc);
#ifdef CREEKDB_HAVE_ENGINE
    opt.mode = "creekdb";
#else
    opt.mode = "selfcheck";
#endif
    bool noCache = false;
    for (int i = 1; i < argc; i++) {
        std::string a = argv[i];
        auto value = [&]() -> std::string {
            if (i + 1 >= argc) {
                usage(("missing value for " + a).c_str());
            }
            return argv[++i];
        };
        if (a == "--mode") {
            opt.mode = value();
        } else if (a == "--out") {
            opt.out = value();
        } else if (a == "--jobs") {
            opt.jobs = std::stoi(value());
        } else if (a == "--timeout") {
            opt.timeout = std::stod(value());
        } else if (a == "--timing-runs") {
            opt.timingRuns = std::stoi(value());
        } else if (a == "--cache") {
            opt.cache = value();
        } else if (a == "--no-cache") {
            noCache = true;
        } else if (a == "--no-ledger") {
            opt.ledger = false;
        } else if (a == "--kuzu") {
            opt.kuzu = value();
        } else if (a == "--ladybug") {
            opt.ladybug = value();
        } else if (a == "--deliberate") {
            opt.deliberate = value();
        } else if (a == "--worker-from") {
            opt.workerFrom = std::stol(value());
        } else if (a == "--worker-dir") {
            opt.workerDir = value();
        } else if (a == "-h" || a == "--help") {
            usage();
        } else if (!a.empty() && a[0] == '-') {
            usage(("unknown option " + a).c_str());
        } else {
            opt.paths.push_back(a);
        }
    }
    if (opt.paths.empty()) {
        usage("no test files or directories given");
    }
    if (opt.mode != "creekdb" && opt.mode != "selfcheck") {
        usage("--mode is creekdb or selfcheck");
    }
#ifndef CREEKDB_HAVE_ENGINE
    if (opt.mode == "creekdb") {
        usage("this build has no engine side: reconfigure with -DCREEKDB_ENGINE_TESTS=ON");
    }
#endif
    if (!fileExists(opt.kuzu)) {
        usage(("reference shell not found: " + opt.kuzu).c_str());
    }
    if (opt.out.empty()) {
        opt.out = std::string(CREEKDB_BUILD_DIR) + "/difftest/" + opt.mode;
    }
    opt.out = fs::absolute(opt.out).string();
    if (opt.cache.empty() && !noCache) {
        opt.cache = fs::absolute(opt.out + "/../reference_cache").lexically_normal().string();
    }
    opt.scratch = opt.out + "/scratch";
    if (opt.workerFrom < 0) {
        removeAll(opt.scratch);
    }
    // The issue ledger: the central file unless the caller chose another.
    if (opt.ledger && opt.mode == "creekdb") {
        setenv("CREEKDB_ISSUE_LEDGER", CREEKDB_ISSUE_LEDGER_PATH, 0);
    } else {
        unsetenv("CREEKDB_ISSUE_LEDGER");
    }
    for (auto& p : opt.paths) {
        if (fs::exists(p)) {
            p = fs::absolute(p).string();
        }
    }
    // Statements use paths relative to the LadybugDB checkout ("dataset/...").
    if (chdir(opt.ladybug.c_str()) != 0) {
        usage(("cannot enter " + opt.ladybug).c_str());
    }
    if (opt.workerFrom >= 0) {
        // Worker process of a creekdb run (see fetchOurs).
        return Difftest(opt).runWorker();
    }
    int rc = Difftest(opt).run();
    removeAll(opt.scratch);
    return rc;
}
