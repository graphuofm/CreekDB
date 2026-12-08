// BM-06: bulk load, COPY FROM of the LDBC dataset, CSV and Parquet: rows per second and peak memory,
// ours and the reference, each load in a fresh process on an empty database, the same files. After a
// load both systems answer the same counts and aggregates; a load whose answers differ is not counted.
//
//   import_bench --out DIR --work-dir DIR --format csv|parquet [--runs N] [--gpu-memory BYTES]
//                [--csv DIR] [--parquet DIR] [--reference-only] [--ours-only]
//
// COPY time: sum of the COPY statements (reference: compile + execute; ours: wall). Process time: start
// to exit, which also has opening the database and the final checkpoint. Peak: resident set of the
// process (wait4) and, for ours, device memory the process held (nvidia-smi every 200 ms).
#include <algorithm>
#include <atomic>
#include <chrono>
#include <cstdio>
#include <filesystem>
#include <fstream>
#include <iostream>
#include <map>
#include <regex>
#include <sstream>
#include <thread>
#include <sys/resource.h>
#include <sys/wait.h>
#include <unistd.h>

#include "creekdb_session.h"
#include "kuzu_shell.h"
#include "process.h"
#include "ref_corpus.h"

using namespace creekdb;
using namespace creekdb::check;
namespace fs = std::filesystem;

namespace {

double nowMs() {
    return std::chrono::duration<double, std::milli>(std::chrono::steady_clock::now().time_since_epoch()).count();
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

std::string gpuState() {
    return command("nvidia-smi --query-gpu=utilization.gpu,memory.used --format=csv,noheader,nounits | tr -d ' ' | tr ',' '/'") + " " +
           command("nvidia-smi --query-compute-apps=pid --format=csv,noheader | wc -l") + "p load " +
           command("cut -d' ' -f1 /proc/loadavg");
}

double median(std::vector<double> v) {
    std::sort(v.begin(), v.end());
    return v.empty() ? -1 : v[v.size() / 2];
}

// The statements of benchmark/serialize.cypher for one format; verification queries for each table.
struct Plan {
    std::vector<std::string> statements;
    std::vector<std::string> checks;
};

Plan makePlan(const std::string& serialize, const std::string& format, const std::string& csvDir, const std::string& parquetDir) {
    Plan plan;
    std::istringstream in(readFile(serialize));
    static const std::regex node(R"(^\s*create\s+node\s+table\s+(\w+))", std::regex::icase);
    static const std::regex rel(R"(^\s*create\s+rel\s+table\s+(\w+))", std::regex::icase);
    static const std::regex copy(R"RE(^\s*copy\s+(\w+)\s+from\s+"\{\}/([^"]+)\.csv"(.*);\s*$)RE", std::regex::icase);
    for (std::string line; std::getline(in, line);) {
        if (line.find_first_not_of(" \t\r") == std::string::npos) {
            continue;
        }
        std::smatch m;
        if (std::regex_search(line, m, copy)) {
            if (format == "csv") {
                plan.statements.push_back("COPY " + m[1].str() + " FROM \"" + csvDir + "/" + m[2].str() + ".csv\"" + m[3].str());
            } else {
                plan.statements.push_back("COPY " + m[1].str() + " FROM \"" + parquetDir + "/" + m[2].str() + ".parquet\"");
            }
            continue;
        }
        if (std::regex_search(line, m, node)) {
            // The keys are large: their sum overflows INT64 (the reference widens, ours reports it).
            plan.checks.push_back("MATCH (n:" + m[1].str() + ") RETURN count(*), min(n.ID), max(n.ID), sum(n.ID % 1000003)");
        } else if (std::regex_search(line, m, rel)) {
            plan.checks.push_back("MATCH (a)-[r:" + m[1].str() + "]->(b) RETURN count(*), min(a.ID), max(b.ID), sum(a.ID % 1000003), sum(b.ID % 1000003)");
        }
        auto end = line.find_last_of(';');
        plan.statements.push_back(end == std::string::npos ? line : line.substr(0, end));
    }
    // Property values too: a load must not only have the right number of rows.
    plan.checks.push_back("MATCH (n:Comment) RETURN sum(n.length), min(n.creationDate), max(n.creationDate), count(n.content), max(n.content), min(n.browserUsed)");
    plan.checks.push_back("MATCH (n:Post) RETURN sum(n.length), min(n.creationDate), count(n.imageFile), max(n.language), max(n.content)");
    plan.checks.push_back("MATCH (n:Person) RETURN min(n.birthday), max(n.creationDate), min(n.firstName), max(n.locationIP)");
    plan.checks.push_back("MATCH ()-[r:knows]->() RETURN min(r.creationDate), max(r.creationDate)");
    plan.checks.push_back("MATCH ()-[r:hasMember]->() RETURN min(r.joinDate), max(r.joinDate)");
    plan.checks.push_back("MATCH ()-[r:studyAt]->() RETURN sum(r.classYear)");
    plan.checks.push_back("MATCH ()-[r:workAt]->() RETURN sum(r.workFrom)");
    return plan;
}

int child(const std::string& db, const std::string& planFile, const std::string& resultFile, uint64_t memory) {
    std::istringstream in(readFile(planFile));
    std::vector<std::string> statements, checks;
    bool inChecks = false;
    for (std::string line; std::getline(in, line);) {
        if (line == "--checks--") {
            inChecks = true;
            continue;
        }
        (inChecks ? checks : statements).push_back(line);
    }
    std::ofstream out(resultFile);
    double total = 0;
    {
        CreekdbSession session(db, memory);
        for (const auto& s : statements) {
            double t0 = nowMs();
            ResultTable r = session.query(s);
            double ms = nowMs() - t0;
            if (!r.ok) {
                out << "FAIL\t" << s << "\t" << r.errorMessage.substr(0, 300) << "\n";
                return 1;
            }
            if (s.rfind("COPY", 0) == 0) {
                total += ms;
                out << "COPY\t" << ms << "\t" << s << "\n";
            }
        }
        out << "TOTAL\t" << total << "\n";
        for (const auto& c : checks) {
            ResultTable r = session.query(c);
            out << "CHECK\t" << c << "\t";
            if (r.ok && !r.rows.empty()) {
                out << renderRow(r.rows[0]);
            } else {
                out << "error: " << r.errorMessage.substr(0, 200);
            }
            out << "\n";
        }
    }
    return 0;
}

} // namespace

int main(int argc, char** argv) {
    if (argc >= 2 && std::string(argv[1]) == "--child") {
        return child(argv[2], argv[3], argv[4], std::stoull(argv[5]));
    }
    std::string out, work, format = "csv", kuzu = creekdb::refcorpus::kuzuShell();
    std::string ladybug = creekdb::refcorpus::ladybugRoot();
    std::string csvDir = ladybug + "/dataset/ldbc-1/csv", parquetDir = creekdb::refcorpus::benchData() + "/ldbc-sf1-parquet";
    int runs = 3;
    uint64_t gpuMemory = uint64_t{2} << 30;
    bool ref = true, ours = true;
    for (int i = 1; i < argc; i++) {
        std::string a = argv[i];
        auto value = [&]() { return std::string(argv[++i]); };
        if (a == "--out") out = value();
        else if (a == "--work-dir") work = value();
        else if (a == "--format") format = value();
        else if (a == "--runs") runs = std::stoi(value());
        else if (a == "--gpu-memory") gpuMemory = std::stoull(value());
        else if (a == "--csv") csvDir = value();
        else if (a == "--parquet") parquetDir = value();
        else if (a == "--reference-only") ours = false;
        else if (a == "--ours-only") ref = false;
        else {
            std::cerr << "unknown option " << a << "\n";
            return 2;
        }
    }
    if (out.empty()) {
        std::cerr << "usage: import_bench --out DIR --work-dir DIR --format csv|parquet ...\n";
        return 2;
    }
    if (work.empty()) work = out;
    fs::create_directories(out);
    fs::create_directories(work);
    Plan plan = makePlan(ladybug + "/benchmark/serialize.cypher", format, csvDir, parquetDir);
    // Rows: from the reference's checks of the first load.
    std::vector<std::string> refAnswers;
    uint64_t totalRows = 0;
    std::ofstream tsv(out + "/import_" + format + ".tsv");
    tsv << "system\tformat\trun\tcopy_ms\tprocess_ms\trows\trows_per_s\tpeak_rss_mib\tpeak_gpu_mib\tverified\tgpu_before\tgpu_after\tnote\n";
    KuzuShell shell(kuzu, work + "/scratch");
    std::string init = work + "/scratch/init.cypher";
    writeFile(init, "CALL threads=32;\n");
    auto refChecks = [&](const std::string& db, std::vector<std::string>& answers) {
        auto r = shell.run(db, plan.checks, 3600, true);
        for (size_t i = 0; i < plan.checks.size(); i++) {
            answers.push_back(i < r.results.size() && r.results[i].ok && !r.results[i].rows.empty() ? renderRow(r.results[i].rows[0]) : "error");
            if (i < r.results.size() && r.results[i].ok && !r.results[i].rows.empty() && plan.checks[i].find("count(*)") != std::string::npos) {
                try {
                    totalRows += std::stoull(r.results[i].rows[0][0].raw);
                } catch (...) {
                }
            }
        }
    };
    // The reference runs first: its answers are what ours is checked against.
    std::vector<double> refMs;
    if (ref || ours) {
        for (int run = 0; run < std::max(runs, 1); run++) {
            const std::string db = work + "/import_ref/db";
            removeAll(work + "/import_ref");
            fs::create_directories(work + "/import_ref");
            std::string before = gpuState();
            auto r = shell.run(db, plan.statements, 7200, false, {"-i", init});
            double copyMs = 0;
            std::string note;
            for (size_t i = 0; i < plan.statements.size(); i++) {
                if (i >= r.results.size() || !r.results[i].ok) {
                    note = i < r.results.size() ? plan.statements[i] + ": " + r.results[i].errorMessage.substr(0, 200) : r.problem;
                    break;
                }
                if (plan.statements[i].rfind("COPY", 0) == 0) {
                    copyMs += r.results[i].compileMs + r.results[i].executeMs;
                }
            }
            if (run == 0 && note.empty()) {
                refChecks(db, refAnswers);
            }
            const double rate = copyMs > 0 ? static_cast<double>(totalRows) * 1000 / copyMs : -1;
            tsv << "reference\t" << format << "\t" << run << "\t" << copyMs << "\t" << r.process.seconds * 1000 << "\t" << totalRows << "\t" << rate << "\t"
                << r.process.maxRssKiB / 1024 << "\t\t" << (note.empty() ? "reference" : "failed") << "\t" << before << "\t" << gpuState() << "\t" << note << "\n";
            tsv.flush();
            std::cerr << "reference " << format << " run " << run << ": " << copyMs << " ms " << note << "\n";
            removeAll(work + "/import_ref");
            if (!note.empty()) {
                break;
            }
            if (!ref) {
                break;
            }
        }
    }
    if (ours) {
        const std::string planFile = work + "/import_plan.txt";
        {
            std::ofstream p(planFile);
            for (const auto& s : plan.statements) {
                p << s << "\n";
            }
            p << "--checks--\n";
            for (const auto& c : plan.checks) {
                p << c << "\n";
            }
        }
        for (int run = 0; run < runs; run++) {
            const std::string db = work + "/import_ours";
            const std::string result = work + "/import_result.txt";
            removeAll(db);
            std::string before = gpuState();
            double t0 = nowMs();
            pid_t pid = fork();
            if (pid == 0) {
                execl("/proc/self/exe", argv[0], "--child", db.c_str(), planFile.c_str(), result.c_str(), std::to_string(gpuMemory).c_str(), static_cast<char*>(nullptr));
                _exit(127);
            }
            std::atomic<bool> done{false};
            std::atomic<long> peakGpu{0};
            std::thread sampler([&] {
                const std::string cmd = "nvidia-smi --query-compute-apps=pid,used_gpu_memory --format=csv,noheader,nounits | grep '^" + std::to_string(pid) + ",'";
                while (!done.load()) {
                    std::string line = command(cmd);
                    auto comma = line.find(',');
                    if (comma != std::string::npos) {
                        peakGpu.store(std::max(peakGpu.load(), std::atol(line.c_str() + comma + 1)));
                    }
                    std::this_thread::sleep_for(std::chrono::milliseconds(200));
                }
            });
            int status = 0;
            struct rusage usage {};
            wait4(pid, &status, 0, &usage);
            double processMs = nowMs() - t0;
            done.store(true);
            sampler.join();
            std::string note;
            double copyMs = -1;
            std::vector<std::string> answers;
            if (fileExists(result)) {
                std::istringstream in(readFile(result));
                for (std::string line; std::getline(in, line);) {
                    if (line.rfind("TOTAL\t", 0) == 0) {
                        copyMs = std::stod(line.substr(6));
                    } else if (line.rfind("CHECK\t", 0) == 0) {
                        answers.push_back(line.substr(line.find('\t', 6) + 1));
                    } else if (line.rfind("FAIL\t", 0) == 0) {
                        note = line;
                    }
                }
            }
            if (!WIFEXITED(status) || WEXITSTATUS(status) != 0) {
                note += " process ended abnormally, status " + std::to_string(status);
            }
            // Compare the answers as cells: numbers and timestamps by meaning.
            std::string verified = "no reference";
            if (!refAnswers.empty()) {
                verified = "verified";
                for (size_t i = 0; i < plan.checks.size(); i++) {
                    std::string mine = i < answers.size() ? answers[i] : "missing";
                    if (mine != refAnswers[i]) {
                        std::vector<Row> a{}, b{};
                        auto toRow = [](const std::string& text) {
                            Row row;
                            for (const auto& cell : splitRow(text, 8)) {
                                row.push_back(parseCell(cell));
                            }
                            return row;
                        };
                        a.push_back(toRow(refAnswers[i]));
                        b.push_back(toRow(mine));
                        if (!compareRows(a, b, {}, "reference", "ours").equal) {
                            verified = "MISMATCH";
                            note += " [" + plan.checks[i] + ": reference " + refAnswers[i] + " ours " + mine + "]";
                        }
                    }
                }
            }
            const double rate = copyMs > 0 ? static_cast<double>(totalRows) * 1000 / copyMs : -1;
            tsv << "ours\t" << format << "\t" << run << "\t" << copyMs << "\t" << processMs << "\t" << totalRows << "\t" << rate << "\t" << usage.ru_maxrss / 1024 << "\t"
                << peakGpu.load() << "\t" << verified << "\t" << before << "\t" << gpuState() << "\t" << note.substr(0, 1500) << "\n";
            tsv.flush();
            std::cerr << "ours " << format << " run " << run << ": " << copyMs << " ms, " << verified << " " << note.substr(0, 300) << "\n";
            removeAll(db);
        }
    }
    removeAll(work + "/scratch");
    return 0;
}
