// BM-20 (temporal expand micro-benchmark), BM-21 (batch curves of T_REACH, T_KHOP, T_WALK against
// one-by-one execution, the reference driven from plain Cypher, and the COST baseline), the path part
// of BM-T04.
#include <algorithm>
#include <chrono>
#include <cmath>
#include <filesystem>
#include <iostream>
#include <map>
#include <random>
#include <sstream>
#include <unordered_map>

#include <cuda_runtime.h>
#include <rmm/device_uvector.hpp>

#include "bm.h"
#include "common/gpu.h"
#include "process.h"
#include "temporal/frontier.h"
#include "temporal/queries.h"
#include "temporal/table_functions.h"
#include "temporal/tcsr.h"

namespace fs = std::filesystem;

namespace tbench {

using creekdb::check::fileExists;
namespace tp = creekdb::temporal;

std::string dataDir(const Options& o, const std::string& name) { return o.data + "/synth/" + name; }

std::string synthGraph(const Options& o, const std::string& name, const std::string& args) {
    const std::string dir = dataDir(o, name);
    if (!fileExists(dir + "/edge.csv")) {
        const std::string cmd = o.tools + "/tgen --out " + dir + " " + args;
        std::cerr << "generating " << name << ": " << cmd << "\n";
        if (std::system((cmd + " > /dev/null").c_str()) != 0) {
            throw std::runtime_error("tgen failed: " + cmd);
        }
    }
    return dir;
}

std::string snapGraph(const Options& o, const std::string& name) {
    const std::string dir = o.data + "/snap/" + name;
    if (!fileExists(dir + "/edge.csv")) {
        creekdb::check::makeDirectories(dir);
        const std::string gz = o.data + "/snap/" + name + ".txt.gz";
        // src dst t, separated by spaces; ids are small dense-ish integers
        const std::string cmd = "zcat " + gz + " | awk 'BEGIN{print \"from,to,ts\"} {print $1\",\"$2\",\"$3; if ($1>m) m=$1; if ($2>m) m=$2} END{print m > \"" +
                                dir + "/maxid\"}' > " + dir + "/edge.csv && awk 'BEGIN{print \"id\"} NR==1{for(i=0;i<=$1;i++) print i}' " + dir +
                                "/maxid > " + dir + "/node.csv";
        if (std::system(cmd.c_str()) != 0) {
            throw std::runtime_error("cannot prepare " + name);
        }
    }
    return dir;
}

std::vector<cost::Seed> sampleSeeds(const cost::EdgeList& e, size_t n, uint64_t seed, int64_t window) {
    std::mt19937_64 rng(seed);
    std::vector<cost::Seed> s(n);
    for (auto& x : s) {
        const size_t i = rng() % static_cast<size_t>(e.m());
        x.v = e.src[i];
        x.t0 = e.t[i] - 1;
        x.param = window >= 0 ? x.t0 + window : cost::NO_DEADLINE;
    }
    return s;
}

std::string writeSeeds(const std::string& path, const std::vector<cost::Seed>& seeds, const std::string& paramName) {
    std::ofstream o(path);
    o << "v,t0" << (paramName.empty() ? "" : "," + paramName) << "\n";
    for (const auto& s : seeds) {
        o << s.v << "," << s.t0;
        if (!paramName.empty()) {
            o << "," << s.param;
        }
        o << "\n";
    }
    return path;
}

std::vector<cost::Check> checksOf(const ResultTable& t, size_t n) {
    std::vector<cost::Check> out(n);
    for (const auto& r : t.rows) {
        const auto q = static_cast<size_t>(cellInt(r[0]));
        if (q < n) {
            out[q].rows = cellInt(r[1]);
            out[q].sumTime = cellInt(r[2]);
            out[q].sumHops = cellInt(r[3]);
            out[q].sumNode = cellInt(r[4]);
        }
    }
    return out;
}

bool compareChecks(const std::vector<cost::Check>& want, const std::vector<cost::Check>& got, bool hops, std::string* diff) {
    for (size_t i = 0; i < want.size(); i++) {
        cost::Check a = want[i], b = got[i];
        if (!hops) {
            a.sumHops = b.sumHops = 0;
        }
        if (!(a == b)) {
            *diff = "q=" + std::to_string(i) + ": baseline " + cost::str(want[i]) + " vs ours " + cost::str(got[i]);
            return false;
        }
    }
    return true;
}

int64_t totalRows(const std::vector<cost::Check>& c) {
    int64_t n = 0;
    for (const auto& x : c) {
        n += x.rows;
    }
    return n;
}

// ---- BM-20 --------------------------------------------------------------------------------------

template<typename T>
static rmm::device_uvector<T> toDevice(const std::vector<T>& host) {
    rmm::device_uvector<T> v(host.size(), creekdb::gpu::stream(), creekdb::gpu::memoryResource());
    if (!host.empty()) {
        GG_CUDA_CHECK(cudaMemcpyAsync(v.data(), host.data(), host.size() * sizeof(T), cudaMemcpyHostToDevice,
            creekdb::gpu::stream().get()));
    }
    creekdb::gpu::stream().sync();
    return v;
}

template<typename T>
static std::vector<T> toHost(const rmm::device_uvector<T>& d) {
    std::vector<T> h(d.size());
    if (!h.empty()) {
        GG_CUDA_CHECK(cudaMemcpyAsync(h.data(), d.data(), d.size() * sizeof(T), cudaMemcpyDeviceToHost, creekdb::gpu::stream().get()));
    }
    creekdb::gpu::stream().sync();
    return h;
}

// STREAM-like read + write through a device-to-device kernel copy, as the "peak" of the bandwidth column.
static double peakCopyBytesPerSec() {
    const size_t bytes = size_t{512} << 20;
    rmm::device_uvector<int64_t> a(bytes / 8, creekdb::gpu::stream(), creekdb::gpu::memoryResource());
    rmm::device_uvector<int64_t> b(bytes / 8, creekdb::gpu::stream(), creekdb::gpu::memoryResource());
    double best = 0;
    for (int i = 0; i < 8; i++) {
        creekdb::gpu::stream().sync();
        const double t0 = nowMs();
        GG_CUDA_CHECK(cudaMemcpyAsync(b.data(), a.data(), bytes, cudaMemcpyDeviceToDevice, creekdb::gpu::stream().get()));
        creekdb::gpu::stream().sync();
        const double ms = nowMs() - t0;
        best = std::max(best, 2.0 * static_cast<double>(bytes) / (ms / 1000)); // read + write
    }
    return best;
}

int bm20(const Options& o) {
    Report rep(o, "bm20");
    creekdb::gpu::initialize(0, o.gpuMemory);
    const int64_t m = o.phase == "final" ? 16'000'000 : (o.quick ? 200'000 : 2'000'000);
    const std::vector<int> degrees{4, 16, 64, 256};
    const std::vector<double> skews{0.0, 1.0};
    const std::vector<int> sels{1, 10, 50, 100};
    std::vector<int> batches{1, 4, 16, 64, 256, 1024, 4096, 16384, 65536};
    const int64_t span = 1'000'000'000;
    double peak;
    {
        peak = peakCopyBytesPerSec();
    }
    rep.note("BM-20 peak bandwidth: device copy read + write " + fmt(peak / 1e9, 1) +
             " GB/s (measured here, best of 8); RTX A5000 nominal 768 GB/s. Bandwidth column: counted bytes (rows x widths, " 
             "see bm_paths.cpp), not hardware counters.");
    for (int degree : degrees) {
        for (double skew : skews) {
            const int64_t n = m / degree;
            const std::string name = "bm20_m" + std::to_string(m) + "_d" + std::to_string(degree) + "_s" + fmt(skew, 1);
            const std::string dir = synthGraph(o, name,
                "--vertices " + std::to_string(n) + " --degree " + std::to_string(degree) + " --skew " + fmt(skew, 1) +
                    " --span " + std::to_string(span));
            cost::EdgeList e = cost::readEdges(dir + "/edge.csv");
            e.n = std::max<int64_t>(e.n, n);
            cost::Graph cg = cost::buildGraph(e);
            std::vector<int64_t> eid(static_cast<size_t>(e.m()));
            std::iota(eid.begin(), eid.end(), 0);
            auto src = toDevice(e.src), dst = toDevice(e.dst);
            auto ts = toDevice(e.t);
            auto eids = toDevice(eid);
            tp::TemporalGraph g = tp::buildTemporalGraph(
                tp::TemporalEdgeListView{src.data(), dst.data(), ts.data(), eids.data(), nullptr, e.m()}, static_cast<int32_t>(e.n));
            creekdb::gpu::stream().sync();
            std::mt19937_64 rng(1234 + static_cast<uint64_t>(degree));
            for (int sel : sels) {
                for (int batch : batches) {
                    if (o.quick && batch > 4096) {
                        continue;
                    }
                    const std::string cs = "deg=" + std::to_string(degree) + " skew=" + fmt(skew, 1) + " sel=" + std::to_string(sel) + "%";
                    const int sets = 4;
                    std::vector<tp::DeviceSeeds> seedSets;
                    std::vector<std::vector<cost::Seed>> host;
                    const int64_t width = span / 100 * sel;
                    for (int k = 0; k < sets; k++) {
                        tp::SeedTable table;
                        std::vector<int64_t> dl;
                        std::vector<cost::Seed> hs;
                        for (int i = 0; i < batch; i++) {
                            auto v = static_cast<int32_t>(rng() % static_cast<uint64_t>(e.n));
                            const int64_t t0 = sel == 100 ? -1 : static_cast<int64_t>(rng() % static_cast<uint64_t>(span - width));
                            table.add(v, t0);
                            dl.push_back(t0 + width);
                            hs.push_back(cost::Seed{v, t0, t0 + width});
                        }
                        table.setParam("deadline", dl);
                        seedSets.push_back(tp::uploadSeeds(table, static_cast<int32_t>(e.n)));
                        host.push_back(std::move(hs));
                    }
                    tp::ExpandOp op{tp::queryStep(tp::TimeRule::DEADLINE, tp::PathDirection::OUT, true), false, std::nullopt};
                    // Verify every seed set against the baseline before timing any of them.
                    int64_t rows = 0;
                    std::string verdict = "verified";
                    std::vector<int64_t> setRows(sets, 0);
                    for (int k = 0; k < sets && verdict == "verified"; k++) {
                        tp::OpContext ctx;
                        ctx.graph = &g;
                        ctx.seeds = &seedSets[static_cast<size_t>(k)];
                        tp::Frontier in = tp::seedFrontier(seedSets[static_cast<size_t>(k)], tp::FrontierLayout{});
                        tp::Frontier f = tp::expandOp(in, op, ctx);
                        const auto qs = toHost(f.q);
                        const auto taus = toHost(f.tau);
                        const auto vs = toHost(f.v);
                        std::vector<cost::Check> got(static_cast<size_t>(batch));
                        for (size_t i = 0; i < qs.size(); i++) {
                            auto& c = got[static_cast<size_t>(qs[i])];
                            c.rows++;
                            c.sumTime += taus[i];
                            c.sumNode += vs[i];
                        }
                        for (int i = 0; i < batch; i++) {
                            const auto want = cost::expand(cg, host[static_cast<size_t>(k)][static_cast<size_t>(i)],
                                host[static_cast<size_t>(k)][static_cast<size_t>(i)].param);
                            if (!(want == got[static_cast<size_t>(i)])) {
                                verdict = "MISMATCH q=" + std::to_string(i) + " want " + cost::str(want) + " got " + cost::str(got[static_cast<size_t>(i)]);
                                ledgerMismatch(o, "BM-20 expand", "expandOp DEADLINE " + cs, name, verdict, "");
                                break;
                            }
                        }
                        setRows[static_cast<size_t>(k)] = static_cast<int64_t>(qs.size());
                        rows += static_cast<int64_t>(qs.size());
                    }
                    Line l;
                    l.row = "BM-20";
                    l.experiment = "expand";
                    l.dataset = name;
                    l.caseName = cs;
                    l.n = batch;
                    l.rows = rows / sets;
                    l.system = "ours_expand_kernel";
                    l.verdict = verdict;
                    rep.begin();
                    if (verdict == "verified") {
                        std::vector<double> times;
                        std::vector<double> rates;
                        const double start = nowMs();
                        for (int run = 0; run < 40; run++) {
                            const int k = run % sets;
                            tp::OpContext ctx;
                            ctx.graph = &g;
                            ctx.seeds = &seedSets[static_cast<size_t>(k)];
                            tp::Frontier in = tp::seedFrontier(seedSets[static_cast<size_t>(k)], tp::FrontierLayout{});
                            creekdb::gpu::stream().sync();
                            const double t0 = nowMs();
                            tp::Frontier f = tp::expandOp(in, op, ctx);
                            creekdb::gpu::stream().sync();
                            const double ms = nowMs() - t0;
                            if (run >= 4) {
                                times.push_back(ms);
                                rates.push_back(static_cast<double>(setRows[static_cast<size_t>(k)]) / (ms / 1000));
                            }
                            if (nowMs() - start > o.budgetSeconds * 1000 / 20 && run >= 8) {
                                break;
                            }
                        }
                        l.ms = stats(times);
                        auto rs = stats(rates);
                        l.qps = rs.median; // output rows per second
                        const double avgRows = static_cast<double>(rows) / sets;
                        const double logd = std::log2(std::max(2.0, static_cast<double>(degree)));
                        // Per input row: row 28 B, offsets 16 B, two binary searches over 8-byte times, deadline 8 B.
                        // Per output row: nbr 4, t 8, eid 8 read, then 28 B written.
                        const double bytes = batch * (28 + 16 + 8 + 16 * logd) + avgRows * (20 + 28);
                        l.note = "bandwidth " + fmt(bytes / (l.ms.median / 1000) / peak * 100, 2) + "% of peak (" +
                                 fmt(bytes / (l.ms.median / 1000) / 1e9, 2) + " GB/s counted); qps column = output rows/s";
                    }
                    rep.add(l);
                }
            }
            // Deterministic and cheap to regenerate; disk is shared.
            fs::remove(dir + "/edge.csv");
            fs::remove(dir + "/node.csv");
        }
    }
    return rep.mismatches();
}

// ---- BM-21 --------------------------------------------------------------------------------------

struct PathCase {
    std::string name;
    std::string fn;       // T_REACH, T_KHOP, T_WALK
    std::string args;     // extra arguments
    std::string param;    // seed column: deadline or empty
    int64_t window = -1;  // deadline = t0 + window
    int32_t k = 0;        // hops for T_KHOP, length for T_WALK
};

// `CALL T_REACH(...)` aggregated per query: the same numbers the baseline computes.
static std::string callText(const PathCase& c, const std::string& seeds) {
    if (c.fn == "T_WALK") {
        return "CALL T_WALK('E', seeds := '" + seeds + "', length := " + std::to_string(c.k) +
               ", rng_seed := 42) WHERE step > 0 RETURN q, count(*), sum(t), sum(step), sum(node.id)";
    }
    return "CALL " + c.fn + "('E', seeds := '" + seeds + "'" + c.args + ") RETURN q, count(*), sum(arrival), sum(hops), sum(node.id)";
}

// A worker's one-by-one run on the reference: an application loop over plain Cypher, the only way to
// write these queries there. Returns the shell-reported time.
struct RefAnswer {
    cost::Check check;
    double ms = 0;
    int statements = 0;
    std::string error;
};

// T_REACH: per round, relax the out-edges of every vertex improved in the last round.
static RefAnswer refReach(RefSession& s, const cost::Seed& seed, int64_t deadline, const std::string& tmp) {
    RefAnswer a;
    std::unordered_map<int64_t, int64_t> arr;
    arr[seed.v] = seed.t0;
    std::vector<std::pair<int64_t, int64_t>> frontier{{seed.v, seed.t0}};
    const std::string dl = deadline == cost::NO_DEADLINE ? "" : " AND e.ts <= " + std::to_string(deadline);
    while (!frontier.empty()) {
        std::string q;
        if (frontier.size() <= 200) {
            std::string list = "[";
            for (size_t i = 0; i < frontier.size(); i++) {
                list += (i ? ",[" : "[") + std::to_string(frontier[i].first) + "," + std::to_string(frontier[i].second) + "]";
            }
            q = "UNWIND " + list + "] AS f MATCH (x:V {id: f[1]})-[e:E]->(y:V) WHERE e.ts > f[2]" + dl + " RETURN y.id, min(e.ts)";
        } else {
            std::ofstream csv(tmp);
            csv << "v,t\n";
            for (auto& [v, t] : frontier) {
                csv << v << "," << t << "\n";
            }
            csv.close();
            q = "LOAD WITH HEADERS (v INT64, t INT64) FROM '" + tmp + "' (HEADER=true) MATCH (x:V {id: v})-[e:E]->(y:V) WHERE e.ts > t" + dl + " RETURN y.id, min(e.ts)";
        }
        ResultTable r = s.exec(q);
        if (!r.ok) {
            a.error = r.errorMessage;
            return a;
        }
        a.ms += r.compileMs + r.executeMs;
        a.statements++;
        frontier.clear();
        for (const auto& row : r.rows) {
            const int64_t y = cellInt(row[0]), t = cellInt(row[1]);
            auto it = arr.find(y);
            if (it == arr.end() || t < it->second) {
                arr[y] = t;
                frontier.emplace_back(y, t);
            }
        }
    }
    for (auto& [v, t] : arr) {
        a.check.rows++;
        a.check.sumTime += t;
        a.check.sumNode += v;
    }
    return a;
}

// T_WALK: one statement per step, the draw made in the application with the same counter RNG.
static RefAnswer refWalk(RefSession& s, const cost::Seed& seed, int32_t length, int64_t rngSeed) {
    RefAnswer a;
    int64_t v = seed.v, tau = seed.t0;
    for (int32_t hop = 0; hop < length; hop++) {
        ResultTable r = s.exec("MATCH (x:V {id: " + std::to_string(v) + "})-[e:E]->(y:V) WHERE e.ts > " + std::to_string(tau) +
                               " RETURN y.id, e.ts ORDER BY e.ts, e.eid");
        if (!r.ok) {
            a.error = r.errorMessage;
            return a;
        }
        a.ms += r.compileMs + r.executeMs;
        a.statements++;
        if (r.rows.empty()) {
            break;
        }
        const uint32_t idx = cost::pick(cost::counterHash6(rngSeed, 0, hop, v, tau, 0), static_cast<uint32_t>(r.rows.size()));
        v = cellInt(r.rows[idx][0]);
        tau = cellInt(r.rows[idx][1]);
        a.check.rows++;
        a.check.sumTime += tau;
        a.check.sumNode += v;
        a.check.sumHops += hop + 1;
    }
    return a;
}

// T_KHOP with k hops: one chain pattern per hop count (time-respecting joins in WHERE), merged in the
// application. Uses only plain WHERE, as a user of the reference would.
static RefAnswer refKHop(RefSession& s, const cost::Seed& seed, int32_t k, int64_t deadline) {
    RefAnswer a;
    std::unordered_map<int64_t, std::pair<int64_t, int32_t>> best;
    best[seed.v] = {seed.t0, 0};
    for (int32_t h = 1; h <= k; h++) {
        std::string pat = "(a:V {id: " + std::to_string(seed.v) + "})";
        std::string where = "e1.ts > " + std::to_string(seed.t0);
        for (int32_t i = 1; i <= h; i++) {
            pat += "-[e" + std::to_string(i) + ":E]->(" + (i == h ? std::string("b:V") : "x" + std::to_string(i) + ":V") + ")";
            if (i > 1) {
                where += " AND e" + std::to_string(i) + ".ts > e" + std::to_string(i - 1) + ".ts";
            }
        }
        if (deadline != cost::NO_DEADLINE) {
            where += " AND e" + std::to_string(h) + ".ts <= " + std::to_string(deadline);
        }
        ResultTable r = s.exec("MATCH " + pat + " WHERE " + where + " RETURN b.id, min(e" + std::to_string(h) + ".ts)");
        if (!r.ok) {
            a.error = r.errorMessage;
            return a;
        }
        a.ms += r.compileMs + r.executeMs;
        a.statements++;
        for (const auto& row : r.rows) {
            const int64_t y = cellInt(row[0]), t = cellInt(row[1]);
            auto it = best.find(y);
            if (it == best.end() || t < it->second.first) {
                best[y] = {t, h};
            }
        }
    }
    for (auto& [v, b] : best) {
        a.check.rows++;
        a.check.sumTime += b.first;
        a.check.sumHops += b.second;
        a.check.sumNode += v;
    }
    return a;
}

// One-by-one on the reference with P workers until the budget is spent, or all of `seeds` done.
struct RefLoopResult {
    double qps = -1;
    Stats latency;
    int64_t queries = 0;
    int procs = 0, threads = 0;
    std::string verdict = "verified";
    std::string tried;
};

static RefLoopResult refLoop(const Options& o, const std::string& db, const PathCase& c, const std::vector<cost::Seed>& seeds,
    const std::vector<cost::Check>& want, int procs, int threads, double budgetSec) {
    RefLoopResult res;
    res.procs = procs;
    res.threads = threads;
    std::atomic<size_t> next{0};
    std::mutex mu;
    std::vector<double> sums(static_cast<size_t>(procs), 0);
    std::vector<double> latencies;
    std::atomic<bool> bad{false};
    std::vector<std::thread> pool;
    for (int p = 0; p < procs; p++) {
        pool.emplace_back([&, p] {
            try {
                RefSession s(o, db, threads, true, std::max(1024, REF_POOL_MIB / procs));
                const std::string tmp = o.data + "/dbs/scratch/f" + std::to_string(getpid()) + "_" + std::to_string(p) + ".csv";
                for (;;) {
                    const size_t i = next++;
                    if (i >= seeds.size() || bad || sums[static_cast<size_t>(p)] > budgetSec * 1000) {
                        break;
                    }
                    RefAnswer a;
                    bool hops = false;
                    if (c.fn == "T_REACH") {
                        a = refReach(s, seeds[i], c.param.empty() ? cost::NO_DEADLINE : seeds[i].param, tmp);
                    } else if (c.fn == "T_KHOP") {
                        a = refKHop(s, seeds[i], c.k, c.param.empty() ? cost::NO_DEADLINE : seeds[i].param);
                        hops = true;
                    } else {
                        a = refWalk(s, seeds[i], c.k, 42);
                        hops = true;
                    }
                    std::lock_guard<std::mutex> lock(mu);
                    if (!a.error.empty()) {
                        res.verdict = "failed: " + a.error.substr(0, 200);
                        bad = true;
                        break;
                    }
                    cost::Check w = want[i], g = a.check;
                    if (!hops) {
                        w.sumHops = g.sumHops = 0;
                    }
                    if (!(w == g)) {
                        res.verdict = "MISMATCH baseline vs reference q=" + std::to_string(i) + " cost " + cost::str(w) + " reference " + cost::str(g);
                        bad = true;
                        break;
                    }
                    sums[static_cast<size_t>(p)] += a.ms;
                    latencies.push_back(a.ms);
                    res.queries++;
                }
                std::remove(tmp.c_str());
            } catch (const std::exception& e) {
                std::lock_guard<std::mutex> lock(mu);
                res.verdict = std::string("failed: ") + e.what();
                bad = true;
            }
        });
    }
    for (auto& t : pool) {
        t.join();
    }
    res.latency = stats(latencies);
    const double maxSum = *std::max_element(sums.begin(), sums.end());
    res.qps = maxSum > 0 ? static_cast<double>(res.queries) / (maxSum / 1000) : -1;
    return res;
}

static void addCost(Report& rep, const Line& base, const std::string& system, double seconds, int64_t queries, std::vector<double> lat,
    const std::string& note = "") {
    Line l = base;
    l.system = system;
    l.ms = stats(std::move(lat));
    l.qps = seconds > 0 ? static_cast<double>(queries) / seconds : -1;
    l.note = note + " (single thread, " + std::to_string(queries) + " queries measured)";
    rep.add(l);
}

// BM-21 on one dataset. Returns mismatches.
static void curves(const Options& o, Report& rep, const std::string& row, const std::string& dataset, const std::string& dir,
    const std::vector<PathCase>& cases, const std::vector<int>& sizes) {
    cost::EdgeList e = cost::readEdges(dir + "/edge.csv");
    {
        // Node table may be larger than the highest id with an edge (isolated vertices).
        std::ifstream nodes(dir + "/node.csv");
        int64_t lines = -1;
        std::string s;
        while (std::getline(nodes, s)) {
            lines++;
        }
        e.n = std::max(e.n, lines);
    }
    cost::Graph g = cost::buildGraph(e);
    rep.note(row + " " + dataset + ": n=" + std::to_string(e.n) + " m=" + std::to_string(e.m()) + "; COST builds its graph in " + fmt(g.buildMs, 0) + " ms");
    const std::string refName = "ref_" + dataset;
    refLoad(o, refName, edgeTableRef(dir));
    const std::string refDb = refDbPath(o, refName);
    Engine engine(o);
    double t0 = nowMs();
    for (const auto& s : edgeTableOurs(dir)) {
        engine.run(s, true);
    }
    rep.note(row + " " + dataset + ": ours loads (DDL + COPY) in " + fmt(nowMs() - t0, 0) + " ms");
    const std::string tmpDir = o.data + "/dbs/scratch/seeds_" + std::to_string(getpid());
    creekdb::check::makeDirectories(tmpDir);
    cost::Reach reach(g);
    std::vector<int64_t> karr(static_cast<size_t>(g.n));
    std::vector<int32_t> khops(static_cast<size_t>(g.n)), kstamp(static_cast<size_t>(g.n), 0);
    int32_t kepoch = 0;
    for (const auto& c : cases) {
        if (!o.filter.empty() && c.name.find(o.filter) == std::string::npos) {
            continue;
        }
        const bool useDl = !c.param.empty();
        const int maxN = sizes.back();
        const auto pool = sampleSeeds(e, std::max<size_t>(static_cast<size_t>(maxN) * 4, 8192), 7777, c.window);
        // The baseline's per-query answer and cost on a sample: one-by-one baselines do not depend on N.
        auto costAnswer = [&](const cost::Seed& s, int64_t q) -> cost::Check {
            if (c.fn == "T_REACH") {
                return reach.stream(s, useDl ? s.param : cost::NO_DEADLINE);
            }
            if (c.fn == "T_KHOP") {
                return cost::kHop(g, s, c.k, useDl ? s.param : cost::NO_DEADLINE, karr, khops, kstamp, kepoch);
            }
            return cost::walk(g, s, q, c.k, 42);
        };
        // COST: frontier and stream one-by-one on the first queries of the pool within the budget.
        auto oneByOne = [&](const std::string& system, const std::function<cost::Check(const cost::Seed&, int64_t)>& f, int64_t cap) {
            Line base;
            base.row = row;
            base.experiment = c.fn;
            base.dataset = dataset;
            base.caseName = c.name;
            base.n = 1;
            base.verdict = "verified";
            std::vector<double> lat;
            rep.begin();
            const double start = nowMs();
            int64_t q = 0;
            int64_t rows = 0;
            for (; q < cap && (nowMs() - start) < o.budgetSeconds * 1000 / 4; q++) {
                const double a = nowMs();
                rows += f(pool[static_cast<size_t>(q) % pool.size()], q).rows;
                lat.push_back(nowMs() - a);
            }
            base.rows = q ? rows / q : 0;
            addCost(rep, base, system, (nowMs() - start) / 1000, q, lat);
            return q > 0 ? static_cast<double>(q) / ((nowMs() - start) / 1000) : -1.0;
        };
        double bestCostQps = -1;
        std::string bestCostName;
        auto noteBest = [&](const std::string& n, double qps) {
            if (qps > bestCostQps) {
                bestCostQps = qps;
                bestCostName = n;
            }
        };
        if (c.fn == "T_REACH") {
            noteBest("cost_frontier", oneByOne("cost_frontier", [&](const cost::Seed& s, int64_t) { return reach.frontier(s, useDl ? s.param : cost::NO_DEADLINE); }, 200000));
            noteBest("cost_stream", oneByOne("cost_stream", [&](const cost::Seed& s, int64_t) { return reach.stream(s, useDl ? s.param : cost::NO_DEADLINE); }, 200000));
        } else {
            noteBest("cost_scan", oneByOne("cost_scan", costAnswer, 2000000));
        }
        // Check the baselines agree with each other on a sample before they verify anyone.
        if (c.fn == "T_REACH") {
            for (int64_t q = 0; q < std::min<int64_t>(64, static_cast<int64_t>(pool.size())); q++) {
                const auto& s = pool[static_cast<size_t>(q)];
                const auto dl = useDl ? s.param : cost::NO_DEADLINE;
                auto a = reach.frontier(s, dl), b = reach.stream(s, dl);
                if (!(a == b)) {
                    throw std::runtime_error("COST strategies disagree on q=" + std::to_string(q) + ": " + cost::str(a) + " vs " + cost::str(b));
                }
            }
        }
        // Ours and the COST bit-parallel variant at each batch size.
        for (int N : sizes) {
            std::vector<cost::Seed> first(pool.begin(), pool.begin() + N);
            Line l;
            l.row = row;
            l.experiment = c.fn;
            l.dataset = dataset;
            l.caseName = c.name;
            l.n = N;
            l.system = "ours_batch";
            const std::string file = writeSeeds(tmpDir + "/s" + std::to_string(N) + ".csv", first, c.param);
            const std::string text = callText(c, file);
            ResultTable first_run = engine.table(text);
            if (!first_run.ok) {
                l.verdict = "failed: " + first_run.errorMessage.substr(0, 300);
                rep.begin();
                rep.add(l);
                std::cerr << "    " << l.verdict << "\n";
                break; // larger batches of this case will not fit either
            }
            // The answers to check against: for T_REACH the bit-parallel pass (itself checked on a sample), the
            // one-by-one strategies would take minutes on a large batch of a large graph.
            std::vector<cost::Check> want(static_cast<size_t>(N));
            if (c.fn == "T_REACH") {
                cost::reachBitParallel(g, first, useDl, want);
                for (int q = 0; q < std::min(N, 16); q++) {
                    const auto& s = first[static_cast<size_t>(q)];
                    auto one = reach.stream(s, useDl ? s.param : cost::NO_DEADLINE);
                    one.sumHops = 0;
                    if (!(one == want[static_cast<size_t>(q)])) {
                        throw std::runtime_error("COST bit-parallel and stream disagree on q=" + std::to_string(q) + ": " + cost::str(want[static_cast<size_t>(q)]) + " vs " + cost::str(one));
                    }
                }
            } else {
                for (int q = 0; q < N; q++) {
                    want[static_cast<size_t>(q)] = costAnswer(first[static_cast<size_t>(q)], q);
                }
            }
            l.rows = totalRows(want);
            std::string diff;
            auto gotChecks = checksOf(first_run, static_cast<size_t>(N));
            // T_REACH: arrival, rows and vertices for the whole batch (stream pass); the hops column
            // (fewest hops over all walks with the earliest arrival) on a sample, from the Bellman-Ford
            // baseline, which is what its definition takes.
            bool ok = compareChecks(want, gotChecks, c.fn != "T_REACH", &diff);
            if (ok && c.fn == "T_REACH") {
                for (int q = 0; q < std::min(N, 64) && ok; q++) {
                    const auto& s = first[static_cast<size_t>(q)];
                    auto exact = cost::kHop(g, s, INT32_MAX, useDl ? s.param : cost::NO_DEADLINE, karr, khops, kstamp, kepoch);
                    if (!(exact == gotChecks[static_cast<size_t>(q)])) {
                        ok = false;
                        diff = "hops q=" + std::to_string(q) + ": baseline " + cost::str(exact) + " vs ours " + cost::str(gotChecks[static_cast<size_t>(q)]);
                    }
                }
            }
            if (!ok) {
                l.verdict = "MISMATCH " + diff;
                ledgerMismatch(o, row + " " + c.name, text, dataset, "batch of " + std::to_string(N), diff);
                rep.begin();
                rep.add(l);
                continue;
            }
            l.verdict = "verified";
            // Different seed sets for each run, the first of them verified above and the rest spot-checked.
            std::vector<double> times;
            rep.begin();
            const double start = nowMs();
            const int maxRuns = 50;
            for (int run = 0; run < maxRuns; run++) {
                const size_t offset = (static_cast<size_t>(run) * static_cast<size_t>(N)) % (pool.size() - static_cast<size_t>(N) + 1);
                std::vector<cost::Seed> set(pool.begin() + static_cast<long>(offset), pool.begin() + static_cast<long>(offset) + N);
                const std::string f = writeSeeds(tmpDir + "/t" + std::to_string(N) + ".csv", set, c.param);
                const std::string runText = callText(c, f);
                OurRun r = engine.run(runText);
                if (!r.ok) {
                    l.verdict = "failed in timed run: " + r.error.substr(0, 200);
                    break;
                }
                if (run >= 2) {
                    times.push_back(r.wallMs);
                }
                if (nowMs() - start > o.budgetSeconds * 1000 / 4 && run >= 6) {
                    break;
                }
            }
            l.ms = stats(times);
            l.qps = l.ms.median > 0 ? N / (l.ms.median / 1000) : -1;
            l.note = "wall including seeds file and copying the per-query aggregate to the host; p50/p99 are of the batch's duration, which is each query's latency";
            rep.add(l);
            const double oursQps = l.qps;
            if (c.fn == "T_REACH") {
                // Bit-parallel COST: all of this batch in words of 256 sources.
                Line b = l;
                b.system = "cost_bitparallel";
                std::vector<double> lat;
                rep.begin();
                const double s0 = nowMs();
                int64_t done = 0;
                std::vector<cost::Check> bits;
                for (int run = 0; run < 5; run++) {
                    const double a = nowMs();
                    const size_t chunk = std::min<size_t>(static_cast<size_t>(N), 256 * 64);
                    std::vector<cost::Seed> part(first.begin(), first.begin() + static_cast<long>(chunk));
                    cost::reachBitParallel(g, part, useDl, bits);
                    lat.push_back(nowMs() - a);
                    done += static_cast<int64_t>(chunk);
                    if (nowMs() - s0 > o.budgetSeconds * 1000 / 4) {
                        break;
                    }
                }
                for (size_t q = 0; q < bits.size(); q++) {
                    cost::Check w = want[q], g2 = bits[q];
                    w.sumHops = g2.sumHops = 0;
                    if (!(w == g2)) {
                        b.verdict = "MISMATCH COST bit-parallel q=" + std::to_string(q) + " " + cost::str(g2) + " vs " + cost::str(w);
                        break;
                    }
                }
                const double seconds = (nowMs() - s0) / 1000;
                b.ms = stats(lat);
                b.qps = static_cast<double>(done) / seconds;
                b.note = "single thread, AVX2, 256 sources per pass over the time-sorted edge stream; arrival only, no hops";
                rep.add(b);
                if (b.verdict == "verified" && b.qps > bestCostQps) {
                    // Best COST for this N: the N-independent one-by-one strategies or this one.
                }
                if (o.phase == "final" && oursQps > 0 && oursQps < std::max(bestCostQps, b.qps)) {
                    ledgerSlower(o, row + " " + c.name + " N=" + std::to_string(N), text, dataset, static_cast<double>(N) / oursQps * 1000,
                        static_cast<double>(N) / std::max(bestCostQps, b.qps) * 1000, profileText(engine, text), "COST baseline, single thread");
                }
            } else if (o.phase == "final" && oursQps > 0 && oursQps < bestCostQps) {
                ledgerSlower(o, row + " " + c.name + " N=" + std::to_string(N), text, dataset, static_cast<double>(N) / oursQps * 1000,
                    static_cast<double>(N) / bestCostQps * 1000, profileText(engine, text), "COST baseline, single thread");
            }
        }
        // Ours one by one: a single-seed CALL per query, measured on a sample of the pool.
        {
            Line l;
            l.row = row;
            l.experiment = c.fn;
            l.dataset = dataset;
            l.caseName = c.name;
            l.n = 1;
            l.system = "ours_one_by_one_call";
            l.verdict = "verified";
            std::vector<double> lat;
            rep.begin();
            const double start = nowMs();
            int64_t q = 0;
            for (; q < 2000 && (nowMs() - start) < o.budgetSeconds * 1000 / 3; q++) {
                const auto& s = pool[static_cast<size_t>(q) % pool.size()];
                std::string seeds = "[{v: " + std::to_string(s.v) + ", t0: " + std::to_string(s.t0);
                if (useDl) {
                    seeds += ", deadline: " + std::to_string(s.param);
                }
                seeds += "}]";
                std::string text;
                if (c.fn == "T_WALK") {
                    text = "CALL T_WALK('E', seeds := " + seeds + ", length := " + std::to_string(c.k) +
                           ", rng_seed := 42) WHERE step > 0 RETURN q, count(*), sum(t), sum(step), sum(node.id)";
                } else {
                    text = "CALL " + c.fn + "('E', seeds := " + seeds + c.args + ") RETURN q, count(*), sum(arrival), sum(hops), sum(node.id)";
                }
                const double a = nowMs();
                ResultTable t = engine.table(text);
                const double ms = nowMs() - a;
                if (!t.ok) {
                    l.verdict = "failed: " + t.errorMessage.substr(0, 200);
                    break;
                }
                auto got = checksOf(t, 1);
                auto want = c.fn == "T_REACH" ? cost::kHop(g, s, INT32_MAX, useDl ? s.param : cost::NO_DEADLINE, karr, khops, kstamp, kepoch) : costAnswer(s, 0);
                if (!(got[0] == want)) {
                    l.verdict = "MISMATCH one-by-one q=" + std::to_string(q) + ": " + cost::str(want) + " vs " + cost::str(got[0]);
                    ledgerMismatch(o, row + " " + c.name + " one by one", text, dataset, l.verdict, "");
                    break;
                }
                if (q >= 3) {
                    lat.push_back(ms);
                }
            }
            l.ms = stats(lat);
            l.qps = l.ms.median > 0 && !lat.empty() ? static_cast<double>(lat.size()) / (std::accumulate(lat.begin(), lat.end(), 0.0) / 1000) : -1;
            l.note = std::to_string(lat.size()) + " queries one by one, verified each against COST";
            rep.add(l);
        }
        // Ours: the TEMPORAL EARLIEST pattern one by one, for T_REACH.
        if (c.fn == "T_REACH") {
            Line l;
            l.row = row;
            l.experiment = c.fn;
            l.dataset = dataset;
            l.caseName = c.name;
            l.n = 1;
            l.system = "ours_one_by_one_pattern";
            l.verdict = "verified";
            std::vector<double> lat;
            rep.begin();
            const double start = nowMs();
            int64_t q = 0;
            for (; q < 500 && (nowMs() - start) < o.budgetSeconds * 1000 / 6; q++) {
                const auto& s = pool[static_cast<size_t>(q) % pool.size()];
                const std::string text = "MATCH p = (a:V {id: " + std::to_string(s.v) + "})-[e:E* TEMPORAL EARLIEST FROM " + std::to_string(s.t0) +
                                         (useDl ? " DEADLINE " + std::to_string(s.param) : std::string()) + "]->(b:V) WHERE b.id <> " + std::to_string(s.v) + " RETURN count(*), sum(ARRIVAL(p)), sum(b.id)";
                const double a = nowMs();
                ResultTable t = engine.table(text);
                const double ms = nowMs() - a;
                if (!t.ok) {
                    l.verdict = "failed: " + t.errorMessage.substr(0, 200);
                    break;
                }
                auto want = costAnswer(s, 0);
                // The pattern has no zero-hop row, and a row for the seed only when a path returns: compare the other vertices.
                const int64_t rows = t.rows.empty() ? 0 : cellInt(t.rows[0][0]);
                const int64_t arrival = t.rows.empty() ? 0 : cellInt(t.rows[0][1]);
                if (rows != want.rows - 1 || arrival != want.sumTime - s.t0) {
                    l.verdict = "MISMATCH pattern q=" + std::to_string(q) + ": rows " + std::to_string(rows) + " arrival " + std::to_string(arrival) + " vs " + cost::str(want);
                    ledgerMismatch(o, row + " " + c.name + " pattern", text, dataset, l.verdict, "");
                    break;
                }
                if (q >= 3) {
                    lat.push_back(ms);
                }
            }
            l.ms = stats(lat);
            l.qps = !lat.empty() ? static_cast<double>(lat.size()) / (std::accumulate(lat.begin(), lat.end(), 0.0) / 1000) : -1;
            l.note = std::to_string(lat.size()) + " queries";
            rep.add(l);
        }
        // Reference: plain Cypher driven one by one, several (workers, threads) splits, best kept.
        {
            std::vector<cost::Check> want(pool.size());
            const size_t pilot = std::min<size_t>(o.quick ? 64 : (c.fn == "T_REACH" ? 256 : 2000), pool.size());
            std::vector<cost::Seed> seeds(pool.begin(), pool.begin() + static_cast<long>(pilot));
            for (size_t i = 0; i < pilot; i++) {
                want[i] = costAnswer(seeds[i], 0);
            }
            RefLoopResult best;
            std::string tried;
            const std::vector<std::pair<int, int>> splits =
                o.phase == "final" ? std::vector<std::pair<int, int>>{{1, 32}, {8, 4}, {16, 2}, {32, 1}} : std::vector<std::pair<int, int>>{{1, 8}, {4, 2}};
            Line l;
            l.row = row;
            l.experiment = c.fn;
            l.dataset = dataset;
            l.caseName = c.name;
            l.n = 1;
            l.system = "ref_cypher_one_by_one";
            rep.begin();
            for (auto [p, t] : splits) {
                RefLoopResult r = refLoop(o, refDb, c, seeds, want, p, t, o.budgetSeconds / 4);
                tried += std::to_string(p) + "x" + std::to_string(t) + ":" + fmt(r.qps, 2) + "qps ";
                if (r.verdict != "verified") {
                    l.verdict = r.verdict;
                }
                if (r.verdict == "verified" && r.qps > best.qps) {
                    best = r;
                }
            }
            if (best.qps > 0) {
                l.verdict = "verified";
                l.ms = best.latency;
                l.qps = best.qps;
                l.note = std::to_string(best.queries) + " queries on " + std::to_string(best.procs) + " shells x " + std::to_string(best.threads) +
                         " threads, each answer checked against COST; tried " + tried +
                         "; statements driven by an application loop; time = shell compile + execute";
            } else {
                l.note = "tried " + tried;
            }
            rep.add(l);
        }
    }
    creekdb::check::removeAll(tmpDir);
    refDrop(o, refName);
}

int bm21(const Options& o) {
    Report rep(o, "bm21");
    const bool final = o.phase == "final";
    std::vector<int> sizes{1, 16, 256, 4096};
    if (final) {
        sizes = {1, 4, 16, 64, 256, 1024, 4096, 16384, 65536};
    } else if (o.quick) {
        sizes = {1, 16, 256};
    }
    const int64_t vertices = final ? 1'000'000 : 100'000;
    const int64_t span = 1'000'000'000;
    const std::string dir = synthGraph(o, "synth_v" + std::to_string(vertices) + "_d10_s08",
        "--vertices " + std::to_string(vertices) + " --degree 10 --skew 0.8 --dst-skew 0.8 --span " + std::to_string(span));
    std::vector<PathCase> cases = {
        {"reach_window_0.1%", "T_REACH", ", mode := 'DEADLINE'", "deadline", span / 1000, 0},
        {"reach_window_1%", "T_REACH", ", mode := 'DEADLINE'", "deadline", span / 100, 0},
        {"reach_unbounded", "T_REACH", "", "", -1, 0},
        {"khop3_window_1%", "T_KHOP", ", k := 3, mode := 'DEADLINE'", "deadline", span / 100, 3},
        {"walk_len10", "T_WALK", "", "", -1, 10},
    };
    curves(o, rep, "BM-21", "synth_v" + std::to_string(vertices) + "_d10_s08", dir, cases, sizes);
    // Real interactions: the time span differs, windows are fractions of it.
    if (!o.quick) {
        const std::string real = final ? "wiki-talk-temporal" : "sx-mathoverflow";
        const std::string rdir = snapGraph(o, real);
        cost::EdgeList e = cost::readEdges(rdir + "/edge.csv");
        const auto [lo, hi] = std::minmax_element(e.t.begin(), e.t.end());
        const int64_t rspan = *hi - *lo;
        std::vector<PathCase> rc = {
            {"reach_window_0.1%", "T_REACH", ", mode := 'DEADLINE'", "deadline", rspan / 1000, 0},
            {"reach_window_1%", "T_REACH", ", mode := 'DEADLINE'", "deadline", rspan / 100, 0},
            {"reach_unbounded", "T_REACH", "", "", -1, 0},
            {"khop3_window_1%", "T_KHOP", ", k := 3, mode := 'DEADLINE'", "deadline", rspan / 100, 3},
            {"walk_len10", "T_WALK", "", "", -1, 10},
        };
        curves(o, rep, "BM-21", real, rdir, rc, sizes);
    }
    return rep.mismatches();
}

} // namespace tbench
