// BM-T05 (delta-temporal motifs against SNAP's original code), BM-T06 (streams), BM-T09 (the full query
// set on SAGA graphs).
#include <algorithm>
#include <cmath>
#include <filesystem>
#include <iostream>
#include <map>
#include <random>
#include <set>
#include <sstream>

#include <cudf/column/column_factories.hpp>
#include <cudf/table/table.hpp>
#include <cuda_runtime.h>
#include <rmm/device_buffer.hpp>

#include "bm.h"
#include "common/gpu.h"
#include "creekdb/temporal_stream.h"
#include "process.h"

namespace fs = std::filesystem;

namespace tbench {

using creekdb::check::fileExists;

// The names T_MOTIFS gives the 36 motifs of the paper's 6 x 6 table (from snap-adv/temporalmotifs: nodes
// numbered by first appearance).
static const char* MOTIF[6][6] = {
    {"01,21,01", "01,21,10", "01,21,02", "01,21,20", "01,21,12", "01,21,21"},
    {"01,12,01", "01,12,10", "01,12,02", "01,12,20", "01,12,12", "01,12,21"},
    {"01,20,01", "01,20,10", "01,20,02", "01,20,20", "01,20,12", "01,20,21"},
    {"01,02,01", "01,02,10", "01,02,02", "01,02,20", "01,02,12", "01,02,21"},
    {"01,10,01", "01,10,10", "01,10,02", "01,10,20", "01,10,12", "01,10,21"},
    {"01,01,01", "01,01,10", "01,01,02", "01,01,20", "01,01,12", "01,01,21"},
};

// SNAP's counter holds times in 32-bit ints and counts tied events in some order, the definition
// (t1 < t2 < t3) excludes them. Both systems therefore get the same input without ties: self loops
// removed, times scaled by K (the largest that fits 31 bits) and pushed up by at most what ties need.
struct MotifInput {
    std::string dir;
    int64_t scale = 1;
    int64_t m = 0, ties = 0, selfLoops = 0;
};

static MotifInput motifInputOf(const std::string& raw, const std::string& outDir) {
    MotifInput mi;
    mi.dir = outDir;
    cost::EdgeList e = cost::readEdges(raw + "/edge.csv");
    std::vector<size_t> order(static_cast<size_t>(e.m()));
    for (size_t i = 0; i < order.size(); i++) {
        order[i] = i;
    }
    std::stable_sort(order.begin(), order.end(), [&](size_t a, size_t b) { return e.t[a] < e.t[b]; });
    const auto [lo, hi] = std::minmax_element(e.t.begin(), e.t.end());
    const int64_t span = *hi - *lo + 1;
    mi.scale = std::max<int64_t>(1, ((int64_t{1} << 31) - 1 - e.m() * 2) / span);
    if (!fileExists(mi.dir + "/edge.csv")) {
        creekdb::check::makeDirectories(mi.dir);
        std::ofstream csv(mi.dir + "/edge.csv"), txt(mi.dir + "/snap.txt");
        csv << "from,to,ts\n";
        int64_t last = -1;
        for (size_t i : order) {
            if (e.src[i] == e.dst[i]) {
                mi.selfLoops++;
                continue;
            }
            int64_t t = (e.t[i] - *lo) * mi.scale;
            if (t <= last) {
                mi.ties++;
                t = last + 1;
            }
            last = t;
            csv << e.src[i] << "," << e.dst[i] << "," << t << "\n";
            txt << e.src[i] << " " << e.dst[i] << " " << t << "\n";
            mi.m++;
        }
        fs::copy_file(raw + "/node.csv", mi.dir + "/node.csv", fs::copy_options::overwrite_existing);
        creekdb::check::writeFile(mi.dir + "/info", std::to_string(mi.m) + " " + std::to_string(mi.ties) + " " + std::to_string(mi.selfLoops) + "\n");
    } else {
        std::istringstream in(creekdb::check::readFile(mi.dir + "/info"));
        in >> mi.m >> mi.ties >> mi.selfLoops;
    }
    return mi;
}

static MotifInput motifInput(const Options& o, const std::string& name) {
    return motifInputOf(snapGraph(o, name), o.data + "/snap/" + name + "_motif");
}

// The 36 counts from SNAP at delta on a prepared input; true when it ran.
static bool snapCounts(const Options& o, const MotifInput& mi, int64_t delta, int threads, std::array<std::array<int64_t, 6>, 6>& table, double& countMs) {
    const std::string out = o.data + "/dbs/scratch/tm_" + std::to_string(getpid()) + ".txt";
    const auto p = creekdb::check::runProcess({o.data + "/build/tm_timed", mi.dir + "/snap.txt", std::to_string(delta), std::to_string(threads)}, "", out, out, std::max(600.0, o.budgetSeconds * 20));
    if (!p.succeeded()) {
        return false;
    }
    std::istringstream in(creekdb::check::readFile(out));
    std::string k;
    double load = 0;
    in >> k >> load >> k >> countMs;
    for (auto& row : table) {
        for (auto& c : row) {
            in >> c;
        }
    }
    std::remove(out.c_str());
    return true;
}

int bmT05(const Options& o) {
    Report rep(o, "t05");
    std::vector<std::string> names{"CollegeMsg", "email-Eu-core-temporal"};
    if (!o.quick) {
        names.push_back("sx-mathoverflow");
        names.push_back("sx-askubuntu");
        names.push_back("sx-superuser");
    }
    if (o.phase == "final") {
        names.push_back("wiki-talk-temporal");
        names.push_back("sx-stackoverflow");
    }
    const std::string snap = o.data + "/build/tm_timed";
    for (const auto& name : names) {
        MotifInput mi = motifInput(o, name);
        Engine e(o);
        for (const auto& s : edgeTableOurs(mi.dir)) {
            e.run(s, true);
        }
        rep.note("BM-T05 " + name + ": " + std::to_string(mi.m) + " events after removing " + std::to_string(mi.selfLoops) + " self loops; times scaled by " + std::to_string(mi.scale) + ", " + std::to_string(mi.ties) + " ties separated");
        for (int64_t deltaSec : std::vector<int64_t>{600, 3600, 86400}) {
            if (o.quick && deltaSec != 3600) {
                continue;
            }
            const int64_t delta = deltaSec * mi.scale;
            const std::string caseName = "delta_" + std::to_string(deltaSec) + "s";
            std::array<std::array<int64_t, 6>, 6> table{};
            Line base;
            base.row = "BM-T05";
            base.experiment = "motifs";
            base.dataset = name;
            base.caseName = caseName;
            base.rows = 36;
            double refMs = -1;
            for (int threads : {32, 1}) {
                if (threads == 1 && o.quick) {
                    continue;
                }
                const std::string out = o.data + "/dbs/scratch/tm_" + std::to_string(getpid()) + ".txt";
                rep.begin();
                std::vector<double> times;
                std::string ok = "baseline";
                for (int run = 0; run < (o.phase == "final" ? 3 : 1); run++) {
                    const auto p = creekdb::check::runProcess({snap, mi.dir + "/snap.txt", std::to_string(delta), std::to_string(threads)}, "", out, out, std::max(600.0, o.budgetSeconds * 20));
                    if (!p.succeeded()) {
                        ok = "failed: " + p.describe();
                        break;
                    }
                    std::istringstream in(creekdb::check::readFile(out));
                    std::string k;
                    double load = 0, count = 0;
                    in >> k >> load >> k >> count;
                    for (auto& row : table) {
                        for (auto& c : row) {
                            in >> c;
                        }
                    }
                    times.push_back(count);
                }
                std::remove(out.c_str());
                Line l = base;
                l.system = "snap_reference_nt" + std::to_string(threads);
                l.verdict = ok;
                l.ms = stats(times);
                l.note = "count only, graph load excluded";
                rep.add(l);
                if (threads == 32) {
                    refMs = l.ms.median;
                }
            }
            const std::string text = "CALL T_MOTIFS('E', delta := " + std::to_string(delta) + ", edges := 3, max_nodes := 3) RETURN motif, count";
            Line l = base;
            l.system = "ours";
            rep.begin();
            ResultTable r = e.table(text);
            if (!r.ok) {
                l.verdict = "failed: " + r.errorMessage.substr(0, 300);
                rep.add(l);
                continue;
            }
            std::map<std::string, int64_t> got;
            for (const auto& row : r.rows) {
                got[row[0].text] = cellInt(row[1]);
            }
            std::string diff;
            int64_t total = 0;
            for (int i = 0; i < 6; i++) {
                for (int j = 0; j < 6; j++) {
                    total += table[static_cast<size_t>(i)][static_cast<size_t>(j)];
                    const int64_t g = got.count(MOTIF[i][j]) ? got[MOTIF[i][j]] : 0;
                    if (g != table[static_cast<size_t>(i)][static_cast<size_t>(j)] && diff.empty()) {
                        diff = std::string(MOTIF[i][j]) + ": ours " + std::to_string(g) + ", SNAP " + std::to_string(table[static_cast<size_t>(i)][static_cast<size_t>(j)]);
                    }
                }
            }
            if (!diff.empty()) {
                l.verdict = "MISMATCH " + diff;
                ledgerMismatch(o, "BM-T05 " + name, text, name, l.verdict, "");
            } else {
                l.verdict = "verified";
                std::vector<double> times;
                for (int i = 0; i < (o.phase == "final" ? 4 : 2); i++) {
                    OurRun x = e.run(text);
                    if (x.ok) {
                        times.push_back(x.engineMs);
                    }
                }
                l.ms = stats(times);
                l.note = "36 counts equal SNAP's; total motifs " + std::to_string(total);
                if (o.phase == "final" && l.ms.median > refMs && refMs > 0) {
                    ledgerSlower(o, "BM-T05 " + name + " " + caseName, text, name, l.ms.median, refMs, profileText(e, text), "SNAP temporalmotifs, 32 threads");
                }
            }
            rep.add(l);
        }
    }
    return rep.mismatches();
}

// ---- BM-T06 -------------------------------------------------------------------------------------

template<typename T>
static std::unique_ptr<cudf::column> hostColumn(const std::vector<T>& v, cudf::type_id type) {
    rmm::device_buffer buf(v.data(), v.size() * sizeof(T), creekdb::gpu::stream(), creekdb::gpu::memoryResource());
    creekdb::gpu::stream().sync();
    return std::make_unique<cudf::column>(cudf::data_type{type}, static_cast<cudf::size_type>(v.size()), std::move(buf), rmm::device_buffer{}, 0);
}

int bmT06(const Options& o) {
    Report rep(o, "t06");
    const bool final = o.phase == "final";
    const int64_t vertices = final ? 1'000'000 : 100'000;
    const std::string dbDir = o.data + "/dbs/scratch/t06_" + std::to_string(getpid());
    const std::string nodesDir = synthGraph(o, "t06_nodes_v" + std::to_string(vertices), "--vertices " + std::to_string(vertices) + " --degree 0");
    const std::vector<int64_t> batchSizes = final ? std::vector<int64_t>{1, 100, 10000, 1000000} : std::vector<int64_t>{1, 100, 10000};
    std::mt19937_64 rng(5);
    // Throughput: append only, with and without keeping the T-CSR merged.
    for (bool maintain : {true, false}) {
        for (int64_t bs : batchSizes) {
            creekdb::check::removeAll(dbDir);
            Engine e(o, dbDir);
            e.run("CREATE NODE TABLE V(id INT64 PRIMARY KEY)", true);
            e.run("CREATE REL TABLE E(FROM V TO V, ts INT64, EVENT TIME (ts))", true);
            e.run("COPY V FROM '" + nodesDir + "/node.csv' (HEADER=true)", true);
            creekdb::EventStreamOptions so;
            so.maintainTemporalGraph = maintain;
            auto stream = creekdb::openEventStream(e.conn(), "E", so);
            Line l;
            l.row = "BM-T06";
            l.experiment = "append";
            l.dataset = "uniform_stream_v" + std::to_string(vertices);
            l.caseName = maintain ? "tcsr_merged" : "wal_only";
            l.n = bs;
            l.system = "ours";
            std::vector<double> lat;
            int64_t ts = 0, rows = 0;
            rep.begin();
            const double start = nowMs();
            std::vector<int64_t> a(static_cast<size_t>(bs)), b(static_cast<size_t>(bs)), t(static_cast<size_t>(bs));
            double appendMs = 0;
            while (nowMs() - start < o.budgetSeconds * 1000 / (final ? 6 : 4) && rows < (final ? 20'000'000 : 2'000'000)) {
                for (int64_t i = 0; i < bs; i++) {
                    a[static_cast<size_t>(i)] = static_cast<int64_t>(rng() % static_cast<uint64_t>(vertices));
                    b[static_cast<size_t>(i)] = static_cast<int64_t>(rng() % static_cast<uint64_t>(vertices));
                    t[static_cast<size_t>(i)] = ++ts;
                }
                std::vector<std::unique_ptr<cudf::column>> cols;
                cols.push_back(hostColumn(a, cudf::type_id::INT64));
                cols.push_back(hostColumn(b, cudf::type_id::INT64));
                cols.push_back(hostColumn(t, cudf::type_id::INT64));
                cudf::table table(std::move(cols));
                const double t0 = nowMs();
                auto r = stream->append(table.view());
                const double ms = nowMs() - t0;
                appendMs += ms;
                lat.push_back(ms);
                rows += static_cast<int64_t>(r.accepted);
            }
            l.ms = stats(lat);
            l.qps = rows / (appendMs / 1000);
            l.rows = rows;
            // Verify: the table holds what was appended; the T-CSR answers.
            stream.reset();
            ResultTable c = e.table("MATCH ()-[x:E]->() RETURN count(*), max(x.ts)");
            l.verdict = c.ok && cellInt(c.rows[0][0]) == rows && cellInt(c.rows[0][1]) == ts ? "verified: row count and last time" : "MISMATCH after append: " + (c.ok ? creekdb::check::renderRow(c.rows[0]) : c.errorMessage);
            l.note = "qps = events/s, durable (WAL on the local NVMe, shared); latency per batch in ms";
            rep.add(l);
        }
    }
    // Continuous queries: incremental (fixed pattern) and re-run forms, batch latency, TS-V08 check.
    struct CQ {
        std::string name, text;
    };
    const int64_t win = 1000;
    for (const CQ& q : std::vector<CQ>{
             {"two_hop_within_window", "MATCH (a:V)-[e1:E]->(b:V)-[e2:E]->(c:V) WHERE e2.ts > e1.ts AND e2.ts <= e1.ts + " + std::to_string(win) + " RETURN a.id, b.id, c.id, e1.ts, e2.ts"},
             {"cycle_back_within_window", "MATCH (a:V)-[e1:E]->(b:V)-[e2:E]->(a) WHERE e2.ts > e1.ts AND e2.ts <= e1.ts + " + std::to_string(win) + " RETURN a.id, b.id, e1.ts, e2.ts"},
             {"edges_of_hot_vertices", "MATCH (a:V)-[e:E]->(b:V) WHERE a.id < 100 RETURN a.id, b.id, e.ts"},
             {"aggregate_rerun", "MATCH (a:V)-[e:E]->(b:V) WHERE a.id < 100 RETURN a.id, count(*)"},
         }) {
        for (int64_t bs : std::vector<int64_t>{100, 10000}) {
            creekdb::check::removeAll(dbDir);
            Engine e(o, dbDir);
            const int64_t cv = 1000; // small id range so that the patterns find matches
            e.run("CREATE NODE TABLE V(id INT64 PRIMARY KEY)", true);
            e.run("CREATE REL TABLE E(FROM V TO V, ts INT64, EVENT TIME (ts))", true);
            e.run("COPY V FROM '" + nodesDir + "/node.csv' (HEADER=true)", true);
            auto stream = creekdb::openEventStream(e.conn(), "E");
            std::map<std::string, int64_t> acc;
            bool incremental = false;
            auto keyOf = [](creekdb::QueryResult& r, uint64_t i) {
                std::string k;
                for (uint64_t c = 0; c < r.getNumColumns(); c++) {
                    k += r.getValue(i, c).toString() + "|";
                }
                return k;
            };
            int64_t pushed = 0;
            stream->registerContinuousQuery(q.text, [&](creekdb::ContinuousUpdate& u) {
                incremental = incremental || u.incremental;
                for (uint64_t i = 0; u.added && i < u.added->getNumRows(); i++) {
                    acc[keyOf(*u.added, i)]++;
                    pushed++;
                }
                for (uint64_t i = 0; u.retracted && i < u.retracted->getNumRows(); i++) {
                    auto k = keyOf(*u.retracted, i);
                    if (--acc[k] == 0) {
                        acc.erase(k);
                    }
                }
            });
            Line l;
            l.row = "BM-T06";
            l.experiment = "continuous_query";
            l.dataset = "uniform_stream_v1000_active";
            l.caseName = q.name;
            l.n = bs;
            l.system = "ours";
            std::vector<double> lat;
            int64_t ts = 0, rows = 0;
            rep.begin();
            const double start = nowMs();
            std::vector<int64_t> a(static_cast<size_t>(bs)), b(static_cast<size_t>(bs)), t(static_cast<size_t>(bs));
            int batches = 0;
            while (nowMs() - start < o.budgetSeconds * 1000 / 8 && batches < (final ? 200 : 20)) {
                for (int64_t i = 0; i < bs; i++) {
                    a[static_cast<size_t>(i)] = static_cast<int64_t>(rng() % static_cast<uint64_t>(cv));
                    b[static_cast<size_t>(i)] = static_cast<int64_t>(rng() % static_cast<uint64_t>(cv));
                    t[static_cast<size_t>(i)] = ++ts;
                }
                std::vector<std::unique_ptr<cudf::column>> cols;
                cols.push_back(hostColumn(a, cudf::type_id::INT64));
                cols.push_back(hostColumn(b, cudf::type_id::INT64));
                cols.push_back(hostColumn(t, cudf::type_id::INT64));
                cudf::table table(std::move(cols));
                const double t0 = nowMs();
                auto r = stream->append(table.view());
                lat.push_back(nowMs() - t0);
                rows += static_cast<int64_t>(r.accepted);
                batches++;
            }
            // TS-V08: the accumulated pushes equal the query on all events.
            ResultTable all = e.table(q.text);
            std::map<std::string, int64_t> direct;
            auto once = e.run(q.text);
            if (once.ok) {
                for (uint64_t i = 0; i < once.result->getNumRows(); i++) {
                    direct[keyOf(*once.result, i)]++;
                }
            }
            l.verdict = direct == acc ? "verified: accumulated pushes = query on all events" : "MISMATCH " + std::to_string(acc.size()) + " accumulated keys vs " + std::to_string(direct.size());
            if (direct != acc) {
                ledgerMismatch(o, "BM-T06 " + q.name, q.text, l.dataset, l.verdict, "");
            }
            l.ms = stats(lat);
            l.rows = pushed;
            l.qps = rows / (std::accumulate(lat.begin(), lat.end(), 0.0) / 1000);
            l.note = std::string(incremental ? "incremental" : "re-run") + "; times = append + delivery per batch; qps = events/s; " + std::to_string(batches) + " batches; " + std::to_string(rows) + " events";
            rep.add(l);
        }
    }
    creekdb::check::removeAll(dbDir);
    return rep.mismatches();
}

// ---- BM-T09 -------------------------------------------------------------------------------------

struct QuerySpec {
    std::string name;
    std::string call; // takes $SEEDS; RETURN q, count, time sum, hops sum, node sum
    std::string param; // seed column
    int64_t window = -1;
    std::function<cost::Check(const cost::Seed&, int64_t)> costFn;
};

// Burstiness of the event times (Goh, Barabasi 2008): (sigma - mu) / (sigma + mu) of the gaps; degree skew:
// share of events on the top 1% of vertices.
static std::string shapeOf(const cost::Graph& g) {
    double sum = 0, sq = 0;
    const size_t m = g.st.size();
    for (size_t i = 1; i < m; i++) {
        const double d = static_cast<double>(g.st[i] - g.st[i - 1]);
        sum += d;
        sq += d * d;
    }
    const double mu = sum / static_cast<double>(m - 1), sigma = std::sqrt(sq / static_cast<double>(m - 1) - mu * mu);
    std::vector<int64_t> deg(static_cast<size_t>(g.n));
    for (int64_t v = 0; v < g.n; v++) {
        deg[static_cast<size_t>(v)] = g.out.off[static_cast<size_t>(v) + 1] - g.out.off[static_cast<size_t>(v)];
    }
    std::sort(deg.rbegin(), deg.rend());
    int64_t top = 0;
    const auto k = static_cast<size_t>(std::max<int64_t>(1, g.n / 100));
    for (size_t i = 0; i < k; i++) {
        top += deg[i];
    }
    return "burstiness " + fmt((sigma - mu) / (sigma + mu), 3) + ", top 1% vertices hold " + fmt(100.0 * static_cast<double>(top) / static_cast<double>(m), 1) + "% of events, max out-degree " + std::to_string(deg[0]);
}

int bmT09(const Options& o) {
    Report rep(o, "t09");
    const bool final = o.phase == "final";
    // Graphs from SAGA are prepared by py/prep_saga.py: <data>/saga/<name>/{node,edge}.csv
    std::vector<std::string> names;
    for (auto& e : fs::directory_iterator(o.data + "/saga")) {
        if (fileExists(e.path().string() + "/edge.csv")) {
            names.push_back(e.path().filename().string());
        }
    }
    std::sort(names.begin(), names.end());
    const std::string tmp = o.data + "/dbs/scratch/t09_" + std::to_string(getpid());
    creekdb::check::makeDirectories(tmp);
    for (const auto& name : names) {
        if (!o.filter.empty() && name.find(o.filter) == std::string::npos) {
            continue;
        }
        const std::string dir = o.data + "/saga/" + name;
        cost::EdgeList e = cost::readEdges(dir + "/edge.csv");
        {
            std::ifstream nodes(dir + "/node.csv");
            int64_t lines = -1;
            for (std::string s; std::getline(nodes, s);) {
                lines++;
            }
            e.n = std::max(e.n, lines);
        }
        cost::Graph g = cost::buildGraph(e);
        const std::string shape = shapeOf(g);
        rep.note("BM-T09 " + name + ": n=" + std::to_string(g.n) + " m=" + std::to_string(e.m()) + "; " + shape);
        Engine engine(o);
        for (const auto& s : edgeTableOurs(dir)) {
            engine.run(s, true);
        }
        const int64_t span = g.st.back() - g.st.front();
        cost::Reach reach(g);
        std::vector<int64_t> karr(static_cast<size_t>(g.n));
        std::vector<int32_t> khops(static_cast<size_t>(g.n)), kstamp(static_cast<size_t>(g.n), 0);
        int32_t kepoch = 0;
        const int64_t w1 = span / 100, w0 = span / 1000;
        const std::string aggArr = " RETURN q, count(*), sum(arrival), sum(hops), sum(node.id)";
        std::vector<QuerySpec> queries = {
            {"T_KHOP_k3_win1%", "CALL T_KHOP('E', seeds := '$SEEDS', k := 3, mode := 'DEADLINE')" + aggArr, "deadline", w1,
                [&](const cost::Seed& s, int64_t) { return cost::kHop(g, s, 3, s.param, karr, khops, kstamp, kepoch); }},
            {"T_REACH_win1%", "CALL T_REACH('E', seeds := '$SEEDS', mode := 'DEADLINE')" + aggArr, "deadline", w1,
                [&](const cost::Seed& s, int64_t) { return cost::kHop(g, s, INT32_MAX, s.param, karr, khops, kstamp, kepoch); }},
            {"T_REACH_unbounded", "CALL T_REACH('E', seeds := '$SEEDS')" + aggArr, "", -1,
                [&](const cost::Seed& s, int64_t) { return cost::kHop(g, s, INT32_MAX, cost::NO_DEADLINE, karr, khops, kstamp, kepoch); }},
            {"T_REACH_WAIT_0.1%", "CALL T_REACH_WAIT('E', seeds := '$SEEDS', delta := " + std::to_string(w0) + ")" + aggArr, "", -1,
                [&](const cost::Seed& s, int64_t) { return cost::reachWait(g, s, w0); }},
            {"T_CYCLE_k3_win1%", "CALL T_CYCLE('E', seeds := '$SEEDS', k := 3) RETURN q, count(*), sum(return_time), sum(hops), 0", "deadline", w1,
                [&](const cost::Seed& s, int64_t) { return cost::cycle(g, s, 3, s.param); }},
            {"T_SAMPLE_RECENT_10_5", "CALL T_SAMPLE_RECENT('E', seeds := '$SEEDS', fanouts := [10, 5], dir := 'IN') RETURN q, count(*), sum(t), sum(layer), sum(nbr.id)", "", -1,
                [&](const cost::Seed& s, int64_t) { return cost::sampleRecent(g, s, {10, 5}); }},
            {"T_WALK_len10", "CALL T_WALK('E', seeds := '$SEEDS', length := 10, rng_seed := 42) WHERE step > 0 RETURN q, count(*), sum(t), sum(step), sum(node.id)", "", -1,
                [&](const cost::Seed& s, int64_t q) { return cost::walk(g, s, q, 10, 42); }},
            {"T_COUNT_PATHS_k2", "CALL T_COUNT_PATHS('E', seeds := '$SEEDS', k := 2) RETURN q, count(*), 0, sum(count), sum(node.id)", "", -1,
                [&](const cost::Seed& s, int64_t) { return cost::countPaths(g, s, 2); }},
            {"T_ASOF_win1%", "CALL T_ASOF('E', seeds := '$SEEDS', window := " + std::to_string(w1) + ", dir := 'OUT') RETURN q, count(*), sum(t), 0, sum(nbr.id)", "", -1,
                [&](const cost::Seed& s, int64_t) { return cost::asOf(g, s, w1, false); }},
            {"T_TRIANGLES_0.1%", "CALL T_TRIANGLES('E', seeds := '$SEEDS', delta := " + std::to_string(w0) + ") RETURN q, count(*), sum(t3), sum(b.id), sum(c.id)", "", -1,
                [&](const cost::Seed& s, int64_t) { return cost::triangles(g, s, w0); }},
            {"T_REACH_latest_departure", "CALL T_REACH('E', seeds := '$SEEDS', mode := 'BWD', dir := 'IN')" + aggArr, "", -1,
                [&](const cost::Seed& s, int64_t) { return cost::latestDeparture(g, s); }},
            {"pattern_EARLIEST", "UNWIND $LIST AS s MATCH (a:V {id: s.v})-[e:E* TEMPORAL EARLIEST FROM s.t]->(b:V) WHERE b.id <> s.v RETURN s.q, count(*), sum(ARRIVAL(e)), sum(length(e)), sum(b.id)", "", -1,
                [&](const cost::Seed& s, int64_t) {
                    auto c = cost::kHop(g, s, INT32_MAX, cost::NO_DEADLINE, karr, khops, kstamp, kepoch);
                    c.rows--;
                    c.sumTime -= s.t0;
                    c.sumNode -= s.v;
                    return c;
                }},
            {"pattern_FASTEST", "UNWIND $LIST AS s MATCH (a:V {id: s.v})-[e:E* TEMPORAL FASTEST FROM s.t]->(b:V) WHERE b.id <> s.v RETURN s.q, count(*), sum(TRAVEL_TIME(e)), 0, sum(b.id)", "", -1,
                [&](const cost::Seed& s, int64_t) { return cost::fastest(g, s); }},
            {"pattern_SHORTEST", "UNWIND $LIST AS s MATCH (a:V {id: s.v})-[e:E* TEMPORAL SHORTEST FROM s.t]->(b:V) WHERE b.id <> s.v RETURN s.q, count(*), sum(ARRIVAL(e)), sum(length(e)), sum(b.id)", "", -1,
                [&](const cost::Seed& s, int64_t) {
                    auto c = cost::fewestHops(g, s);
                    c.rows--;
                    c.sumTime -= s.t0;
                    c.sumNode -= s.v;
                    return c;
                }},
        };
        const int N = final ? 1024 : (o.quick ? 16 : 64);
        for (const auto& q : queries) {
            auto seeds = sampleSeeds(e, static_cast<size_t>(N), 2024, q.window);
            const std::string file = writeSeeds(tmp + "/s.csv", seeds, q.param);
            std::string text = q.call;
            if (text.find("$SEEDS") != std::string::npos) {
                text.replace(text.find("$SEEDS"), 6, file);
            } else {
                // Patterns take their seeds from a list; a smaller batch, written out in the statement.
                seeds.resize(std::min<size_t>(seeds.size(), 64));
                std::string list = "[";
                for (size_t i = 0; i < seeds.size(); i++) {
                    list += (i ? ",{q: " : "{q: ") + std::to_string(i) + ", v: " + std::to_string(seeds[i].v) + ", t: " + std::to_string(seeds[i].t0) + "}";
                }
                text.replace(text.find("$LIST"), 5, list + "]");
            }
            std::vector<cost::Check> want(seeds.size());
            Line cl;
            cl.row = "BM-T09";
            cl.experiment = "query_set";
            cl.dataset = name;
            cl.caseName = q.name;
            cl.n = static_cast<int64_t>(seeds.size());
            cl.system = "cost_single_thread";
            cl.verdict = "baseline";
            want.resize(seeds.size());
            rep.begin();
            double t0 = nowMs();
            int64_t rows = 0;
            bool costDone = true;
            for (size_t i = 0; i < seeds.size(); i++) {
                want[i] = q.costFn(seeds[i], static_cast<int64_t>(i));
                rows += want[i].rows;
                if (nowMs() - t0 > o.budgetSeconds * 1000) {
                    costDone = false;
                    want.resize(i + 1);
                    break;
                }
            }
            const double costMs = nowMs() - t0;
            cl.rows = rows;
            cl.ms = stats({costMs});
            cl.qps = static_cast<double>(want.size()) / (costMs / 1000);
            cl.note = costDone ? "" : "stopped at the budget after " + std::to_string(want.size()) + " queries; ours verified on those";
            rep.add(cl);
            Line ol = cl;
            ol.system = "ours_batch";
            ol.note = "";
            rep.begin();
            ResultTable r = engine.table(text);
            if (!r.ok) {
                ol.verdict = "failed: " + r.errorMessage.substr(0, 300);
                rep.add(ol);
                continue;
            }
            auto got = checksOf(r, seeds.size());
            got.resize(want.size());
            std::string diff;
            if (!compareChecks(want, got, true, &diff)) {
                ol.verdict = "MISMATCH " + diff;
                ledgerMismatch(o, "BM-T09 " + q.name, text, name, diff, "");
                rep.add(ol);
                continue;
            }
            ol.verdict = "verified";
            std::vector<double> ts;
            for (int i = 0; i < (final ? 8 : 3); i++) {
                OurRun x = engine.run(text);
                if (i >= 1 && x.ok) {
                    ts.push_back(x.wallMs);
                }
            }
            ol.ms = stats(ts);
            ol.qps = static_cast<double>(seeds.size()) / (ol.ms.median / 1000);
            ol.note = shape;
            rep.add(ol);
            const double costPerQuery = costMs / static_cast<double>(want.size());
            if (final && ol.ms.median / static_cast<double>(seeds.size()) > costPerQuery) {
                ledgerSlower(o, "BM-T09 " + q.name, text.substr(0, 2000), name, ol.ms.median, costPerQuery * static_cast<double>(seeds.size()), profileText(engine, text), "COST baseline, single thread");
            }
        }
        auto addSimple = [&](const std::string& caseName, int64_t n, const std::string& verdict, std::vector<double> ms, const std::string& system, const std::string& note) {
            Line l;
            l.row = "BM-T09";
            l.experiment = "query_set";
            l.dataset = name;
            l.caseName = caseName;
            l.n = n;
            l.system = system;
            l.verdict = verdict;
            l.ms = stats(std::move(ms));
            l.note = note;
            rep.add(l);
        };
        const int timedRuns = final ? 6 : 2;
        auto timed = [&](Engine& en, const std::string& text) {
            std::vector<double> ts;
            for (int i = 0; i < timedRuns + 1; i++) {
                OurRun x = en.run(text);
                if (i >= 1 && x.ok) {
                    ts.push_back(x.wallMs);
                }
            }
            return ts;
        };
        // T_REACH_SERIES: one vertex at many times.
        {
            const auto top = static_cast<int32_t>(std::max_element(g.out.off.begin() + 1, g.out.off.end(), [&, prev = g.out.off.data()](const int64_t& a, const int64_t& b) {
                return a - *(&a - 1) < b - *(&b - 1);
            }) - (g.out.off.begin() + 1));
            std::vector<int64_t> times;
            std::string list = "[";
            for (int i = 0; i < 1024; i++) {
                times.push_back(g.st.front() + span / 1024 * i);
                list += (i ? "," : "") + std::to_string(times.back());
            }
            list += "]";
            std::vector<int64_t> want;
            rep.begin();
            const double t0 = nowMs();
            cost::reachSeries(g, top, times, w1, want);
            addSimple("T_REACH_SERIES_1024_win1%", 1024, "baseline", {nowMs() - t0}, "cost_single_thread", "");
            const std::string text = "CALL T_REACH_SERIES('E', v := " + std::to_string(top) + ", times := " + list + ", window := " + std::to_string(w1) + ") RETURN q, count";
            rep.begin();
            ResultTable r = engine.table(text);
            if (!r.ok) {
                addSimple("T_REACH_SERIES_1024_win1%", 1024, "failed: " + r.errorMessage.substr(0, 300), {}, "ours_batch", "");
            } else {
                std::vector<int64_t> got(times.size(), 0);
                for (const auto& row : r.rows) {
                    got[static_cast<size_t>(cellInt(row[0]))] = cellInt(row[1]);
                }
                const bool same = got == want;
                if (!same) {
                    ledgerMismatch(o, "BM-T09 series", text.substr(0, 500), name, "series counts differ", "");
                }
                addSimple("T_REACH_SERIES_1024_win1%", 1024, same ? "verified" : "MISMATCH", same ? timed(engine, text) : std::vector<double>{}, "ours_batch", shape);
            }
        }
        // Event counts per day: the time bucket aggregate, against a plain count here.
        {
            const int64_t day = 86400;
            std::map<int64_t, int64_t> want;
            rep.begin();
            const double t0 = nowMs();
            for (int64_t t : g.st) {
                want[t >= 0 ? t / day * day : -((-t + day - 1) / day) * day]++;
            }
            addSimple("TIME_BUCKET_day_count", 1, "baseline", {nowMs() - t0}, "cost_single_thread", "");
            const std::string text = "MATCH ()-[e:E]->() RETURN TIME_BUCKET(86400, e.ts) AS d, count(*)";
            rep.begin();
            ResultTable r = engine.table(text);
            if (!r.ok) {
                addSimple("TIME_BUCKET_day_count", 1, "failed: " + r.errorMessage.substr(0, 300), {}, "ours", "");
            } else {
                std::map<int64_t, int64_t> got;
                for (const auto& row : r.rows) {
                    got[cellInt(row[0])] = cellInt(row[1]);
                }
                const bool same = got == want;
                if (!same) {
                    ledgerMismatch(o, "BM-T09 time bucket", text, name, "day counts differ", "");
                }
                addSimple("TIME_BUCKET_day_count", 1, same ? "verified" : "MISMATCH", same ? timed(engine, text) : std::vector<double>{}, "ours", shape);
            }
        }
        // Snapshot sequence: the events as facts valid for a week after they happen.
        {
            const std::string vfile = tmp + "/valid.csv";
            {
                std::ofstream v(vfile);
                v << "from,to,vf,vt\n";
                for (size_t i = 0; i < g.st.size(); i++) {
                    v << g.ssrc[i] << "," << g.sdst[i] << "," << g.st[i] << "," << g.st[i] + 7 * 86400 << "\n";
                }
            }
            engine.run("CREATE REL TABLE W(FROM V TO V, vf INT64, vt INT64, VALID TIME (vf, vt))", true);
            engine.run("COPY W FROM '" + vfile + "' (HEADER=true)", true);
            std::remove(vfile.c_str());
            std::string list = "[";
            std::vector<int64_t> want;
            for (int i = 0; i < 365; i++) {
                const int64_t t = g.st.front() + span / 365 * i;
                list += (i ? "," : "") + std::to_string(t);
                want.push_back((std::upper_bound(g.st.begin(), g.st.end(), t) - g.st.begin()) - (std::upper_bound(g.st.begin(), g.st.end(), t - 7 * 86400) - g.st.begin()));
            }
            list += "]";
            const std::string text = "UNWIND " + list + " AS t MATCH (a:V)-[k:W]->(b:V) AT VALID TIME t RETURN t, count(*)";
            rep.begin();
            ResultTable r = engine.table(text);
            if (!r.ok) {
                addSimple("snapshot_sequence_365", 365, "failed: " + r.errorMessage.substr(0, 300), {}, "ours", "");
            } else {
                std::map<int64_t, int64_t> got;
                for (const auto& row : r.rows) {
                    got[cellInt(row[0])] = cellInt(row[1]);
                }
                bool same = true;
                for (int i = 0; i < 365 && same; i++) {
                    const int64_t t = g.st.front() + span / 365 * i;
                    same = (got.count(t) ? got[t] : 0) == want[static_cast<size_t>(i)];
                }
                if (!same) {
                    ledgerMismatch(o, "BM-T09 snapshot sequence", text.substr(0, 500), name, "counts per instant differ", "");
                }
                addSimple("snapshot_sequence_365", 365, same ? "verified" : "MISMATCH", same ? timed(engine, text) : std::vector<double>{}, "ours", "events valid for 7 days; verified against sorted event times");
            }
        }
        // T_MOTIFS against SNAP's code, delta one hour.
        {
            MotifInput mi = motifInputOf(dir, tmp + "/motif_" + name);
            Engine me(o);
            for (const auto& s : edgeTableOurs(mi.dir)) {
                me.run(s, true);
            }
            const int64_t delta = 3600 * mi.scale;
            std::array<std::array<int64_t, 6>, 6> table{};
            double snapMs = -1;
            rep.begin();
            const bool ranSnap = snapCounts(o, mi, delta, 32, table, snapMs);
            addSimple("T_MOTIFS_delta_1h", 36, ranSnap ? "baseline" : "failed: SNAP did not finish", {snapMs}, "snap_reference_nt32", "count only");
            const std::string text = "CALL T_MOTIFS('E', delta := " + std::to_string(delta) + ", edges := 3, max_nodes := 3) RETURN motif, count";
            rep.begin();
            ResultTable r = me.table(text);
            if (!r.ok) {
                addSimple("T_MOTIFS_delta_1h", 36, "failed: " + r.errorMessage.substr(0, 300), {}, "ours", "");
            } else if (ranSnap) {
                std::map<std::string, int64_t> got;
                for (const auto& row : r.rows) {
                    got[row[0].text] = cellInt(row[1]);
                }
                std::string diff;
                for (int i = 0; i < 6; i++) {
                    for (int j = 0; j < 6; j++) {
                        const int64_t x = got.count(MOTIF[i][j]) ? got[MOTIF[i][j]] : 0;
                        if (x != table[static_cast<size_t>(i)][static_cast<size_t>(j)] && diff.empty()) {
                            diff = std::string(MOTIF[i][j]) + ": ours " + std::to_string(x) + ", SNAP " + std::to_string(table[static_cast<size_t>(i)][static_cast<size_t>(j)]);
                        }
                    }
                }
                if (!diff.empty()) {
                    ledgerMismatch(o, "BM-T09 motifs " + name, text, name, diff, "");
                }
                addSimple("T_MOTIFS_delta_1h", 36, diff.empty() ? "verified" : "MISMATCH " + diff, diff.empty() ? timed(me, text) : std::vector<double>{}, "ours", "times scaled by " + std::to_string(mi.scale));
            }
            creekdb::check::removeAll(mi.dir);
        }
    }
    creekdb::check::removeAll(tmp);
    return rep.mismatches();
}

} // namespace tbench
