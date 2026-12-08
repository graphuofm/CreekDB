// BM-22 + BM-T04's sampling part: temporal neighbor sampling against TGL's ParallelSampler and cuGraph's
// temporal sampling, semantics aligned first. BM-T07: TGB's official LastNeighborLoader and
// NegativeEdgeGenerator on TGB datasets.
#include <algorithm>
#include <array>
#include <cstdlib>
#include <numeric>
#include <set>
#include <filesystem>
#include <iostream>
#include <map>
#include <random>
#include <sstream>
#include <unordered_map>

#include "bm.h"
#include "process.h"

namespace tbench {

using creekdb::check::fileExists;

// The RAPIDS conda env creekdb-py: $CREEKDB_CONDA_ROOT/envs/creekdb-py, default ~/miniforge3/envs/creekdb-py.
static std::string rapidsEnv() {
    const char* root = std::getenv("CREEKDB_CONDA_ROOT");
    const char* home = std::getenv("HOME");
    return (root && *root ? std::string(root) : std::string(home ? home : "") + "/miniforge3") + "/envs/creekdb-py";
}

// Runs an external baseline; its 'key value' lines. Failures are reported, not hidden.
static std::map<std::string, std::string> external(const Options& o, const std::string& envPython, const std::string& args, std::string* problem) {
    const std::string script = std::string(CREEKDB_SOURCE_DIR) + "/benchmark/temporal/py/sampling_ext.py";
    const std::string log = o.data + "/dbs/scratch/ext_" + std::to_string(getpid()) + ".txt";
    // cupy in the RAPIDS env wants the CUDA headers of its own toolkit.
    const std::string cmd = "TB_EXTERNAL_GPU_BYTES=" + std::to_string(o.externalGpuMemory) + " CUDA_PATH=" + rapidsEnv() + "/targets/x86_64-linux " + envPython + " -I " + script + " " + args + " > " + log + " 2>&1";
    int rc = std::system(cmd.c_str());
    std::map<std::string, std::string> kv;
    std::ifstream in(log);
    std::string tail;
    for (std::string line; std::getline(in, line);) {
        tail = line;
        auto sp = line.find(' ');
        if (sp != std::string::npos) {
            kv[line.substr(0, sp)] = line.substr(sp + 1);
        }
    }
    if (rc != 0 && problem) {
        *problem = "exit " + std::to_string(rc) + ": " + tail.substr(0, 300);
    }
    std::remove(log.c_str());
    return kv;
}

static std::string pyTbench(const Options& o) { return o.data + "/envs/tbench-py/bin/python"; }
static std::string pyRapids() { return rapidsEnv() + "/bin/python"; }
static double num(const std::map<std::string, std::string>& kv, const std::string& k) {
    auto it = kv.find(k);
    return it == kv.end() ? -1 : std::atof(it->second.c_str());
}

// Endpoints of consecutive events of the stream at their time, from the middle of the stream on: what a
// TGN-style training loop asks for, batch after batch.
static std::vector<cost::Seed> chronologicalSeeds(const cost::Graph& g, size_t n) {
    std::vector<cost::Seed> s;
    s.reserve(n);
    const size_t m = g.st.size();
    size_t i = m / 2;
    if (i + n / 2 >= m) {
        i = n / 2 >= m ? 0 : m - n / 2 - 1;
    }
    for (; s.size() + 1 < n + 1 && i < m; i++) {
        s.push_back(cost::Seed{g.ssrc[i], g.st[i], 0});
        s.push_back(cost::Seed{g.sdst[i], g.st[i], 0});
    }
    s.resize(std::min(s.size(), n));
    return s;
}

int bm22(const Options& o) {
    Report rep(o, "bm22");
    const bool final = o.phase == "final";
    struct DS {
        std::string name, dir;
    };
    std::vector<DS> sets{{"tgbl-wiki", o.data + "/tgb/wiki"}};
    if (!o.quick) {
        sets.push_back({"tgbl-review", o.data + "/tgb/review"});
        if (fileExists(o.data + "/tgb/coin/edge.csv")) {
            sets.push_back({"tgbl-coin", o.data + "/tgb/coin"});
        }
        // A synthetic graph whose times fit TGL's float32 exactly: span 2^24.
        const std::string synth = final ? "synth_v1M_span2e24" : "synth_v100k_span2e24";
        const std::string synthDir = synthGraph(o, synth, std::string("--vertices ") + (final ? "1000000" : "100000") + " --degree 10 --skew 0.8 --dst-skew 0.8 --span 16777216");
        sets.push_back({synth, synthDir});
        // The same without parallel edges: where cuGraph's temporal sampling and the definition agree.
        const std::string simple = dataDir(o, synth + "_simple");
        if (!fileExists(simple + "/edge.csv")) {
            creekdb::check::makeDirectories(simple);
            const std::string cmd = "awk -F, 'NR==1 || !seen[$1\",\"$2]++' " + synthDir + "/edge.csv > " + simple + "/edge.csv && cp " + synthDir + "/node.csv " + simple + "/node.csv";
            if (std::system(cmd.c_str()) != 0) {
                throw std::runtime_error("cannot make " + simple);
            }
        }
        sets.push_back({synth + "_simple", simple});
    }
    const std::string tmp = o.data + "/dbs/scratch/bm22_" + std::to_string(getpid());
    creekdb::check::makeDirectories(tmp);
    for (const auto& ds : sets) {
        if (!o.filter.empty() && ds.name.find(o.filter) == std::string::npos) {
            continue;
        }
        cost::EdgeList e = cost::readEdges(ds.dir + "/edge.csv");
        {
            std::ifstream nodes(ds.dir + "/node.csv");
            int64_t lines = -1;
            for (std::string s; std::getline(nodes, s);) {
                lines++;
            }
            e.n = std::max(e.n, lines);
        }
        cost::Graph g = cost::buildGraph(e);
        Engine engine(o);
        for (const auto& s : edgeTableOurs(ds.dir)) {
            engine.run(s, true);
        }
        std::vector<int> sizes = final ? std::vector<int>{1200, 19200, 307200} : std::vector<int>{1200, 19200};
        for (int N : sizes) {
            auto seeds = chronologicalSeeds(g, static_cast<size_t>(N));
            const std::string file = writeSeeds(tmp + "/s.csv", seeds, "");
            for (const auto& fans : std::vector<std::vector<int32_t>>{{10}, {10, 10}}) {
                std::string fanText, fanArg = "[";
                for (size_t i = 0; i < fans.size(); i++) {
                    fanText += (i ? "," : "") + std::to_string(fans[i]);
                    fanArg += (i ? "," : "") + std::to_string(fans[i]);
                }
                fanArg += "]";
                // --- Against TGL. fan [10]: its TGN config (recent, one layer); ours LAST, IN, BWD, exact against COST.
                // fan [10,10]: its TGAT config (uniform, the edge's time carries over); ours UNIFORM, IN, BWD. Its 2-layer
                // recent path dereferences an unset pointer (sampler_core.cpp, sample_layer), so it has no such config.
                {
                    const bool recent = fans.size() == 1;
                    const std::string caseName = (recent ? "recent_fan" : "uniform_bwd_fan") + fanText;
                    std::vector<cost::Check> want(seeds.size());
                    rep.begin();
                    const double t0 = nowMs();
                    int64_t rowsCost = 0;
                    if (recent) {
                        for (size_t q = 0; q < seeds.size(); q++) {
                            want[q] = cost::sampleRecent(g, seeds[q], fans);
                            rowsCost += want[q].rows;
                        }
                        const double costMs = nowMs() - t0;
                        Line cl;
                        cl.row = "BM-22";
                        cl.experiment = "recent";
                        cl.dataset = ds.name;
                        cl.caseName = caseName;
                        cl.n = N;
                        cl.rows = rowsCost;
                        cl.system = "cost_single_thread";
                        cl.verdict = "baseline";
                        cl.ms = stats({costMs});
                        cl.qps = static_cast<double>(rowsCost) / (costMs / 1000);
                        cl.note = "qps column = samples/s";
                        rep.add(cl);
                    }
                    Line ol;
                    ol.row = "BM-22";
                    ol.experiment = recent ? "recent" : "uniform_bwd";
                    ol.dataset = ds.name;
                    ol.caseName = caseName;
                    ol.n = N;
                    ol.system = "ours_batch";
                    const std::string agg = recent ? " RETURN q, count(*), sum(t), sum(layer), sum(nbr.id)" : " RETURN layer, count(*)";
                    const std::string text = "CALL T_SAMPLE_RECENT('E', seeds := '" + file + "', fanouts := " + fanArg + ", dir := 'IN'" +
                                             (recent ? std::string() : std::string(", policy := 'UNIFORM', rng_seed := 42")) + ")" + agg;
                    rep.begin();
                    ResultTable r = engine.table(text);
                    int64_t rows = 0;
                    if (!r.ok) {
                        ol.verdict = "failed: " + r.errorMessage.substr(0, 300);
                    } else {
                        std::string diff;
                        if (recent) {
                            auto got = checksOf(r, seeds.size());
                            rows = rowsCost;
                            ol.verdict = compareChecks(want, got, true, &diff) ? "verified" : "MISMATCH " + diff;
                        } else {
                            for (const auto& row : r.rows) {
                                rows += cellInt(row[1]);
                            }
                            ol.verdict = "verified: draws differ by design; layer-1 rows per the definition checked in tests (TS-T05)";
                        }
                        if (ol.verdict.rfind("MISMATCH", 0) == 0) {
                            ledgerMismatch(o, "BM-22 recent", text, ds.name, diff, "");
                        } else {
                            std::vector<double> ts;
                            for (int i = 0; i < (final ? 12 : 4); i++) {
                                OurRun x = engine.run(text);
                                if (i >= 2 && x.ok) {
                                    ts.push_back(x.wallMs);
                                }
                            }
                            ol.ms = stats(ts);
                            ol.rows = rows;
                            ol.qps = static_cast<double>(rows) / (ol.ms.median / 1000);
                            ol.note = "one call for all roots; qps column = samples/s; wall incl. seeds file and aggregate to host";
                        }
                    }
                    rep.add(ol);
                    // Ours in the loop TGL runs: one call per batch of 1200 roots.
                    if (recent && ol.ms.median > 0) {
                        Line pb = ol;
                        pb.system = "ours_per_batch_1200";
                        std::vector<std::string> texts;
                        for (size_t b = 0, idx = 0; b < seeds.size(); b += 1200, idx++) {
                            std::vector<cost::Seed> part(seeds.begin() + static_cast<long>(b), seeds.begin() + static_cast<long>(std::min(seeds.size(), b + 1200)));
                            const std::string f = writeSeeds(tmp + "/b" + std::to_string(idx) + ".csv", part, "");
                            texts.push_back("CALL T_SAMPLE_RECENT('E', seeds := '" + f + "', fanouts := " + fanArg + ", dir := 'IN')" + agg);
                        }
                        rep.begin();
                        std::vector<double> tot;
                        for (int run = 0; run < 3; run++) {
                            double sum = 0;
                            for (const auto& t : texts) {
                                OurRun x = engine.run(t);
                                sum += x.wallMs;
                            }
                            tot.push_back(sum);
                        }
                        pb.ms = stats(tot);
                        pb.qps = static_cast<double>(rows) / (pb.ms.median / 1000);
                        pb.note = std::to_string(texts.size()) + " calls; qps column = samples/s";
                        rep.add(pb);
                    }
                    std::string problem;
                    rep.begin();
                    auto kv = external(o, pyTbench(o), "tgl " + ds.dir + "/edge.csv " + file + " " + fanText + " 32 " + std::to_string(final ? 8 : 2) + " " + o.data + "/build/tgl_sampler " + (recent ? "recent" : "uniform") + " 1200", &problem);
                    Line tl = ol;
                    tl.system = "tgl_parallel_sampler_32t";
                    tl.note = "";
                    if (!problem.empty()) {
                        tl.verdict = "failed: " + problem;
                        tl.ms = Stats{};
                        tl.qps = -1;
                    } else {
                        tl.ms = stats({num(kv, "median_ms")});
                        tl.rows = static_cast<int64_t>(num(kv, "rows"));
                        tl.qps = static_cast<double>(tl.rows) / (tl.ms.median / 1000);
                        if (recent) {
                            const bool own = num(kv, "rows") == num(kv, "rows_by_its_definition") && num(kv, "sum_eid") == num(kv, "sum_eid_by_its_definition");
                            tl.verdict = own ? "verified: equals its own definition" : "not verified: " + kv["rows"] + " rows vs " + kv["rows_by_its_definition"] + " by its own definition (its time pointers move with later roots of the same batch)";
                            tl.note = "its definition never returns a segment's first edge (k > s_search) and reads times as float32: " + kv["rows"] + " rows vs " + std::to_string(rowsCost) + " in the last-k definition. ";
                        } else {
                            tl.verdict = "not verified: random draws; rows " + kv["rows"];
                        }
                        tl.note += "Batches of 1200 roots, 32 threads; qps column = samples/s on its own rows; time span " + kv["time_span"] + ", float32 exact " + kv["float32_exact"];
                    }
                    rep.add(tl);
                }
                // --- Uniform sampling forward in time (cuGraph's temporal sampling; our UNIFORM_NR, OUT, FWD).
                {
                    const std::string caseName = "uniform_fwd_fan" + fanText;
                    // cuGraph's 'strictly_decreasing' walk starts at +infinity, not at a given time (its docs), so the two
                    // systems line up going forward. Rows of the first layer are determined: min(fanout, edges after t0).
                    int64_t wantFirst = 0;
                    const int64_t* ts = g.out.t.data();
                    for (const auto& s : seeds) {
                        const auto v = static_cast<size_t>(s.v);
                        const int64_t cand = g.out.off[v + 1] - (std::upper_bound(ts + g.out.off[v], ts + g.out.off[v + 1], s.t0) - ts);
                        wantFirst += std::min<int64_t>(cand, fans[0]);
                    }
                    Line ol;
                    ol.row = "BM-22";
                    ol.experiment = "uniform_fwd";
                    ol.dataset = ds.name;
                    ol.caseName = caseName;
                    ol.n = N;
                    ol.system = "ours_batch";
                    const std::string text = "CALL T_SAMPLE_RECENT('E', seeds := '" + file + "', fanouts := " + fanArg +
                                             ", dir := 'OUT', mode := 'FWD', policy := 'UNIFORM_NR', rng_seed := 42) RETURN layer, count(*)";
                    rep.begin();
                    ResultTable r = engine.table(text);
                    int64_t firstRows = 0, allRows = 0;
                    if (r.ok) {
                        for (const auto& row : r.rows) {
                            allRows += cellInt(row[1]);
                            if (cellInt(row[0]) == 1) {
                                firstRows = cellInt(row[1]);
                            }
                        }
                    }
                    ol.rows = allRows;
                    if (!r.ok) {
                        ol.verdict = "failed: " + r.errorMessage.substr(0, 300);
                    } else if (firstRows != wantFirst) {
                        ol.verdict = "MISMATCH first layer rows " + std::to_string(firstRows) + " vs " + std::to_string(wantFirst);
                        ledgerMismatch(o, "BM-22 uniform", text, ds.name, ol.verdict, "");
                    } else {
                        ol.verdict = "verified: first layer rows equal definition; random draws differ by design";
                        std::vector<double> times;
                        for (int i = 0; i < (final ? 12 : 4); i++) {
                            OurRun x = engine.run(text);
                            if (i >= 2 && x.ok) {
                                times.push_back(x.wallMs);
                            }
                        }
                        ol.ms = stats(times);
                        ol.qps = static_cast<double>(allRows) / (ol.ms.median / 1000);
                        ol.note = "qps column = samples/s";
                    }
                    rep.add(ol);
                    std::string problem;
                    rep.begin();
                    auto kv = external(o, pyRapids(), "cugraph " + ds.dir + "/edge.csv " + file + " " + fanText + " " + std::to_string(final ? 8 : 2) + " random", &problem);
                    Line cg = ol;
                    cg.system = "cugraph_temporal_sample";
                    if (!problem.empty()) {
                        cg.verdict = "failed: " + problem;
                    } else {
                        cg.ms = stats({num(kv, "median_ms")});
                        cg.rows = static_cast<int64_t>(num(kv, "rows"));
                        cg.qps = cg.rows > 0 ? static_cast<double>(cg.rows) / (cg.ms.median / 1000) : -1;
                        const int64_t hop0 = static_cast<int64_t>(num(kv, "rows_hop0"));
                        const bool timesOk = num(kv, "first_hop_time_violations") == 0;
                        cg.verdict = hop0 == wantFirst && timesOk ? "verified: first hop rows equal definition, all later than the seed's time" :
                                     hop0 <= wantFirst && timesOk ? "verified: first hop later than the seed's time; " + std::to_string(hop0) + " rows vs " + std::to_string(wantFirst) + " (disjoint sampling drops repeated destinations)" :
                                                                    "not comparable: first hop rows " + std::to_string(hop0) + " vs definition " + std::to_string(wantFirst) + ", time violations " + kv["first_hop_time_violations"];
                        cg.note = "samples/s on its own rows; graph build " + kv["build_ms"] + " ms not counted (ours: T-CSR cached too)";
                    }
                    rep.add(cg);
                }
                // --- Deterministic against cuGraph: the last k edges forward in time (cuGraph neighbor_selection 'last', ours
                // LAST with mode FWD). Exact on a graph without parallel edges; with them its disjoint sampling keeps one edge
                // per destination and reports times out of the window.
                if (fans.size() == 1) {
                    const std::string caseName = "last_fwd_fan" + fanText;
                    std::vector<cost::Check> want(seeds.size());
                    cost::Check all;
                    for (size_t q = 0; q < seeds.size(); q++) {
                        want[q] = cost::lastForward(g, seeds[q], fans[0]);
                        all.rows += want[q].rows;
                        all.sumTime += want[q].sumTime;
                        all.sumNode += want[q].sumNode;
                    }
                    Line ol;
                    ol.row = "BM-22";
                    ol.experiment = "last_fwd";
                    ol.dataset = ds.name;
                    ol.caseName = caseName;
                    ol.n = N;
                    ol.rows = all.rows;
                    ol.system = "ours_batch";
                    const std::string text = "CALL T_SAMPLE_RECENT('E', seeds := '" + file + "', fanouts := " + fanArg + ", dir := 'OUT', mode := 'FWD') RETURN q, count(*), sum(t), sum(layer), sum(nbr.id)";
                    rep.begin();
                    ResultTable r = engine.table(text);
                    if (!r.ok) {
                        ol.verdict = "failed: " + r.errorMessage.substr(0, 300);
                    } else {
                        std::string diff;
                        if (compareChecks(want, checksOf(r, seeds.size()), true, &diff)) {
                            ol.verdict = "verified";
                            std::vector<double> ts;
                            for (int i = 0; i < (final ? 12 : 4); i++) {
                                OurRun x = engine.run(text);
                                if (i >= 2 && x.ok) {
                                    ts.push_back(x.wallMs);
                                }
                            }
                            ol.ms = stats(ts);
                            ol.qps = static_cast<double>(all.rows) / (ol.ms.median / 1000);
                            ol.note = "qps column = samples/s";
                        } else {
                            ol.verdict = "MISMATCH " + diff;
                            ledgerMismatch(o, "BM-22 last forward", text, ds.name, diff, "");
                        }
                    }
                    rep.add(ol);
                    std::string problem;
                    rep.begin();
                    auto kv = external(o, pyRapids(), "cugraph " + ds.dir + "/edge.csv " + file + " " + fanText + " " + std::to_string(final ? 8 : 2) + " last", &problem);
                    Line cg = ol;
                    cg.system = "cugraph_temporal_sample";
                    cg.note = "";
                    if (!problem.empty()) {
                        cg.verdict = "failed: " + problem;
                        cg.ms = Stats{};
                        cg.qps = -1;
                    } else {
                        cg.ms = stats({num(kv, "median_ms")});
                        cg.rows = static_cast<int64_t>(num(kv, "rows"));
                        cg.qps = cg.rows > 0 ? static_cast<double>(cg.rows) / (cg.ms.median / 1000) : -1;
                        const bool same = static_cast<int64_t>(num(kv, "rows_hop0")) == all.rows && kv["first_hop_sum_time"] == std::to_string(all.sumTime) && kv["first_hop_sum_node"] == std::to_string(all.sumNode);
                        cg.verdict = same ? "verified: rows, sum of times, sum of neighbors equal the definition" :
                                            "not comparable: " + kv["rows_hop0"] + " rows vs " + std::to_string(all.rows) + ", time violations " + kv["first_hop_time_violations"] + " (parallel edges under its disjoint sampling)";
                        cg.note = "samples/s on its own rows";
                    }
                    rep.add(cg);
                }
            }
        }
    }
    creekdb::check::removeAll(tmp);
    return rep.mismatches();
}

// TGB's temporal neighbor sampling is LastNeighborLoader: an in-memory table of the last `size`
// neighbors, updated as batches arrive (undirected). The same question in time: the graph holds each
// event in both directions with its position in the stream as time, and query (v, b) reads the last
// `size` edges with position < b.
static std::string bidirectional(const Options& o, const std::string& name, const std::string& dir) {
    const std::string out = o.data + "/tgb/" + name + "_bi";
    if (!fileExists(out + "/edge.csv")) {
        creekdb::check::makeDirectories(out);
        std::ifstream in(dir + "/edge.csv");
        std::ofstream g(out + "/edge.csv");
        std::string line;
        std::getline(in, line);
        g << "from,to,ts\n";
        int64_t i = 0;
        while (std::getline(in, line)) {
            std::istringstream ss(line);
            std::string a, b;
            std::getline(ss, a, ',');
            std::getline(ss, b, ',');
            g << a << "," << b << "," << i << "\n" << b << "," << a << "," << i << "\n";
            i++;
        }
        std::filesystem::copy_file(dir + "/node.csv", out + "/node.csv", std::filesystem::copy_options::overwrite_existing);
    }
    return out;
}

int bmT07(const Options& o) {
    Report rep(o, "t07");
    const bool final = o.phase == "final";
    const std::string tmp = o.data + "/dbs/scratch/t07_" + std::to_string(getpid());
    creekdb::check::makeDirectories(tmp);
    for (const std::string name : {std::string("wiki"), std::string("review"), std::string("coin"), std::string("comment")}) {
        if ((o.quick && name != "wiki") || !fileExists(o.data + "/tgb/" + name + "/edge.csv")) {
            continue;
        }
        const std::string dir = o.data + "/tgb/" + name;
        const std::string ds = "tgbl-" + name;
        // --- LastNeighborLoader.
        {
            const std::string bi = bidirectional(o, name, dir);
            const int size = 10, batch = 200;
            const int maxb = name == "wiki" ? 1000 : (final ? 2000 : 200);
            const std::string qfile = tmp + "/loader.csv";
            std::string problem;
            rep.begin();
            auto kv = external(o, pyTbench(o), "tgb-loader " + dir + "/edge.csv " + qfile + " " + std::to_string(size) + " " + std::to_string(batch) + " " + std::to_string(maxb), &problem);
            Line l;
            l.row = "BM-T07";
            l.experiment = "neighbor_sampling";
            l.dataset = ds;
            l.caseName = "last_neighbors_size" + std::to_string(size);
            l.system = "tgb_last_neighbor_loader";
            if (!problem.empty()) {
                l.verdict = "failed: " + problem;
                rep.add(l);
            } else {
                const int64_t queries = static_cast<int64_t>(num(kv, "queries"));
                l.n = queries;
                l.rows = static_cast<int64_t>(num(kv, "rows"));
                l.verdict = "baseline";
                l.ms = stats({num(kv, "query_ms")});
                l.qps = static_cast<double>(queries) / (l.ms.median / 1000);
                l.note = "official PyG / TGB loader on CPU, batches of " + std::to_string(batch) + "; query time only, its inserts took " + kv["insert_ms"] + " ms more; answers taken with one-at-a-time inserts (batch inserts lose neighbors of nodes with more than size interactions in a batch); qps = node queries/s";
                rep.add(l);
                // Ours on the same queries, in one call and per stream batch.
                Engine e(o);
                for (const auto& s : edgeTableOurs(bi)) {
                    e.run(s, true);
                }
                // Read the queries the loader answered: (v, b, rows, sum nbr). The stream position is t0.
                std::ifstream in(qfile);
                std::string line;
                std::getline(in, line);
                std::vector<cost::Seed> seeds;
                std::vector<std::pair<int64_t, int64_t>> answers;
                while (std::getline(in, line)) {
                    std::istringstream ss(line);
                    std::string a, b, c, d;
                    std::getline(ss, a, ',');
                    std::getline(ss, b, ',');
                    std::getline(ss, c, ',');
                    std::getline(ss, d, ',');
                    seeds.push_back(cost::Seed{std::stoi(a), std::stoll(b), 0});
                    answers.emplace_back(std::stoll(c), std::stoll(d));
                }
                const std::string file = writeSeeds(tmp + "/s.csv", seeds, "");
                const std::string text = "CALL T_SAMPLE_RECENT('E', seeds := '" + file + "', fanouts := [" + std::to_string(size) + "], dir := 'IN') RETURN q, count(*), sum(nbr.id)";
                Line ol = l;
                ol.system = "ours_batch";
                rep.begin();
                ResultTable r = e.table(text);
                if (!r.ok) {
                    ol.verdict = "failed: " + r.errorMessage.substr(0, 300);
                } else {
                    std::vector<std::pair<int64_t, int64_t>> got(seeds.size(), {0, 0});
                    for (const auto& row : r.rows) {
                        got[static_cast<size_t>(cellInt(row[0]))] = {cellInt(row[1]), cellInt(row[2])};
                    }
                    ol.verdict = "verified";
                    for (size_t i = 0; i < seeds.size(); i++) {
                        if (got[i] != answers[i]) {
                            ol.verdict = "MISMATCH q=" + std::to_string(i) + " (" + std::to_string(got[i].first) + "," + std::to_string(got[i].second) + ") vs official (" + std::to_string(answers[i].first) + "," + std::to_string(answers[i].second) + ")";
                            ledgerMismatch(o, "BM-T07 loader " + ds, text.substr(0, 400), ds, ol.verdict, "");
                            break;
                        }
                    }
                    if (ol.verdict == "verified") {
                        std::vector<double> ts;
                        for (int i = 0; i < (final ? 12 : 4); i++) {
                            OurRun x = e.run(text);
                            if (i >= 2 && x.ok) {
                                ts.push_back(x.wallMs);
                            }
                        }
                        ol.ms = stats(ts);
                        ol.qps = static_cast<double>(seeds.size()) / (ol.ms.median / 1000);
                        ol.note = "all queries in one call; qps = node queries/s; streaming by the loader is not the same access pattern";
                    }
                }
                rep.add(ol);
            }
        }
        // --- Negative sampling: TGB's generator and ours on the same positives. The draws differ by design; what the
        // protocol determines is checked per query against the graph, and the totals against the official output.
        {
            Engine e(o);
            for (const auto& s : edgeTableOurs(dir)) {
                e.run(s, true);
            }
            cost::EdgeList el = cost::readEdges(dir + "/edge.csv");
            std::vector<size_t> byTime(static_cast<size_t>(el.m()));
            std::iota(byTime.begin(), byTime.end(), size_t{0});
            std::stable_sort(byTime.begin(), byTime.end(), [&](size_t a, size_t b) { return el.t[a] < el.t[b]; });
            const int k = name == "wiki" ? 999 : 100; // TGB's evaluation: 999 on tgbl-wiki, 100 on the larger sets
            // The official generator scans all destinations per positive: as many positives as it finishes in minutes.
            const int maxp = o.quick ? 200 : (!final ? 500 : name == "wiki" ? 23000 : name == "comment" ? 200 : 2000);
            for (const auto& [off, ours] : std::vector<std::pair<std::string, std::string>>{{"rnd", "TGB_RND"}, {"hist_rnd", "TGB_HIST_RND"}}) {
                const std::string file = tmp + "/neg.csv";
                std::string problem;
                rep.begin();
                auto kv = external(o, pyTbench(o), "tgb-neg " + dir + "/edge.csv " + off + " " + std::to_string(k) + " " + std::to_string(maxp) + " " + file, &problem);
                Line l;
                l.row = "BM-T07";
                l.experiment = "negative_sampling";
                l.dataset = ds;
                l.caseName = off + "_k" + std::to_string(k);
                l.system = "tgb_negative_generator";
                if (!problem.empty()) {
                    l.verdict = "failed: " + problem;
                    rep.add(l);
                    continue;
                }
                const int64_t positives = static_cast<int64_t>(num(kv, "positives"));
                l.n = positives;
                l.rows = static_cast<int64_t>(num(kv, "negatives_count"));
                l.verdict = "baseline";
                l.ms = stats({num(kv, "total_ms")});
                l.qps = static_cast<double>(positives) / (l.ms.median / 1000);
                l.note = "official generator, one process, numpy; destination range [" + kv["first_dst"] + ", " + kv["last_dst"] + "]; " + kv["historical_count"] + " negatives the source saw in training; qps = positives/s";
                rep.add(l);
                // Read the positives back.
                std::vector<std::array<int64_t, 3>> pos;
                int64_t split = 0;
                {
                    std::ifstream in(file);
                    std::string line;
                    std::getline(in, line);
                    while (std::getline(in, line)) {
                        std::istringstream ss(line);
                        std::string a, b, c, d, f;
                        std::getline(ss, a, ',');
                        std::getline(ss, b, ',');
                        std::getline(ss, c, ',');
                        std::getline(ss, d, ',');
                        std::getline(ss, f, ',');
                        pos.push_back({std::stoll(a), std::stoll(b), std::stoll(c)});
                        split = std::stoll(f);
                    }
                }
                std::unordered_map<int64_t, std::set<int64_t>> seenBy;
                std::map<std::pair<int64_t, int64_t>, std::set<int64_t>> atInstant;
                std::set<int64_t> wanted;
                for (const auto& p : pos) {
                    wanted.insert(p[0]);
                }
                for (int64_t i = 0; i < el.m(); i++) {
                    const auto u = static_cast<size_t>(i);
                    if (!wanted.count(el.src[u])) {
                        continue;
                    }
                    if (el.t[u] < split) {
                        seenBy[el.src[u]].insert(el.dst[u]);
                    }
                    atInstant[{el.src[u], el.t[u]}].insert(el.dst[u]);
                }
                const std::string args = "seeds := '" + file + "', kind := '" + ours + "', k := " + std::to_string(k) + ", first_dst := " + kv["first_dst"] + ", last_dst := " + kv["last_dst"];
                const std::string rowsText = "CALL T_NEGATIVE_SAMPLES('E', " + args + ") WHERE q < 2000 RETURN q, neg.id";
                const std::string text = "CALL T_NEGATIVE_SAMPLES('E', " + args + ") RETURN q, count(*), sum(neg.id)";
                Line ol = l;
                ol.system = "ours_batch";
                rep.begin();
                ResultTable r = e.table(rowsText);
                if (!r.ok) {
                    ol.verdict = "failed: " + r.errorMessage.substr(0, 300);
                    rep.add(ol);
                    continue;
                }
                // Per query, on at most 2000 queries: in the range, distinct, nothing forbidden; hist_rnd: as many seen ones
                // as the protocol takes. Totals over all queries: the same counts as the official output.
                const int64_t first = std::stoll(kv["first_dst"]), last = std::stoll(kv["last_dst"]);
                const auto histCap = static_cast<int64_t>(k * 0.5);
                std::map<int64_t, std::vector<int64_t>> byQ;
                for (const auto& row : r.rows) {
                    byQ[cellInt(row[0])].push_back(cellInt(row[1]));
                }
                std::string bad;
                const size_t limit = std::min<size_t>(pos.size(), 2000);
                for (size_t q = 0; q < limit && bad.empty(); q++) {
                    const auto& got = byQ[static_cast<int64_t>(q)];
                    const std::set<int64_t> uniq(got.begin(), got.end());
                    const auto& forbid = atInstant[{pos[q][0], pos[q][1]}];
                    const auto& seen = seenBy[pos[q][0]];
                    int64_t numSeen = 0, usableSeen = 0;
                    for (int64_t x : seen) {
                        usableSeen += forbid.count(x) || x == pos[q][2] ? 0 : 1;
                    }
                    for (int64_t x : got) {
                        numSeen += seen.count(x) ? 1 : 0;
                        const bool forbidden = forbid.count(x) || x == pos[q][2];
                        const bool outside = x < first || x > last;
                        if (forbidden || (outside && !seen.count(x))) {
                            bad = "q=" + std::to_string(q) + " neg " + std::to_string(x) + (forbidden ? " forbidden" : " outside the range");
                        }
                    }
                    if (uniq.size() != got.size()) {
                        bad = "q=" + std::to_string(q) + " has repeats";
                    } else if (off == "hist_rnd" && numSeen != std::min(histCap, usableSeen)) {
                        bad = "q=" + std::to_string(q) + ": " + std::to_string(numSeen) + " seen negatives, the protocol takes " + std::to_string(std::min(histCap, usableSeen));
                    }
                }
                std::vector<double> ts;
                int64_t totalNeg = 0;
                if (bad.empty()) {
                    ResultTable all = e.table(text);
                    for (const auto& row : all.rows) {
                        totalNeg += cellInt(row[1]);
                    }
                    if (std::abs(totalNeg - l.rows) > l.rows / 2000) {
                        bad = "total negatives " + std::to_string(totalNeg) + " vs official " + std::to_string(l.rows);
                    }
                }
                if (!bad.empty()) {
                    ol.verdict = "MISMATCH " + bad;
                    ledgerMismatch(o, "BM-T07 negatives " + ds, rowsText, ds, bad, "");
                } else {
                    for (int i = 0; i < (final ? 12 : 4); i++) {
                        OurRun x = e.run(text);
                        if (i >= 2 && x.ok) {
                            ts.push_back(x.wallMs);
                        }
                    }
                    ol.ms = stats(ts);
                    ol.rows = totalNeg;
                    ol.qps = static_cast<double>(positives) / (ol.ms.median / 1000);
                    ol.verdict = "verified: protocol constraints per query (" + std::to_string(limit) + " queries), total negatives against the official output";
                    ol.note = "same positives, one batch; qps = positives/s";
                    if (final && ol.ms.median > l.ms.median) {
                        ledgerSlower(o, "BM-T07 negatives " + ds + " " + off, text, ds, ol.ms.median, l.ms.median, profileText(e, text), "TGB NegativeEdgeGenerator");
                    }
                }
                rep.add(ol);
            }
        }
    }
    creekdb::check::removeAll(tmp);
    return rep.mismatches();
}

} // namespace tbench
