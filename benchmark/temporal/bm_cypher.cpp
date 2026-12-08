// The rows that pair a native temporal query with its plain-Cypher form on the reference: BM-T01
// (LDBC with time), BM-T08 (8760-instant snapshot sequence), and the query files of BM-T02 / BM-T03.
#include <algorithm>
#include <chrono>
#include <random>
#include <set>
#include <thread>
#include <cmath>
#include <ctime>
#include <filesystem>
#include <fstream>
#include <iostream>
#include <optional>
#include <regex>
#include <sstream>

#include "bm.h"
#include "process.h"

namespace fs = std::filesystem;

namespace tbench {

static std::string trim(const std::string& s) {
    size_t a = s.find_first_not_of(" \t\r");
    return a == std::string::npos ? "" : s.substr(a, s.find_last_not_of(" \t\r") - a + 1);
}

std::string timestampLiteral(int64_t secs) {
    std::time_t t = secs;
    std::tm tm;
    gmtime_r(&t, &tm);
    char buf[64];
    std::strftime(buf, sizeof(buf), "timestamp('%Y-%m-%d %H:%M:%S')", &tm);
    return buf;
}

int64_t epochOfDate(const std::string& date) {
    std::tm tm{};
    strptime(date.c_str(), "%Y-%m-%d", &tm);
    return timegm(&tm);
}

// @TIMES(YYYY-MM-DD,step seconds,count)
static std::string expandMacros(std::string s) {
    static const std::regex times(R"(@TIMES\(([0-9-]+),(\d+),(\d+)\))");
    std::smatch m;
    while (std::regex_search(s, m, times)) {
        const int64_t start = epochOfDate(m[1].str()), step = std::stoll(m[2].str()), count = std::stoll(m[3].str());
        std::string list = "[";
        for (int64_t i = 0; i < count; i++) {
            list += (i ? "," : "") + timestampLiteral(start + i * step);
        }
        s = m.prefix().str() + list + "]" + m.suffix().str();
    }
    static const std::regex at(R"(@AT\((\w+),([^@]*?\)|[\w.]+)\))");
    static const std::regex dur(R"(@DUR\((\w+),([^,]*?\)),([^,]*?\))\))");
    static const std::regex thr(R"(@THR\((\w+),([^,]*?\)),([^,]*?\))\))");
    s = std::regex_replace(s, at, "($1.vf <= $2 AND ($1.vt IS NULL OR $1.vt > $2))");
    s = std::regex_replace(s, dur, "($1.vf < $3 AND ($1.vt IS NULL OR $1.vt > $2))");
    s = std::regex_replace(s, thr, "($1.vf <= $2 AND ($1.vt IS NULL OR $1.vt >= $3))");
    return s;
}

std::vector<PairQuery> loadTq(const std::string& path) {
    std::ifstream in(path);
    if (!in) {
        throw std::runtime_error("cannot read " + path);
    }
    std::vector<PairQuery> out;
    std::map<std::string, std::string> defs;
    PairQuery cur;
    std::string* field = nullptr;
    auto flush = [&] {
        if (!cur.name.empty()) {
            for (auto& [k, v] : defs) {
                const std::string key = "${" + k + "}";
                for (std::string* s : {&cur.ours, &cur.ref}) {
                    size_t p;
                    while ((p = s->find(key)) != std::string::npos) {
                        s->replace(p, key.size(), v);
                    }
                }
            }
            cur.ours = expandMacros(cur.ours);
            cur.ref = expandMacros(cur.ref);
            out.push_back(cur);
        }
        cur = PairQuery{};
        field = nullptr;
    };
    for (std::string line; std::getline(in, line);) {
        const std::string t = trim(line);
        if (t.empty()) {
            flush();
        } else if (t[0] == '#' || t.rfind("dataset ", 0) == 0) {
            continue;
        } else if (t.rfind("define ", 0) == 0) {
            auto eq = t.find('=');
            defs[trim(t.substr(7, eq - 7))] = trim(t.substr(eq + 1));
        } else if (t.rfind("query ", 0) == 0) {
            std::istringstream ws(t.substr(6));
            ws >> cur.name;
            for (std::string w; ws >> w;) {
                if (w == "ordered") {
                    cur.ordered = true;
                } else {
                    cur.tag = w;
                }
            }
        } else if (t.rfind("ours:", 0) == 0) {
            cur.ours = trim(t.substr(5));
            field = &cur.ours;
        } else if (t.rfind("ref:", 0) == 0) {
            cur.ref = trim(t.substr(4));
            field = &cur.ref;
        } else if (field) {
            *field += " " + t;
        }
    }
    flush();
    return out;
}

PairOutcome runPair(const Options& o, Report& rep, const std::string& row, const std::string& dataset, const PairQuery& q,
    Engine& e, const std::string& refDb, int warm, int runs) {
    PairOutcome res;
    // Reference: warm runs and a PROFILE on all cores in one process, then a cold run in a fresh one.
    std::vector<std::string> script{"CALL threads=32"};
    for (int i = 0; i < warm + runs; i++) {
        script.push_back(q.ref);
    }
    script.push_back("PROFILE " + q.ref);
    rep.begin();
    creekdb::check::makeDirectories(o.data + "/dbs/scratch");
    KuzuShell shell(o.kuzu, o.data + "/dbs/scratch");
    auto refRun = shell.run(refDb, script, std::max(1800.0, o.budgetSeconds * 30), true, refMemoryArgs());
    std::vector<double> refTimes;
    std::optional<ResultTable> refAnswer;
    std::string verdict = refRun.problem;
    for (int i = 0; i < warm + runs && static_cast<size_t>(i + 1) < refRun.results.size(); i++) {
        auto& r = refRun.results[static_cast<size_t>(i + 1)];
        if (!r.ok) {
            verdict = "reference fails: " + r.errorMessage.substr(0, 300);
            break;
        }
        if (i == 0) {
            refAnswer = r;
        }
        if (i >= warm) {
            refTimes.push_back(r.compileMs + r.executeMs);
        }
    }
    Line rl;
    rl.row = row;
    rl.experiment = q.tag;
    rl.dataset = dataset;
    rl.caseName = q.name;
    rl.system = "ref_plain_where";
    rl.ms = stats(refTimes);
    rl.rows = refAnswer ? static_cast<int64_t>(refAnswer->rows.size()) : -1;
    rl.verdict = verdict.empty() ? "baseline" : verdict;
    rl.note = "all cores (CALL threads=32), warm, compile + execute";
    rep.add(rl);
    res.refMs = rl.ms.median;

    Line l = rl;
    l.system = "ours_native";
    l.note = "";
    rep.begin();
    if (!verdict.empty()) {
        l.verdict = "not verified: " + verdict.substr(0, 200);
        res.verdict = l.verdict;
    }
    ResultTable ansOurs = e.table(q.ours);
    if (!ansOurs.ok) {
        l.verdict = "failed: " + ansOurs.errorMessage.substr(0, 300);
        res.verdict = l.verdict;
        rep.add(l);
        return res;
    }
    if (verdict.empty()) {
        std::string diff;
        if (sameRows(refAnswer->rows, ansOurs.rows, q.ordered, &diff)) {
            l.verdict = "verified";
        } else {
            l.verdict = "MISMATCH " + std::to_string(ansOurs.rows.size()) + " rows vs " + std::to_string(refAnswer->rows.size());
            ledgerMismatch(o, row + " " + q.name, q.ours, dataset, l.verdict, diff);
            std::cerr << diff.substr(0, 800) << "\n";
        }
    }
    res.verdict = l.verdict;
    if (l.verdict == "verified") {
        std::vector<double> times, wall;
        for (int i = 0; i < warm + runs; i++) {
            OurRun r = e.run(q.ours);
            if (!r.ok) {
                l.verdict = "failed in timed run: " + r.error.substr(0, 200);
                break;
            }
            if (i >= warm) {
                times.push_back(r.engineMs);
                wall.push_back(r.wallMs);
            }
        }
        l.ms = stats(times);
        res.oursMs = l.ms.median;
        l.note = "compile + execute; wall incl. host copy " + fmt(stats(wall).median, 3) + " ms";
        if (o.phase == "final" && res.oursMs > 0 && res.refMs > 0 && res.oursMs > res.refMs) {
            std::string refProfile;
            ledgerSlower(o, row + " " + q.name, q.ours, dataset, res.oursMs, res.refMs, profileText(e, q.ours), refRun.rawOutput.substr(refRun.rawOutput.size() > 8000 ? refRun.rawOutput.size() - 8000 : 0));
        }
    }
    rep.add(l);
    return res;
}

std::vector<std::string> statementsOf(const std::string& path) {
    std::ifstream in(path);
    std::vector<std::string> out;
    for (std::string line; std::getline(in, line);) {
        std::string t = trim(line);
        if (!t.empty()) {
            if (t.back() == ';') {
                t.pop_back();
            }
            out.push_back(t);
        }
    }
    return out;
}

static std::vector<std::string> concat(std::vector<std::string> a, const std::vector<std::string>& b) {
    a.insert(a.end(), b.begin(), b.end());
    return a;
}

int bmT01(const Options& o) {
    Report rep(o, "t01");
    const std::string dir = o.data + "/ldbc/sf1";
    if (!creekdb::check::fileExists(dir + "/copy.cypher")) {
        throw std::runtime_error("run py/prep_ldbc.py first");
    }
    const auto copy = statementsOf(dir + "/copy.cypher");
    refLoad(o, "ref_ldbc_sf1_t", concat(statementsOf(dir + "/schema_ref.cypher"), copy));
    Engine e(o);
    double t0 = nowMs();
    for (const auto& s : concat(statementsOf(dir + "/schema_ours.cypher"), copy)) {
        e.run(s, true);
    }
    rep.note("BM-T01 ldbc-sf1-t: ours loads in " + fmt(nowMs() - t0, 0) + " ms (in memory); reference database " +
             run("du -sh " + refDbPath(o, "ref_ldbc_sf1_t") + " | cut -f1"));
    auto queries = loadTq(std::string(CREEKDB_SOURCE_DIR) + "/benchmark/queries/temporal/t01_ldbc.tq");
    const int warm = o.phase == "final" ? 3 : 1, runs = o.phase == "final" ? 10 : 2;
    for (const auto& q : queries) {
        if (!o.filter.empty() && q.name.find(o.filter) == std::string::npos) {
            continue;
        }
        PairQuery p = q;
        p.tag = q.name.rfind("ss_", 0) == 0 ? "snapshot_sequence" : (q.name.rfind("r_", 0) == 0 ? "range" : "snapshot");
        runPair(o, rep, "BM-T01", "ldbc-sf1-t", p, e, refDbPath(o, "ref_ldbc_sf1_t"), warm, runs);
    }
    refDrop(o, "ref_ldbc_sf1_t");
    return rep.mismatches();
}

// BM-T08: one batch of 8760 instants against one by one, on ours and on the reference.
struct SeqCase {
    std::string name, pattern, cond, aggs; // cond has $T where the instant goes
};

static std::string atInstant(std::string s, const std::string& t) {
    size_t p;
    while ((p = s.find("$T")) != std::string::npos) {
        s.replace(p, 2, t);
    }
    return s;
}

static void sequenceCase(const Options& o, Report& rep, const std::string& dataset, Engine& e, const std::string& refDb,
    const SeqCase& c, const std::vector<std::string>& times) {
    std::cerr << "BM-T08 " << dataset << " " << c.name << "\n";
    std::string list = "[";
    for (size_t i = 0; i < times.size(); i++) {
        list += (i ? "," : "") + times[i];
    }
    list += "]";
    const int64_t N = static_cast<int64_t>(times.size());
    const std::string batchText = "UNWIND " + list + " AS t " + c.pattern + " AT VALID TIME t RETURN t, " + c.aggs;
    auto oursAt = [&](const std::string& t) { return c.pattern + " AT VALID TIME " + t + " RETURN " + c.aggs; };
    auto refAt = [&](const std::string& t) { return c.pattern + " WHERE " + atInstant(c.cond, t) + " RETURN " + c.aggs; };
    Line base;
    base.row = "BM-T08";
    base.experiment = "snapshot_sequence";
    base.dataset = dataset;
    base.caseName = c.name;
    base.n = N;
    // Reference answers, one by one, on concurrent read-only shells: also the verification.
    std::vector<std::string> oneRef;
    for (const auto& t : times) {
        oneRef.push_back(refAt(t));
    }
    std::string tried;
    rep.begin();
    // The best split of the CPUs, tried on a pilot of the batch, then the whole batch on that split.
    std::pair<int, int> split{4, 2};
    if (o.phase == "final") {
        std::vector<std::string> pilot;
        for (size_t i = 0; i < oneRef.size() && pilot.size() < 512; i += std::max<size_t>(1, oneRef.size() / 512)) {
            pilot.push_back(oneRef[i]);
        }
        RefBatch p = refBest(o, refDb, pilot, 1800, &tried, {{1, 32}, {8, 4}, {16, 2}, {32, 1}});
        if (p.batchMs >= 0) {
            split = {p.procs, p.threads};
        }
    }
    RefBatch rb = refConcurrent(o, refDb, oneRef, split.first, split.second, 7200);
    Line rl = base;
    rl.system = "ref_one_by_one_concurrent";
    rl.verdict = rb.problem.empty() && rb.batchMs >= 0 ? "baseline" : "failed: " + rb.problem.substr(0, 200);
    rl.ms = stats({rb.batchMs});
    rl.qps = rb.batchMs > 0 ? static_cast<double>(N) / (rb.batchMs / 1000) : -1;
    rl.note = "split " + std::to_string(rb.procs) + "x" + std::to_string(rb.threads) + ", the best on a pilot of 512: " + tried + "; time = slowest process's compile + execute, second pass";
    rep.add(rl);
    // Ours in one statement.
    Line l = base;
    l.system = "ours_batch";
    rep.begin();
    ResultTable ans = e.table(batchText);
    if (!ans.ok) {
        l.verdict = "failed: " + ans.errorMessage.substr(0, 300);
        rep.add(l);
    } else {
        std::map<std::string, std::vector<Row>> mine;
        for (const auto& r : ans.rows) {
            mine[r[0].text].push_back(Row(r.begin() + 1, r.end()));
        }
        // The t column as ours prints it, in the order of the list.
        ResultTable order = e.table("UNWIND " + list + " AS t RETURN t");
        l.verdict = order.rows.size() == times.size() && rb.results.size() == times.size() ? "verified" : "not verified: no reference answers";
        for (size_t i = 0; i < times.size() && l.verdict == "verified"; i++) {
            const auto it = mine.find(order.rows[i][0].text);
            const std::vector<Row> got = it == mine.end() ? std::vector<Row>{} : it->second;
            const std::vector<Row>& want = rb.results[i].rows;
            // A count on no rows: one row 0 one by one, no row with the instant grouped.
            if (got.empty() && want.size() == 1 && !want[0].empty() && want[0][0].text == "0") {
                continue;
            }
            std::string diff;
            if (!rb.results[i].ok || !sameRows(want, got, false, &diff)) {
                l.verdict = "MISMATCH at " + times[i];
                ledgerMismatch(o, "BM-T08 " + c.name, batchText.substr(0, 1000), dataset, l.verdict, diff);
                std::cerr << diff.substr(0, 400) << "\n";
            }
        }
        l.rows = static_cast<int64_t>(ans.rows.size());
        if (l.verdict == "verified") {
            std::vector<double> ts;
            for (int i = 0; i < (o.phase == "final" ? 8 : 3); i++) {
                OurRun r = e.run(batchText);
                if (i >= 1 && r.ok) {
                    ts.push_back(r.engineMs);
                }
            }
            l.ms = stats(ts);
            l.qps = l.ms.median > 0 ? static_cast<double>(N) / (l.ms.median / 1000) : -1;
            l.note = "one statement, compile + execute";
        }
        rep.add(l);
    }
    if (o.phase == "final" && l.ms.median > 0 && rb.batchMs > 0 && l.ms.median > rb.batchMs) {
        ledgerSlower(o, "BM-T08 " + c.name, batchText.substr(0, 2000), dataset, l.ms.median, rb.batchMs, profileText(e, batchText), "reference one by one, concurrent");
    }
    // Ours one by one: each instant its own statement, until the budget ends.
    {
        Line s = base;
        s.system = "ours_one_by_one";
        s.verdict = "verified";
        std::vector<double> lat;
        rep.begin();
        const double start = nowMs();
        int64_t done = 0;
        for (size_t i = 0; i < times.size() && (nowMs() - start) < o.budgetSeconds * 1000; i++) {
            ResultTable r = e.table(oursAt(times[i]));
            if (!r.ok) {
                s.verdict = "failed: " + r.errorMessage.substr(0, 200);
                break;
            }
            if (rb.results.size() == times.size()) {
                std::string diff;
                if (!sameRows(rb.results[i].rows, r.rows, false, &diff)) {
                    s.verdict = "MISMATCH at " + times[i];
                    ledgerMismatch(o, "BM-T08 " + c.name + " one by one", oursAt(times[i]), dataset, s.verdict, diff);
                    break;
                }
            }
            if (i >= 3) {
                lat.push_back(r.compileMs + r.executeMs);
            }
            done++;
        }
        s.ms = stats(lat);
        double total = 0;
        for (double x : lat) {
            total += x;
        }
        s.qps = total > 0 ? static_cast<double>(lat.size()) / (total / 1000) : -1;
        s.note = std::to_string(done) + " of " + std::to_string(N) + " instants within the budget, each verified; times are per instant; qps from their sum";
        rep.add(s);
    }
    // The reference's best single statement: UNWIND + WHERE.
    {
        Line u = base;
        u.system = "ref_unwind_statement";
        const std::string text = "UNWIND " + list + " AS t " + c.pattern + " WHERE " + atInstant(c.cond, "t") + " RETURN t, " + c.aggs;
        KuzuShell shell(o.kuzu, o.data + "/dbs/scratch");
        rep.begin();
        auto r = shell.run(refDb, {"CALL threads=32", text, text}, std::max(120.0, o.budgetSeconds * 4), true, refMemoryArgs());
        if (r.results.size() >= 3 && r.results[2].ok) {
            u.verdict = "baseline";
            u.ms = stats({r.results[2].compileMs + r.results[2].executeMs});
            u.qps = u.ms.median > 0 ? static_cast<double>(N) / (u.ms.median / 1000) : -1;
            u.note = "one statement on all cores, second run";
        } else {
            u.verdict = "failed or over the limit: " + (r.results.size() >= 2 && !r.results[1].ok ? r.results[1].errorMessage.substr(0, 200) : r.problem.substr(0, 200));
        }
        rep.add(u);
    }
}

int bmT08(const Options& o) {
    Report rep(o, "t08");
    const bool final = o.phase == "final";
    const int count = o.quick ? 240 : 8760;
    {
        // Valid-time interactions over one year; instants hourly.
        const int64_t vertices = final ? 1'000'000 : 100'000;
        const int64_t span = 31'536'000;
        const std::string name = "valid_v" + std::to_string(vertices);
        const std::string dir = synthGraph(o, name, "--vertices " + std::to_string(vertices) + " --degree 10 --skew 0.8 --dst-skew 0.8 --span " + std::to_string(span) + " --valid 2592000");
        refLoad(o, "ref_" + name, {"CREATE NODE TABLE V(id INT64 PRIMARY KEY)",
            "CREATE REL TABLE K(FROM V TO V, ts INT64, vf INT64, vt INT64)",
            "COPY V FROM '" + dir + "/node.csv' (HEADER=true)", "COPY K FROM '" + dir + "/edge.csv' (HEADER=true)"});
        Engine e(o);
        for (const auto& s : {std::string("CREATE NODE TABLE V(id INT64 PRIMARY KEY)"),
                 std::string("CREATE REL TABLE K(FROM V TO V, ts INT64, vf INT64, vt INT64, VALID TIME (vf, vt))"),
                 "COPY V FROM '" + dir + "/node.csv' (HEADER=true)", "COPY K FROM '" + dir + "/edge.csv' (HEADER=true)"}) {
            e.run(s, true);
        }
        std::vector<std::string> times;
        const int64_t step = span / count;
        for (int i = 0; i < count; i++) {
            times.push_back(std::to_string(static_cast<int64_t>(i) * step + step / 2));
        }
        const std::string db = refDbPath(o, "ref_" + name);
        const std::string kk = "k.vf <= $T AND (k.vt IS NULL OR k.vt > $T)";
        // The highest out-degree vertex: a per-vertex question with something to answer.
        const std::string top = run("cut -d, -f1 " + dir + "/edge.csv | tail -n +2 | sort -n | uniq -c | sort -rn | head -1 | awk '{print $2}'");
        for (const SeqCase& c : std::vector<SeqCase>{
                 {"count_edges", "MATCH (a:V)-[k:K]->(b:V)", kk, "count(*)"},
                 {"edges_by_sum_ts", "MATCH (a:V)-[k:K]->(b:V)", kk, "count(*), sum(k.ts)"},
                 {"vertex_degree", "MATCH (a:V {id: " + top + "})-[k:K]->(b:V)", kk, "count(*)"},
                 {"vertex_2hop", "MATCH (a:V {id: " + top + "})-[k:K]->(b:V)-[k2:K]->(c:V)", kk + " AND k2.vf <= $T AND (k2.vt IS NULL OR k2.vt > $T)", "count(*)"},
             }) {
            if (o.filter.empty() || c.name.find(o.filter) != std::string::npos) {
                sequenceCase(o, rep, name, e, db, c, times);
            }
        }
        // T_REACH_SERIES: the temporal-path form of a sequence, against COST (no plain-Cypher form).
        cost::EdgeList el = cost::readEdges(dir + "/edge.csv");
        cost::Graph g = cost::buildGraph(el);
        e.run("CALL PROJECT_TEMPORAL_GRAPH('TG', ['V'], ['K'], 'ts') RETURN *", true);
        std::vector<int64_t> tvals;
        std::string list = "[";
        for (size_t i = 0; i < times.size(); i++) {
            tvals.push_back(std::stoll(times[i]));
            list += (i ? "," : "") + times[i];
        }
        list += "]";
        const int64_t window = 86400 * 3;
        std::vector<int64_t> want;
        Line base;
        base.row = "BM-T08";
        base.experiment = "t_reach_series";
        base.dataset = name;
        base.caseName = "reach_series_3day_window";
        base.n = count;
        base.verdict = "baseline";
        rep.begin();
        double t0 = nowMs();
        cost::reachSeries(g, std::stoi(top), tvals, window, want);
        Line cl = base;
        cl.system = "cost_frontier";
        cl.ms = stats({nowMs() - t0});
        cl.qps = static_cast<double>(count) / (cl.ms.median / 1000);
        rep.add(cl);
        const std::string text = "CALL T_REACH_SERIES('TG', v := " + top + ", times := " + list + ", window := " + std::to_string(window) + ") RETURN q, count";
        Line ol = base;
        ol.system = "ours_batch";
        rep.begin();
        ResultTable r = e.table(text);
        if (!r.ok) {
            ol.verdict = "failed: " + r.errorMessage.substr(0, 300);
        } else {
            std::vector<int64_t> got(tvals.size(), 0);
            for (const auto& row : r.rows) {
                got[static_cast<size_t>(cellInt(row[0]))] = cellInt(row[1]);
            }
            ol.verdict = got == want ? "verified" : "MISMATCH";
            if (ol.verdict == "verified") {
                std::vector<double> ts;
                for (int i = 0; i < 6; i++) {
                    OurRun x = e.run(text);
                    if (i >= 1) {
                        ts.push_back(x.engineMs);
                    }
                }
                ol.ms = stats(ts);
                ol.qps = static_cast<double>(count) / (ol.ms.median / 1000);
            } else {
                ledgerMismatch(o, "BM-T08 reach series", text.substr(0, 500), name, "series counts differ", "");
            }
        }
        rep.add(ol);
        refDrop(o, "ref_" + name);
        std::filesystem::remove(dir + "/edge.csv");
    }
    // LDBC knows, hourly over 2011.
    {
        const std::string dir = o.data + "/ldbc/sf1";
        const auto copy = statementsOf(dir + "/copy.cypher");
        refLoad(o, "ref_ldbc_sf1_t", concat(statementsOf(dir + "/schema_ref.cypher"), copy));
        Engine e(o);
        for (const auto& s : concat(statementsOf(dir + "/schema_ours.cypher"), copy)) {
            e.run(s, true);
        }
        std::vector<std::string> times;
        const int64_t start = epochOfDate("2011-01-01");
        for (int i = 0; i < count; i++) {
            times.push_back(timestampLiteral(start + static_cast<int64_t>(i) * 3600));
        }
        const std::string db = refDbPath(o, "ref_ldbc_sf1_t");
        const auto at = [](const std::string& x) { return "(" + x + ".vf <= $T AND (" + x + ".vt IS NULL OR " + x + ".vt > $T))"; };
        for (const SeqCase& c : std::vector<SeqCase>{
                 {"knows_count", "MATCH (a:Person)-[k:knows]->(b:Person)", at("a") + " AND " + at("k") + " AND " + at("b"), "count(*)"},
                 {"friends_of_person", "MATCH (a:Person {ID: 2199023262543})-[k:knows]-(b:Person)", at("a") + " AND " + at("k") + " AND " + at("b"), "count(*)"},
             }) {
            if (o.filter.empty() || c.name.find(o.filter) != std::string::npos) {
                sequenceCase(o, rep, "ldbc-sf1-t", e, db, c, times);
            }
        }
        refDrop(o, "ref_ldbc_sf1_t");
    }
    return rep.mismatches();
}

} // namespace tbench

namespace tbench {

// BM-T03: Gradoop's CitiBike workload. Gradoop itself (0.6.0 on a local Flink) runs through the driver in ext/.
int bmT03(const Options& o) {
    Report rep(o, "t03");
    // The whole history Gradoop's paper covers when it is there (97.5M trips; its CBA program selects 2017 and 2018 from it), the
    // two years alone if that does not load; --quick: every 17th trip of those two years.
    std::vector<std::pair<std::string, std::string>> sets;
    if (o.quick) {
        sets.push_back({"citibike_every17th", o.data + "/citibike/sample"});
    } else {
        if (creekdb::check::fileExists(o.data + "/citibike/full/trip.csv")) {
            sets.push_back({"citibike_full", o.data + "/citibike/full"});
        }
        sets.push_back({"citibike_2017_2018", o.data + "/citibike/data"});
    }
    const std::string station = "CREATE NODE TABLE Station(id INT64, name STRING, lat DOUBLE, lon DOUBLE, cellId INT64, PRIMARY KEY(id))";
    auto queries = loadTq(std::string(CREEKDB_SOURCE_DIR) + "/benchmark/queries/temporal/t03_citibike.tq");
    const int warm = o.phase == "final" ? 1 : 0, runs = o.phase == "final" ? 3 : 1;
    for (const auto& [dataset, dir] : sets) {
        const std::string refName = "ref_" + dataset;
        if (!creekdb::check::fileExists(dir + "/trip.csv")) {
            throw std::runtime_error("run py/prep_citibike.py first: " + dir);
        }
        const std::string copyStation = "COPY Station FROM '" + dir + "/station.csv' (HEADER=true)";
        const std::string copyTrip = "COPY Trip FROM '" + dir + "/trip.csv' (HEADER=true)";
        refLoad(o, refName, {station, "CREATE REL TABLE Trip(FROM Station TO Station, vf TIMESTAMP, vt TIMESTAMP, bike INT64, dur INT64)", copyStation, copyTrip});
        Engine e(o);
        double t0 = nowMs();
        bool loaded = true;
        for (const auto& s : {station, std::string("CREATE REL TABLE Trip(FROM Station TO Station, vf TIMESTAMP, vt TIMESTAMP, bike INT64, dur INT64, VALID TIME (vf, vt))"), copyStation, copyTrip}) {
            OurRun r = e.run(s);
            if (!r.ok) {
                Line l;
                l.row = "BM-T03";
                l.experiment = "load";
                l.dataset = dataset;
                l.caseName = "load";
                l.system = "ours_native";
                l.verdict = "failed: " + r.error.substr(0, 300);
                rep.begin();
                rep.add(l);
                loaded = false;
                break;
            }
        }
        if (!loaded) {
            refDrop(o, refName);
            continue;
        }
        rep.note("BM-T03 " + dataset + ": " + run("head -1 " + dir + "/INFO") + "; ours loads in " + fmt(nowMs() - t0, 0) + " ms; reference database " + run("du -sh " + refDbPath(o, refName) + " | cut -f1"));
        // A busy cell of our grid: the one with the most departing trips, asked of the reference.
        KuzuShell shell(o.kuzu, o.data + "/dbs/scratch");
        auto cellRun = shell.run(refDbPath(o, refName), {"MATCH (a:Station)-[t:Trip]->() RETURN a.cellId AS c, count(*) AS n ORDER BY n DESC, c LIMIT 1"}, 1800, true, refMemoryArgs());
        const std::string cell = cellRun.results.empty() || !cellRun.results[0].ok || cellRun.results[0].rows.empty() ? "0" : cellRun.results[0].rows[0][0].text;
        rep.note("BM-T03 " + dataset + " cell used by CBA: " + cell);
        size_t asked = 0, failed = 0;
        for (auto q : queries) {
            if (!o.filter.empty() && q.name.find(o.filter) == std::string::npos) {
                continue;
            }
            for (std::string* s : {&q.ours, &q.ref}) {
                size_t p;
                while ((p = s->find("${CELL}")) != std::string::npos) {
                    s->replace(p, 7, cell);
                }
            }
            q.tag = q.name.rfind("snapshot", 0) == 0 ? "snapshot" : q.name.rfind("diff", 0) == 0 ? "diff" : q.name.rfind("group", 0) == 0 ? "grouping" : "cba";
            const PairOutcome outcome = runPair(o, rep, "BM-T03", dataset, q, e, refDbPath(o, refName), warm, runs);
            asked++;
            failed += outcome.verdict.rfind("failed", 0) == 0 ? 1 : 0;
        }
        refDrop(o, refName);
        // The two years are the fallback: measured only when the whole history did not load or most of it failed.
        if (failed * 2 <= asked) {
            break;
        }
        rep.note("BM-T03 " + dataset + ": " + std::to_string(failed) + " of " + std::to_string(asked) + " queries failed, going on to the next data set");
    }
    return rep.mismatches();
}

// BM-T02: AeonG's T-LDBC: 80% updates, 10% creates, 10% deletes on LDBC SF1 with Zipf(1.1) access (tests/benchmarks/T-LDBC in
// its repository), then IS1..IS7 FOR TT AS OF. Answers are verified by replaying the same operations on the reference up to
// each checkpoint (guide/10 TS-V03). AeonG itself: see the report.
namespace {

struct Op {
    std::string text;
};

// Zipf ranks by inverse CDF on a table, as tgen.
class ZipfIds {
public:
    ZipfIds(std::vector<int64_t> ids, double s, uint64_t seed) : ids_(std::move(ids)), rng_(seed) {
        std::shuffle(ids_.begin(), ids_.end(), rng_);
        cdf_.resize(ids_.size());
        double sum = 0;
        for (size_t i = 0; i < ids_.size(); i++) {
            sum += 1.0 / std::pow(static_cast<double>(i + 1), s);
            cdf_[i] = sum;
        }
        for (auto& c : cdf_) {
            c /= sum;
        }
    }
    int64_t next() {
        const double u = static_cast<double>(rng_() >> 11) * 0x1.0p-53;
        const size_t r = static_cast<size_t>(std::lower_bound(cdf_.begin(), cdf_.end(), u) - cdf_.begin());
        return ids_[std::min(r, ids_.size() - 1)];
    }
    int64_t top(size_t rank) const { return ids_[rank]; }

private:
    std::vector<int64_t> ids_;
    std::vector<double> cdf_;
    std::mt19937_64 rng_;
};

std::vector<int64_t> firstColumn(const std::string& path) {
    std::vector<int64_t> out;
    std::ifstream in(path);
    std::string line;
    std::getline(in, line);
    while (std::getline(in, line)) {
        out.push_back(std::stoll(line.substr(0, line.find('|'))));
    }
    return out;
}

int64_t dirBytes(const std::string& path) {
    int64_t b = 0;
    std::error_code ec;
    for (auto it = fs::recursive_directory_iterator(path, ec); !ec && it != fs::recursive_directory_iterator(); it.increment(ec)) {
        if (it->is_regular_file(ec)) {
            b += static_cast<int64_t>(it->file_size(ec));
        }
    }
    return b;
}

} // namespace

int bmT02(const Options& o) {
    Report rep(o, "t02");
    const bool final = o.phase == "final";
    const std::string dir = o.data + "/ldbc/sf1";
    const std::string ourDir = o.data + "/dbs/t02_ours";
    creekdb::check::removeAll(ourDir);
    Engine e(o, ourDir);
    const auto copy = statementsOf(dir + "/copy.cypher");
    double t0 = nowMs();
    for (auto s : statementsOf(dir + "/schema_ref.cypher")) {
        e.run(s + " WITH SYSTEM VERSIONING", true);
    }
    for (const auto& s : copy) {
        e.run(s, true);
    }
    const double loadMs = nowMs() - t0;
    e.reopen();
    const int64_t bytesLoaded = dirBytes(ourDir);
    rep.note("BM-T02: LDBC SF1 subset (the tables of prep_ldbc.py, " + std::to_string(bytesLoaded >> 20) + " MiB on disk with system versioning), load " + fmt(loadMs / 1000, 1) + " s");
    ZipfIds persons(firstColumn(dir + "/Person.csv"), 1.1, 1), comments(firstColumn(dir + "/Comment.csv"), 1.1, 2), posts(firstColumn(dir + "/Post.csv"), 1.1, 3);
    std::mt19937_64 rng(4);
    // The operations, run on ours one statement at a time, with checkpoints in between.
    const int checkpoints = 4;
    const double opBudgetMs = (final ? o.budgetSeconds * 4 : o.budgetSeconds) * 1000;
    std::vector<std::string> log;
    std::vector<size_t> cpAt;
    std::vector<int64_t> cpTime;
    std::vector<double> updMs, crtMs, delMs;
    std::set<int64_t> deleted;
    int64_t nextId = int64_t{1} << 50;
    const double start = nowMs();
    int cp = 0;
    auto nowMicros = [] { return std::chrono::duration_cast<std::chrono::microseconds>(std::chrono::system_clock::now().time_since_epoch()).count(); };
    const size_t maxOps = final ? 1000000 : 3000;
    while (log.size() < maxOps) {
        const double elapsed = nowMs() - start;
        if (elapsed > opBudgetMs) {
            break;
        }
        const double u = static_cast<double>(rng() >> 11) * 0x1.0p-53;
        std::string text;
        std::vector<double>* bucket;
        const size_t i = log.size();
        if (u < 0.8) {
            const double w = static_cast<double>(rng() >> 11) * 0x1.0p-53;
            if (w < 0.5) {
                int64_t id = persons.next();
                while (deleted.count(id)) {
                    id = persons.next();
                }
                text = "MATCH (n:Person {ID: " + std::to_string(id) + "}) SET n.firstName = 'u" + std::to_string(i) + "'";
            } else if (w < 0.75) {
                int64_t id = comments.next();
                while (deleted.count(id)) {
                    id = comments.next();
                }
                text = "MATCH (n:Comment {ID: " + std::to_string(id) + "}) SET n.length = " + std::to_string(i);
            } else {
                int64_t id = posts.next();
                while (deleted.count(id)) {
                    id = posts.next();
                }
                text = "MATCH (n:Post {ID: " + std::to_string(id) + "}) SET n.length = " + std::to_string(i);
            }
            bucket = &updMs;
        } else if (u < 0.9) {
            text = "CREATE (:Comment {ID: " + std::to_string(nextId++) + ", length: " + std::to_string(i) + "})";
            bucket = &crtMs;
        } else {
            int64_t id = comments.next();
            while (deleted.count(id)) {
                id = comments.next();
            }
            deleted.insert(id);
            text = "MATCH (n:Comment {ID: " + std::to_string(id) + "}) DETACH DELETE n";
            bucket = &delMs;
        }
        OurRun r = e.run(text);
        if (!r.ok) {
            throw std::runtime_error("T-LDBC operation failed: " + text + ": " + r.error);
        }
        bucket->push_back(r.wallMs);
        log.push_back(text);
        if (cp < checkpoints && (elapsed > opBudgetMs * (cp + 1) / (checkpoints + 1) || (!final && log.size() == maxOps * static_cast<size_t>(cp + 1) / (checkpoints + 1)))) {
            std::this_thread::sleep_for(std::chrono::milliseconds(2));
            cpAt.push_back(log.size());
            cpTime.push_back(nowMicros());
            std::this_thread::sleep_for(std::chrono::milliseconds(2));
            cp++;
        }
    }
    const double opsSeconds = (nowMs() - start) / 1000;
    Line opl;
    opl.row = "BM-T02";
    opl.experiment = "graph_operations";
    opl.dataset = "ldbc-sf1-subset";
    opl.system = "ours";
    opl.verdict = "verified by replay below";
    opl.n = static_cast<int64_t>(log.size());
    rep.begin();
    auto addOps = [&](const std::string& name, const std::vector<double>& ms) {
        Line l = opl;
        l.caseName = name;
        l.n = static_cast<int64_t>(ms.size());
        l.ms = stats(ms);
        rep.add(l);
    };
    addOps("update", updMs);
    addOps("create", crtMs);
    addOps("delete", delMs);
    rep.note("BM-T02: " + std::to_string(log.size()) + " operations in " + fmt(opsSeconds, 1) + " s (" + fmt(static_cast<double>(log.size()) / opsSeconds, 0) + "/s); AeonG's T-LDBC uses 1M: fewer here when the time budget ended first");
    e.reopen();
    const int64_t bytesAfter = dirBytes(ourDir);
    rep.note("BM-T02 storage: " + std::to_string(bytesLoaded >> 20) + " MiB after load, " + std::to_string(bytesAfter >> 20) + " MiB after " + std::to_string(log.size()) +
             " operations: " + fmt(static_cast<double>(bytesAfter - bytesLoaded) / std::max<size_t>(log.size(), 1), 0) + " bytes per operation (the database keeps both the per-row history and the manifests + WAL)");
    // Replay on the reference, answers at each checkpoint.
    const std::string refName = "ref_t02";
    creekdb::check::removeAll(o.data + "/dbs/" + refName);
    refLoad(o, refName, [&] {
        std::vector<std::string> all = statementsOf(dir + "/schema_ref.cypher");
        all.insert(all.end(), copy.begin(), copy.end());
        return all;
    }());
    // The IS queries of AeonG's create_temporal_query.py on this subset's labels; $P a hot person, $M a hot comment, $F a hot post.
    const int64_t P = 2199023262543, M = comments.top(0);
    struct IS {
        std::string name, match, rest;
    };
    const auto ids = [&](std::string s) {
        auto rep1 = [&](const std::string& k, int64_t v) {
            size_t p;
            while ((p = s.find(k)) != std::string::npos) {
                s.replace(p, k.size(), std::to_string(v));
            }
        };
        rep1("$P", P);
        rep1("$M", M);
        rep1("$H", persons.top(0));
        rep1("$F", posts.top(0));
        return s;
    };
    const std::vector<IS> isq{
        {"IS1_profile", "MATCH (n:Person {ID: $H})-[:personIsLocatedIn]->(p:Place)", "RETURN n.firstName, n.lastName, n.birthday, p.ID"},
        {"IS2_recent_comments", "MATCH (p:Person {ID: $P})<-[:commentHasCreator]-(c:Comment)", "RETURN c.ID, c.length ORDER BY c.ID DESC LIMIT 10"},
        {"IS3_friends", "MATCH (n:Person {ID: $H})-[r:knows]-(f:Person)", "RETURN f.ID, f.firstName"},
        {"IS4_message", "MATCH (m:Comment {ID: $M})", "RETURN m.length"},
        {"IS5_creator", "MATCH (m:Comment {ID: $M})-[:commentHasCreator]->(p:Person)", "RETURN p.ID, p.firstName, p.lastName"},
        {"IS6_forum", "MATCH (m:Comment {ID: $M})-[:replyOfPost]->(:Post)<-[:containerOf]-(f:Forum)-[:hasModerator]->(mod:Person)", "RETURN f.ID, f.title, mod.ID"},
        {"IS7_replies", "MATCH (m:Post {ID: $F})<-[:replyOfPost]-(c:Comment)-[:commentHasCreator]->(p:Person)", "RETURN c.ID, c.length, p.ID, p.firstName"},
    };
    RefSession ref(o, refDbPath(o, refName), 32, false, REF_POOL_MIB);
    size_t applied = 0;
    std::vector<std::vector<ResultTable>> answers;
    for (size_t k = 0; k < cpAt.size(); k++) {
        ref.exec("BEGIN TRANSACTION");
        for (; applied < cpAt[k]; applied++) {
            ResultTable r = ref.exec(log[applied]);
            if (!r.ok) {
                throw std::runtime_error("reference cannot replay: " + log[applied] + ": " + r.errorMessage);
            }
        }
        ref.exec("COMMIT");
        std::vector<ResultTable> a;
        for (const auto& q : isq) {
            a.push_back(ref.exec(ids(q.match + " " + q.rest)));
        }
        answers.push_back(std::move(a));
    }
    // Ours: FOR TT AS OF each checkpoint, verified, then timed.
    const int runs = final ? 10 : 2;
    for (size_t k = 0; k < cpAt.size(); k++) {
        for (size_t qi = 0; qi < isq.size(); qi++) {
            const std::string text = ids(isq[qi].match + " FOR TT AS OF " + std::to_string(cpTime[k]) + " " + isq[qi].rest);
            Line l;
            l.row = "BM-T02";
            l.experiment = "as_of";
            l.dataset = "ldbc-sf1-subset";
            l.caseName = isq[qi].name + "_checkpoint" + std::to_string(k);
            l.system = "ours_for_tt_as_of";
            rep.begin();
            ResultTable first = e.table(text);
            if (!first.ok) {
                l.verdict = "failed: " + first.errorMessage.substr(0, 300);
                rep.add(l);
                continue;
            }
            std::string diff;
            const auto& want = answers[k][qi];
            if (!want.ok) {
                l.verdict = "not verified: reference fails: " + want.errorMessage.substr(0, 200);
            } else if (!sameRows(want.rows, first.rows, false, &diff)) {
                l.verdict = "MISMATCH";
                ledgerMismatch(o, "BM-T02 " + isq[qi].name, text, "ldbc-sf1-subset", "AS OF differs from the replay on the reference", diff);
                std::cerr << diff.substr(0, 500) << "\n";
            } else {
                l.verdict = "verified";
            }
            l.rows = static_cast<int64_t>(first.rows.size());
            std::vector<double> ts;
            if (l.verdict == "verified") {
                for (int i = 0; i < runs + 2; i++) {
                    OurRun x = e.run(text);
                    if (i >= 2 && x.ok) {
                        ts.push_back(x.engineMs);
                    }
                }
                l.ms = stats(ts);
                l.note = "first run " + fmt(first.compileMs + first.executeMs, 2) + " ms";
            }
            rep.add(l);
            // The current state on the reference, for scale only (same query, no history to look at).
            if (k + 1 == cpAt.size()) {
                Line b = l;
                b.system = "ref_plain_current_state";
                b.verdict = "baseline";
                b.ms = stats({want.compileMs + want.executeMs});
                b.note = "reference holds no history: its state at this checkpoint, one run";
                rep.add(b);
            }
        }
    }
    // Range: all versions of the hottest person between the first and the last checkpoint, against the log.
    if (cpTime.size() >= 2) {
        const std::string text = ids("MATCH (n:Person {ID: $H}) FOR TT FROM " + std::to_string(cpTime.front()) + " TO " + std::to_string(cpTime.back()) + " RETURN n.firstName");
        Line l;
        l.row = "BM-T02";
        l.experiment = "time_range";
        l.dataset = "ldbc-sf1-subset";
        l.caseName = "versions_of_hottest_person";
        l.system = "ours_for_tt_from_to";
        rep.begin();
        ResultTable r = e.table(text);
        if (!r.ok) {
            l.verdict = "failed: " + r.errorMessage.substr(0, 300);
        } else {
            // Expected: the version current at the first checkpoint plus each update up to the last.
            const std::string key = ids("{ID: $H})");
            int64_t updates = 0;
            for (size_t i = cpAt.front(); i < cpAt.back(); i++) {
                if (log[i].find(key) != std::string::npos && log[i].find("Person") != std::string::npos) {
                    updates++;
                }
            }
            l.rows = static_cast<int64_t>(r.rows.size());
            l.verdict = l.rows == updates + 1 ? "verified: version count from the log" : "MISMATCH " + std::to_string(l.rows) + " versions vs " + std::to_string(updates + 1) + " from the log";
            if (l.verdict.rfind("MISMATCH", 0) == 0) {
                ledgerMismatch(o, "BM-T02 range", text, "ldbc-sf1-subset", l.verdict, "");
            } else {
                std::vector<double> ts;
                for (int i = 0; i < runs + 2; i++) {
                    OurRun x = e.run(text);
                    if (i >= 2 && x.ok) {
                        ts.push_back(x.engineMs);
                    }
                }
                l.ms = stats(ts);
            }
        }
        rep.add(l);
    }
    refDrop(o, refName);
    return rep.mismatches();
}

} // namespace tbench
