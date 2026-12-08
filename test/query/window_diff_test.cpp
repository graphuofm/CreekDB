// RL-04..RL-07: random window queries on small data with duplicates and NULLs, against DuckDB running
// the same query in SQL. Every comparison is on the rows of one query, by the unique id. Where SQL
// leaves the answer to the implementation (the order among peers), the query orders by id as well.
//
// Our default is NULL as the largest value (SPEC_DECISIONS W1), so the SQL text spells it out:
// ASC NULLS LAST, DESC NULLS FIRST. A third of the keys write NULLS FIRST or LAST on both sides (CY-95).
//
// CREEKDB_WINDOW_DIFF_QUERIES (default 400 per data set) and CREEKDB_WINDOW_DIFF_SEED change the run.

#include <gtest/gtest.h>

#include <cmath>
#include <cstdlib>
#include <filesystem>
#include <fstream>
#include <random>
#include <iostream>
#include <string>
#include <vector>

#include <sys/wait.h>
#include <unistd.h>

#include "db_util.h"
#include "duckdb.h"

using namespace creekdb;
using namespace creekdb::qtest;

namespace {

struct Duck {
    duckdb_database database = nullptr;
    duckdb_connection connection = nullptr;
    Duck() {
        EXPECT_EQ(duckdb_open(nullptr, &database), DuckDBSuccess);
        EXPECT_EQ(duckdb_connect(database, &connection), DuckDBSuccess);
    }
    ~Duck() {
        duckdb_disconnect(&connection);
        duckdb_close(&database);
    }
    // Rows of cells; NULL as "NULL". Throws on error.
    std::vector<std::vector<std::string>> run(const std::string& sql) {
        duckdb_result result;
        std::vector<std::vector<std::string>> out;
        if (duckdb_query(connection, sql.c_str(), &result) != DuckDBSuccess) {
            std::string error = duckdb_result_error(&result);
            duckdb_destroy_result(&result);
            throw std::runtime_error(sql + "\n" + error);
        }
        const auto columns = duckdb_column_count(&result);
        const auto rows = duckdb_row_count(&result);
        for (idx_t r = 0; r < rows; r++) {
            std::vector<std::string> row;
            for (idx_t c = 0; c < columns; c++) {
                char* value = duckdb_value_varchar(&result, c, r);
                row.push_back(value ? value : "NULL");
                duckdb_free(value);
            }
            out.push_back(std::move(row));
        }
        duckdb_destroy_result(&result);
        return out;
    }
};

bool asNumber(const std::string& s, double& out) {
    if (s.empty()) {
        return false;
    }
    char* end = nullptr;
    out = std::strtod(s.c_str(), &end);
    return end == s.c_str() + s.size();
}

// DuckDB and we print the same values alike except for floats' digits and timestamps' zone-less tail.
bool sameCell(const std::string& a, const std::string& b) {
    if (a == b) {
        return true;
    }
    double x, y;
    if (asNumber(a, x) && asNumber(b, y)) {
        return std::fabs(x - y) <= 1e-9 * std::max({1.0, std::fabs(x), std::fabs(y)});
    }
    return false;
}

struct Generator {
    std::mt19937_64 rng;
    explicit Generator(uint64_t seed) : rng(seed) {}
    int pick(int n) { return static_cast<int>(rng() % static_cast<uint64_t>(n)); }
    template <typename T>
    const T& of(const std::vector<T>& v) {
        return v[static_cast<size_t>(pick(static_cast<int>(v.size())))];
    }
};

// A query in both languages. Columns are named by column; the Cypher side prefixes t.
struct Pair {
    std::string cypher, sql;
};

std::string join(const std::vector<std::string>& v, const char* sep) {
    std::string out;
    for (size_t i = 0; i < v.size(); i++) {
        out += (i ? sep : "") + v[i];
    }
    return out;
}

struct OrderKey {
    std::string column;
    bool desc;
    std::string nulls = {}; // " NULLS FIRST", " NULLS LAST", or empty: our default
};

std::string randomNulls(int pick) {
    return pick == 0 ? " NULLS FIRST" : pick == 1 ? " NULLS LAST" : "";
}

struct Window {
    std::vector<std::string> partition;
    std::vector<OrderKey> order;
    std::string frame; // same words in both languages
};

std::string spec(const Window& w, bool cypher) {
    std::vector<std::string> parts;
    const std::string prefix = cypher ? "t." : "";
    if (!w.partition.empty()) {
        std::vector<std::string> keys;
        for (const auto& k : w.partition) {
            keys.push_back(prefix + k);
        }
        parts.push_back("PARTITION BY " + join(keys, ", "));
    }
    if (!w.order.empty()) {
        std::vector<std::string> keys;
        for (const auto& k : w.order) {
            const std::string nulls = !k.nulls.empty() ? k.nulls : cypher ? "" : k.desc ? " NULLS FIRST" : " NULLS LAST";
            keys.push_back(prefix + k.column + (k.desc ? " DESC" : "") + nulls);
        }
        parts.push_back("ORDER BY " + join(keys, ", "));
    }
    if (!w.frame.empty()) {
        parts.push_back(w.frame);
    }
    return "(" + join(parts, " ") + ")";
}

// Column families of the table.
const std::vector<std::string> NUMBERS{"x", "y", "d"};
const std::vector<std::string> ANY_VALUE{"x", "y", "d", "s", "ts", "dt", "k1"};

std::string rowsFrame(Generator& g) {
    const std::string n = std::to_string(g.pick(4)), m = std::to_string(g.pick(4)), big = std::to_string(g.pick(60));
    switch (g.pick(9)) {
    case 0: return "ROWS BETWEEN UNBOUNDED PRECEDING AND CURRENT ROW";
    case 1: return "ROWS BETWEEN " + n + " PRECEDING AND " + m + " FOLLOWING";
    case 2: return "ROWS BETWEEN " + n + " PRECEDING AND CURRENT ROW";
    case 3: return "ROWS BETWEEN CURRENT ROW AND UNBOUNDED FOLLOWING";
    case 4: return "ROWS BETWEEN UNBOUNDED PRECEDING AND UNBOUNDED FOLLOWING";
    case 5: return "ROWS BETWEEN " + n + " FOLLOWING AND " + std::to_string(std::stoi(n) + std::stoi(m)) + " FOLLOWING";
    case 6: return "ROWS BETWEEN " + std::to_string(std::stoi(n) + std::stoi(m)) + " PRECEDING AND " + n + " PRECEDING";
    case 7: return "ROWS BETWEEN " + big + " PRECEDING AND " + big + " FOLLOWING";
    default: return "ROWS BETWEEN UNBOUNDED PRECEDING AND " + m + " FOLLOWING";
    }
}

std::string plainRangeFrame(Generator& g) {
    switch (g.pick(5)) {
    case 0: return "";
    case 1: return "RANGE BETWEEN UNBOUNDED PRECEDING AND CURRENT ROW";
    case 2: return "RANGE BETWEEN CURRENT ROW AND CURRENT ROW";
    case 3: return "RANGE BETWEEN CURRENT ROW AND UNBOUNDED FOLLOWING";
    default: return "RANGE BETWEEN UNBOUNDED PRECEDING AND UNBOUNDED FOLLOWING";
    }
}

// CY-98: offsets count groups of peers.
std::string groupsFrame(Generator& g) {
    const std::string n = std::to_string(g.pick(4)), m = std::to_string(g.pick(4));
    switch (g.pick(7)) {
    case 0: return "GROUPS BETWEEN " + n + " PRECEDING AND " + m + " FOLLOWING";
    case 1: return "GROUPS BETWEEN " + n + " PRECEDING AND CURRENT ROW";
    case 2: return "GROUPS BETWEEN CURRENT ROW AND " + m + " FOLLOWING";
    case 3: return "GROUPS BETWEEN UNBOUNDED PRECEDING AND " + m + " FOLLOWING";
    case 4: return "GROUPS BETWEEN " + n + " FOLLOWING AND " + std::to_string(std::stoi(n) + std::stoi(m)) + " FOLLOWING";
    case 5: return "GROUPS BETWEEN " + std::to_string(std::stoi(n) + std::stoi(m)) + " PRECEDING AND " + n + " PRECEDING";
    default: return "GROUPS " + n + " PRECEDING";
    }
}

// RANGE with offsets over a key of this kind. Both languages write the offsets differently for time.
struct OffsetFrame {
    std::string cypher, sql;
};
OffsetFrame offsetFrame(Generator& g, const std::string& key) {
    std::string a, b, sqlA, sqlB;
    auto offset = [&](std::string& cy, std::string& sq) {
        if (key == "ts") {
            static const std::vector<std::string> units{"6 hours", "1 day", "36 hours", "2 days", "1 month", "1 day 12 hours"};
            const auto u = g.of(units);
            cy = "INTERVAL('" + u + "')";
            sq = "INTERVAL '" + u + "'";
        } else if (key == "dt") {
            static const std::vector<std::string> units{"1 day", "3 days", "1 month", "2 months", "48 hours"};
            const auto u = g.of(units);
            cy = "INTERVAL('" + u + "')";
            sq = "INTERVAL '" + u + "'";
        } else if (key == "y") {
            cy = sq = std::to_string(g.pick(5)) + ".5";
        } else if (key == "d") {
            cy = sq = std::to_string(g.pick(5)) + ".25";
        } else {
            cy = sq = std::to_string(g.pick(6));
        }
    };
    offset(a, sqlA);
    offset(b, sqlB);
    switch (g.pick(6)) {
    case 0: return {"RANGE BETWEEN " + a + " PRECEDING AND " + b + " FOLLOWING", "RANGE BETWEEN " + sqlA + " PRECEDING AND " + sqlB + " FOLLOWING"};
    case 1: return {"RANGE BETWEEN " + a + " PRECEDING AND CURRENT ROW", "RANGE BETWEEN " + sqlA + " PRECEDING AND CURRENT ROW"};
    case 2: return {"RANGE BETWEEN CURRENT ROW AND " + b + " FOLLOWING", "RANGE BETWEEN CURRENT ROW AND " + sqlB + " FOLLOWING"};
    case 3: return {"RANGE BETWEEN UNBOUNDED PRECEDING AND " + b + " FOLLOWING", "RANGE BETWEEN UNBOUNDED PRECEDING AND " + sqlB + " FOLLOWING"};
    case 4: return {"RANGE BETWEEN " + a + " PRECEDING AND UNBOUNDED FOLLOWING", "RANGE BETWEEN " + sqlA + " PRECEDING AND UNBOUNDED FOLLOWING"};
    default:
        // DuckDB 1.2.2 gets `UNBOUNDED PRECEDING AND 0 PRECEDING` wrong: it leaves peers out, although 0
        // PRECEDING is the same place as 0 FOLLOWING and CURRENT ROW, which it gets right. Our answer has its
        // own test (WindowTest.RangeOverNumbers); SPEC_DECISIONS T18 says what to do with such a shape.
        if (a == "0") {
            a = sqlA = "1";
        }
        return {"RANGE BETWEEN UNBOUNDED PRECEDING AND " + a + " PRECEDING", "RANGE BETWEEN UNBOUNDED PRECEDING AND " + sqlA + " PRECEDING"};
    }
}

std::vector<std::string> randomPartition(Generator& g) {
    switch (g.pick(4)) {
    case 0: return {};
    case 1: return {"k1"};
    case 2: return {"k2"};
    default: return {"k1", "k2"};
    }
}

// Functions whose answer is fixed by the peers alone.
Pair peerFunction(Generator& g, const Window& w, const std::string& frameCypher, const std::string& frameSql) {
    Window cy = w, sq = w;
    cy.frame = frameCypher;
    sq.frame = frameSql;
    const auto over = " OVER " + spec(cy, true);
    const auto overSql = " OVER " + spec(sq, false);
    switch (g.pick(5)) {
    case 0: {
        const auto c = g.of(NUMBERS);
        static const std::vector<std::string> names{"sum", "avg", "min", "max", "count"};
        const auto f = g.of(names);
        return {f + "(t." + c + ")" + over, f + "(" + c + ")" + overSql};
    }
    case 1: {
        const auto c = g.of(ANY_VALUE);
        static const std::vector<std::string> names{"min", "max", "count"};
        const auto f = g.of(names);
        return {f + "(t." + c + ")" + over, f + "(" + c + ")" + overSql};
    }
    case 2: return {"count(*)" + over, "count(*)" + overSql};
    case 3: {
        // Ranks ignore the frame; only the ORDER BY matters.
        static const std::vector<std::string> names{"rank", "dense_rank", "percent_rank", "cume_dist"};
        const auto f = g.of(names);
        Window plain = w;
        plain.frame = "";
        return {f + "() OVER " + spec(plain, true), f + "() OVER " + spec(plain, false)};
    }
    default: {
        const auto c = g.of(NUMBERS);
        return {"sum(t." + c + " * 2)" + over, "sum(" + c + " * 2)" + overSql};
    }
    }
}

// Functions that see the order among peers: the window orders by id at the end.
Pair orderedFunction(Generator& g, const Window& w) {
    const auto over = " OVER " + spec(w, true);
    const auto overSql = " OVER " + spec(w, false);
    const auto c = g.of(ANY_VALUE);
    Window noFrame = w;
    noFrame.frame = "";
    const auto plain = " OVER " + spec(noFrame, true);
    const auto plainSql = " OVER " + spec(noFrame, false);
    const auto n = std::to_string(g.pick(4));
    switch (g.pick(8)) {
    case 0: return {"row_number()" + plain, "row_number()" + plainSql};
    case 1: {
        const auto b = std::to_string(1 + g.pick(9));
        return {"ntile(" + b + ")" + plain, "ntile(" + b + ")" + plainSql};
    }
    case 2: return {"lag(t." + c + ", " + n + ")" + plain, "lag(" + c + ", " + n + ")" + plainSql};
    case 3: return {"lead(t." + c + ", " + n + ")" + plain, "lead(" + c + ", " + n + ")" + plainSql};
    case 4: return {"lag(t.x, " + n + ", -7)" + plain, "lag(x, " + n + ", -7)" + plainSql};
    case 5: return {"first_value(t." + c + ")" + over, "first_value(" + c + ")" + overSql};
    case 6: return {"last_value(t." + c + ")" + over, "last_value(" + c + ")" + overSql};
    default: {
        const auto at = std::to_string(1 + g.pick(4));
        return {"nth_value(t." + c + ", " + at + ")" + over, "nth_value(" + c + ", " + at + ")" + overSql};
    }
    }
}

std::vector<OrderKey> randomOrder(Generator& g) {
    static const std::vector<std::string> keys{"x", "y", "d", "s", "ts", "dt", "k1"};
    std::vector<OrderKey> order;
    const int count = g.pick(3);
    for (int i = 0; i < count; i++) {
        order.push_back({g.of(keys), g.pick(2) == 0, randomNulls(g.pick(6))});
    }
    return order;
}

// One random query.
Pair randomQuery(Generator& g) {
    std::vector<Pair> items;
    const int windows = 1 + g.pick(2);
    for (int w = 0; w < windows; w++) {
        Window window;
        window.partition = randomPartition(g);
        const int kind = g.pick(3);
        if (kind == 0) {
            // Peers matter: duplicates in the keys, no id.
            window.order = randomOrder(g);
            auto frame = window.order.empty() ? std::string{} : g.pick(2) == 0 ? groupsFrame(g) : plainRangeFrame(g);
            const int functions = 1 + g.pick(3);
            for (int f = 0; f < functions; f++) {
                items.push_back(peerFunction(g, window, frame, frame));
            }
        } else if (kind == 1) {
            // RANGE with offsets: one key, peers matter, aggregates only.
            static const std::vector<std::string> rangeKeys{"x", "y", "d", "ts", "dt", "k1"};
            const auto key = g.of(rangeKeys);
            window.order = {{key, g.pick(2) == 0, randomNulls(g.pick(6))}};
            const auto frame = offsetFrame(g, key);
            const int functions = 1 + g.pick(2);
            for (int f = 0; f < functions; f++) {
                Pair p;
                do {
                    p = peerFunction(g, window, frame.cypher, frame.sql);
                } while (p.cypher.find("RANGE") == std::string::npos); // ranks would not test the frame
                items.push_back(p);
            }
        } else {
            // A total order: everything is determined.
            window.order = randomOrder(g);
            window.order.push_back({"id", g.pick(2) == 0});
            window.frame = g.pick(3) == 0 ? "" : g.pick(4) == 0 ? groupsFrame(g) : rowsFrame(g);
            const int functions = 1 + g.pick(3);
            for (int f = 0; f < functions; f++) {
                items.push_back(g.pick(3) == 0 ? peerFunction(g, window, window.frame, window.frame) : orderedFunction(g, window));
            }
        }
    }
    std::vector<std::string> cy{"t.id"}, sq{"id"};
    for (const auto& p : items) {
        cy.push_back(p.cypher + " AS c" + std::to_string(cy.size()));
        sq.push_back(p.sql);
    }
    return {"MATCH (t:T) RETURN " + join(cy, ", ") + " ORDER BY t.id", "SELECT " + join(sq, ", ") + " FROM T ORDER BY id"};
}

// WINDOW w AS (...), v AS (w frame), OVER w, OVER (w frame) (CY-98). id makes the order total, so that
// ROWS frames are determined.
Pair randomNamedWindowQuery(Generator& g) {
    Window base;
    base.partition = randomPartition(g);
    const bool late = g.pick(2) == 0; // ORDER BY in w, or added by the windows based on it
    Window ordered;
    ordered.order = randomOrder(g);
    ordered.order.push_back({"id", g.pick(2) == 0, randomNulls(g.pick(6))});
    if (!late) {
        base.order = ordered.order;
    }
    auto body = [](const std::string& text) { return text.substr(1, text.size() - 2); };
    const auto w = spec(base, true), wSql = spec(base, false);
    const auto extra = late ? body(spec(ordered, true)) + " " : std::string{};
    const auto extraSql = late ? body(spec(ordered, false)) + " " : std::string{};
    const auto f1 = g.pick(2) == 0 ? rowsFrame(g) : groupsFrame(g), f2 = g.pick(2) == 0 ? rowsFrame(g) : groupsFrame(g);
    const auto c = g.of(NUMBERS);
    const auto a = g.of(ANY_VALUE);
    std::string plain = late ? " OVER (w " + extra + ")" : " OVER w";
    std::string plainSql = late ? " OVER (w " + extraSql + ")" : " OVER w";
    return {"MATCH (t:T) RETURN t.id, rank()" + plain + " AS c1, sum(t." + c + ")" + plain + " AS c2, count(*) OVER (w " + extra + f1 +
                ") AS c3, min(t." + a + ") OVER v AS c4 WINDOW w AS " + w + ", v AS (w " + extra + f2 + ") ORDER BY t.id",
        "SELECT id, rank()" + plainSql + ", sum(" + c + ")" + plainSql + ", count(*) OVER (w " + extraSql + f1 + "), min(" + a +
            ") OVER v FROM T WINDOW w AS " + wSql + ", v AS (w " + extraSql + f2 + ") ORDER BY id"};
}

// ORDER BY [NULLS FIRST | LAST] of the query itself (CY-95); id makes the order total.
Pair randomSortQuery(Generator& g) {
    static const std::vector<std::string> keys{"x", "y", "d", "s", "ts", "dt", "k1"};
    std::vector<std::string> cy, sq;
    const int count = 1 + g.pick(2);
    for (int i = 0; i < count; i++) {
        const auto key = g.of(keys);
        const bool desc = g.pick(2) == 0;
        auto nulls = randomNulls(g.pick(3));
        cy.push_back("t." + key + (desc ? " DESC" : "") + nulls);
        if (nulls.empty()) {
            nulls = desc ? " NULLS FIRST" : " NULLS LAST";
        }
        sq.push_back(key + (desc ? " DESC" : "") + nulls);
    }
    std::string tail;
    switch (g.pick(3)) {
    case 0: tail = " LIMIT " + std::to_string(1 + g.pick(20)); break;
    case 1: tail = " LIMIT " + std::to_string(1 + g.pick(20)) + " OFFSET " + std::to_string(g.pick(5)); break;
    default: break;
    }
    const auto tailCypher = tail.find("OFFSET") == std::string::npos
                                ? tail
                                : " SKIP" + tail.substr(tail.find("OFFSET") + 6) + tail.substr(0, tail.find(" OFFSET"));
    return {"MATCH (t:T) RETURN t.id ORDER BY " + join(cy, ", ") + ", t.id" + tailCypher,
        "SELECT id FROM T ORDER BY " + join(sq, ", ") + ", id" + tail};
}

// Windows on top of aggregates in the same clause.
Pair randomGroupedQuery(Generator& g) {
    const std::string key = g.of(std::vector<std::string>{"k1", "k2", "x"});
    const std::string arg = g.of(NUMBERS);
    const std::string aggregate = g.of(std::vector<std::string>{"sum", "min", "max", "count", "avg"});
    const std::string call = aggregate + "(t." + arg + ")", callSql = aggregate + "(" + arg + ")";
    const bool desc = g.pick(2) == 0;
    const std::string dir = desc ? " DESC" : "", dirSql = desc ? " DESC NULLS FIRST" : " NULLS LAST";
    switch (g.pick(4)) {
    case 0:
        return {"MATCH (t:T) RETURN t." + key + " AS k, " + call + " AS a, rank() OVER (ORDER BY " + call + dir + ") AS r ORDER BY k",
            "SELECT " + key + " AS k, " + callSql + " AS a, rank() OVER (ORDER BY " + callSql + dirSql + ") AS r FROM T GROUP BY " + key + " ORDER BY k NULLS LAST"};
    case 1:
        return {"MATCH (t:T) RETURN t." + key + " AS k, " + call + " AS a, sum(" + call + ") OVER (ORDER BY t." + key + dir + ") AS r ORDER BY k",
            "SELECT " + key + " AS k, " + callSql + " AS a, sum(" + callSql + ") OVER (ORDER BY " + key + dirSql + ") AS r FROM T GROUP BY " + key + " ORDER BY k NULLS LAST"};
    case 2:
        return {"MATCH (t:T) RETURN t." + key + " AS k, count(*) AS c, lag(count(*)) OVER (ORDER BY t." + key + dir + ") AS r ORDER BY k",
            "SELECT " + key + " AS k, count(*) AS c, lag(count(*)) OVER (ORDER BY " + key + dirSql + ") AS r FROM T GROUP BY " + key + " ORDER BY k NULLS LAST"};
    default:
        return {"MATCH (t:T) WITH t." + key + " AS k, " + call + " AS a RETURN k, a, row_number() OVER (ORDER BY a" + dir + ", k) AS r ORDER BY k",
            "WITH g AS (SELECT " + key + " AS k, " + callSql + " AS a FROM T GROUP BY " + key + ") SELECT k, a, row_number() OVER (ORDER BY a" + dirSql + ", k NULLS LAST) AS r FROM g ORDER BY k NULLS LAST"};
    }
}

std::string cellOf(const Value& v) {
    return v.isNull() ? "NULL" : v.toString();
}

TEST(WindowDiff, RandomQueriesAgainstDuckDB) {
    const int perSet = std::getenv("CREEKDB_WINDOW_DIFF_QUERIES") ? std::atoi(std::getenv("CREEKDB_WINDOW_DIFF_QUERIES")) : 400;
    const uint64_t seed = std::getenv("CREEKDB_WINDOW_DIFF_SEED") ? std::strtoull(std::getenv("CREEKDB_WINDOW_DIFF_SEED"), nullptr, 10) : 20261103;
    int failures = 0, compared = 0, skipped = 0;
    const auto dir = std::filesystem::temp_directory_path() / ("creekdb_window_diff_" + std::to_string(getpid()));
    std::filesystem::create_directories(dir);
    for (int set = 0; set < 4 && failures < 20; set++) {
        Generator g(seed + static_cast<uint64_t>(set));
        // Duplicates in every key, NULLs in everything but id, a handful of rows to a couple of hundred.
        const int rows = std::vector<int>{1, 7, 60, 250}[static_cast<size_t>(set)];
        const auto csv = dir / ("t" + std::to_string(set) + ".csv");
        {
            std::ofstream out(csv);
            auto maybe = [&](const std::string& v, int nullPercent) { return g.pick(100) < nullPercent ? std::string{} : v; };
            for (int i = 0; i < rows; i++) {
                char ts[64], dt[32], dec[32], dbl[32];
                std::snprintf(ts, sizeof ts, "2026-%02d-%02d %02d:00:00", 1 + g.pick(3), 1 + g.pick(28), 6 * g.pick(4));
                std::snprintf(dt, sizeof dt, "2026-%02d-%02d", 1 + g.pick(6), 1 + g.pick(28));
                std::snprintf(dec, sizeof dec, "%d.%02d", g.pick(10) - 3, 25 * g.pick(4));
                std::snprintf(dbl, sizeof dbl, "%.2f", (g.pick(40) - 15) * 0.25);
                out << i * 3 << ',' << maybe(std::to_string(g.pick(4)), 15) << ',' << g.pick(2) << ',' << maybe(std::to_string(g.pick(15) - 5), 20) << ','
                    << maybe(dbl, 15) << ',' << maybe(dec, 15) << ',' << maybe("v" + std::to_string(g.pick(6)), 15) << ',' << maybe(ts, 15) << ',' << maybe(dt, 15) << '\n';
            }
        }
        Duck duck;
        duck.run("CREATE TABLE T(id BIGINT, k1 BIGINT, k2 BIGINT, x BIGINT, y DOUBLE, d DECIMAL(10,2), s VARCHAR, ts TIMESTAMP, dt DATE)");
        duck.run("COPY T FROM '" + csv.string() + "' (HEADER false, NULL '')");
        Database db(":memory:", testConfig());
        Connection conn(&db);
        for (const auto& text : {std::string("CREATE NODE TABLE T(id INT64, k1 INT64, k2 INT64, x INT64, y DOUBLE, d DECIMAL(10,2), s STRING, ts TIMESTAMP, dt DATE, PRIMARY KEY(id))"),
                 "COPY T FROM '" + csv.string() + "' (HEADER=false)"}) {
            auto r = conn.query(text);
            ASSERT_TRUE(r->isSuccess()) << r->getErrorMessage();
        }
        for (int q = 0; q < perSet && failures < 20; q++) {
            const Pair pair = q % 8 == 7   ? randomGroupedQuery(g)
                              : q % 8 == 5 ? randomSortQuery(g)
                              : q % 8 == 1 ? randomNamedWindowQuery(g)
                                           : randomQuery(g);
            std::vector<std::vector<std::string>> expected;
            try {
                expected = duck.run(pair.sql);
            } catch (const std::exception& e) {
                // A query DuckDB refuses tells nothing about ours.
                skipped++;
                continue;
            }
            // Every fourth query through the spill paths as well.
            const bool spill = q % 4 == 3;
            if (spill) {
                conn.query("CALL gpu_memory_limit=" + std::to_string(rows < 20 ? 256 : 4096));
            }
            auto result = conn.query(pair.cypher);
            if (spill) {
                conn.query("CALL gpu_memory_limit=0");
            }
            compared++;
            if (!result->isSuccess()) {
                ADD_FAILURE() << "ours failed: " << result->getErrorMessage() << "\n" << pair.cypher << "\n" << pair.sql;
                failures++;
                continue;
            }
            bool same = result->getNumRows() == expected.size();
            std::string difference = same ? "" : "rows " + std::to_string(result->getNumRows()) + " vs " + std::to_string(expected.size());
            for (size_t r = 0; same && r < expected.size(); r++) {
                for (size_t c = 0; same && c < expected[r].size(); c++) {
                    const auto cell = cellOf(result->getValue(r, c));
                    if (!sameCell(cell, expected[r][c])) {
                        same = false;
                        difference = "row " + std::to_string(r) + " column " + std::to_string(c) + ": ours " + cell + ", DuckDB " + expected[r][c];
                    }
                }
            }
            if (!same) {
                ADD_FAILURE() << difference << (spill ? " (spilled)" : "") << "\n" << pair.cypher << "\n" << pair.sql;
                failures++;
            }
        }
    }
    std::filesystem::remove_all(dir);
    std::cout << "window differential: compared " << compared << " queries, " << skipped << " refused by DuckDB, " << failures << " different\n";
    EXPECT_EQ(failures, 0);
}

// RL-07: 10M rows at a small device limit spill instead of running out of memory, and the answers stay
// DuckDB's. Long, so disabled: --gtest_also_run_disabled_tests --gtest_filter='WindowDiff.DISABLED_TenMillion*'.
// CREEKDB_WINDOW_SPILL_MIB (default 256) is the device limit.
TEST(WindowDiff, DISABLED_TenMillionRowsSpill) {
    const uint64_t mib = std::getenv("CREEKDB_WINDOW_SPILL_MIB") ? std::strtoull(std::getenv("CREEKDB_WINDOW_SPILL_MIB"), nullptr, 10) : 256;
    const auto dir = std::filesystem::temp_directory_path() / ("creekdb_window_spill_" + std::to_string(getpid()));
    std::filesystem::create_directories(dir);
    Duck duck;
    duck.run("CREATE TABLE T AS SELECT i AS id, (i * 2654435761) % 1000 AS k, (i * 7919) % 100003 AS x, "
             "CAST((i * 31) % 1000 AS DOUBLE) / 8 AS y FROM range(10000000) t(i)");
    const auto parquet = (dir / "t.parquet").string();
    duck.run("COPY T TO '" + parquet + "' (FORMAT PARQUET)");
    // COPY needs more room than the check gives the query: it loads in a process of its own, with 4 GiB.
    const pid_t loader = fork();
    if (loader == 0) {
        SystemConfig big;
        big.gpuMemoryLimit = uint64_t{4} << 30;
        Database db((dir / "db").string(), big);
        Connection conn(&db);
        for (const auto& text : {std::string("CREATE NODE TABLE T(id INT64, k INT64, x INT64, y DOUBLE, PRIMARY KEY(id))"), "COPY T FROM '" + parquet + "'"}) {
            auto r = conn.query(text);
            if (!r->isSuccess()) {
                std::cerr << r->getErrorMessage() << std::endl;
                _exit(1);
            }
        }
        conn.query("CHECKPOINT");
        _exit(0);
    }
    int status = 0;
    waitpid(loader, &status, 0);
    ASSERT_TRUE(WIFEXITED(status) && WEXITSTATUS(status) == 0) << "load failed";
    SystemConfig config;
    config.gpuMemoryLimit = mib << 20;
    Database db((dir / "db").string(), config);
    Connection conn(&db);
    const Pair queries[] = {
        // Keyed: partitions of about 10000 rows.
        {"MATCH (t:T) WITH rank() OVER (PARTITION BY t.k ORDER BY t.x) AS r, row_number() OVER (PARTITION BY t.k ORDER BY t.x, t.id) AS n, "
         "sum(t.x) OVER (PARTITION BY t.k ORDER BY t.x, t.id ROWS BETWEEN 2 PRECEDING AND 2 FOLLOWING) AS s, lag(t.x, 1, 0) OVER (PARTITION BY t.k ORDER BY t.x, t.id) AS l, "
         "sum(t.y) OVER (PARTITION BY t.k) AS w RETURN count(*), sum(r), sum(n), sum(s), sum(l), max(r), sum(w)",
            "WITH w AS (SELECT rank() OVER (PARTITION BY k ORDER BY x) AS r, row_number() OVER (PARTITION BY k ORDER BY x, id) AS n, "
            "sum(x) OVER (PARTITION BY k ORDER BY x, id ROWS BETWEEN 2 PRECEDING AND 2 FOLLOWING) AS s, lag(x, 1, 0) OVER (PARTITION BY k ORDER BY x, id) AS l, "
            "sum(y) OVER (PARTITION BY k) AS w FROM T) SELECT count(*), sum(r), sum(n), sum(s), sum(l), max(r), sum(w) FROM w"},
        // One partition of 10M rows, through sorted runs.
        {"MATCH (t:T) WITH row_number() OVER (ORDER BY t.x, t.id) AS n, rank() OVER (ORDER BY t.x) AS r, dense_rank() OVER (ORDER BY t.x) AS d, "
         "sum(t.x) OVER (ORDER BY t.x) AS running, lag(t.id, 3, -1) OVER (ORDER BY t.x, t.id) AS l, "
         "sum(t.x) OVER (ORDER BY t.x, t.id ROWS BETWEEN 5 PRECEDING AND 5 FOLLOWING) AS f, count(*) OVER () AS c, "
         "max(t.x) OVER (ORDER BY t.x, t.id ROWS BETWEEN 1000 PRECEDING AND CURRENT ROW) AS m, "
         "cume_dist() OVER (ORDER BY t.x) AS cd, sum(t.y) OVER (ORDER BY t.x, t.id ROWS BETWEEN 2 PRECEDING AND CURRENT ROW) AS w "
         "RETURN sum(n), sum(r), sum(d), sum(running % 1000), sum(l), sum(f), max(c), sum(m), sum(cd), sum(w)",
            "WITH w AS (SELECT row_number() OVER (ORDER BY x, id) AS n, rank() OVER (ORDER BY x) AS r, dense_rank() OVER (ORDER BY x) AS d, "
            "sum(x) OVER (ORDER BY x) AS running, lag(id, 3, -1) OVER (ORDER BY x, id) AS l, "
            "sum(x) OVER (ORDER BY x, id ROWS BETWEEN 5 PRECEDING AND 5 FOLLOWING) AS f, count(*) OVER () AS c, "
            "max(x) OVER (ORDER BY x, id ROWS BETWEEN 1000 PRECEDING AND CURRENT ROW) AS m, "
            "cume_dist() OVER (ORDER BY x) AS cd, sum(y) OVER (ORDER BY x, id ROWS BETWEEN 2 PRECEDING AND CURRENT ROW) AS w FROM T) "
            "SELECT sum(n), sum(r), sum(d), sum(running::HUGEINT % 1000), sum(l), sum(f), max(c), sum(m), sum(cd), sum(w) FROM w"},
    };
    for (const auto& q : queries) {
        const auto expected = duck.run(q.sql);
        auto profile = conn.query("PROFILE " + q.cypher);
        ASSERT_TRUE(profile->isSuccess()) << profile->getErrorMessage();
        const auto text = profile->toString();
        EXPECT_NE(text.find("spilled to"), std::string::npos) << text;
        std::cout << text << "\n";
        auto result = conn.query(q.cypher);
        ASSERT_TRUE(result->isSuccess()) << result->getErrorMessage();
        ASSERT_EQ(result->getNumRows(), 1u);
        for (size_t c = 0; c < expected[0].size(); c++) {
            const auto cell = cellOf(result->getValue(0, c));
            EXPECT_TRUE(sameCell(cell, expected[0][c])) << "column " << c << ": ours " << cell << ", DuckDB " << expected[0][c];
            std::cout << "column " << c << " ours " << cell << " DuckDB " << expected[0][c] << "\n";
        }
    }
    std::filesystem::remove_all(dir);
}

} // namespace
