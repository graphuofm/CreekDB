// CY-96: random INTERSECT and EXCEPT queries on small data with duplicates and NULLs, against DuckDB
// running the same query in SQL. Set operators promise no order, so rows compare as multisets.
//
// CREEKDB_LANGUAGE_DIFF_QUERIES (default 200 per data set) and CREEKDB_LANGUAGE_DIFF_SEED change the run.

#include <gtest/gtest.h>

#include <algorithm>
#include <cmath>
#include <cstdlib>
#include <filesystem>
#include <fstream>
#include <iostream>
#include <random>
#include <string>
#include <vector>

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

struct Generator {
    std::mt19937_64 rng;
    explicit Generator(uint64_t seed) : rng(seed) {}
    int pick(int n) { return static_cast<int>(rng() % static_cast<uint64_t>(n)); }
    template <typename T>
    const T& of(const std::vector<T>& v) {
        return v[static_cast<size_t>(pick(static_cast<int>(v.size())))];
    }
};

struct Pair {
    std::string cypher, sql;
};

// One operand: some columns of some rows, over tables whose values overlap a lot.
Pair operand(Generator& g, const std::vector<std::string>& columns) {
    const auto table = g.of(std::vector<std::string>{"T", "U"});
    std::string where, whereSql;
    switch (g.pick(5)) {
    case 0:
        where = " WHERE t.x > " + std::to_string(g.pick(5));
        whereSql = " WHERE x > " + where.substr(where.rfind(' ') + 1);
        break;
    case 1:
        where = " WHERE t.x IS NOT NULL";
        whereSql = " WHERE x IS NOT NULL";
        break;
    case 2:
        where = " WHERE t.k % 2 = " + std::to_string(g.pick(2));
        whereSql = " WHERE k % 2 = " + where.substr(where.rfind(' ') + 1);
        break;
    default: break;
    }
    std::string items, itemsSql;
    for (size_t i = 0; i < columns.size(); i++) {
        items += (i ? ", " : "") + ("t." + columns[i]) + " AS c" + std::to_string(i);
        itemsSql += (i ? ", " : "") + columns[i] + " AS c" + std::to_string(i);
    }
    return {"MATCH (t:" + table + ")" + where + " RETURN " + items, "SELECT " + itemsSql + " FROM " + table + whereSql};
}

Pair randomQuery(Generator& g) {
    static const std::vector<std::vector<std::string>> shapes{{"x"}, {"s"}, {"y"}, {"d"}, {"x", "s"}, {"x", "y", "s"}, {"dt"}, {"l"}, {"x", "l"}, {"f"}};
    const auto& columns = g.of(shapes);
    static const std::vector<std::string> ops{"INTERSECT", "INTERSECT ALL", "EXCEPT", "EXCEPT ALL"};
    auto first = operand(g, columns);
    std::string cypher = first.cypher, sql = first.sql;
    const int more = 1 + g.pick(3);
    for (int i = 0; i < more; i++) {
        auto next = operand(g, columns);
        // Now and then a UNION among them: precedence and left-to-right order matter.
        const auto op = i > 0 && g.pick(4) == 0 ? g.of(std::vector<std::string>{"UNION", "UNION ALL"}) : g.of(ops);
        cypher += " " + op + " " + next.cypher;
        sql += " " + op + " " + next.sql;
    }
    // The C API gives no text for a list cell: a list comes out cast.
    if (std::find(columns.begin(), columns.end(), "l") != columns.end()) {
        std::string items;
        for (size_t i = 0; i < columns.size(); i++) {
            items += (i ? ", " : "") + ("CAST(c" + std::to_string(i) + " AS VARCHAR)");
        }
        sql = "SELECT " + items + " FROM (" + sql + ")";
    }
    return {cypher, sql};
}

std::string cellOf(const Value& v) {
    return v.isNull() ? "NULL" : v.toString();
}

// The same value prints alike except for numbers: compare through a number when both are one.
std::string normal(std::string s) {
    char* end = nullptr;
    const double d = std::strtod(s.c_str(), &end);
    if (!s.empty() && end == s.c_str() + s.size()) {
        if (std::isnan(d)) {
            return "nan";
        }
        if (d == 0) {
            return "0"; // 0.0 and -0.0 are equal rows: either one may stand for them
        }
        char buffer[64];
        std::snprintf(buffer, sizeof buffer, "%.9g", d);
        return buffer;
    }
    return s;
}

TEST(LanguageDiff, SetOperatorsAgainstDuckDB) {
    const int perSet = std::getenv("CREEKDB_LANGUAGE_DIFF_QUERIES") ? std::atoi(std::getenv("CREEKDB_LANGUAGE_DIFF_QUERIES")) : 200;
    const uint64_t seed = std::getenv("CREEKDB_LANGUAGE_DIFF_SEED") ? std::strtoull(std::getenv("CREEKDB_LANGUAGE_DIFF_SEED"), nullptr, 10) : 20261104;
    int failures = 0, compared = 0, refused = 0;
    const auto dir = std::filesystem::temp_directory_path() / ("creekdb_language_diff_" + std::to_string(getpid()));
    std::filesystem::create_directories(dir);
    for (int set = 0; set < 3 && failures < 20; set++) {
        Generator g(seed + static_cast<uint64_t>(set));
        const int rows = std::vector<int>{3, 40, 300}[static_cast<size_t>(set)];
        Duck duck;
        Database db(":memory:", testConfig());
        Connection conn(&db);
        for (const std::string table : {"T", "U"}) {
            const auto csv = dir / (table + std::to_string(set) + ".csv");
            {
                std::ofstream out(csv);
                auto maybe = [&](const std::string& v, int nullPercent) { return g.pick(100) < nullPercent ? std::string{} : v; };
                for (int i = 0; i < rows; i++) {
                    char dt[32], dbl[32], dec[32];
                    std::snprintf(dt, sizeof dt, "2026-01-%02d", 1 + g.pick(4));
                    std::snprintf(dbl, sizeof dbl, "%.2f", (g.pick(6) - 2) * 0.25);
                    std::snprintf(dec, sizeof dec, "%d.%02d", g.pick(4), 25 * g.pick(2));
                    const std::string nan = g.pick(4) == 0 ? "nan" : g.pick(2) == 0 ? "0.0" : "-0.0";
                    out << i << ',' << maybe(std::to_string(g.pick(6)), 20) << ',' << maybe(dbl, 20) << ',' << maybe(dec, 20) << ','
                        << maybe("v" + std::to_string(g.pick(4)), 20) << ',' << maybe(dt, 20) << ',' << maybe(nan, 20) << '\n';
                }
            }
            duck.run("CREATE TABLE " + table + "(k BIGINT, x BIGINT, y DOUBLE, d DECIMAL(10,2), s VARCHAR, dt DATE, f DOUBLE)");
            duck.run("COPY " + table + " FROM '" + csv.string() + "' (HEADER false, NULL '')");
            duck.run("ALTER TABLE " + table + " ADD COLUMN l BIGINT[]");
            duck.run("UPDATE " + table + " SET l = CASE WHEN x IS NULL THEN NULL WHEN x > 3 THEN [x, 1] ELSE [x] END");
            for (const auto& text : {"CREATE NODE TABLE " + table + "(k INT64, x INT64, y DOUBLE, d DECIMAL(10,2), s STRING, dt DATE, f DOUBLE, PRIMARY KEY(k))",
                     "COPY " + table + " FROM '" + csv.string() + "' (HEADER=false)",
                     "ALTER TABLE " + table + " ADD l INT64[]",
                     "MATCH (t:" + table + ") WHERE t.x IS NOT NULL SET t.l = CASE WHEN t.x > 3 THEN [t.x, 1] ELSE [t.x] END"}) {
                auto r = conn.query(text);
                ASSERT_TRUE(r->isSuccess()) << r->getErrorMessage() << "\n" << text;
            }
        }
        for (int q = 0; q < perSet && failures < 20; q++) {
            const auto pair = randomQuery(g);
            std::vector<std::vector<std::string>> expected;
            try {
                expected = duck.run(pair.sql);
            } catch (const std::exception&) {
                refused++; // says nothing about ours
                continue;
            }
            // Every fourth query through the spill path as well.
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
            std::vector<std::string> ours, theirs;
            for (size_t r = 0; r < result->getNumRows(); r++) {
                std::string row;
                const size_t columns = expected.empty() ? 0 : expected[0].size();
                for (size_t c = 0; c < columns; c++) {
                    row += normal(cellOf(result->getValue(r, c))) + "|";
                }
                ours.push_back(row);
            }
            for (const auto& cells : expected) {
                std::string row;
                for (const auto& cell : cells) {
                    row += normal(cell) + "|";
                }
                theirs.push_back(row);
            }
            std::sort(ours.begin(), ours.end());
            std::sort(theirs.begin(), theirs.end());
            if (ours != theirs) {
                std::string shown;
                for (const auto* side : {&ours, &theirs}) {
                    shown += "\n" + std::string(side == &ours ? "ours" : "DuckDB") + " (" + std::to_string(side->size()) + "):";
                    for (size_t i = 0; i < side->size() && i < 12; i++) {
                        shown += " " + (*side)[i];
                    }
                }
                ADD_FAILURE() << (spill ? "(spilled) " : "") << pair.cypher << "\n" << pair.sql << shown;
                failures++;
            }
        }
    }
    std::filesystem::remove_all(dir);
    std::cout << "set operators against DuckDB: compared " << compared << " queries, " << refused << " refused by DuckDB, " << failures << " different\n";
    EXPECT_EQ(failures, 0);
}

// CY-90: random hops on a random graph. The answer written out by hand is a UNION ALL of fixed-length
// joins, one per length, with the condition on every hop; a condition on the rel alone also has the
// var-length form.
TEST(LanguageDiff, QuantifiedPatternsAgainstWrittenOut) {
    const int perSet = std::getenv("CREEKDB_LANGUAGE_DIFF_QUERIES") ? std::atoi(std::getenv("CREEKDB_LANGUAGE_DIFF_QUERIES")) : 200;
    const uint64_t seed = std::getenv("CREEKDB_LANGUAGE_DIFF_SEED") ? std::strtoull(std::getenv("CREEKDB_LANGUAGE_DIFF_SEED"), nullptr, 10) : 20261105;
    int compared = 0, failures = 0;
    auto sortedRows = [](Connection& conn, const std::string& text, std::string& error) {
        auto result = conn.query(text);
        if (!result->isSuccess()) {
            error = result->getErrorMessage();
            return std::vector<std::string>{};
        }
        auto rows = resultRows(*result);
        std::sort(rows.begin(), rows.end());
        return rows;
    };
    for (int set = 0; set < 3 && failures < 10; set++) {
        Generator g(seed + static_cast<uint64_t>(set));
        Database db(":memory:", testConfig());
        Connection conn(&db);
        const int nodes = std::vector<int>{4, 12, 30}[static_cast<size_t>(set)], edges = nodes * 2;
        for (const std::string text : {"CREATE NODE TABLE N(id INT64, v INT64, PRIMARY KEY(id))", "CREATE NODE TABLE M(id INT64, v INT64, PRIMARY KEY(id))",
                 "CREATE REL TABLE R(FROM N TO N, FROM N TO M, FROM M TO N, w INT64)"}) {
            auto r = conn.query(text);
            ASSERT_TRUE(r->isSuccess()) << r->getErrorMessage();
        }
        for (int i = 0; i < nodes; i++) {
            const auto table = i % 3 == 2 ? "M" : "N";
            auto r = conn.query(std::string("CREATE (:") + table + " {id: " + std::to_string(i) + ", v: " + std::to_string(g.pick(5)) + "})");
            ASSERT_TRUE(r->isSuccess()) << r->getErrorMessage();
        }
        auto tableOf = [](int i) { return i % 3 == 2 ? "M" : "N"; };
        for (int e = 0; e < edges; e++) {
            int a = g.pick(nodes), b = g.pick(nodes);
            if (a % 3 == 2 && b % 3 == 2) {
                continue; // no M to M
            }
            auto r = conn.query(std::string("MATCH (a:") + tableOf(a) + " {id: " + std::to_string(a) + "}), (b:" + tableOf(b) + " {id: " + std::to_string(b) +
                                "}) CREATE (a)-[:R {w: " + std::to_string(g.pick(5)) + "}]->(b)");
            ASSERT_TRUE(r->isSuccess()) << r->getErrorMessage();
        }
        for (int q = 0; q < perSet && failures < 10; q++) {
            const int lower = 1 + g.pick(2), upper = lower + g.pick(2);
            const auto arrow = g.of(std::vector<std::string>{"->", "->", "<-", "--"});
            auto hopText = [&](const std::string& left, const std::string& rel, const std::string& right) {
                if (arrow == "->") {
                    return "(" + left + ")-[" + rel + "]->(" + right + ")";
                }
                if (arrow == "<-") {
                    return "(" + left + ")<-[" + rel + "]-(" + right + ")";
                }
                return "(" + left + ")-[" + rel + "]-(" + right + ")";
            };
            const std::string leftLabel = g.of(std::vector<std::string>{"", "", ":N", ":M", ":N|M"}), rightLabel = g.of(std::vector<std::string>{"", "", ":N", ":M", ":N|M"});
            // A condition over the left end, the rel and the right end of one hop.
            const std::string a = "a", r = "r", b = "b";
            auto condition = [&, kind = g.pick(6), k = std::to_string(g.pick(5))](const std::string& x, const std::string& e, const std::string& y) -> std::string {
                switch (kind) {
                case 0: return "";
                case 1: return e + ".w > " + k;
                case 2: return x + ".v <= " + y + ".v";
                case 3: return x + ".v + " + e + ".w > " + y + ".v";
                case 4: return y + ".v <> " + k;
                default: return x + ".v <> " + k + " AND " + e + ".w < 4";
                }
            };
            const auto where = condition(a, r, b);
            const auto start = g.pick(2) == 0 ? std::string("(x {id: " + std::to_string(g.pick(nodes)) + "})") : std::string("(x)");
            const auto quantified = "MATCH " + start + "(" + hopText(a + leftLabel, r + ":R", b + rightLabel) + (where.empty() ? "" : " WHERE " + where) + "){" +
                                    std::to_string(lower) + "," + std::to_string(upper) + "}(y) RETURN x.id AS s, y.id AS t, size(r) AS n";
            std::string written;
            for (int length = lower; length <= upper; length++) {
                std::string pattern = start, conditions;
                for (int h = 0; h < length; h++) {
                    const auto left = h == 0 ? std::string("x") : "m" + std::to_string(h - 1);
                    const auto right = h + 1 == length ? std::string("y") : "m" + std::to_string(h);
                    const auto rel = "r" + std::to_string(h);
                    const auto text = hopText("", rel + ":R", right);
                    pattern += text.substr(2); // without the left bracket pair: the node before it stands there
                    std::string labels;
                    auto labelTest = [](const std::string& node, const std::string& label) -> std::string {
                        if (label.empty()) {
                            return "";
                        }
                        return label == ":N|M" ? "" : "label(" + node + ") = '" + label.substr(1) + "'";
                    };
                    for (const auto& c : {labelTest(left, leftLabel), labelTest(right, rightLabel), condition(left, rel, right)}) {
                        if (!c.empty()) {
                            conditions += (conditions.empty() ? " WHERE " : " AND ") + c;
                        }
                    }
                }
                written += (written.empty() ? "" : " UNION ALL ") + ("MATCH " + pattern + conditions + " RETURN x.id AS s, y.id AS t, " + std::to_string(length) + " AS n");
            }
            // A hop over one rel table's FROM and TO with a condition on the rel alone is also a `*` pattern.
            if (leftLabel.empty() && rightLabel.empty() && (where.empty() || where.find("r.w > ") == 0)) {
                const auto arrowed = arrow == "->" ? std::pair<std::string, std::string>{"-", "->"} : arrow == "<-" ? std::pair<std::string, std::string>{"<-", "-"} : std::pair<std::string, std::string>{"-", "-"};
                const auto filter = where.empty() ? std::string{} : " (t, u | WHERE t." + where.substr(2) + ")";
                const auto variable = "MATCH " + start + arrowed.first + "[e:R* " + std::to_string(lower) + ".." + std::to_string(upper) + filter + "]" + arrowed.second +
                                      "(y) RETURN x.id AS s, y.id AS t, length(e) AS n";
                std::string errorVariable, errorQuantified;
                const auto byStar = sortedRows(conn, variable, errorVariable);
                const auto byHops = sortedRows(conn, quantified, errorQuantified);
                EXPECT_TRUE(errorVariable.empty()) << errorVariable << "\n" << variable;
                EXPECT_EQ(byStar, byHops) << variable << "\n" << quantified;
            }
            std::string errorOurs, errorWritten;
            auto ours = sortedRows(conn, quantified, errorOurs);
            auto expected = sortedRows(conn, written, errorWritten);
            ASSERT_TRUE(errorWritten.empty()) << errorWritten << "\n" << written;
            compared++;
            if (!errorOurs.empty() || ours != expected) {
                std::string shown = errorOurs;
                for (const auto* side : {&ours, &expected}) {
                    shown += "\n" + std::string(side == &ours ? "quantified" : "written out") + " (" + std::to_string(side->size()) + "):";
                    for (size_t i = 0; i < side->size() && i < 12; i++) {
                        shown += " " + (*side)[i] + ";";
                    }
                }
                ADD_FAILURE() << quantified << "\n" << written << shown;
                failures++;
            }
        }
    }
    std::cout << "quantified patterns against written-out joins: compared " << compared << " queries, " << failures << " different\n";
    EXPECT_EQ(failures, 0);
}

} // namespace
