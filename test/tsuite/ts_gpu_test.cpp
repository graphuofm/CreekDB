// TS-D01, TS-D20, TS-G03..G06: the data generator on both systems, equivalence across execution modes,
// the GPU index against a host map, stress, low memory and fault injection.
#include <signal.h>
#include <sys/wait.h>
#include <unistd.h>

#include <bit>
#include <chrono>
#include <cstdlib>
#include <thread>
#include <fstream>
#include <map>
#include <random>
#include <unordered_map>

#include <cudf/lists/lists_column_view.hpp>
#include <cudf/null_mask.hpp>
#include <cudf/strings/strings_column_view.hpp>
#include <cudf/utilities/traits.hpp>
#include <cuda_runtime_api.h>

#include "cell.h"
#include "common/gpu.h"
#include "diff_harness.h"
#include "creekdb_session.h"
#include "main/database_impl.h"
#include "process.h"
#include "storage/buffer_manager.h"
#include "storage/compression.h"
#include "storage/storage_manager.h"
#include "write_workload.h"

using namespace creekdb;
using namespace creekdb::tsuite;

namespace {

int64_t envCount(const char* name, int64_t fallback) {
    const char* v = std::getenv(name);
    return v ? std::atoll(v) : fallback;
}

std::string replaceAll(std::string s, const std::string& from, const std::string& to) {
    size_t at = 0;
    while ((at = s.find(from, at)) != std::string::npos) {
        s.replace(at, from.size(), to);
        at += to.size();
    }
    return s;
}

// The statements of a datagen output (schema + copy), with the paths filled in.
std::vector<std::string> datagenStatements(const std::string& dir, const std::string& schemaFile = "schema.cypher") {
    std::vector<std::string> out;
    for (const std::string file : {schemaFile, std::string("copy.cypher")}) {
        std::string text = replaceAll(check::readFile(dir + "/" + file), "${DATASET_DIR}", dir);
        std::stringstream ss(text);
        std::string statement;
        for (std::string line; std::getline(ss, line);) {
            if (line.empty() || line.rfind("//", 0) == 0) {
                continue;
            }
            statement += line + " ";
            if (line.find(';') != std::string::npos) {
                statement = statement.substr(0, statement.find_last_of(';'));
                out.push_back(statement);
                statement.clear();
            }
        }
    }
    return out;
}

void runDatagen(const std::string& out, int persons, int degree, double skew, int seed) {
    const auto r = check::runProcess({CREEKDB_DATAGEN, "--out", out, "--persons", std::to_string(persons), "--degree", std::to_string(degree), "--skew", std::to_string(skew), "--seed", std::to_string(seed)}, "", "", "", 300);
    ASSERT_TRUE(r.succeeded()) << r.describe();
}

const std::vector<std::string>& socialQueries() {
    static const std::vector<std::string> q = {
        "MATCH (p:Person) RETURN count(*), sum(p.age), min(p.firstName), max(p.lastName), avg(p.score)",
        "MATCH (c:City) RETURN count(*), sum(c.population)",
        "MATCH (p:Post) RETURN p.language, count(*), sum(p.length) ",
        "MATCH ()-[k:Knows]->() RETURN count(*), sum(k.weight)",
        "MATCH ()-[l:Likes]->() RETURN count(*)",
        "MATCH (a:Person)-[t:Transfer]->(b:Person) RETURN count(*), sum(t.amount)",
        "MATCH (p:Person)-[:LivesIn]->(c:City) RETURN c.country, count(*), avg(p.age)",
        "MATCH (a:Person)-[:Knows]->(b:Person) WHERE a.age > 50 AND b.age < 30 RETURN count(*)",
        "MATCH (a:Person)-[:Knows]->(b:Person)-[:Knows]->(c:Person) WHERE a.id < 200 RETURN count(*)",
        "MATCH (a:Person)-[:Knows]->(b:Person)-[:Knows]->(c:Person)-[:Knows]->(a) WHERE a.id < 200 RETURN count(*)",
        "MATCH (p:Post)-[:HasCreator]->(a:Person)-[:LivesIn]->(c:City) RETURN c.name, count(*) ",
        "MATCH (a:Person) RETURN a.gender, a.age, count(*) ORDER BY a.gender, a.age LIMIT 50",
        "MATCH (a:Person {id: 77})-[:Knows*1..2]->(b:Person) RETURN count(*)",
        "MATCH (a:Person {id: 77})-[e:Knows* SHORTEST 1..4]->(b:Person) RETURN length(e), count(*)",
        "MATCH (a:Person) OPTIONAL MATCH (a)-[:Likes]->(p:Post) WHERE a.id < 1000 RETURN count(*), count(p)",
        "MATCH (a:Person) WHERE a.id < 500 WITH a ORDER BY a.score DESC, a.id LIMIT 20 RETURN a.id",
        "MATCH (a:Person) RETURN a.lastName, count(*) ORDER BY count(*) DESC, a.lastName LIMIT 10",
    };
    return q;
}

} // namespace

// TS-D01: the same seed gives byte-identical files (benchmark.datagen_deterministic checks that too); a
// generated database loads by COPY on both systems and they agree on its contents, at several shapes.
static void d01Shapes(const std::vector<std::tuple<int, int, double, int>>& shapes) {
    for (const auto& [persons, degree, skew, seed] : shapes) {
        SCOPED_TRACE("persons " + std::to_string(persons));
        Scratch dir("d01");
        runDatagen(dir.file("a"), persons, degree, skew, seed);
        runDatagen(dir.file("b"), persons, degree, skew, seed);
        for (const auto& entry : std::filesystem::directory_iterator(dir.file("a"))) {
            const auto name = entry.path().filename().string();
            EXPECT_EQ(check::readFile(entry.path().string()), check::readFile(dir.file("b/" + name))) << name << " differs between two runs";
        }
        const auto statements = datagenStatements(dir.file("a"));
        ASSERT_GT(statements.size(), 8u);
        Scratch refDir("d01ref");
        ReferenceDb reference(refDir, statements);
        Engine ours;
        for (const auto& s : statements) {
            auto o = ours.attempt(s);
            ASSERT_TRUE(o.ok) << s << "\n" << o.error;
        }
        const auto results = reference.run(socialQueries(), 300);
        int compared = 0;
        for (size_t i = 0; i < results.size(); i++) {
            ASSERT_TRUE(results[i].has_value()) << socialQueries()[i];
            std::string diff;
            const auto kind = compareOutcome(*results[i], runOurs(ours, socialQueries()[i]), socialQueries()[i], &diff);
            EXPECT_EQ(kind, DiffKind::SAME) << socialQueries()[i] << "\n" << diff << results[i]->errorMessage;
            compared += kind == DiffKind::SAME;
        }
        EXPECT_EQ(compared, static_cast<int>(results.size()));
    }
}

TEST(TsGpu, D01Small) {
    CREEKDB_REQUIRE_REFERENCE();
    d01Shapes({{500, 6, 0.9, 5}});
}

TEST(TsGpu, D01Shard) {
    CREEKDB_REQUIRE_REFERENCE();
    d01Shapes({{3000, 8, 0.9, 7}, {5000, 4, 0.0, 8}, {2000, 16, 1.2, 9}});
}

namespace {

// A dataset with parallel edges (which TS-D03's leaves out): the answers of the default mode, then each
// other mode against them.
struct ModeResult {
    bool ok;
    std::string error;
    check::ResultTable table;
};

check::ResultTable guarded(Engine& e, const std::string& q) {
    return runOurs(e, q);
}

} // namespace

// TS-D20. There is no CPU engine (SPEC_DECISIONS S6, T15), so "CPU, GPU, auto" reads: AUTO = GPU = every
// plan and storage choice that must not change an answer: expression fusion, intersection, semi masks,
// factorization, morsel streams, zone maps, the plan optimizer, one segment or many small ones; and the reference (TS-D03) for what the modes agree on.
class TsD20 : public TsShard {};
INSTANTIATE_TEST_SUITE_P(Shards, TsD20, ::testing::Range(0, 4));
INSTANTIATE_TEST_SUITE_P(Small, TsD20, ::testing::Values(-1));

TEST_P(TsD20, ModesAgree) {
    const int QUERIES = sized(100, 10); // 4 shards: 400 queries.
    const std::vector<std::pair<std::string, std::string>> modes = {
        {"device_placement", "'GPU'"},
        {"gpu_jit_threshold", "0"},
        {"gpu_jit", "false"},
        {"enable_wcoj", "false"},
        {"enable_semi_mask", "false"},
        {"enable_factorization", "false"},
        {"gpu_streams", "4"},
        {"enable_zone_map", "false"},
        {"enable_plan_optimizer", "false"},
        {"gpu_deterministic", "true"},
    };
    int64_t compared = 0, different = 0;
    std::vector<std::string> shown;
    {
        const int64_t round = shard();
        Scratch dir("d20");
        auto data = makeDiffDataset(dir, 2000 + round, 80);
        // Parallel edges and more self loops.
        std::vector<std::string> statements = data.statements;
        Engine base;
        for (const auto& s : statements) {
            ASSERT_TRUE(base.attempt(s).ok) << s;
        }
        for (const std::string extra : {"MATCH (a:Person)-[k:Knows]->(b:Person) WHERE a.id % 3 = 0 CREATE (a)-[:Knows {since: 1999, weight: 0.5}]->(b)", "MATCH (a:Person) WHERE a.id % 4 = 0 CREATE (a)-[:Knows {since: 1998, weight: 0.25}]->(a)"}) {
            base.run(extra);
            statements.push_back(extra);
        }
        base.run("CALL timeout=30000");
        // The same data with tiny segments.
        SystemConfig tiny;
        tiny.gpuMemoryLimit = check::testGpuMemoryLimit();
        tiny.segmentSizeLog2 = 5;
        Database tinyDb(":memory:", tiny);
        Connection tinyConn(&tinyDb);
        for (const auto& s : statements) {
            auto a = tinyConn.query(s);
            ASSERT_TRUE(a->isSuccess()) << s << "\n" << a->getErrorMessage();
        }
        tinyConn.query("CALL timeout=30000");
        CypherGenerator gen(data.schema, 5000 + round);
        auto report = [&](const std::string& mode, const std::string& q, const std::string& diff) {
            different++;
            const auto text = "mode " + mode + " dataset seed " + std::to_string(2000 + round) + "\nquery: " + q + "\n" + diff + "\n";
            const auto path = archive("ts_d20", text);
            if (shown.size() < 8) {
                shown.push_back(text.substr(0, 1800) + "archived: " + path);
            }
        };
        auto check_ = [&](const std::string& mode, const std::string& q, const check::ResultTable& want, const check::ResultTable& got) {
            if (!got.ok && isResourceError(got.errorMessage)) {
                return;
            }
            if (!got.ok) {
                report(mode, q, "ours in this mode: " + got.errorMessage);
                return;
            }
            check::CompareOptions options;
            options.ordered = false;
            const auto outcome = check::compareRows(want.rows, got.rows, options, "default mode", mode);
            compared++;
            if (!outcome.equal) {
                report(mode, q, outcome.diff);
            }
        };
        for (int i = 0; i < QUERIES; i++) {
            const auto text = gen.query()->render();
            writeText(archiveDir() + "/ts_d20_current_query.txt", text);
            const auto want = runOurs(base, text);
            if (!want.ok) {
                continue;
            }
            const auto& [name, value] = modes[static_cast<size_t>(i) % modes.size()];
            const auto& [oldName, oldValue] = modes[(static_cast<size_t>(i) + modes.size() - 1) % modes.size()];
            // Reset the previous mode, set this one.
            static const std::map<std::string, std::string> defaults = {{"device_placement", "'AUTO'"}, {"gpu_jit_threshold", "2147483648"}, {"gpu_jit", "true"}, {"enable_wcoj", "true"},
                {"enable_semi_mask", "true"}, {"enable_factorization", "true"}, {"gpu_streams", "1"}, {"enable_zone_map", "true"}, {"enable_plan_optimizer", "true"}, {"gpu_deterministic", "false"}};
            base.run("CALL " + oldName + "=" + defaults.at(oldName));
            (void)oldValue;
            base.run("CALL " + name + "=" + value);
            check_(name, text, want, runOurs(base, text));
            base.run("CALL " + name + "=" + defaults.at(name));
            auto tinyResult = tinyConn.query(text);
            check_("32-row segments", text, want, check::toResultTable(*tinyResult));
        }
        // Batch against one by one (the third reading of "modes").
        for (const std::string q : {"MATCH (a:Person)-[:Knows]->(b:Person) WHERE a.id = $p RETURN b.id", "MATCH (a:Person {id: $p})-[:LivesIn]->(c:City) RETURN c.name",
                 "MATCH (a:Person) WHERE a.age > $p RETURN count(*)", "MATCH (a:Person {id: $p})-[:Knows*1..2]->(b:Person) RETURN b.id, count(*)", "UNWIND [1, 2] AS i MATCH (a:Person {id: $p + i}) RETURN a.name"}) {
            auto prepared = base.connection().prepare(q);
            ASSERT_TRUE(prepared->isSuccess()) << q << "\n" << prepared->getErrorMessage();
            std::vector<Parameters> sets;
            std::vector<std::vector<check::Row>> singles;
            for (int64_t p = 0; p < 12; p++) {
                sets.push_back({{"p", Value(p * 3)}});
                auto one = base.connection().execute(prepared.get(), sets.back());
                ASSERT_TRUE(one->isSuccess()) << q << "\n" << one->getErrorMessage();
                singles.push_back(check::toResultTable(*one).rows);
            }
            auto batch = base.connection().executeBatch(prepared.get(), sets);
            ASSERT_TRUE(batch->isSuccess()) << q << "\n" << batch->getErrorMessage();
            // The batch's first column is the query number: each query's rows, as it answered alone.
            auto t = check::toResultTable(*batch);
            std::map<std::string, std::vector<check::Row>> perQuery;
            for (const auto& row : t.rows) {
                perQuery[check::render(row[0])].emplace_back(row.begin() + 1, row.end());
            }
            for (size_t s = 0; s < sets.size(); s++) {
                const auto outcome = check::compareRows(singles[s], perQuery[std::to_string(s)], check::CompareOptions{}, "alone", "in the batch");
                compared++;
                if (!outcome.equal) {
                    report("batch, query " + std::to_string(s), q, outcome.diff);
                }
            }
        }
    }
    for (const auto& s : shown) {
        ADD_FAILURE() << s;
    }
    EXPECT_EQ(different, 0);
    std::cout << "TS-D20: " << compared << " mode comparisons, " << different << " different\n";
}

// TS-G03: 10^6 random keys looked up in one batch on the GPU index against a host map, with misses, on
// integer and string keys, after inserts, deletes, a checkpoint and a reopen.
static void g03Lookups(const int64_t KEYS, const int64_t LOOKUPS, const int changes) {
    std::mt19937_64 rng(303);
    Scratch dir("g03");
    const auto path = dir.file("db");
    Engine e(path);
    e.run("CREATE NODE TABLE T(id INT64, v INT64, PRIMARY KEY(id))");
    e.run("CREATE NODE TABLE S(id STRING, v INT64, PRIMARY KEY(id))");
    std::unordered_map<int64_t, int64_t> ints;
    std::unordered_map<std::string, int64_t> strings;
    {
        std::ofstream t(dir.file("t.csv")), s(dir.file("s.csv"));
        while (static_cast<int64_t>(ints.size()) < KEYS) {
            const int64_t k = static_cast<int64_t>(rng() >> 1) - (int64_t{1} << 61);
            if (ints.emplace(k, static_cast<int64_t>(ints.size())).second) {
                t << k << "," << ints.size() - 1 << "\n";
            }
        }
        while (static_cast<int64_t>(strings.size()) < KEYS / 5) {
            const auto k = "k" + std::to_string(rng() % (KEYS * 10)) + std::string(rng() % 20, 'x');
            if (strings.emplace(k, static_cast<int64_t>(strings.size())).second) {
                s << k << "," << strings.size() - 1 << "\n";
            }
        }
    }
    e.run("COPY T FROM '" + dir.file("t.csv") + "'");
    e.run("COPY S FROM '" + dir.file("s.csv") + "'");
    std::vector<int64_t> allKeys;
    allKeys.reserve(ints.size());
    for (const auto& [k, v] : ints) {
        allKeys.push_back(k);
    }
    std::sort(allKeys.begin(), allKeys.end());
    auto checkLookups = [&](const char* when) {
        SCOPED_TRACE(when);
        // A list of keys, each row a lookup: hits, misses and repeats.
        std::vector<Value> probes;
        probes.reserve(LOOKUPS);
        Rows want;
        std::unordered_map<int64_t, int64_t> seen;
        for (int64_t i = 0; i < LOOKUPS; i++) {
            const int64_t k = rng() % 10 == 0 ? static_cast<int64_t>(rng()) : allKeys[rng() % allKeys.size()];
            probes.emplace_back(k);
            auto it = ints.find(k);
            if (it != ints.end()) {
                seen[k]++;
            }
        }
        const auto listType = LogicalType::list(LogicalType(TypeID::INT64));
        auto prepared = e.connection().prepare("UNWIND $ks AS k MATCH (n:T {id: k}) RETURN n.id, n.v, count(*)");
        ASSERT_TRUE(prepared->isSuccess()) << prepared->getErrorMessage();
        auto r = e.connection().execute(prepared.get(), {{"ks", Value::nested(listType, std::move(probes))}});
        ASSERT_TRUE(r->isSuccess()) << r->getErrorMessage();
        ASSERT_EQ(r->getNumRows(), seen.size());
        for (uint64_t i = 0; i < r->getNumRows(); i++) {
            const auto id = r->getValue(i, 0).get<int64_t>();
            ASSERT_TRUE(ints.count(id)) << id;
            ASSERT_EQ(r->getValue(i, 1).get<int64_t>(), ints.at(id));
            ASSERT_EQ(r->getValue(i, 2).get<int64_t>(), seen.at(id));
        }
        // Strings.
        std::vector<Value> stringProbes;
        std::unordered_map<std::string, int64_t> seenS;
        auto it = strings.begin();
        for (int64_t i = 0; i < KEYS / 5; i++, ++it) {
            if (it == strings.end()) {
                it = strings.begin();
            }
            if (i % 10 == 0) {
                stringProbes.emplace_back("missing" + std::to_string(i));
            } else {
                stringProbes.emplace_back(it->first);
                seenS[it->first]++;
            }
        }
        auto preparedS = e.connection().prepare("UNWIND $ks AS k MATCH (n:S {id: k}) RETURN n.id, n.v, count(*)");
        ASSERT_TRUE(preparedS->isSuccess()) << preparedS->getErrorMessage();
        auto rs = e.connection().execute(preparedS.get(), {{"ks", Value::nested(LogicalType::list(LogicalType(TypeID::STRING)), std::move(stringProbes))}});
        ASSERT_TRUE(rs->isSuccess()) << rs->getErrorMessage();
        ASSERT_EQ(rs->getNumRows(), seenS.size());
        for (uint64_t i = 0; i < rs->getNumRows(); i++) {
            const auto id = rs->getValue(i, 0).str();
            ASSERT_TRUE(strings.count(id)) << id;
            ASSERT_EQ(rs->getValue(i, 1).get<int64_t>(), strings.at(id));
            ASSERT_EQ(rs->getValue(i, 2).get<int64_t>(), seenS.at(id));
        }
    };
    checkLookups("after COPY");
    // Inserts and deletes keep the index in step with the map.
    for (int i = 0; i < changes; i++) {
        const int64_t k = static_cast<int64_t>(rng());
        if (ints.emplace(k, -i - 1).second) {
            e.run("CREATE (:T {id: " + std::to_string(k) + ", v: " + std::to_string(-i - 1) + "})");
            allKeys.push_back(k);
        }
        const int64_t gone = allKeys[rng() % allKeys.size()];
        if (ints.erase(gone)) {
            e.run("MATCH (n:T {id: " + std::to_string(gone) + "}) DELETE n");
        }
    }
    checkLookups("after inserts and deletes");
    e.run("CHECKPOINT");
    checkLookups("after a checkpoint");
    e.close();
    e.open(path);
    checkLookups("after a reopen");
}

TEST(TsGpu, G03Small) {
    g03Lookups(20000, 20000, 20);
}

TEST(TsGpu, G03Shard) {
    g03Lookups(1'000'000, 1'000'000, 400);
}

// TS-G04: skew and sizes at the edges of the representations.
static void g04Stress(const int64_t DEGREE, const int64_t LEAVES, const int64_t PARALLEL, const int stringCopies, const int64_t stringPairs) {
    auto started = std::chrono::steady_clock::now();
    auto lap = [&](const char* what) {
        const auto now = std::chrono::steady_clock::now();
        std::cout << "TS-G04 " << what << ": " << std::chrono::duration<double>(now - started).count() << " s" << std::endl;
        started = now;
    };
    const auto pairs = std::to_string(stringPairs), bytes = std::to_string(2 * stringPairs), twice = std::to_string(4 * stringPairs);
    SystemConfig config;
    config.gpuMemoryLimit = check::testGpuMemoryLimit();
    Scratch dir("g04");
    Engine e(":memory:", uint64_t{2} << 30);
    // A vertex of degree 10^7.
    e.run("CREATE NODE TABLE N(id INT64, PRIMARY KEY(id))");
    e.run("CREATE REL TABLE R(FROM N TO N, w INT64)");
    {
        std::ofstream nodes(dir.file("n.csv")), rels(dir.file("r.csv"));
        const int64_t leaves = LEAVES;
        for (int64_t i = 0; i <= leaves + 1; i++) {
            nodes << i << "\n";
        }
        for (int64_t i = 0; i < DEGREE - PARALLEL; i++) {
            rels << 0 << "," << 1 + i % leaves << "," << i % 7 << "\n";
        }
        // The last leaf gets PARALLEL edges from the hub: PARALLEL * DEGREE paths through it, past 2^31 in the
        // full size without 10^11 rows of work.
        for (int64_t i = DEGREE - PARALLEL; i < DEGREE; i++) {
            rels << 0 << "," << leaves + 1 << "," << i % 7 << "\n";
        }
    }
    e.run("COPY N FROM '" + dir.file("n.csv") + "'");
    e.run("COPY R FROM '" + dir.file("r.csv") + "'");
    std::filesystem::remove(dir.file("r.csv"));
    lap("load");
    int64_t weight = 0;
    for (int64_t i = 0; i < DEGREE; i++) {
        weight += i % 7;
    }
    const auto perLeaf = std::to_string((DEGREE - PARALLEL + LEAVES - 1) / LEAVES); // Leaves 1 and 5 get the rounded-up share.
    const auto special = std::to_string(LEAVES + 1);
    EXPECT_EQ(e.rows("MATCH (a:N {id: 0})-[r:R]->(b) RETURN count(*), sum(r.w)"), Rows{std::to_string(DEGREE) + "|" + std::to_string(weight)});
    EXPECT_EQ(e.rows("MATCH (a:N {id: 1})<-[r:R]-(b) RETURN count(*)"), Rows{perLeaf});
    EXPECT_EQ(e.rows("MATCH (a:N {id: 0})-[r:R]->(b:N {id: 5}) RETURN count(*)"), Rows{perLeaf});
    lap("one hop");
    // Two hops from a hub through a leaf: 10^7 * 10^4 paths, counted without being listed.
    EXPECT_EQ(e.rows("MATCH (b:N {id: " + special + "})<-[:R]-(a:N)-[:R]->(c:N) RETURN count(*)"), Rows{std::to_string(PARALLEL * DEGREE)})
        << "a count that passes 2^31 rows in the full size";
    lap("count over 2^31");
    // Listing them cannot fit in a cudf table (2^31 rows): an error, not a wrong answer or a crash.
    auto too = e.attempt("MATCH (b:N {id: " + special + "})<-[:R]-(a:N)-[:R]->(c:N) RETURN b.id, c.id");
    if (too.ok) {
        EXPECT_EQ(too.rows.size(), static_cast<size_t>(PARALLEL * DEGREE));
    } else {
        std::cout << "TS-G04, a result over 2^31 rows: " << too.error.substr(0, 200) << "\n";
    }
    EXPECT_EQ(e.rows("RETURN 1"), Rows{"1"}) << "the database goes on after that";
    lap("list over 2^31");

    // Long strings.
    e.run("CREATE NODE TABLE L(id INT64, s STRING, PRIMARY KEY(id))");
    e.run("CREATE (:L {id: 1, s: repeat('ab', " + pairs + ")})");
    EXPECT_EQ(e.rows("MATCH (l:L) RETURN size(l.s), left(l.s, 3), right(l.s, 3), size(upper(l.s)), size(l.s + l.s), l.s STARTS WITH 'abab', l.s = repeat('ab', " + pairs + ")"),
        Rows{bytes + "|aba|bab|" + bytes + "|" + twice + "|true|true"});
    const auto copies = std::to_string(stringCopies);
    e.run("UNWIND range(2, " + std::to_string(stringCopies + 1) + ") AS i MATCH (l:L {id: 1}) CREATE (:L {id: i, s: l.s + string(i)})");
    EXPECT_EQ(e.rows("MATCH (l:L) WHERE l.id > 1 RETURN count(*), min(size(l.s))"), Rows{copies + "|" + std::to_string(2 * stringPairs + 1)});
    EXPECT_EQ(e.rows("MATCH (l:L) WHERE l.id > 1 RETURN count(DISTINCT l.s)"), Rows{copies});

    lap("long strings");
    // Deep nesting: a value and a column.
    std::string type = "INT64", literal = "1";
    for (int d = 0; d < 12; d++) {
        if (d % 2 == 0) {
            type += "[]";
            literal = "[" + literal + ", " + literal + "]";
        } else {
            type = "STRUCT(a " + type + ", b INT64)";
            literal = "{a: " + literal + ", b: " + std::to_string(d) + "}";
        }
    }
    e.run("CREATE NODE TABLE D(id INT64, v " + type + ", PRIMARY KEY(id))");
    e.run("CREATE (:D {id: 1, v: " + literal + "})");
    e.run("CREATE (:D {id: 2, v: " + literal + "})");
    const auto got = e.rows("MATCH (d:D) RETURN d.v");
    ASSERT_EQ(got.size(), 2u);
    EXPECT_EQ(got[0], got[1]);
    EXPECT_EQ(e.rows("RETURN " + literal + " = " + literal), Rows{"true"});
    EXPECT_EQ(e.rows("MATCH (d:D) RETURN size(d.v.a), d.v.b ORDER BY d.id"), (Rows{"2|11", "2|11"}));
    e.run("CHECKPOINT");
    EXPECT_EQ(e.rows("MATCH (d:D) RETURN d.v"), got);
}

TEST(TsGpu, G04Small) {
    g04Stress(100000, 100, 20, 3, 100000);
}

TEST(TsGpu, G04Shard) {
    g04Stress(10'000'000, 1000, 300, 40, 8'000'000); // 40 strings of 16 MB: count(DISTINCT) on them passes the 2 GiB cap.
}

// This binary again, running one test with the given environment. gpu_memory_limit takes effect at the first
// Database of a process (gpu::initialize), so anything run under another limit needs a process of its own.
static int runSelf(const std::string& filter, const std::vector<std::pair<std::string, std::string>>& env) {
    char self[4096];
    const auto n = ::readlink("/proc/self/exe", self, sizeof(self) - 1);
    self[n] = 0;
    std::cout.flush();
    const pid_t pid = ::fork();
    if (pid == 0) {
        for (const auto& [name, value] : env) {
            ::setenv(name.c_str(), value.c_str(), 1);
        }
        ::unsetenv("CREEKDB_ISSUE_LEDGER");
        const std::string arg = "--gtest_filter=" + filter;
        ::execl(self, self, arg.c_str(), nullptr);
        ::_exit(127);
    }
    int status = 0;
    ::waitpid(pid, &status, 0);
    return status;
}

// TS-G02: GPU decoding (GM-03) against the host, every column chunk of the test databases.
// There is no second, CPU decoder to compare with: the answer is the plain column as storage holds it, copied
// to the host before the encoder sees it, and the decoded column is copied over and compared byte by byte,
// floats by their bits, NULL masks row by row. What a NULL row's slot holds is not compared
// (src/storage/compression.h promises the bits of valid rows).
namespace {

void hostCopy(void* host, const void* device, size_t bytes) {
    GG_CUDA_CHECK(cudaMemcpyAsync(host, device, bytes, cudaMemcpyDeviceToHost, gpu::stream().get()));
    gpu::stream().wait();
}

std::vector<char> hostBytes(const void* device, size_t bytes) {
    std::vector<char> host(bytes);
    if (bytes > 0) {
        hostCopy(host.data(), device, bytes);
    }
    return host;
}

// A column on the host. Rows of `data`, `offsets` and `mask` count from the view's offset.
struct HostColumn {
    cudf::type_id type = cudf::type_id::EMPTY;
    int64_t size = 0;
    int64_t maskOffset = 0;
    int64_t structOffset = 0;
    size_t width = 0;
    std::vector<char> mask;
    std::vector<char> data;
    std::vector<int64_t> offsets;
    std::vector<HostColumn> children;

    bool valid(int64_t row) const {
        if (mask.empty()) {
            return true;
        }
        const auto bit = row + maskOffset;
        return (static_cast<uint8_t>(mask[static_cast<size_t>(bit / 8)]) >> (bit % 8)) & 1;
    }
};

std::vector<int64_t> hostOffsets(const cudf::column_view& offsets, int64_t first, int64_t count) {
    std::vector<int64_t> out(static_cast<size_t>(count));
    const auto at = first + offsets.offset();
    if (offsets.type().id() == cudf::type_id::INT64) {
        hostCopy(out.data(), offsets.head<int64_t>() + at, static_cast<size_t>(count) * 8);
    } else {
        std::vector<int32_t> narrow(static_cast<size_t>(count));
        hostCopy(narrow.data(), offsets.head<int32_t>() + at, static_cast<size_t>(count) * 4);
        std::copy(narrow.begin(), narrow.end(), out.begin());
    }
    return out;
}

HostColumn hostColumn(const cudf::column_view& c) {
    HostColumn out;
    out.type = c.type().id();
    out.size = c.size();
    if (c.nullable()) {
        // The whole words up to the last row, so that bits keep their positions.
        out.maskOffset = c.offset();
        out.mask = hostBytes(c.null_mask(), cudf::bitmask_allocation_size_bytes(c.offset() + c.size()));
    }
    if (c.size() == 0) {
        return out;
    }
    switch (out.type) {
    case cudf::type_id::STRING: {
        if (c.num_children() == 0) {
            break; // Every row NULL.
        }
        out.offsets = hostOffsets(c.child(cudf::strings_column_view::offsets_column_index), c.offset(), c.size() + 1);
        out.data = hostBytes(c.head<char>() + out.offsets.front(), static_cast<size_t>(out.offsets.back() - out.offsets.front()));
        const auto first = out.offsets.front();
        for (auto& o : out.offsets) {
            o -= first;
        }
        break;
    }
    case cudf::type_id::LIST:
        if (c.num_children() == 0) {
            break;
        }
        out.offsets = hostOffsets(c.child(cudf::lists_column_view::offsets_column_index), c.offset(), c.size() + 1);
        out.children.push_back(hostColumn(c.child(cudf::lists_column_view::child_column_index)));
        break;
    case cudf::type_id::STRUCT:
        out.structOffset = c.offset();
        for (int i = 0; i < c.num_children(); i++) {
            out.children.push_back(hostColumn(c.child(i)));
        }
        break;
    default:
        if (!cudf::is_fixed_width(c.type())) {
            throw std::runtime_error("TS-G02: a column type this test cannot read");
        }
        out.width = cudf::size_of(c.type());
        out.data = hostBytes(c.head<char>() + static_cast<size_t>(c.offset()) * out.width, static_cast<size_t>(c.size()) * out.width);
    }
    return out;
}

void appendLength(int64_t n, std::string& out) {
    out.append(reinterpret_cast<const char*>(&n), sizeof(n));
}

// One row as bytes: validity, then the value. Two rows are bit-identical when these are.
void rowBits(const HostColumn& c, int64_t row, std::string& out) {
    if (!c.valid(row)) {
        out.push_back('\0');
        return;
    }
    out.push_back('\1');
    const auto r = static_cast<size_t>(row);
    switch (c.type) {
    case cudf::type_id::STRING:
        if (!c.offsets.empty()) {
            appendLength(c.offsets[r + 1] - c.offsets[r], out);
            out.append(c.data.data() + c.offsets[r], static_cast<size_t>(c.offsets[r + 1] - c.offsets[r]));
        }
        break;
    case cudf::type_id::LIST:
        if (!c.offsets.empty()) {
            appendLength(c.offsets[r + 1] - c.offsets[r], out);
            for (auto i = c.offsets[r]; i < c.offsets[r + 1]; i++) {
                rowBits(c.children[0], i, out);
            }
        }
        break;
    case cudf::type_id::STRUCT:
        for (const auto& child : c.children) {
            rowBits(child, row + c.structOffset, out);
        }
        break;
    default:
        out.append(c.data.data() + r * c.width, c.width);
    }
}

std::string chunkBits(const cudf::column_view& c) {
    const auto host = hostColumn(c);
    std::string out;
    for (int64_t row = 0; row < host.size; row++) {
        rowBits(host, row, out);
    }
    return out;
}

// The first row at which two columns differ, for the message.
std::string firstDifference(const cudf::column_view& want, const cudf::column_view& got) {
    const auto a = hostColumn(want);
    const auto b = hostColumn(got);
    if (a.size != b.size) {
        return "sizes " + std::to_string(a.size) + " and " + std::to_string(b.size);
    }
    for (int64_t row = 0; row < a.size; row++) {
        std::string x, y;
        rowBits(a, row, x);
        rowBits(b, row, y);
        if (x != y) {
            return "row " + std::to_string(row) + " of " + std::to_string(a.size);
        }
    }
    return "no row differs";
}

struct G02Count {
    std::map<std::string, int64_t> encodings; // the outermost, and the children of nested columns
    int64_t chunks = 0;
    int64_t rows = 0;
    int64_t differ = 0;
    int64_t plainBytes = 0;
    int64_t compressedBytes = 0;
    void addEncodings(const storage::CompressedColumn& c) {
        encodings[c.name()]++;
        for (const auto& child : c.children) {
            addEncodings(*child);
        }
    }
};

template <class F>
void forEachChunk(storage::StorageManager& storage, F visit) {
    auto txn = storage.beginReadOnly();
    for (auto table : txn->catalog().tables()) {
        std::vector<catalog::table_id_t> ids;
        if (table->isNode()) {
            ids.push_back(table->id);
        } else {
            for (auto& conn : table->connections) {
                ids.push_back(conn.id);
            }
        }
        std::vector<catalog::property_id_t> columns;
        for (auto& p : table->properties) {
            columns.push_back(p.id);
        }
        if (!table->isNode()) {
            columns.push_back(storage::SRC_COLUMN);
            columns.push_back(storage::DST_COLUMN);
        }
        if (table->temporal.systemVersioning) {
            columns.push_back(storage::TX_FROM_COLUMN);
            columns.push_back(storage::TX_TO_COLUMN);
        }
        for (auto id : ids) {
            for (uint32_t s = 0; s < txn->numSegments(id); s++) {
                for (auto column : columns) {
                    auto rows = txn->readSegment(id, s, {column});
                    visit(table->name + "/" + std::to_string(id) + "/" + std::to_string(s) + "/" + std::to_string(column), rows.table->view().column(0));
                }
            }
        }
    }
}

// Every chunk through the encoder and the decoder. A chunk the encoder declines has no GPU form to decode
// (compressColumn: no encoding for the type, or under 10% saved); compressColumn is then forced on nothing and
// the chunk counts as "none".
void g02RoundTrips(Database& db, const std::string& what, G02Count& count) {
    forEachChunk(db.impl().storage(), [&](const std::string& name, const cudf::column_view& column) {
        count.chunks++;
        count.rows += column.size();
        const auto want = chunkBits(column);
        const auto compressed = storage::compressColumn(column);
        count.plainBytes += static_cast<int64_t>(want.size());
        if (!compressed) {
            count.encodings["none"]++;
            count.compressedBytes += static_cast<int64_t>(want.size());
            return;
        }
        count.addEncodings(*compressed);
        count.compressedBytes += static_cast<int64_t>(compressed->bytes());
        const auto back = storage::decompressColumn(*compressed);
        const bool same = back->type() == column.type() && back->null_count() == column.null_count() && chunkBits(back->view()) == want;
        if (!same) {
            count.differ++;
            ADD_FAILURE() << what << " chunk " << name << " (" << compressed->name() << "): " << firstDifference(column, back->view());
        }
    });
}

// Values at the edges of each encoding, on the host, so that the file is the answer.
std::vector<std::string> g02EdgeDatabase(const Scratch& dir, const int64_t rows) {
    std::mt19937_64 rng(202);
    const auto csv = dir.file("edges.csv");
    std::ofstream out(csv);
    const std::vector<std::string> specials = {"nan", "inf", "-inf", "-0.0", "0.0", "1e-310", "1.7976931348623157e308", "-2.2250738585072014e-308", "0.1", "3.3333333333333335"};
    const std::vector<std::string> words = {"alpha", "beta", "gamma", "", "delta;epsilon", "\xC3\xA9t\xC3\xA9"};
    const std::string longText(5000, 'x');
    auto maybe = [&](const std::string& v, unsigned percentNull) { return rng() % 100 < percentNull ? std::string() : v; };
    for (int64_t i = 0; i < rows; i++) {
        std::string nums = "[";
        for (uint64_t k = 0, n = rng() % 5; k < n; k++) {
            nums += (k ? "," : "") + std::to_string(static_cast<int64_t>(rng()) >> (rng() % 64));
        }
        nums += "]";
        out << i                                                                             // id: ascends
            << ',' << static_cast<int>(static_cast<int8_t>(rng()))                            // full range of each width
            << ',' << static_cast<int16_t>(rng())
            << ',' << static_cast<int32_t>(rng())
            << ',' << static_cast<int64_t>(rng())
            << ',' << static_cast<uint64_t>(rng())
            << ',' << 1000000 + static_cast<int64_t>(rng() % 16)                              // narrow, with a large minimum
            << ',' << 42                                                                      // one value
            << ',' << maybe(std::to_string(static_cast<int64_t>(rng() % 1000)), 30)           // with NULLs
            << ','                                                                            // all NULL
            << ',' << static_cast<double>(static_cast<int64_t>(rng() % 100000)) / 100.0       // two decimals: ALP
            << ',' << (rng() % 20 == 0 ? specials[rng() % specials.size()] : std::to_string(static_cast<double>(rng() % 100000) / 100.0))
            << ',' << std::bit_cast<double>(rng() | (uint64_t{1} << 52))                      // no pattern
            << ',' << static_cast<float>(rng() % 1000) / 8.0f
            << ',' << (rng() % 2 ? "true" : "false")
            << ',' << maybe(words[rng() % words.size()], 10)                                  // few distinct
            << ',' << maybe(std::to_string(rng()) + (i % 2000 == 0 ? longText : std::string()), 5) // many distinct
            << ',' << "2000-01-01"
            << ',' << (1970 + rng() % 100) << "-0" << (1 + rng() % 9) << "-1" << rng() % 10
            << ',' << (1970 + rng() % 100) << "-0" << (1 + rng() % 9) << "-1" << rng() % 10 << " 0" << rng() % 10 << ":3" << rng() % 10 << ":00"
            << ",\"" << nums << "\"\n";
    }
    out.close();
    std::vector<std::string> statements = {
        "CREATE NODE TABLE Edge(id INT64, i8 INT8, i16 INT16, i32 INT32, i64 INT64, u64 UINT64, narrow INT64, one INT64, gaps INT64, empty INT64, cents DOUBLE, odd DOUBLE, noise DOUBLE, f FLOAT, b BOOL, word STRING, text STRING, day0 DATE, day DATE, ts TIMESTAMP, nums INT64[], PRIMARY KEY(id))",
        "COPY Edge FROM \"" + csv + "\"",
        "CREATE NODE TABLE Nest(id INT64, big INT128, money DECIMAL(18, 4), span INTERVAL, st STRUCT(a INT64, b STRING, c DOUBLE[]), ll STRING[][], arr DOUBLE[3], PRIMARY KEY(id))",
        "UNWIND range(0, " + std::to_string(rows / 2) + ") AS i CREATE (:Nest {id: i, big: CAST(i AS INT128) * CAST('1000000000000000000000000000000' AS INT128), money: CAST(i / 8.0 AS DECIMAL(18, 4)), span: to_days(i % 40), "
            "st: CASE WHEN i % 7 = 0 THEN NULL ELSE {a: i * i, b: 'n' + CAST(i % 50 AS STRING), c: [i / 4.0, 0.5]} END, ll: [['a', CAST(i AS STRING)], [], CASE WHEN i % 3 = 0 THEN NULL ELSE ['z'] END], arr: [i * 0.25, 1.0, 2.5]})",
        "CREATE NODE TABLE V(id INT64, x INT64, s STRING, PRIMARY KEY(id)) WITH SYSTEM VERSIONING",
        "CREATE REL TABLE W(FROM V TO V, w DOUBLE, at TIMESTAMP, EVENT TIME (at))",
        "UNWIND range(0, " + std::to_string(rows / 4) + ") AS i CREATE (:V {id: i, x: i % 10, s: 'v' + CAST(i % 3 AS STRING)})",
        "MATCH (a:V), (b:V) WHERE b.id = (a.id + 1) % 1000 AND a.id < 1000 CREATE (a)-[:W {w: a.id * 0.5, at: timestamp('2024-01-01 00:00:00') + to_days(a.id % 365)}]->(b)",
        "MATCH (a:V) WHERE a.id % 5 = 0 SET a.x = a.x + 1",
        "MATCH (a:V) WHERE a.id % 7 = 0 SET a.s = 'changed'",
        "MATCH (a:V) WHERE a.id % 11 = 0 AND a.id > 1001 DELETE a",
    };
    return statements;
}

} // namespace

static void g02Chunks(const int64_t edgeRows, const bool everyDatabase) {
    SystemConfig config;
    config.gpuMemoryLimit = check::testGpuMemoryLimit();
    config.segmentSizeLog2 = 14;
    G02Count generated;
    Scratch dir("g02");
    const auto path = dir.file("db");
    std::map<std::string, std::string> snapshot;
    {
        Database db(path, config);
        Connection c(&db);
        for (const auto& s : g02EdgeDatabase(dir, edgeRows)) {
            auto r = c.query(s);
            ASSERT_TRUE(r->isSuccess()) << s << "\n" << r->getErrorMessage();
        }
        for (const auto& s : makeDiffDataset(dir, 2020, 300).statements) {
            auto r = c.query(s);
            ASSERT_TRUE(r->isSuccess()) << s << "\n" << r->getErrorMessage();
        }
        g02RoundTrips(db, "generated", generated);
        ASSERT_TRUE(c.query("CHECKPOINT")->isSuccess());
        forEachChunk(db.impl().storage(), [&](const std::string& name, const cudf::column_view& column) {
            snapshot[name] = chunkBits(column);
        });
    }
    for (const char* encoding : {"CONSTANT", "BITPACK", "ALP", "DICT", "STRING_LENGTHS", "STRUCT", "LIST", "DELTA"}) {
        EXPECT_GT(generated.encodings[encoding], 0) << encoding << " was never chosen";
    }
    auto print = [](const std::string& what, const G02Count& c) {
        std::cout << "TS-G02: " << what << ": " << c.chunks << " chunks, " << c.rows << " rows, " << c.plainBytes << " bytes as compared, " << c.compressedBytes << " compressed, " << c.differ << " differ; encodings:";
        for (const auto& [name, n] : c.encodings) {
            std::cout << " " << name << "=" << n;
        }
        std::cout << "\n";
    };
    print("generated database", generated);
    EXPECT_EQ(generated.differ, 0);

    // The same database through the buffer manager: a cache that holds its chunks compressed but not plain makes it
    // compress rather than evict, so that a second scan decodes in the path queries take.
    {
        SystemConfig tight = config;
        tight.gpuCacheLimit = static_cast<uint64_t>(generated.compressedBytes) / 4 * 5;
        Database db(path, tight);
        int64_t differ = 0, seen = 0;
        for (int pass = 0; pass < 2; pass++) { // The first loads and compresses; the second decodes what stayed.
            forEachChunk(db.impl().storage(), [&](const std::string& name, const cudf::column_view& column) {
                seen++;
                const auto it = snapshot.find(name);
                if (it == snapshot.end() || it->second != chunkBits(column)) {
                    differ++;
                    ADD_FAILURE() << "chunk " << name << " read from the cache differs";
                }
            });
        }
        const auto stats = db.impl().storage().bufferManager().stats();
        std::cout << "TS-G02: read back under a " << (tight.gpuCacheLimit >> 20) << " MiB cache: " << seen << " chunk reads over 2 passes, " << differ << " differ; " << stats.decodes << " decodes, " << stats.compressedChunks << " chunks resident compressed\n";
        EXPECT_GT(stats.decodes, 0u);
    }

    if (!everyDatabase) {
        return;
    }
    // LDBC SF0.1, the database the storage tests load.
    const std::string ldbc = refcorpus::ladybugDataset() + "ldbc-sf01/";
    CREEKDB_REQUIRE_REF_CORPUS(ldbc);
    Database db(":memory:", config);
    Connection c(&db);
    std::ifstream schema(ldbc + "schema.cypher");
    for (std::string line; std::getline(schema, line);) {
        if (!line.empty()) {
            ASSERT_TRUE(c.query(line)->isSuccess()) << line;
        }
    }
    std::ifstream copies(ldbc + "copy.cypher");
    for (std::string line; std::getline(copies, line);) {
        if (!line.empty()) {
            const auto at = line.find("dataset/ldbc-sf01/");
            const auto statement = line.substr(0, line.find('"') + 1) + ldbc + line.substr(at + 18);
            ASSERT_TRUE(c.query(statement)->isSuccess()) << statement;
        }
    }
    G02Count count;
    g02RoundTrips(db, "ldbc-sf01", count);
    print("ldbc-sf01", count);
    EXPECT_EQ(count.differ, 0);
}

TEST(TsGpu, G02Small) {
    g02Chunks(20000, false);
}

TEST(TsGpu, G02Shard) {
    g02Chunks(400000, true);
}

// TS-G05: a device limit at a tenth of the working set, answers from the reference.
static void g05LowMemory(const int persons) {
    Scratch dir("g05");
    runDatagen(dir.file("data"), persons, 8, 0.8, 11);
    const auto statements = datagenStatements(dir.file("data"));
    const auto path = dir.file("db");
    // Loaded under the normal limit, read under the small one.
    uint64_t rows = 0;
    {
        Engine e(path);
        for (const auto& s : statements) {
            auto o = e.attempt(s);
            ASSERT_TRUE(o.ok) << s << "\n" << o.error;
        }
        e.run("CHECKPOINT");
        rows = static_cast<uint64_t>(std::stoll(e.rows("MATCH ()-[k:Knows]->() RETURN count(*)")[0]));
    }
    // What the queries read: the Knows and Person columns and their topologies, at 8 bytes a cell.
    const uint64_t workingSet = (rows * 8 * 5 + static_cast<uint64_t>(persons) * 8 * 8);
    const uint64_t limit = workingSet / 10;
    std::cout << "TS-G05: Knows " << rows << " rows, working set about " << (workingSet >> 20) << " MiB, device limit " << (limit >> 20) << " MiB\n";
    auto under = [&](uint64_t bytes) {
        const int status = runSelf("TsGpuChild.G05UnderLimit", {{"CREEKDB_TS_G05_DB", path}, {"CREEKDB_TS_G05_DATA", dir.file("data")}, {"CREEKDB_TS_G05_LIMIT", std::to_string(bytes)}});
        return WIFEXITED(status) && WEXITSTATUS(status) == 0;
    };
    const bool passed = under(limit);
    EXPECT_TRUE(passed) << "not every query answers under a device limit of a tenth of the working set";
    if (!passed) {
        // How far off: the lowest doubling of the limit under which every query answers.
        for (uint64_t bytes = limit * 2; bytes <= uint64_t{1} << 30; bytes *= 2) {
            if (under(bytes)) {
                std::cout << "TS-G05: every query answers from a device limit of " << (bytes >> 20) << " MiB, " << static_cast<double>(bytes) / static_cast<double>(workingSet) << " of the working set estimate\n";
                break;
            }
        }
    }
}

TEST(TsGpuChild, G05UnderLimit) {
    const char* path = std::getenv("CREEKDB_TS_G05_DB");
    if (!path) {
        GTEST_SKIP() << "only run by TS-G05";
    }
    const uint64_t limit = std::stoull(std::getenv("CREEKDB_TS_G05_LIMIT"));
    Scratch refDir("g05ref");
    ReferenceDb reference(refDir, datagenStatements(std::getenv("CREEKDB_TS_G05_DATA")));
    const auto want = reference.run(socialQueries(), 600);
    Engine low(path, limit);
    ASSERT_EQ(gpu::memoryLimit(), limit);
    low.run("CALL timeout=300000");
    int same = 0, failed = 0;
    for (size_t i = 0; i < socialQueries().size(); i++) {
        ASSERT_TRUE(want[i].has_value()) << socialQueries()[i];
        std::string diff;
        const auto kind = compareOutcome(*want[i], runOurs(low, socialQueries()[i]), socialQueries()[i], &diff);
        // A clean out-of-memory is counted, not shown query by query; a wrong answer is a failure of its own.
        EXPECT_TRUE(kind == DiffKind::SAME || (kind == DiffKind::OURS_FAILED && isResourceError(diff))) << socialQueries()[i] << "\n" << diff;
        same += kind == DiffKind::SAME;
        failed += kind != DiffKind::SAME;
    }
    EXPECT_EQ(low.rows("RETURN 1"), Rows{"1"});
    const auto stats = low.database().impl().storage().bufferManager().stats();
    std::cout << "TS-G05: device limit " << (limit >> 20) << " MiB: " << same << " queries the same, " << failed << " out of memory; " << stats.evictions << " evictions, " << stats.decodes << " decodes, " << stats.spills << " spills\n" << std::flush;
    EXPECT_EQ(failed, 0);
}

// What surrounds the limit: a later Database changes it, what does not fit goes to host memory, and past the
// host limit too the error says what the limits are.
TEST(TsGpuChild, G05Limits) {
    if (!std::getenv("CREEKDB_TS_G05_LIMITS")) {
        GTEST_SKIP() << "only run by TS-G05";
    }
    const std::string query = "UNWIND range(1, 2000000) AS x WITH x ORDER BY x DESC RETURN sum(x), min(x), count(*)";
    {
        Engine a(":memory:", uint64_t{64} << 20);
        EXPECT_EQ(gpu::memoryLimit(), uint64_t{64} << 20);
    }
    const uint64_t limit = uint64_t{4} << 20;
    Engine small(":memory:", limit);
    EXPECT_EQ(gpu::memoryLimit(), limit) << "a later Database with a limit of its own";
    gpu::resetMemoryPeak();
    const auto before = gpu::hostOverflow();
    EXPECT_EQ(small.rows(query), Rows{"2000001000000|1|2000000"});
    const auto after = gpu::hostOverflow();
    EXPECT_GT(after.allocations, before.allocations) << "16 MiB of rows under a limit of 4 MiB";
    EXPECT_GT(after.peakBytes, uint64_t{1} << 20);
    EXPECT_EQ(after.bytes, before.bytes) << "the host memory is given back after the statement";
    EXPECT_LE(gpu::memoryPeak(), limit + (uint64_t{2} << 20)) << "the device pool works in 2 MiB pages";
    // Past both limits.
    gpu::setHostOverflowLimit(uint64_t{1} << 20);
    auto failed = small.attempt(query);
    ASSERT_FALSE(failed.ok);
    std::cout << "TS-G05, past both limits: " << failed.error << "\n";
    EXPECT_NE(failed.error.find("Out of memory"), std::string::npos) << failed.error;
    EXPECT_NE(failed.error.find("hostMemoryLimit"), std::string::npos) << failed.error;
    EXPECT_EQ(failed.error.find("RMM"), std::string::npos) << failed.error;
    gpu::setHostOverflowLimit(0);
    EXPECT_EQ(small.rows(query), Rows{"2000001000000|1|2000000"}) << "and goes on when there is room again";
    // A topology past its share stays in host memory; padded when a node table grows, built again after writes.
    small.run("CREATE NODE TABLE N(id INT64, PRIMARY KEY(id))");
    small.run("CREATE REL TABLE E(FROM N TO N, w INT64)");
    small.run("CREATE NODE TABLE M(id INT64, PRIMARY KEY(id))");
    small.run("CREATE REL TABLE F(FROM N TO M)");
    small.run("UNWIND range(0, 99999) AS i CREATE (:N {id: i})");
    small.run("MATCH (a:N) WHERE a.id < 40000 UNWIND range(1, 5) AS d MATCH (b:N {id: (a.id + d) % 100000}) CREATE (a)-[:E {w: d}]->(b)");
    EXPECT_EQ(small.rows("MATCH (a:N)-[e:E]->(b:N) WHERE a.id % 2 = 0 RETURN count(*), sum(e.w), sum(b.id - a.id)"), Rows{"100000|300000|300000"});
    EXPECT_EQ(small.rows("MATCH (a:N {id: 7})-[:E*1..2]->(b:N) RETURN count(*)"), Rows{"30"});
    small.run("CREATE (:N {id: 100000})");
    EXPECT_EQ(small.rows("MATCH (a:N)-[e:E]->(b:N) RETURN count(*)"), Rows{"200000"});
    EXPECT_EQ(small.rows("MATCH (a:N {id: 100000})-[e:E]->(b:N) RETURN count(*)"), Rows{"0"});
    small.run("MATCH (a:N {id: 100000}), (b:N {id: 0}) CREATE (a)-[:E {w: 1}]->(b)");
    EXPECT_EQ(small.rows("MATCH (a:N {id: 100000})-[e:E]->(b:N) RETURN b.id, e.w"), Rows{"0|1"});
    EXPECT_EQ(small.rows("MATCH (a:N {id: 0})<-[e:E]-(b:N) WHERE b.id = 100000 RETURN count(*)"), Rows{"1"});
    EXPECT_EQ(gpu::hostOverflow().bytes > 0, true) << "the topology";
    // Too large for the device, no end node read: the rel table is scanned, and these are the same answers.
    EXPECT_EQ(small.rows("MATCH ()-[e:E]->() RETURN count(*), sum(e.w)"), Rows{"200001|600001"});
    EXPECT_EQ(small.rows("MATCH (a:N)-[e:E]->(b:N) RETURN count(a), count(b), count(e)"), Rows{"200001|200001|200001"});
    EXPECT_EQ(small.rows("OPTIONAL MATCH ()-[e:E]->() RETURN count(e)"), Rows{"200001"});
    EXPECT_EQ(small.rows("MATCH (a:N)-[e:E]->(b:M) RETURN count(*)"), Rows{"0"});
    small.run("MATCH (a:N {id: 100000})-[e:E]->(b:N) DELETE e");
    EXPECT_EQ(small.rows("MATCH ()-[e:E]->() RETURN count(*), sum(e.w)"), Rows{"200000|600000"});
    EXPECT_EQ(small.rows("MATCH ()-[e:E]->(b:N) WHERE id(b) = id(b) RETURN count(*), min(e.w)"), Rows{"200000|1"});
    EXPECT_EQ(small.rows("MATCH ()-[e:E]->() WHERE e.w = 2 RETURN count(*)"), Rows{"40000"});
    EXPECT_EQ(small.rows("MATCH ()<-[e:E]-() RETURN count(*)"), Rows{"200000"});
    EXPECT_EQ(small.rows("MATCH ()-[e:E]-() RETURN count(*)"), Rows{"400000"});
    EXPECT_EQ(small.rows("MATCH (a:N)-[e:E]->(a) RETURN count(*)"), Rows{"0"});
}

TEST(TsGpu, G05Limits) {
    const int status = runSelf("TsGpuChild.G05Limits", {{"CREEKDB_TS_G05_LIMITS", "1"}});
    EXPECT_TRUE(WIFEXITED(status) && WEXITSTATUS(status) == 0) << "status " << status;
}

TEST(TsGpu, G05Small) {
    CREEKDB_REQUIRE_REFERENCE();
    g05LowMemory(5000);
}

TEST(TsGpu, G05Shard) {
    CREEKDB_REQUIRE_REFERENCE();
    g05LowMemory(200000);
}

// TS-G06: CUDA calls fail at random points of random statements (only the engine's own GG_CUDA_CHECK sites: calls
// inside libcudf are out of reach), then device allocations do (under the retry adaptor, so every allocation of
// the engine and of libcudf). A read fails or answers correctly; a write fails with no effect or is complete; the
// database goes on with its contents unchanged. Then a device limit that no query fits in (out of memory for
// real), and an illegal access in a child process.
static const std::vector<std::string>& g06Reads() {
    static const std::vector<std::string> reads = {
        "MATCH (a:N)-[e:E]->(b:N) RETURN a.id, b.id, e.w",
        "MATCH (a:N) RETURN a.x % 3, count(*), sum(a.x)",
        "MATCH (a:N)-[:E]->(b:N)-[:E]->(c:N) RETURN a.id, c.id, count(*)",
        "MATCH (a:N)-[:E*1..2]->(b:N) RETURN a.id, count(*)",
        "MATCH (a:N) OPTIONAL MATCH (a)-[:F]->(p:P) RETURN a.id, p.y ORDER BY a.id",
    };
    return reads;
}

static std::string joined(const Rows& rows) {
    std::string out;
    for (const auto& r : rows) {
        out += r + "\n";
    }
    return out;
}

static void g06Faults(const int iterations) {
    std::mt19937_64 rng(606);
    Scratch dir("g06");
    const auto path = dir.file("db");
    Engine e(path);
    for (const auto& s : WriteWorkload::plainSchema()) {
        e.run(s);
    }
    Scratch csv("g06csv");
    WriteWorkload workload(66, csv, false);
    for (int i = 0; i < 60; i++) {
        auto step = workload.next();
        for (const auto& s : step.statements) {
            e.attempt(s);
        }
    }
    const auto dumps = WriteWorkload::dumpQueries();
    auto state = [&] {
        std::vector<Rows> s;
        for (const auto& q : dumps) {
            s.push_back(sorted(e.rows(q)));
        }
        return s;
    };
    const auto& reads = g06Reads();
    std::vector<Rows> truth;
    for (const auto& q : reads) {
        truth.push_back(sorted(e.rows(q)));
    }
    int64_t failedReads = 0, goodReads = 0, failedWrites = 0, goodWrites = 0;
    for (int i = 0; i < iterations; i++) {
        const auto& q = reads[rng() % reads.size()];
        const size_t index = static_cast<size_t>(&q - reads.data());
        gpu::injectCudaErrors(1 + static_cast<int>(rng() % 2), static_cast<int>(rng() % 40));
        auto o = e.attempt(q);
        gpu::injectCudaErrors(0, 0);
        if (o.ok) {
            ASSERT_EQ(sorted(o.rows), truth[index]) << "a read under injection gave a wrong answer: " << q;
            goodReads++;
        } else {
            failedReads++;
        }
        ASSERT_FALSE(gpu::contextLost()) << "injected errors are not a lost context: " << o.error;
        if (i % 10 == 0) {
            // Writes: all or nothing.
            const auto before = state();
            const int64_t id = 100000 + i;
            const std::string insert = "CREATE (:N {id: " + std::to_string(id) + ", x: 1, s: 'w'})";
            gpu::injectCudaErrors(1, static_cast<int>(rng() % 40));
            auto w = e.attempt(insert);
            gpu::injectCudaErrors(0, 0);
            const auto count = e.rows("MATCH (n:N {id: " + std::to_string(id) + "}) RETURN count(*)");
            if (w.ok) {
                EXPECT_EQ(count, Rows{"1"});
                goodWrites++;
                e.run("MATCH (n:N {id: " + std::to_string(id) + "}) DELETE n");
            } else {
                EXPECT_EQ(count, Rows{"0"}) << "a failed write left its row: " << w.error;
                failedWrites++;
            }
            EXPECT_EQ(state(), before);
        }
    }
    EXPECT_GT(failedReads, 0);
    for (size_t i = 0; i < reads.size(); i++) {
        EXPECT_EQ(sorted(e.rows(reads[i])), truth[i]) << "after the injections";
    }
    std::cout << "TS-G06: reads under injection: " << goodReads << " right, " << failedReads << " failed, none wrong; writes: " << goodWrites << " complete, " << failedWrites << " without effect\n";

    // Simulated out of memory: allocations fail at random points of random statements, a few (eviction and a retry
    // may answer those) or all of them from there on. The same rules hold.
    int64_t oomFailedReads = 0, oomGoodReads = 0, oomFailedWrites = 0, oomGoodWrites = 0;
    for (int i = 0; i < iterations; i++) {
        const size_t index = rng() % reads.size();
        const auto skip = static_cast<int64_t>(rng() % 30); // These statements allocate a few dozen times.
        const int64_t count = rng() % 3 == 0 ? 1000000 : 1 + static_cast<int64_t>(rng() % 3);
        gpu::injectAllocationFailures(count, skip);
        auto o = e.attempt(reads[index]);
        gpu::injectAllocationFailures(0, 0);
        if (o.ok) {
            ASSERT_EQ(sorted(o.rows), truth[index]) << "a read under allocation failures gave a wrong answer: " << reads[index];
            oomGoodReads++;
        } else {
            ASSERT_TRUE(isResourceError(o.error) || o.error.find("injected") != std::string::npos) << reads[index] << "\n" << o.error;
            oomFailedReads++;
        }
        ASSERT_FALSE(gpu::contextLost()) << o.error;
        if (i % 10 == 0) {
            const auto before = state();
            const int64_t id = 200000 + i;
            const std::string insert = "CREATE (:N {id: " + std::to_string(id) + ", x: 1, s: 'w'})";
            gpu::injectAllocationFailures(rng() % 3 == 0 ? 1000000 : 1, static_cast<int64_t>(rng() % 60));
            auto w = e.attempt(insert);
            gpu::injectAllocationFailures(0, 0);
            const auto count2 = e.rows("MATCH (n:N {id: " + std::to_string(id) + "}) RETURN count(*)");
            if (w.ok) {
                EXPECT_EQ(count2, Rows{"1"});
                oomGoodWrites++;
                e.run("MATCH (n:N {id: " + std::to_string(id) + "}) DELETE n");
            } else {
                EXPECT_EQ(count2, Rows{"0"}) << "a failed write left its row: " << w.error;
                oomFailedWrites++;
            }
            EXPECT_EQ(state(), before);
        }
    }
    EXPECT_GT(oomFailedReads, 0);
    for (size_t i = 0; i < reads.size(); i++) {
        EXPECT_EQ(sorted(e.rows(reads[i])), truth[i]) << "after the allocation failures";
    }
    std::cout << "TS-G06: reads under allocation failures: " << oomGoodReads << " right, " << oomFailedReads << " failed, none wrong; writes: " << oomGoodWrites << " complete, " << oomFailedWrites << " without effect\n";
    e.close();

    // A very small device limit for real, in a process of its own. Failing is fine; a wrong answer or a crash not.
    // (These statements are small enough to fit; TS-G05 has queries that do not.)
    for (size_t i = 0; i < reads.size(); i++) {
        writeText(dir.file("truth" + std::to_string(i)), joined(truth[i]));
    }
    const int status = runSelf("TsGpuChild.G06TinyLimit", {{"CREEKDB_TS_G06_TINY", path}, {"CREEKDB_TS_G06_TRUTH", dir.file("truth")}});
    EXPECT_TRUE(WIFEXITED(status) && WEXITSTATUS(status) == 0) << "status " << status;
    // The data is still there.
    Engine again(path);
    for (size_t i = 0; i < reads.size(); i++) {
        EXPECT_EQ(sorted(again.rows(reads[i])), truth[i]);
    }
}

TEST(TsGpuChild, G06TinyLimit) {
    const char* path = std::getenv("CREEKDB_TS_G06_TINY");
    if (!path) {
        GTEST_SKIP() << "only run by TS-G06";
    }
    const std::string truth = std::getenv("CREEKDB_TS_G06_TRUTH");
    const uint64_t limit = uint64_t{64} << 10;
    std::unique_ptr<Engine> small;
    try {
        small = std::make_unique<Engine>(path, limit);
    } catch (const std::exception& error) {
        std::cout << "TS-G06: under 64 KiB the database does not open: " << std::string(error.what()).substr(0, 200) << "\n";
        return;
    }
    ASSERT_EQ(gpu::memoryLimit(), limit);
    int good = 0, failed = 0;
    const auto& reads = g06Reads();
    for (size_t i = 0; i < reads.size(); i++) {
        auto o = small->attempt(reads[i]);
        if (o.ok) {
            EXPECT_EQ(joined(sorted(o.rows)), check::readFile(truth + std::to_string(i))) << reads[i];
            good++;
        } else {
            std::cout << "TS-G06: under 64 KiB: " << o.error.substr(0, 160) << "\n";
            failed++;
        }
    }
    std::cout << "TS-G06: reads under a 64 KiB device limit: " << good << " right, " << failed << " failed\n";
    // Still serving: a statement that needs no table memory.
    auto o = small->attempt("RETURN 1 + 1");
    std::cout << "TS-G06: RETURN 1 + 1 under 64 KiB: " << (o.ok ? "answers" : o.error.substr(0, 160)) << "\n";
}

TEST(TsGpu, G06Small) {
    g06Faults(30);
}

TEST(TsGpu, G06Shard) {
    g06Faults(300);
}

// An illegal memory access poisons the CUDA context (EE-35): this process's statements then fail with a clear
// error and it stays up; the data is intact for the next process.
TEST(TsGpuChild, PoisonedContext) {
    const char* dir = std::getenv("CREEKDB_TS_G06_DIR");
    if (!dir) {
        GTEST_SKIP() << "only run by the fault test";
    }
    Engine e(dir);
    // The watcher of GPU errors starts on its own thread: give it time, so that the message below shows the fault.
    std::this_thread::sleep_for(std::chrono::seconds(2));
    gpu::injectIllegalAccess();
    auto bad = e.attempt("MATCH (n:N) RETURN sum(n.x)");
    auto after = e.attempt("MATCH (n:N) RETURN count(*)");
    std::cerr << "after the fault: " << after.error << std::endl;
    std::_Exit(!bad.ok && !after.ok && gpu::contextLost() ? 42 : 1);
}

TEST(TsGpu, PoisonedContextKeepsDataG06) {
    Scratch dir("g06p");
    const auto path = dir.file("db");
    {
        Engine e(path);
        e.run("CREATE NODE TABLE N(id INT64, x INT64, PRIMARY KEY(id))");
        e.run("UNWIND range(1, 1000) AS i CREATE (:N {id: i, x: i})");
    }
    char self[4096];
    const auto n = ::readlink("/proc/self/exe", self, sizeof(self) - 1);
    self[n] = 0;
    const pid_t pid = ::fork();
    if (pid == 0) {
        ::setenv("CREEKDB_TS_G06_DIR", path.c_str(), 1);
        ::unsetenv("CREEKDB_ISSUE_LEDGER");
        ::execl(self, self, "--gtest_filter=TsGpuChild.PoisonedContext", nullptr);
        ::_exit(127);
    }
    int status = 0;
    ::waitpid(pid, &status, 0);
    EXPECT_TRUE(WIFEXITED(status) && WEXITSTATUS(status) == 42) << "status " << status;
    Engine e(path);
    EXPECT_EQ(e.rows("MATCH (n:N) RETURN count(*), sum(n.x)"), Rows{"1000|500500"});
}
