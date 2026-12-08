// TS-D01..D03: the generators and the differential run against the reference shell.
#include <cstdlib>
#include <set>

#include "diff_harness.h"
#include "cell.h"

using namespace creekdb;
using namespace creekdb::tsuite;

namespace {

int64_t envCount(const char* name, int64_t fallback) {
    const char* v = std::getenv(name);
    return v ? std::atoll(v) : fallback;
}

std::vector<std::string> mustRunAll(Engine& e, const std::vector<std::string>& statements) {
    for (const auto& s : statements) {
        auto o = e.attempt(s);
        if (!o.ok) {
            throw std::runtime_error(s + "\n" + o.error);
        }
    }
    return statements;
}

} // namespace

// TS-D02: the share of generated queries that the reference accepts.
static void d02Acceptance(const int QUERIES) {
    Scratch dir("d02");
    auto data = makeDiffDataset(dir, 1, 60);
    ReferenceDb reference(dir, data.statements);
    CypherGenerator gen(data.schema, 2);
    std::vector<std::string> queries;
    for (int i = 0; i < QUERIES; i++) {
        queries.push_back(gen.query()->render());
    }
    int64_t ok = 0, rejected = 0, died = 0;
    std::map<std::string, int64_t> reasons;
    for (size_t at = 0; at < queries.size(); at += 200) {
        std::vector<std::string> part(queries.begin() + at, queries.begin() + std::min(at + 200, queries.size()));
        auto results = reference.run(part, 240);
        for (size_t i = 0; i < part.size(); i++) {
            if (!results[i]) {
                died++;
                continue;
            }
            if (results[i]->ok) {
                ok++;
            } else {
                rejected++;
                reasons[results[i]->errorMessage.substr(0, 70)]++;
            }
        }
    }
    std::vector<std::pair<int64_t, std::string>> top;
    for (const auto& [m, n] : reasons) {
        top.emplace_back(n, m);
    }
    std::sort(top.rbegin(), top.rend());
    for (size_t i = 0; i < top.size() && i < 25; i++) {
        std::cout << "  " << top[i].first << " x " << top[i].second << "\n";
    }
    const double share = static_cast<double>(ok) / static_cast<double>(ok + rejected);
    std::cout << "TS-D02: " << ok << " accepted, " << rejected << " rejected, " << died << " lost to timeouts: " << 100 * share << "% accepted\n";
    std::set<std::string> fns;
    for (const auto& [f, n] : gen.stats().features) {
        std::cout << "  " << f << ": " << n << "\n";
    }
    EXPECT_GT(share, 0.95);
}

TEST(TsDiff, D02Small) {
    CREEKDB_REQUIRE_REFERENCE();
    d02Acceptance(300);
}

TEST(TsDiff, D02Shard) {
    CREEKDB_REQUIRE_REFERENCE();
    d02Acceptance(5000);
}

// TS-D03: random queries on both systems, scale set by CREEKDB_TS_D03_QUERIES (the nightly size is 10^5).
namespace {

// One dataset, `queries` random queries on both systems.
void d03Round(uint64_t seedBase, int64_t round, int64_t queries, DiffCounts& all, std::vector<std::string>& failures) {
    {
        Scratch dir("d03");
        auto data = makeDiffDataset(dir, seedBase + round, 40 + 20 * static_cast<int>(round % 6));
        ReferenceDb reference(dir, data.statements);
        Engine ours;
        mustRunAll(ours, data.statements);
        ours.run("CALL timeout=20000");
        DiffRun diff(reference, ours, "ts_d03", "dataset seed " + std::to_string(seedBase + round), 25);
        CypherGenerator gen(data.schema, seedBase * 31 + round);
        diff.addQueries(gen, queries);
        const auto& c = diff.counts();
        all.same += c.same;
        all.different += c.different;
        all.oursFailed += c.oursFailed;
        all.referenceFailed += c.referenceFailed;
        all.bothFailed += c.bothFailed;
        all.resourceSkipped += c.resourceSkipped;
        failures.insert(failures.end(), diff.failures().begin(), diff.failures().end());
        all.knownReference += c.knownReference;
        all.knownDefect += c.knownDefect;
        all.unrepeatable += c.unrepeatable;
        std::cout << "TS-D03 round " << round << ": " << c.text() << std::endl;
        for (const auto& [bug, n] : c.perKnownBug) {
            std::cout << "TS-D03 round " << round << ": " << n << " x " << bug << std::endl;
        }
    }
}

} // namespace

class TsD03 : public TsShard {};
INSTANTIATE_TEST_SUITE_P(Shards, TsD03, ::testing::Range(0, 20));
INSTANTIATE_TEST_SUITE_P(Small, TsD03, ::testing::Values(-1));

// 20 shards of 500: 10,000 queries (spec 10^5 nightly, lead decision 2026-11-02).
TEST_P(TsD03, AgainstReference) {
    CREEKDB_REQUIRE_REFERENCE();
    DiffCounts all;
    std::vector<std::string> failures;
    d03Round(20261102, shard(), sized(500, 40), all, failures);
    EXPECT_EQ(all.different, 0) << "first shrunk queries are archived under " << archiveDir() << "/ts_d03";
    EXPECT_EQ(all.oursFailed, 0);
    EXPECT_GT(all.same, sized(250, 10));
}


// A debugging aid: one query (CREEKDB_TS_QUERY, or lines of the file CREEKDB_TS_QUERY_FILE) on the dataset of
// CREEKDB_TS_D03_SEED + CREEKDB_TS_ROUND, printed from both systems.
TEST(TsDiff, DISABLED_Replay) {
    CREEKDB_REQUIRE_REFERENCE();
    const int64_t round = envCount("CREEKDB_TS_ROUND", 0);
    const uint64_t seed = static_cast<uint64_t>(envCount("CREEKDB_TS_D03_SEED", 20261102)) + round;
    Scratch dir("replay");
    auto data = makeDiffDataset(dir, seed, 40 + 20 * static_cast<int>(round % 6));
    ReferenceDb reference(dir, data.statements);
    Engine ours;
    mustRunAll(ours, data.statements);
    std::vector<std::string> queries;
    if (const char* q = std::getenv("CREEKDB_TS_QUERY")) {
        queries.push_back(q);
    }
    if (const char* f = std::getenv("CREEKDB_TS_QUERY_FILE")) {
        std::ifstream in(f);
        for (std::string line; std::getline(in, line);) {
            if (!line.empty()) {
                queries.push_back(line);
            }
        }
    }
    for (const auto& q : queries) {
        auto ref = referenceAnswers(reference, {q}, 60);
        std::cout << "QUERY: " << q << "\n";
        if (!ref[0]) {
            std::cout << "reference lost\n";
            continue;
        }
        auto got = runOurs(ours, q);
        auto oursOutcome = ours.attempt(q);
        std::string diff;
        const auto kind = compareOutcome(*ref[0], got, q, &diff);
        std::cout << "kind " << static_cast<int>(kind) << " reference rows " << ref[0]->rows.size() << " error [" << ref[0]->errorMessage << "], ours rows "
                  << got.rows.size() << " error [" << got.errorMessage << "]\n" << diff << "\n";
        if (envCount("CREEKDB_TS_SHOW", 0)) {
            for (size_t i = 0; i < ref[0]->rows.size() && i < 30; i++) {
                std::cout << "  R " << check::renderRow(ref[0]->rows[i]) << "\n";
            }
            for (size_t i = 0; i < got.rows.size() && i < 30; i++) {
                std::cout << "  O " << check::renderRow(got.rows[i]) << "\n";
            }
        }
    }
}

// Debug aid: a script of statements (CREEKDB_TS_SCRIPT) on both systems, printing what each answers.
TEST(TsDiff, DISABLED_Script) {
    CREEKDB_REQUIRE_REFERENCE();
    std::ifstream in(std::getenv("CREEKDB_TS_SCRIPT"));
    Scratch dir("script");
    check::KuzuShell shell(referenceShellPath(), dir.path());
    Engine ours;
    std::vector<std::string> statements;
    for (std::string line; std::getline(in, line);) {
        if (!line.empty()) {
            statements.push_back(line);
        }
    }
    auto ref = shell.run("", statements, 120);
    for (size_t i = 0; i < statements.size(); i++) {
        std::cout << "> " << statements[i] << "\n";
        auto got = runOurs(ours, statements[i]);
        if (statements[i].rfind("CREATE", 0) == 0 && got.ok) {
            continue;
        }
        if (i < ref.results.size()) {
            const auto& r = ref.results[i];
            std::cout << "  reference: " << (r.ok ? "" : r.errorMessage) << "\n";
            for (const auto& row : r.rows) {
                std::cout << "    " << check::renderRow(row) << "\n";
            }
        }
        std::cout << "  ours: " << (got.ok ? "" : got.errorMessage) << "\n";
        for (const auto& row : got.rows) {
            std::cout << "    " << check::renderRow(row) << "\n";
        }
    }
}

// What the differential run found, as regressions.
// STRING_SPLIT keeps a last empty part (D03: string_split(left('ab;cd', 3), ';') gave [ab], the reference [ab, ]).
TEST(TsDiffRegression, StringSplitKeepsTheLastEmptyPart) {
    Engine e;
    e.run("CREATE NODE TABLE T(id INT64, s STRING, PRIMARY KEY(id))");
    e.run("CREATE (:T {id: 1, s: 'ab;'}), (:T {id: 2, s: ';'}), (:T {id: 3, s: ''}), (:T {id: 4, s: ';ab'}), (:T {id: 5, s: 'ab;;cd;'}), (:T {id: 6, s: 'a;b'})");
    EXPECT_EQ(e.rows("MATCH (t:T) RETURN t.id, size(string_split(t.s, ';')), string_split(t.s, ';')[1] ORDER BY t.id"),
        (Rows{"1|2|ab", "2|1|", "3|1|", "4|1|ab", "5|3|ab", "6|2|a"}));
    EXPECT_EQ(e.rows("RETURN size(string_split('ab;', ';')), size(string_to_array('ab;;cd;', ';'))"), Rows{"2|3"});
}

// A list quantifier over a NULL list is NULL, as in openCypher; the reference reads it as empty (SPEC_DECISIONS D16).
TEST(TsDiffRegression, QuantifierOverNullList) {
    Engine e;
    e.run("CREATE NODE TABLE T(id INT64, l INT64[], PRIMARY KEY(id))");
    e.run("CREATE (:T {id: 1, l: NULL}), (:T {id: 2, l: [1, 2]})");
    EXPECT_EQ(e.rows("MATCH (t:T) RETURN t.id, ANY(x IN t.l WHERE x > 1), ALL(x IN t.l WHERE x > 1), NONE(x IN t.l WHERE x > 1), SINGLE(x IN t.l WHERE x > 1) ORDER BY t.id"),
        (Rows{"1||||", "2|true|false|false|true"}));
}

// A predicate on a named path of a later MATCH reads the path's rels (D03: "column _r0._DST needs rel _r0").
TEST(TsDiffRegression, PredicateOnPathOfLaterMatch) {
    Engine e;
    for (const std::string s : {"CREATE NODE TABLE A(id INT64, PRIMARY KEY(id))", "CREATE NODE TABLE B(id INT64, PRIMARY KEY(id))", "CREATE REL TABLE R(FROM A TO B)",
             "CREATE REL TABLE S(FROM B TO A)", "CREATE (:A {id: 1}), (:A {id: 2}), (:B {id: 3})", "MATCH (a:A), (b:B) CREATE (a)-[:R]->(b)", "MATCH (a:A {id: 1}), (b:B) CREATE (b)-[:S]->(a)"}) {
        e.run(s);
    }
    EXPECT_EQ(e.rows("MATCH (a:A) MATCH p = (a)-[:R]->(b:B) WHERE is_acyclic(p) RETURN a.id ORDER BY a.id"), (Rows{"1", "2"}));
    EXPECT_EQ(e.rows("MATCH (a:A) MATCH p = (a)-[:R]->(b:B) WHERE is_trail(p) RETURN count(*)"), Rows{"2"});
    EXPECT_EQ(e.rows("MATCH (a:A) MATCH (a)-[:R]->(c:B), p = (a)-[:R]->(b:B)-[:S]->(d:A) WHERE is_acyclic(p) RETURN count(*)"), Rows{"1"});
    EXPECT_EQ(e.rows("MATCH (a:A) MATCH (a)-[:R]->(c:B), p = (a)-[:R]->(b:B)-[:S]->(d:A) WHERE is_trail(p) RETURN count(*)"), Rows{"2"});
    EXPECT_EQ(e.rows("MATCH (a:A) OPTIONAL MATCH p = (a)-[:R]->(b:B)-[:S]->(d:A) MATCH (a)-[:R]->(c:B) WHERE is_trail(p) RETURN a.id ORDER BY a.id"), (Rows{"1", "2"}));
}

TEST(TsDiffRegression, ContainsEmptyString) {
    Engine e;
    EXPECT_EQ(e.rows("RETURN 'ab' CONTAINS '', '' CONTAINS '', 'ab' STARTS WITH '', 'ab' ENDS WITH ''"), Rows{"true|true|true|true"});
    e.run("CREATE NODE TABLE T(id INT64, a STRING, b STRING, PRIMARY KEY(id))");
    e.run("CREATE (:T {id: 1, a: 'xy', b: ''}), (:T {id: 2, a: 'xy', b: 'x'}), (:T {id: 3, a: NULL, b: ''}), (:T {id: 4, a: 'xy', b: NULL})");
    EXPECT_EQ(e.rows("MATCH (t:T) RETURN t.id, t.a CONTAINS t.b, t.a CONTAINS '' ORDER BY t.id"),
        (Rows{"1|true|true", "2|true|true", "3||", "4||true"}));
}

TEST(TsDiffRegression, CorrelatedSubqueriesReadOuterVariables) {
    Engine e;
    for (const std::string s : {"CREATE NODE TABLE P(id INT64, a BOOLEAN, PRIMARY KEY(id))", "CREATE NODE TABLE C(id INT64, PRIMARY KEY(id))",
             "CREATE REL TABLE R(FROM P TO P, x INT64)", "CREATE REL TABLE L(FROM P TO C)",
             "CREATE (:P {id:0, a:true}), (:P {id:1, a:false}), (:P {id:2, a:true}), (:C {id:7}), (:C {id:8})",
             "MATCH (a:P {id:0}), (b:P {id:1}) CREATE (a)-[:R {x:1}]->(b), (b)-[:R {x:2}]->(a)",
             "MATCH (a:P), (c:C {id:7}) WHERE a.id < 2 CREATE (a)-[:L]->(c)", "MATCH (a:P {id:2}), (c:C {id:8}) CREATE (a)-[:L]->(c)"}) {
        e.run(s);
    }
    // A rel property next to a plain value whose name is three characters or fewer.
    EXPECT_EQ(e.rows("MATCH (p:P)-[r:R]->(q:P) WITH p, r, count(*) AS m RETURN p.id, COUNT { MATCH (p)-[:L]->(c:C) WHERE r.x < m + 1 } AS n ORDER BY p.id"),
        (Rows{"0|1", "1|0"}));
    EXPECT_EQ(e.rows("MATCH (p:P)-[r:R]->(q:P) WITH p, r, 1 AS m RETURN p.id, COUNT { MATCH (p)-[:L]->(c:C) WHERE r.x < m + 1 } AS n ORDER BY p.id"),
        (Rows{"0|1", "1|0"}));
    // A subquery in the WHERE of an OPTIONAL MATCH reads a variable the clause does not mention.
    EXPECT_EQ(e.rows("MATCH (p:P)-[r:R]->(q:P) OPTIONAL MATCH (p)-[:L]->(c:C) WHERE EXISTS { MATCH (c)<-[:L]-(z:P) WHERE q.a } RETURN p.id, c.id ORDER BY p.id"),
        (Rows{"0|", "1|7"}));
    EXPECT_EQ(e.rows("MATCH (p:P)-[r:R]->(q:P) OPTIONAL MATCH (s:C) WHERE (p.id = COUNT { MATCH (q)-[:L]->(c:C) WHERE r.x > 0 }) RETURN p.id, s.id ORDER BY p.id, s.id"),
        (Rows{"0|", "1|7", "1|8"}));
}

// D15: the operator gives NULL; CONCAT is the one that reads NULL as empty.
TEST(TsDiffRegression, StringPlusWithNullIsNull) {
    Engine e;
    e.run("CREATE NODE TABLE N(id INT64, a STRING, b STRING, PRIMARY KEY(id))");
    e.run("CREATE (:N {id: 1, a: 'x', b: 'y'}), (:N {id: 2, b: 'y'}), (:N {id: 3, a: 'x'}), (:N {id: 4})");
    EXPECT_EQ(e.rows("MATCH (n:N) RETURN n.a + n.b, n.a + '!', '!' + n.a, (n.a + n.b) IS NULL ORDER BY n.id"),
        (Rows{"xy|x!|!x|false", "|||true", "|x!|!x|true", "|||true"}));
    EXPECT_EQ(e.rows("MATCH (n:N) RETURN concat(n.a, '!') ORDER BY n.id"), (Rows{"x!", "!", "x!", "!"}));
    e.run("MATCH (n:N) SET n.a = n.a + '?'");
    EXPECT_EQ(e.rows("MATCH (n:N) RETURN n.a ORDER BY n.id"), (Rows{"x?", "", "x?", ""}));
}

TEST(TsDiffRegression, MatchOfNodeBoundToNullMatchesNothing) {
    Engine e;
    for (const std::string s : {"CREATE NODE TABLE P(id INT64, PRIMARY KEY(id))", "CREATE NODE TABLE O(id INT64, name STRING, PRIMARY KEY(id))",
             "CREATE REL TABLE W(FROM P TO O)", "CREATE (:P {id: 1}), (:P {id: 2}), (:O {id: 7, name: 'x'})", "MATCH (p:P {id: 1}), (o:O) CREATE (p)-[:W]->(o)"}) {
        e.run(s);
    }
    EXPECT_EQ(e.rows("MATCH (a:P) OPTIONAL MATCH (a)-[:W]->(o:O) MATCH (o) RETURN a.id, o.id"), Rows{"1|7"});
    EXPECT_EQ(e.rows("MATCH (a:P) OPTIONAL MATCH (a)-[:W]->(o:O {name: 'nope'}) MATCH (o) RETURN count(*)"), Rows{"0"});
    // OPTIONAL MATCH (o) keeps the row.
    EXPECT_EQ(sorted(e.rows("MATCH (a:P) OPTIONAL MATCH (a)-[:W]->(o:O) OPTIONAL MATCH (o) RETURN a.id, o.id")), (Rows{"1|7", "2|"}));
}

// The reference gets LIST_TRANSFORM and LIST_FILTER wrong on list columns (reference bug R15, kept out of the
// generator), so these answers are computed by hand.
TEST(TsDiffRegression, ListLambdasAgainstHostLists) {
    Engine e;
    e.run("CREATE NODE TABLE T(id INT64, l INT64[], PRIMARY KEY(id))");
    std::mt19937_64 rng(5);
    Rows want;
    for (int id = 0; id < 200; id++) {
        std::vector<int64_t> list(rng() % 5);
        std::string text = "[", doubled = "[", odd = "[";
        for (size_t i = 0; i < list.size(); i++) {
            list[i] = static_cast<int64_t>(rng() % 20);
            text += (i ? ", " : "") + std::to_string(list[i]);
            doubled += (i ? ", " : "") + std::to_string(list[i] * 2 + 1);
            if (list[i] % 2 == 1) {
                odd += (odd.size() > 1 ? ", " : "") + std::to_string(list[i]);
            }
        }
        e.run("CREATE (:T {id: " + std::to_string(id) + ", l: " + text + "]})");
        want.push_back(std::to_string(id) + "|" + doubled + "]|" + odd + "]|" + std::to_string(odd.size() > 1 ? std::count(odd.begin(), odd.end(), ',') + 1 : 0));
    }
    EXPECT_EQ(e.rows("MATCH (n:T) RETURN n.id, list_transform(n.l, x -> x * 2 + 1), list_filter(n.l, x -> x % 2 = 1), size(list_filter(n.l, x -> x % 2 = 1)) ORDER BY n.id"), want);
    // As a grouping key.
    EXPECT_EQ(e.rows("MATCH (n:T) WITH list_transform(n.l, x -> x * 2 + 1) AS d, count(*) AS c RETURN sum(c)"), Rows{"200"});
}
