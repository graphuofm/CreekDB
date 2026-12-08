// FOR PORTION OF VALID TIME end to end (guide/10 TU-02, TU-03; §5 example; TS-V06 against the
// point-by-point reference model).
#include <random>

#include "e2e_util.h"
#include "reference/valid_time_model.h"

using namespace creekdb;
using namespace creekdb::temporal::testing;
namespace ref = creekdb::temporal::reference;

namespace {

class TemporalE2EPortionTest : public TemporalE2E {
protected:
    void createAccount() {
        run("CREATE NODE TABLE Account(id INT64, balance INT64, vf INT64, vt INT64, PRIMARY KEY(id) WITHOUT OVERLAPS, "
            "VALID TIME (vf, vt))");
        const LogicalType i(TypeID::INT64);
        loadRows(*db, "Account", {i, i, i, i},
            {{Value(int64_t{1}), Value(int64_t{100}), Value(int64_t{0}), Value::null(TypeID::INT64)}});
    }
    std::vector<std::string> versions() {
        return rows("MATCH (a:Account) FOR ALL VERSIONS WHERE a.id = 1 RETURN a.vf, a.vt, a.balance ORDER BY a.vf");
    }
};

using Rows = std::vector<std::string>;

} // namespace

TEST_F(TemporalE2EPortionTest, Section5Example) {
    createAccount();
    run("MATCH (a:Account) WHERE a.id = 1 SET a.balance = 50 FOR PORTION OF VALID TIME FROM 10 TO 20");
    EXPECT_EQ(versions(), (Rows{"0|10|100", "10|20|50", "20||100"}));
    run("MATCH (a:Account) WHERE a.id = 1 SET a.balance = 70 FOR PORTION OF VALID TIME FROM 15 TO 30");
    EXPECT_EQ(versions(), (Rows{"0|10|100", "10|15|50", "15|20|70", "20|30|70", "30||100"}));
    // AT VALID TIME sees one version per time.
    EXPECT_EQ(rows("MATCH (a:Account) AT VALID TIME 17 RETURN a.balance"), Rows{"70"});
}

TEST_F(TemporalE2EPortionTest, DeletePortion) {
    createAccount();
    run("MATCH (a:Account) WHERE a.id = 1 SET a.balance = 50 FOR PORTION OF VALID TIME FROM 10 TO 20");
    run("MATCH (a:Account) WHERE a.id = 1 DELETE a FOR PORTION OF VALID TIME FROM 5 TO 12");
    EXPECT_EQ(versions(), (Rows{"0|5|100", "12|20|50", "20||100"}));
    EXPECT_EQ(rows("MATCH (a:Account) AT VALID TIME 7 RETURN count(*)"), Rows{"0"});
}

// Review W1: FROM >= TO is refused (as P6 refuses PERIOD(8, 3)); no inverted, overlapping or
// zero-length version appears, for constants and for parameters.
TEST_F(TemporalE2EPortionTest, InvertedOrEmptyPortionRefused) {
    createAccount();
    run("MATCH (a:Account) WHERE a.id = 1 SET a.balance = 50 FOR PORTION OF VALID TIME FROM 0 TO 10");
    for (const std::string range : {"FROM 8 TO 3", "FROM 5 TO 5"}) {
        EXPECT_NE(error("MATCH (a:Account) WHERE a.id = 1 SET a.balance = 5 FOR PORTION OF VALID TIME " + range)
                      .find("FROM must be before TO"),
            std::string::npos);
        EXPECT_NE(error("MATCH (a:Account) WHERE a.id = 1 DELETE a FOR PORTION OF VALID TIME " + range)
                      .find("FROM must be before TO"),
            std::string::npos);
    }
    auto stmt = conn->prepare("MATCH (a:Account) WHERE a.id = 1 SET a.balance = 5 FOR PORTION OF VALID TIME FROM $f TO $t");
    ASSERT_TRUE(stmt->isSuccess()) << stmt->getErrorMessage();
    auto r = conn->execute(stmt.get(), {{"f", Value(int64_t{8})}, {"t", Value(int64_t{3})}});
    EXPECT_FALSE(r->isSuccess());
    EXPECT_TRUE(conn->execute(stmt.get(), {{"f", Value(int64_t{3})}, {"t", Value(int64_t{8})}})->isSuccess());
    EXPECT_EQ(versions(), (Rows{"0|3|50", "3|8|5", "8|10|50", "10||100"}));
    for (int64_t t = 0; t < 12; ++t) {
        EXPECT_EQ(rows("MATCH (a:Account) AT VALID TIME " + std::to_string(t) + " RETURN count(*)"), Rows{"1"}) << t;
    }
}

// Review W11: a portion that covers a row splits nothing, and the row's rels keep their bounds (on
// a plain key a rel may reach past its node); on a versioned key a split cuts the rels at the
// portion's bounds only.
TEST_F(TemporalE2EPortionTest, UnsplitRowKeepsItsRels) {
    run("CREATE NODE TABLE P(id INT64, x INT64, vf INT64, vt INT64, PRIMARY KEY(id), VALID TIME (vf, vt))");
    run("CREATE REL TABLE K(FROM P TO P, w INT64, vf INT64, vt INT64, VALID TIME (vf, vt))");
    run("CREATE (:P {id: 1, x: 0}) VALID FROM 0 TO 30");
    run("CREATE (:P {id: 2, x: 0}) VALID FROM 0");
    run("MATCH (a:P {id: 1}), (b:P {id: 2}) CREATE (a)-[:K {w: 1}]->(b) VALID FROM 0 TO 100");
    run("MATCH (a:P {id: 1}), (b:P {id: 2}) CREATE (a)-[:K {w: 2}]->(b) VALID FROM 20 TO 25");
    run("MATCH (a:P {id: 1}) SET a.x = 1 FOR PORTION OF VALID TIME FROM 0 TO 30");
    EXPECT_EQ(rows("MATCH (a:P {id: 1})-[k:K]->() FOR ALL VERSIONS RETURN a.x, a.vf, a.vt, k.w, k.vf, k.vt ORDER BY k.w"),
        (Rows{"1|0|30|1|0|100", "1|0|30|2|20|25"}));
    EXPECT_EQ(rows("MATCH (:P {id: 1})-[k:K {w: 1}]->() AT VALID TIME 25 RETURN count(*)"), Rows{"1"});
    // Versioned key: a split at 10 and 20 cuts [0, 30) into three; [12, 14) stays whole on the middle.
    run("CREATE NODE TABLE V(id INT64, x INT64, vf INT64, vt INT64, PRIMARY KEY(id) WITHOUT OVERLAPS, VALID TIME (vf, vt))");
    run("CREATE REL TABLE L(FROM V TO V, w INT64, vf INT64, vt INT64, VALID TIME (vf, vt))");
    run("CREATE (:V {id: 1, x: 0}) VALID FROM 0 TO 30");
    run("CREATE (:V {id: 2, x: 0}) VALID FROM 0");
    run("MATCH (a:V {id: 1}), (b:V {id: 2}) CREATE (a)-[:L {w: 1}]->(b) VALID FROM 0 TO 30");
    run("MATCH (a:V {id: 1}), (b:V {id: 2}) CREATE (a)-[:L {w: 2}]->(b) VALID FROM 12 TO 14");
    run("MATCH (a:V {id: 1}) SET a.x = 1 FOR PORTION OF VALID TIME FROM 10 TO 20");
    EXPECT_EQ(rows("MATCH (a:V {id: 1})-[k:L]->() FOR ALL VERSIONS RETURN a.x, a.vf, a.vt, k.w, k.vf, k.vt ORDER BY a.vf, k.w"),
        (Rows{"0|0|10|1|0|10", "1|10|20|1|10|20", "1|10|20|2|12|14", "0|20|30|1|20|30"}));
    for (int64_t t : {5, 15, 25}) {
        EXPECT_EQ(rows("MATCH (:V {id: 1})-[k:L {w: 1}]->() AT VALID TIME " + std::to_string(t) + " RETURN count(*)"), Rows{"1"}) << t;
    }
}

// V24: a plain primary key holds one row per key, so a portion that covers only part of a row cannot
// be applied (it needs a second row of the key). The statement says so before it writes anything (it
// used to fail in the insert of the outside piece with "duplicated primary key"); a portion covering
// the row still works.
TEST_F(TemporalE2EPortionTest, PlainKeyCannotSplit) {
    run("CREATE NODE TABLE P(id INT64, x INT64, vf INT64, vt INT64, PRIMARY KEY(id), VALID TIME (vf, vt))");
    run("CREATE REL TABLE K(FROM P TO P, w INT64, vf INT64, vt INT64, VALID TIME (vf, vt))");
    run("CREATE (:P {id: 1, x: 0}) VALID FROM 0 TO 30");
    run("CREATE (:P {id: 2, x: 0}) VALID FROM 10 TO 20");
    run("MATCH (a:P {id: 1}), (b:P {id: 2}) CREATE (a)-[:K {w: 1}]->(b) VALID FROM 10 TO 20");
    const Rows before{"1|0|0|30", "2|0|10|20"};
    auto state = [&] { return rows("MATCH (a:P) FOR ALL VERSIONS RETURN a.id, a.x, a.vf, a.vt ORDER BY a.id"); };
    const Rows relsBefore = rows("MATCH (:P)-[k:K]->(:P) FOR ALL VERSIONS RETURN k.w, k.vf, k.vt");
    for (const std::string statement : {
             "MATCH (a:P {id: 1}) SET a.x = 5 FOR PORTION OF VALID TIME FROM 10 TO 20",   // both sides remain
             "MATCH (a:P {id: 1}) SET a.x = 5 FOR PORTION OF VALID TIME FROM 0 TO 10",    // the right side remains
             "MATCH (a:P {id: 1}) SET a.x = 5 FOR PORTION OF VALID TIME FROM 25 TO NULL", // the left side remains
             "MATCH (a:P {id: 1}) DELETE a FOR PORTION OF VALID TIME FROM 10 TO 20",
             "MATCH (a:P {id: 1}) DETACH DELETE a FOR PORTION OF VALID TIME FROM 20 TO NULL",
             "MATCH (a:P) SET a.x = 5 FOR PORTION OF VALID TIME FROM 10 TO 20"}) {        // covers 2, splits 1
        const auto message = error(statement);
        EXPECT_NE(message.find("WITHOUT OVERLAPS"), std::string::npos) << statement << "\n" << message;
        EXPECT_NE(message.find("primary key 1 of P"), std::string::npos) << statement << "\n" << message;
        EXPECT_EQ(message.find("uplicate"), std::string::npos) << statement << "\n" << message;
        EXPECT_EQ(state(), before) << statement;
        EXPECT_EQ(rows("MATCH (:P)-[k:K]->(:P) FOR ALL VERSIONS RETURN k.w, k.vf, k.vt"), relsBefore) << statement;
    }
    // Covering portions are no split: the row changes in place (W11).
    run("MATCH (a:P) SET a.x = 7 FOR PORTION OF VALID TIME FROM 0 TO 30");
    EXPECT_EQ(state(), (Rows{"1|7|0|30", "2|7|10|20"}));
    run("MATCH (a:P {id: 2}) SET a.x = 8 FOR PORTION OF VALID TIME FROM 5 TO NULL");
    EXPECT_EQ(state(), (Rows{"1|7|0|30", "2|8|10|20"}));
    // Rel tables have no key: their rows still split.
    run("MATCH (:P)-[k:K]->(:P) SET k.w = 2 FOR PORTION OF VALID TIME FROM 12 TO 15");
    EXPECT_EQ(rows("MATCH (:P)-[k:K]->(:P) FOR ALL VERSIONS RETURN k.w, k.vf, k.vt ORDER BY k.vf"),
        (Rows{"1|10|12", "2|12|15", "1|15|20"}));
}

// Review M16 / V25: on a rel table with VALID TIME the ONE side of the multiplicity holds per instant.
// FOR PORTION OF splits a rel into versions that follow each other; the degree check used to count
// the original row and refused every split.
TEST_F(TemporalE2EPortionTest, OneMultiplicityPerInstant) {
    run("CREATE NODE TABLE P(id INT64, PRIMARY KEY(id))");
    run("CREATE REL TABLE Boss(FROM P TO P, w INT64, vf INT64, vt INT64, VALID TIME (vf, vt), MANY_ONE)");
    run("UNWIND range(1, 4) AS i CREATE (:P {id: i})");
    run("MATCH (a:P {id: 1}), (b:P {id: 2}) CREATE (a)-[:Boss {w: 1}]->(b) VALID FROM 0 TO 30");
    auto versions = [&] {
        return rows("MATCH (a:P {id: 1})-[b:Boss]->(c:P) FOR ALL VERSIONS RETURN b.vf, b.vt, b.w, c.id ORDER BY b.vf");
    };
    auto onePerInstant = [&] {
        for (int64_t t = -1; t < 45; ++t) {
            auto n = rows("MATCH (a:P)-[b:Boss]->() AT VALID TIME " + std::to_string(t) + " RETURN a.id, count(*) ORDER BY a.id");
            for (const auto& r : n) {
                EXPECT_EQ(r.substr(r.find('|') + 1), "1") << "t " << t << " " << r;
            }
        }
    };
    run("MATCH (:P {id: 1})-[b:Boss]->() SET b.w = 5 FOR PORTION OF VALID TIME FROM 10 TO 20");
    EXPECT_EQ(versions(), (Rows{"0|10|1|2", "10|20|5|2", "20|30|1|2"}));
    run("MATCH (:P {id: 1})-[b:Boss]->() DELETE b FOR PORTION OF VALID TIME FROM 12 TO 14");
    EXPECT_EQ(versions(), (Rows{"0|10|1|2", "10|12|5|2", "14|20|5|2", "20|30|1|2"}));
    onePerInstant();
    // A second neighbour at an instant that has one is refused; in the gap and after the end it is not.
    for (const std::string valid : {"FROM 5 TO 8", "FROM 13 TO 15", "FROM 29", "FROM -5 TO 1"}) {
        EXPECT_NE(error("MATCH (a:P {id: 1}), (b:P {id: 3}) CREATE (a)-[:Boss {w: 9}]->(b) VALID " + valid).find("more than one neighbour"),
            std::string::npos) << valid;
    }
    EXPECT_NE(error("MATCH (a:P {id: 1}), (b:P {id: 3}) CREATE (a)-[:Boss {w: 9, vf: 0}]->(b)").find("more than one neighbour"),
        std::string::npos);
    run("MATCH (a:P {id: 1}), (b:P {id: 3}) CREATE (a)-[:Boss {w: 7}]->(b) VALID FROM 12 TO 14");
    run("MATCH (a:P {id: 1}), (b:P {id: 4}) CREATE (a)-[:Boss {w: 8}]->(b) VALID FROM 30");
    EXPECT_EQ(versions(), (Rows{"0|10|1|2", "10|12|5|2", "12|14|7|3", "14|20|5|2", "20|30|1|2", "30||8|4"}));
    EXPECT_NE(error("MATCH (a:P {id: 1}), (b:P {id: 3}) CREATE (a)-[:Boss {w: 9}]->(b) VALID FROM 100").find("more than one neighbour"),
        std::string::npos);
    // Two rels of one node in one statement: refused when they overlap.
    EXPECT_NE(error("MATCH (a:P {id: 2}), (b:P) WHERE b.id >= 3 CREATE (a)-[:Boss {w: 1}]->(b) VALID FROM 0 TO 10").find("more than one neighbour"),
        std::string::npos);
    run("MATCH (a:P {id: 2}), (b:P) WHERE b.id >= 3 CREATE (a)-[:Boss {w: b.id, vf: b.id * 10, vt: b.id * 10 + 10}]->(b)");
    EXPECT_EQ(rows("MATCH (:P {id: 2})-[b:Boss]->(c) FOR ALL VERSIONS RETURN b.vf, b.vt, c.id ORDER BY b.vf"), (Rows{"30|40|3", "40|50|4"}));
    // A plain SET of the valid time that makes two versions overlap is refused at commit.
    EXPECT_NE(error("MATCH (:P {id: 1})-[b:Boss]->() WHERE b.vf = 0 SET b.vt = 11").find("more than one neighbour"), std::string::npos);
    run("MATCH (:P {id: 1})-[b:Boss]->() WHERE b.vf = 0 SET b.vt = 9");
    EXPECT_EQ(versions(), (Rows{"0|9|1|2", "10|12|5|2", "12|14|7|3", "14|20|5|2", "20|30|1|2", "30||8|4"}));
    onePerInstant();
    // ONE on both sides: the TO node is checked as well.
    run("CREATE REL TABLE Pair(FROM P TO P, vf INT64, vt INT64, VALID TIME (vf, vt), ONE_ONE)");
    run("MATCH (a:P {id: 1}), (b:P {id: 2}) CREATE (a)-[:Pair]->(b) VALID FROM 0 TO 10");
    run("MATCH (:P)-[r:Pair]->(:P) DELETE r FOR PORTION OF VALID TIME FROM 3 TO 5");
    EXPECT_EQ(rows("MATCH (:P)-[r:Pair]->(:P) FOR ALL VERSIONS RETURN r.vf, r.vt ORDER BY r.vf"), (Rows{"0|3", "5|10"}));
    EXPECT_NE(error("MATCH (a:P {id: 3}), (b:P {id: 2}) CREATE (a)-[:Pair]->(b) VALID FROM 2 TO 4").find("more than one neighbour"),
        std::string::npos);
    run("MATCH (a:P {id: 3}), (b:P {id: 2}) CREATE (a)-[:Pair]->(b) VALID FROM 3 TO 5");
    // Without VALID TIME the ONE side counts rels, as before.
    run("CREATE REL TABLE Plain(FROM P TO P, MANY_ONE)");
    run("MATCH (a:P {id: 1}), (b:P {id: 2}) CREATE (a)-[:Plain]->(b)");
    EXPECT_NE(error("MATCH (a:P {id: 1}), (b:P {id: 3}) CREATE (a)-[:Plain]->(b)").find("more than one neighbour"), std::string::npos);
}

// Review W6 / V20: a NULL start means "never valid" on every path: MATCH, VALUE_AT, PROPERTY_HISTORY,
// FOR PORTION OF (nodes and the rels that follow a split), and the rels attached to versioned keys.
TEST_F(TemporalE2EPortionTest, NullStartIsNeverValidEverywhere) {
    run("CREATE NODE TABLE Acc(id INT64, bal INT64, vf INT64, vt INT64, PRIMARY KEY(id), VALID TIME (vf, vt))");
    run("CREATE (:Acc {id: 1, bal: 5, vf: NULL, vt: NULL})");
    run("CREATE (:Acc {id: 2, bal: 7, vf: 0, vt: NULL})");
    EXPECT_EQ(rows("MATCH (a:Acc) AT VALID TIME 10 RETURN a.id"), Rows{"2"});
    EXPECT_EQ(rows("MATCH (a:Acc) FOR ALL VERSIONS RETURN a.id, VALUE_AT(a.bal, 10), size(PROPERTY_HISTORY(a.bal)) ORDER BY a.id"),
        (Rows{"1||0", "2|7|1"}));
    // A portion covering 2 splits nothing; 1 has no portion at all (before: a left piece from -infinity).
    run("MATCH (a:Acc) SET a.bal = 9 FOR PORTION OF VALID TIME FROM 0 TO NULL");
    EXPECT_EQ(rows("MATCH (a:Acc) FOR ALL VERSIONS RETURN a.id, a.bal, a.vf, a.vt ORDER BY a.id"), (Rows{"1|5||", "2|9|0|"}));
    // Versioned key: the same row split around a portion; the NULL start stays NULL.
    run("CREATE NODE TABLE W(id INT64, bal INT64, vf INT64, vt INT64, PRIMARY KEY(id) WITHOUT OVERLAPS, VALID TIME (vf, vt))");
    run("CREATE REL TABLE R(FROM W TO W, vf INT64, vt INT64, VALID TIME (vf, vt))");
    run("CREATE (:W {id: 1, bal: 5, vf: NULL, vt: NULL})");
    run("CREATE (:W {id: 2, bal: 7, vf: 0, vt: NULL})");
    run("MATCH (a:W {id: 2}), (b:W {id: 1}) CREATE (a)-[:R {vf: NULL, vt: NULL}]->(b)");
    run("MATCH (a:W {id: 2}), (b:W {id: 1}) CREATE (a)-[:R {vf: 0, vt: 40}]->(b)");
    EXPECT_EQ(rows("MATCH (a:W {id: 2})-[r:R]->(b:W) FOR ALL VERSIONS RETURN r.vf, r.vt ORDER BY r.vf"), (Rows{"0|40", "|"}));
    EXPECT_EQ(rows("MATCH (a:W)-[r:R]->(b:W) AT VALID TIME 10 RETURN count(*)"), Rows{"0"}); // b is never valid
    run("MATCH (a:W) SET a.bal = 9 FOR PORTION OF VALID TIME FROM 10 TO 20");
    EXPECT_EQ(rows("MATCH (a:W) FOR ALL VERSIONS RETURN a.id, a.bal, a.vf, a.vt ORDER BY a.id, a.vf"),
        (Rows{"1|5||", "2|7|0|10", "2|9|10|20", "2|7|20|"}));
    EXPECT_EQ(rows("MATCH (a:W) AT VALID TIME 15 RETURN a.id, a.bal"), Rows{"2|9"});
    EXPECT_EQ(rows("MATCH (a:W) FOR ALL VERSIONS RETURN a.id, VALUE_AT(a.bal, 15) ORDER BY a.id"), (Rows{"1|", "2|9", "2|9", "2|9"}));
    run("MATCH (a:W) DELETE a FOR PORTION OF VALID TIME FROM 0 TO 5");
    EXPECT_EQ(rows("MATCH (a:W) FOR ALL VERSIONS RETURN a.id, a.bal, a.vf, a.vt ORDER BY a.id, a.vf"),
        (Rows{"1|5||", "2|7|5|10", "2|9|10|20", "2|7|20|"}));
    // The never-valid rel stayed on its row (the original, now the middle piece) untouched; the
    // valid one followed the split.
    EXPECT_EQ(rows("MATCH (a:W {id: 2})-[r:R]->() FOR ALL VERSIONS RETURN a.vf, a.vt, r.vf, r.vt ORDER BY a.vf, r.vf"),
        (Rows{"5|10|5|10", "10|20|10|20", "10|20||", "20||20|40"}));
}

// TS-V06: random updates and deletes against the reference model, compared at every point.
TEST_F(TemporalE2EPortionTest, RandomAgainstModel) {
    std::mt19937_64 rng(5);
    for (int iter = 0; iter < 4; ++iter) {
        SetUp();
        createAccount();
        constexpr int64_t INF = INT64_MAX;
        std::vector<ref::Version> model{{{0, INF}, 100}};
        for (int op = 0; op < 6; ++op) {
            const int64_t a = static_cast<int64_t>(rng() % 30);
            const bool open = rng() % 5 == 0;
            const int64_t b = open ? INF : a + 1 + static_cast<int64_t>(rng() % 10);
            const std::string range = "FROM " + std::to_string(a) + " TO " + (open ? std::string("NULL") : std::to_string(b));
            if (rng() % 3 == 0) {
                run("MATCH (a:Account) WHERE a.id = 1 DELETE a FOR PORTION OF VALID TIME " + range);
                model = ref::deleteForPortionOf(model, {a, b});
            } else {
                const int64_t value = 1 + static_cast<int64_t>(rng() % 100);
                run("MATCH (a:Account) WHERE a.id = 1 SET a.balance = " + std::to_string(value) +
                    " FOR PORTION OF VALID TIME " + range);
                model = ref::updateForPortionOf(model, {a, b}, value);
            }
            for (int64_t t = 0; t < 42; t += 3) {
                int64_t value = 0;
                const bool found = ref::valueAt(model, t, value);
                ASSERT_EQ(rows("MATCH (a:Account) AT VALID TIME " + std::to_string(t) + " RETURN a.balance"),
                    found ? Rows{std::to_string(value)} : Rows{})
                    << "iter " << iter << " op " << op << " t " << t;
            }
        }
    }
}

// Rels with VALID TIME, two properties in one SET, and a target without VALID TIME.
TEST_F(TemporalE2EPortionTest, RelsAndErrors) {
    run("CREATE NODE TABLE P(id INT64, n INT64, PRIMARY KEY(id))");
    run("CREATE REL TABLE R(FROM P TO P, w INT64, c INT64, vf INT64, vt INT64, VALID TIME (vf, vt))");
    const LogicalType i(TypeID::INT64);
    loadRows(*db, "P", {i, i}, {{Value(int64_t{1}), Value(int64_t{0})}, {Value(int64_t{2}), Value(int64_t{0})}});
    loadRows(*db, "R", {i, i, i, i, i, i},
        {{Value(int64_t{1}), Value(int64_t{2}), Value(int64_t{1}), Value(int64_t{1}), Value(int64_t{0}),
            Value(int64_t{10})}});
    run("MATCH (:P)-[r:R]->(:P) SET r.w = 5, r.c = 6 FOR PORTION OF VALID TIME FROM 2 TO 4");
    EXPECT_EQ(rows("MATCH (:P)-[r:R]->(:P) FOR ALL VERSIONS RETURN r.vf, r.vt, r.w, r.c ORDER BY r.vf"),
        (Rows{"0|2|1|1", "2|4|5|6", "4|10|1|1"}));
    run("MATCH (:P)-[r:R]->(:P) DELETE r FOR PORTION OF VALID TIME FROM 3 TO NULL");
    EXPECT_EQ(rows("MATCH (:P)-[r:R]->(:P) FOR ALL VERSIONS RETURN r.vf, r.vt, r.w ORDER BY r.vf"),
        (Rows{"0|2|1", "2|3|5"}));
    EXPECT_NE(error("MATCH (p:P) SET p.n = 3 FOR PORTION OF VALID TIME FROM 1 TO 2").find("VALID TIME"),
        std::string::npos);
    EXPECT_NE(error("MATCH (:P)-[r:R]->(:P) SET r.w = 3 FOR PORTION OF VALID TIME FROM NULL TO 2").find("NULL"),
        std::string::npos);
}
