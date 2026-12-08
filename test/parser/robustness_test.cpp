// Hostile and broken input: the parser must answer with a ParserException (or an AST), never crash,
// hang or throw anything else.
#include <random>

#include "parser_test_util.h"

namespace creekdb::parser::test {
namespace {

const char* SAMPLES[] = {
    "MATCH (a:person)-[e:knows*1..2 (r, n | WHERE r.date > date('1999-01-01') | {r.since}, {n.name})]->(b) "
    "WHERE a.ID = 0 AND NOT b.x IN [1, 2,, 3] HINT (a JOIN e) JOIN b RETURN DISTINCT a.name AS n, count(*) "
    "ORDER BY n DESC SKIP 1 LIMIT 2",
    "UNWIND $times AS t MATCH (a)-[e:T* ACYCLIC TEMPORAL EARLIEST FROM $t0 DEADLINE t + 5 1..4]->(b) "
    "AT VALID TIME t AS OF SYSTEM TIME 3 RETURN t, [x IN nodes(e) WHERE x.v > 1 | x.v], "
    "CASE WHEN EXISTS { MATCH (b)-->(c) } THEN COUNT { MATCH (b)<--() } ELSE -1 END",
    "CREATE NODE TABLE P(id INT64 DEFAULT nextval('s'), s STRUCT(a INT64[], m MAP(STRING, DECIMAL(10, 2))), "
    "vf DATE, vt DATE, PRIMARY KEY (id) WITHOUT OVERLAPS, VALID TIME (vf, vt)) WITH SYSTEM VERSIONING",
    "COPY (MATCH (a)-[e]->(b) RETURN a.id, list_transform(e.l, x -> x * 2)) TO 'out.csv' (header = true); "
    "LOAD WITH HEADERS (a INT64) FROM ['a.csv', 'b.csv'] (header) WHERE a > 1 RETURN *",
    "MATCH (a) SET a.x = CAST(a.y AS INT64), a += {k: 'v\\'q'} FOR PORTION OF VALID TIME FROM 1 TO 2 "
    "WITH a MERGE (a)-[:R]->(:B {id: 1}) ON CREATE SET a.c = 1 ON MATCH SET a.m = 2",
    "CALL T_REACH('TG', seeds := [{v: 1, t0: 0}], mode := 'FWD') RETURN q, node.id UNION ALL "
    "SEQUENCED DURING PERIOD(0, 12) MATCH ()-[k:Knows]->() RETURN count(*) AS q, 1",
};

void expectParserExceptionOrSuccess(const std::string& text) {
    try {
        parse(text);
    } catch (const ParserException&) {
    } catch (const std::exception& e) {
        ADD_FAILURE() << "unexpected exception " << e.what() << " for: " << text;
    }
}

TEST(RobustnessTest, EveryPrefixOfValidStatements) {
    for (const char* sample : SAMPLES) {
        const std::string text = sample;
        ASSERT_NO_THROW(parse(text)) << text;
        for (size_t n = 0; n < text.size(); ++n) {
            expectParserExceptionOrSuccess(text.substr(0, n));
        }
    }
}

TEST(RobustnessTest, RandomMutations) {
    std::mt19937 rng(42);
    const std::string alphabet = "()[]{}<>-=:,;.|*'\"`$!+^%&/ \nabcMATCHRETURNWITH0123456789";
    for (const char* sample : SAMPLES) {
        const std::string text = sample;
        for (int round = 0; round < 300; ++round) {
            std::string mutated = text;
            const int edits = 1 + static_cast<int>(rng() % 4);
            for (int e = 0; e < edits; ++e) {
                const size_t at = rng() % mutated.size();
                switch (rng() % 3) {
                case 0: mutated.erase(at, 1); break;
                case 1: mutated.insert(at, 1, alphabet[rng() % alphabet.size()]); break;
                default: mutated[at] = alphabet[rng() % alphabet.size()]; break;
                }
            }
            expectParserExceptionOrSuccess(mutated);
        }
    }
}

TEST(RobustnessTest, NestingDepthIsBounded) {
    const std::string deep = "RETURN " + std::string(100000, '(') + "1" + std::string(100000, ')');
    EXPECT_NE(parseError(deep).find("nested too deeply"), std::string::npos);
    EXPECT_NE(parseError("RETURN " + std::string(100000, '-') + "x").find("nested too deeply"), std::string::npos);
    std::string nots = "RETURN ";
    for (int i = 0; i < 10000; ++i) {
        nots += "NOT ";
    }
    EXPECT_NE(parseError(nots + "x").find("nested too deeply"), std::string::npos);
    std::string type = "RETURN CAST(x AS ";
    for (int i = 0; i < 1000; ++i) {
        type += "STRUCT(a ";
    }
    EXPECT_NE(parseError(type).find("nested too deeply"), std::string::npos);
    // Moderate nesting is fine.
    EXPECT_EQ(expr(std::string(100, '(') + "1" + std::string(100, ')')), "1");
}

TEST(RobustnessTest, NestedAlternativesAreNotExponential) {
    // Each level is first tried as a list comprehension, which fails ([x IN l] is a list holding a
    // boolean); without memoisation this takes 2^levels steps.
    std::string text = "RETURN ";
    for (int i = 0; i < 120; ++i) {
        text += "[x IN ";
    }
    text += "[1]" + std::string(120, ']');
    EXPECT_NO_THROW(parse(text));
    std::string patterns = "RETURN ";
    for (int i = 0; i < 120; ++i) {
        patterns += "[(";
    }
    patterns += "1";
    for (int i = 0; i < 120; ++i) {
        patterns += ")]";
    }
    EXPECT_NO_THROW(parse(patterns));
}

TEST(RobustnessTest, InvalidUtf8) {
    EXPECT_NE(parseError("RETURN '\xff'").find("invalid UTF-8"), std::string::npos);
    EXPECT_NE(parseError("RETURN a\xc3").find("invalid UTF-8"), std::string::npos);
    EXPECT_NE(parseError(std::string("RETURN 1\0", 9)).find("unexpected character"), std::string::npos);
}

} // namespace
} // namespace creekdb::parser::test
