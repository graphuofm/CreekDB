#include "parser_test_util.h"

namespace creekdb::parser::test {
namespace {

TEST(ExpressionTest, Literals) {
    EXPECT_EQ(expr("1"), "1");
    EXPECT_EQ(expr("-1"), "-1");
    EXPECT_EQ(expr("- 2.5"), "-2.5");
    EXPECT_EQ(expr("-9223372036854775808"), "-9223372036854775808");
    EXPECT_EQ(expr("1e3"), "1e3");
    EXPECT_EQ(expr("'abc'"), "'abc'");
    EXPECT_EQ(expr("\"it's\""), "'it\\'s'");
    EXPECT_EQ(expr("TRUE"), "true");
    EXPECT_EQ(expr("false"), "false");
    EXPECT_EQ(expr("null"), "NULL");
    EXPECT_EQ(expr("[1, 'a', [], NULL]"), "[1, 'a', [], NULL]");
    // Empty elements after the first are NULL, as in the reference.
    EXPECT_EQ(expr("[1,,2]"), "[1, NULL, 2]");
    EXPECT_EQ(expr("[1,]"), "[1, NULL]");
    EXPECT_NE(parseError("RETURN [,1]").find("expected an expression"), std::string::npos);
    EXPECT_EQ(expr("{a: 1, `b c`: [2], 'd': {}}"), "{a: 1, `b c`: [2], d: {}}");
    EXPECT_EQ(expr("$p"), "$p");
    EXPECT_EQ(expr("$1"), "$1");
}

TEST(ExpressionTest, LiteralAst) {
    auto q = first<QueryStatement>("RETURN -42, 'x'");
    const auto& items = q->parts[0].clauses[0]->as<ReturnClause>().body.items;
    const auto& lit = items[0].expr->as<LiteralExpr>();
    EXPECT_EQ(lit.literalKind, LiteralKind::INTEGER);
    EXPECT_EQ(lit.text, "-42");
    EXPECT_EQ(lit.pos.column, 8u);
    EXPECT_EQ(items[1].expr->as<LiteralExpr>().literalKind, LiteralKind::STRING);
}

// Precedence follows the reference implementation (see expression.h).
TEST(ExpressionTest, ArithmeticPrecedence) {
    EXPECT_EQ(expr("1 + 2 * 3"), "(1 + (2 * 3))");
    EXPECT_EQ(expr("1 - 2 - 3"), "((1 - 2) - 3)");
    EXPECT_EQ(expr("2 ^ 3 ^ 2"), "((2 ^ 3) ^ 2)");
    EXPECT_EQ(expr("2 * 3 ^ 2"), "(2 * (3 ^ 2))");
    EXPECT_EQ(expr("7 % 4 * 2"), "((7 % 4) * 2)");
    EXPECT_EQ(expr("-2 ^ 2"), "(-2 ^ 2)");
    EXPECT_EQ(expr("-x ^ 2"), "((-x) ^ 2)");
    EXPECT_EQ(expr("-3!"), "(-3!)");
    EXPECT_EQ(expr("3! ^ 2"), "((3!) ^ 2)");
    EXPECT_EQ(expr("1 + -2!"), "(1 + (-2!))");
    EXPECT_EQ(expr("2 - - 1"), "(2 - -1)");
    // The sign of a number belongs to the literal, below the string/list/null predicates.
    EXPECT_EQ(expr("-1 IS NULL"), "(-1 IS NULL)");
    EXPECT_EQ(expr("- 1 IN [-1]"), "(-1 IN [-1])");
    // Prefix minus binds tighter than the predicates, looser than factorial (as in the reference).
    EXPECT_EQ(expr("-x IS NULL"), "((-x) IS NULL)");
    EXPECT_EQ(expr("- -x IS NULL"), "((-(-x)) IS NULL)");
    EXPECT_EQ(expr("-x IN [1]"), "((-x) IN [1])");
    EXPECT_EQ(expr("-x!"), "(-(x!))");
    EXPECT_EQ(expr("-x.a!"), "(-(x.a!))");
    EXPECT_EQ(expr("-(3)!"), "(-(3!))");
    EXPECT_EQ(expr("-x.a"), "(-x.a)");
    EXPECT_EQ(expr("-(3)"), "(-(3))");
    EXPECT_EQ(expr("--3!"), "(3!)");
    EXPECT_EQ(expr("- - -1.5"), "-1.5");
    EXPECT_EQ(expr("1 --1"), "(1 - -1)");
    EXPECT_EQ(expr("+1"), "(+(1))");
    EXPECT_EQ(expr("+a"), "(+a)");
    EXPECT_EQ(expr("(1 + 2) * 3"), "((1 + 2) * 3)");
}

TEST(ExpressionTest, BitwisePrecedence) {
    EXPECT_EQ(expr("1 + 2 & 3"), "((1 + 2) & 3)");
    EXPECT_EQ(expr("1 << 2 + 1"), "(1 << (2 + 1))");
    EXPECT_EQ(expr("1 & 2 | 3"), "((1 & 2) | 3)");
    EXPECT_EQ(expr("1 | 2 & 3"), "(1 | (2 & 3))");
    EXPECT_EQ(expr("1 & 2 << 1"), "(1 & (2 << 1))");
    EXPECT_EQ(expr("6 >> 1 << 1"), "((6 >> 1) << 1)");
    EXPECT_EQ(expr("1 = 1 | 0"), "(1 = (1 | 0))");
}

TEST(ExpressionTest, BooleanAndComparison) {
    EXPECT_EQ(expr("a OR b XOR c AND NOT d"), "(a OR (b XOR (c AND (NOT d))))");
    EXPECT_EQ(expr("NOT NOT true"), "(NOT (NOT true))");
    EXPECT_EQ(expr("NOT a = b"), "(NOT (a = b))");
    EXPECT_EQ(expr("a <> b AND c <= d"), "((a <> b) AND (c <= d))");
    EXPECT_EQ(expr("a < b OR a > b OR a >= b"), "(((a < b) OR (a > b)) OR (a >= b))");
    EXPECT_NE(parseError("RETURN 1 < 2 < 3").find("non-binary comparison"), std::string::npos);
    EXPECT_NE(parseError("RETURN a = b = c").find("non-binary comparison"), std::string::npos);
    EXPECT_NE(parseError("RETURN a != b").find("'<>'"), std::string::npos);
}

TEST(ExpressionTest, StringListNullPredicates) {
    EXPECT_EQ(expr("a STARTS WITH 'x'"), "(a STARTS WITH 'x')");
    EXPECT_EQ(expr("a ends with 'x'"), "(a ENDS WITH 'x')");
    EXPECT_EQ(expr("a CONTAINS b.c"), "(a CONTAINS b.c)");
    EXPECT_EQ(expr("a =~ '.*'"), "(a =~ '.*')");
    EXPECT_EQ(expr("x IN [1, 2]"), "(x IN [1, 2])");
    EXPECT_EQ(expr("x IS NULL"), "(x IS NULL)");
    EXPECT_EQ(expr("x.y IS NOT NULL"), "(x.y IS NOT NULL)");
    // They bind tighter than arithmetic, and their right operand is a primary.
    EXPECT_EQ(expr("1 + x IS NULL"), "(1 + (x IS NULL))");
    EXPECT_EQ(expr("'ab' + 'b' CONTAINS 'b'"), "('ab' + ('b' CONTAINS 'b'))");
    EXPECT_EQ(expr("'a' =~ 'a' + 'b'"), "(('a' =~ 'a') + 'b')");
    EXPECT_EQ(expr("1 IN [1] IN [true]"), "((1 IN [1]) IN [true])");
    EXPECT_EQ(expr("'abc' STARTS WITH 'a' = true"), "(('abc' STARTS WITH 'a') = true)");
    EXPECT_EQ(expr("NOT x IN [1]"), "(NOT (x IN [1]))");
}

TEST(ExpressionTest, PropertySubscriptSlice) {
    EXPECT_EQ(expr("a.b.c"), "a.b.c");
    EXPECT_EQ(expr("a.`weird name`"), "a.`weird name`");
    EXPECT_EQ(expr("n.*"), "n.*");
    EXPECT_EQ(expr("l[1]"), "l[1]");
    EXPECT_EQ(expr("[1,2,3][1:2]"), "[1, 2, 3][1:2]");
    EXPECT_EQ(expr("l[:2]"), "l[:2]");
    EXPECT_EQ(expr("l[2:]"), "l[2:]");
    EXPECT_EQ(expr("l[:]"), "l[:]");
    EXPECT_EQ(expr("rels(e)[1].x"), "rels(e)[1].x");
    EXPECT_EQ(expr("m['k']"), "m['k']");
    EXPECT_NE(parseError("RETURN l[1..2]").find("list[from:to]"), std::string::npos);
    EXPECT_NE(parseError("RETURN x.order").find("reserved word 'order'"), std::string::npos);
}

TEST(ExpressionTest, FunctionCalls) {
    EXPECT_EQ(expr("count(*)"), "count(*)");
    EXPECT_EQ(expr("COUNT(DISTINCT a.x)"), "COUNT(DISTINCT a.x)");
    EXPECT_EQ(expr("f()"), "f()");
    EXPECT_EQ(expr("date('2020-01-01')"), "date('2020-01-01')");
    EXPECT_EQ(expr("union_value(age := p.age)"), "union_value(age := p.age)");
    EXPECT_EQ(expr("T_REACH('TG', seeds := $seeds, mode := 'DEADLINE')"),
              "T_REACH('TG', seeds := $seeds, mode := 'DEADLINE')");
    EXPECT_EQ(expr("ns.fn(1)"), "ns.fn(1)");
    EXPECT_EQ(expr("contains('abc', 'b')"), "contains('abc', 'b')");
    auto q = first<QueryStatement>("RETURN f(1, k := 2)");
    const auto& f = q->parts[0].clauses[0]->as<ReturnClause>().body.items[0].expr->as<FunctionCallExpr>();
    ASSERT_EQ(f.args.size(), 2u);
    EXPECT_EQ(f.argNames, (std::vector<std::string>{"", "k"}));
    EXPECT_NE(parseError("RETURN exists(1)").find("'{'"), std::string::npos);
}

TEST(ExpressionTest, Lambdas) {
    EXPECT_EQ(expr("list_transform([1, 2], x -> x * 2)"), "list_transform([1, 2], x -> (x * 2))");
    EXPECT_EQ(expr("LIST_REDUCE([1,2,3], (x, y) -> x + y)"), "LIST_REDUCE([1, 2, 3], (x, y) -> (x + y))");
    EXPECT_EQ(expr("list_filter(l, x -> x > 1)"), "list_filter(l, x -> (x > 1))");
    // A parenthesized argument that is not a lambda.
    EXPECT_EQ(expr("f((a), b)"), "f(a, b)");
}

TEST(ExpressionTest, Case) {
    EXPECT_EQ(expr("CASE WHEN a THEN 1 WHEN b THEN 2 ELSE 3 END"),
              "CASE WHEN a THEN 1 WHEN b THEN 2 ELSE 3 END");
    EXPECT_EQ(expr("case x when 1 then 'one' end"), "CASE x WHEN 1 THEN 'one' END");
    EXPECT_NE(parseError("RETURN CASE ELSE 1 END").find("expected WHEN"), std::string::npos);
}

TEST(ExpressionTest, Casts) {
    EXPECT_EQ(expr("CAST(1 AS STRING)"), "CAST(1 AS STRING)");
    EXPECT_EQ(expr("cast(x as decimal(10, 2))"), "CAST(x AS DECIMAL(10, 2))");
    EXPECT_EQ(expr("CAST(x AS INT64[])"), "CAST(x AS INT64[])");
    EXPECT_EQ(expr("CAST(x AS FLOAT[3])"), "CAST(x AS FLOAT[3])");
    EXPECT_EQ(expr("CAST(x AS STRUCT(a INT64, b STRING[]))"), "CAST(x AS STRUCT(a INT64, b STRING[]))");
    EXPECT_EQ(expr("CAST(x AS MAP(STRING, INT64))"), "CAST(x AS MAP(STRING, INT64))");
    EXPECT_EQ(expr("CAST(x AS UNION(a INT64, b STRING))"), "CAST(x AS UNION(a INT64, b STRING))");
    EXPECT_EQ(expr("CAST(1, 'STRING')"), "CAST(1, 'STRING')");
    // Typed literals (guide/10 TT-01).
    EXPECT_EQ(expr("TIMESTAMP '2026-01-01'"), "TIMESTAMP '2026-01-01'");
    EXPECT_EQ(expr("PERIOD(DATE '2026-01-01', DATE '2026-02-01')"),
              "PERIOD(DATE '2026-01-01', DATE '2026-02-01')");
    auto q = first<QueryStatement>("RETURN CAST(x AS INT64[][2])");
    const auto& cast = q->parts[0].clauses[0]->as<ReturnClause>().body.items[0].expr->as<CastExpr>();
    EXPECT_EQ(cast.type.kind, TypeName::Kind::ARRAY);
    EXPECT_EQ(cast.type.arraySize, 2u);
    EXPECT_EQ(cast.type.children[0].kind, TypeName::Kind::LIST);
}

TEST(ExpressionTest, Comprehensions) {
    EXPECT_EQ(expr("[x IN l WHERE x > 1 | x * 2]"), "[x IN l WHERE (x > 1) | (x * 2)]");
    EXPECT_EQ(expr("[x IN l | x]"), "[x IN l | x]");
    EXPECT_EQ(expr("[x IN l WHERE x.a]"), "[x IN l WHERE x.a]");
    // Without WHERE or '|' it is a list holding `x IN l` (as in the reference).
    EXPECT_EQ(expr("[x IN [1, 2]]"), "[(x IN [1, 2])]");
    // '|' inside brackets is bitwise OR again.
    EXPECT_EQ(expr("[x IN l WHERE (x | 1) > 0 | x]"), "[x IN l WHERE ((x | 1) > 0) | x]");
    EXPECT_EQ(expr("[(a)-[:R]->(b) | b.name]"), "[(a)-[:R]->(b) | b.name]");
    EXPECT_EQ(expr("[p = (a)-->(b:B) WHERE b.x > 1 | p]"), "[p = (a)-->(b:B) WHERE (b.x > 1) | p]");
    // Not a pattern comprehension: a list of parenthesized expressions.
    EXPECT_EQ(expr("[(1 + 2), (a)]"), "[(1 + 2), a]");
}

TEST(ExpressionTest, Quantifiers) {
    EXPECT_EQ(expr("ALL(x IN l WHERE x > 0)"), "ALL(x IN l WHERE (x > 0))");
    EXPECT_EQ(expr("any(length in [3,2,5] where length=3)"),
              "ANY(length IN [3, 2, 5] WHERE (length = 3))");
    EXPECT_EQ(expr("NONE(x IN l WHERE x)"), "NONE(x IN l WHERE x)");
    EXPECT_EQ(expr("single(u in a.names WHERE u in ['A', 'B'])"),
              "SINGLE(u IN a.names WHERE (u IN ['A', 'B']))");
    EXPECT_NE(parseError("RETURN NONE(x in [1,2,3])").find("expected WHERE"), std::string::npos);
}

TEST(ExpressionTest, Subqueries) {
    EXPECT_EQ(expr("EXISTS { MATCH (a)-[:K]->(b) WHERE b.x = 1 }"),
              "EXISTS { MATCH (a)-[:K]->(b) WHERE (b.x = 1) }");
    EXPECT_EQ(expr("COUNT { MATCH (b)-[:knows|:workAt]->(c) WHERE a.ID < c.ID}"),
              "COUNT { MATCH (b)-[:knows|workAt]->(c) WHERE (a.ID < c.ID) }");
    EXPECT_EQ(expr("exists { (a)-->() }"), "EXISTS { MATCH (a)-->() }");
    EXPECT_EQ(expr("COUNT {MATCH (a)-[e]->(b) HINT a JOIN (e JOIN b)}"),
              "COUNT { MATCH (a)-[e]->(b) HINT (a JOIN (e JOIN b)) }");
    // A relationship pattern used as an expression is an EXISTS predicate.
    EXPECT_EQ(expr("(a)-[:K]->() AND NOT (a)<--(b)"), "((a)-[:K]->() AND (NOT (a)<--(b)))");
    auto q = first<QueryStatement>("RETURN (a)-->(b)");
    const auto& s = q->parts[0].clauses[0]->as<ReturnClause>().body.items[0].expr->as<SubqueryExpr>();
    EXPECT_TRUE(s.patternPredicate);
    EXPECT_EQ(s.subquery, SubqueryKind::EXISTS);
    // Arithmetic on parenthesized operands is not a pattern.
    EXPECT_EQ(expr("(a) - (b)"), "(a - b)");
    EXPECT_EQ(expr("(a) < -(b)"), "(a < (-b))");
    EXPECT_NE(parseError("RETURN EXISTS { MATCH (a) RETURN a }").find("expected '}'"),
              std::string::npos);
}

TEST(ExpressionTest, PeriodPredicates) {
    EXPECT_EQ(expr("p OVERLAPS q"), "(p OVERLAPS q)");
    EXPECT_EQ(expr("VALID_PERIOD(r1) PRECEDES VALID_PERIOD(r2)"),
              "(VALID_PERIOD(r1) PRECEDES VALID_PERIOD(r2))");
    EXPECT_EQ(expr("p IMMEDIATELY SUCCEEDS q AND p EQUALS q"),
              "((p IMMEDIATELY SUCCEEDS q) AND (p EQUALS q))");
    EXPECT_EQ(expr("p CONTAINS t"), "(p CONTAINS t)");
    EXPECT_EQ(expr("MEETS(p, q)"), "MEETS(p, q)");
    // Allen's relations (TT-03) written infix are calls of ALLEN_<R>.
    EXPECT_EQ(expr("p BEFORE q"), "ALLEN_BEFORE(p, q)");
    EXPECT_EQ(expr("p after q.r"), "ALLEN_AFTER(p, q.r)");
    EXPECT_EQ(expr("p MEETS q OR p MET BY q OR p MET_BY q"),
              "((ALLEN_MEETS(p, q) OR ALLEN_MET_BY(p, q)) OR ALLEN_MET_BY(p, q))");
    EXPECT_EQ(expr("p STARTS q AND p STARTED BY q AND p DURING q AND p FINISHES q AND p FINISHED BY q"),
              "((((ALLEN_STARTS(p, q) AND ALLEN_STARTED_BY(p, q)) AND ALLEN_DURING(p, q)) AND "
              "ALLEN_FINISHES(p, q)) AND ALLEN_FINISHED_BY(p, q))");
    EXPECT_EQ(expr("p OVERLAPPED BY q"), "ALLEN_OVERLAPPED_BY(p, q)");
    // The names SQL:2011 also uses keep the SQL meaning; the Allen ones take the prefix (P3).
    EXPECT_EQ(expr("p ALLEN_OVERLAPS q AND p allen_contains q AND p ALLEN_EQUALS q"),
              "((ALLEN_OVERLAPS(p, q) AND ALLEN_CONTAINS(p, q)) AND ALLEN_EQUALS(p, q))");
    EXPECT_EQ(expr("NOT p BEFORE q"), "(NOT ALLEN_BEFORE(p, q))");
    EXPECT_EQ(expr("s STARTS WITH 'a'"), "(s STARTS WITH 'a')");
    EXPECT_NE(parseError("RETURN p ALLEN_NEAR q").find("ALLEN_NEAR"), std::string::npos);
    EXPECT_EQ(expr("abs(e1.ts - e2.ts) <= INTERVAL('5 minutes')"),
              "(abs((e1.ts - e2.ts)) <= INTERVAL('5 minutes'))");
}

TEST(ExpressionTest, ReservedWordsAsNames) {
    // Non-reserved keywords are fine as variables.
    EXPECT_EQ(expr("match"), "match");
    EXPECT_EQ(expr("count + limit"), "(count + limit)");
    EXPECT_EQ(expr("`order`"), "`order`");
    EXPECT_NE(parseError("WITH 1 AS order RETURN order").find("reserved word 'order'"), std::string::npos);
}

TEST(ExpressionTest, SourceText) {
    auto q = first<QueryStatement>("MATCH (a) RETURN  (a.x + 1) * 2 AS y, count(*)");
    const auto& items = q->parts[0].clauses[1]->as<ReturnClause>().body.items;
    EXPECT_EQ(items[0].text, "(a.x + 1) * 2");
    EXPECT_EQ(items[0].alias, "y");
    EXPECT_EQ(q->sourceOf(*items[0].expr), "(a.x + 1) * 2");
    const auto& mul = items[0].expr->as<BinaryExpr>();
    EXPECT_EQ(q->sourceOf(*mul.left), "(a.x + 1)");
    EXPECT_EQ(q->sourceOf(*mul.left->as<BinaryExpr>().left), "a.x");
    EXPECT_EQ(items[1].text, "count(*)");
}

} // namespace
} // namespace creekdb::parser::test
