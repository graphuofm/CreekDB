// FN-LST, EXP-07, EXP-10, EXP-11: expectations checked against the reference shell.

#include <random>

#include <gtest/gtest.h>

#include "creekdb/exception.h"
#include "test_util.h"

using namespace creekdb;
using namespace creekdb::test;

namespace {

class ListTest : public ExprTest {
protected:
    static Value ints(std::vector<std::optional<int64_t>> v) {
        std::vector<Value> e;
        for (auto x : v) {
            e.push_back(x ? I(*x) : N(TypeID::INT64));
        }
        return L(TypeID::INT64, e);
    }
    std::string text(const ExprPtr& e) {
        auto v = eval1(e);
        return v.isNull() ? "NULL" : v.toString();
    }
    // x -> body(x) over a list
    ExprPtr lambda1(uint32_t id, const LogicalType& t, const std::function<ExprPtr(ExprPtr)>& body) {
        return expr::lambda({id}, body(expr::lambdaVar(id, t, "x")));
    }
};

using V = std::vector<std::string>;
using O = std::optional<int64_t>;

TEST_F(ListTest, Construction) {
    EXPECT_EQ(call("RANGE", {I(1), I(5)}), "[1, 2, 3, 4, 5]");
    EXPECT_EQ(call("RANGE", {I(1), I(10), I(3)}), "[1, 4, 7, 10]");
    EXPECT_EQ(call("RANGE", {I(5), I(1), I(-2)}), "[5, 3, 1]");
    EXPECT_EQ(call("RANGE", {I(5), I(1)}), "[]");
    EXPECT_EQ(call("RANGE", {I(0), I(2), I(1)}), "[0, 1, 2]");
    EXPECT_THROW(call("RANGE", {I(1), I(5), I(0)}), RuntimeException);
    EXPECT_EQ(fn("RANGE", {lit(F<int32_t>(TypeID::INT32, 1)), lit(F<int32_t>(TypeID::INT32, 3))})->type,
        LogicalType::list(TypeID::INT32));
    EXPECT_EQ(call("LIST_CREATION", {I(1), D(2.0)}), "[1.0, 2.0]");
    EXPECT_EQ(call("SIZE", {ints({1, 2, 3})}), "3");
    EXPECT_EQ(call("SIZE", {ints({})}), "0");
    auto chunk = makeChunk({{TypeID::INT64, {I(1), I(3), N(TypeID::INT64)}}});
    EXPECT_EQ(strings(eval(fn("RANGE", {lit(I(1)), expr::column(0, TypeID::INT64)}), chunk)),
        (V{"[1]", "[1, 2, 3]", "NULL"}));
}

TEST_F(ListTest, ExtractSliceConcat) {
    auto l = ints({1, 2, 3});
    EXPECT_EQ(call("LIST_EXTRACT", {l, I(2)}), "2");
    EXPECT_EQ(call("LIST_ELEMENT", {l, I(-1)}), "3");
    EXPECT_EQ(call("LIST_EXTRACT", {l, I(-3)}), "1");
    EXPECT_THROW(call("LIST_EXTRACT", {l, I(5)}), RuntimeException);
    EXPECT_THROW(call("LIST_EXTRACT", {l, I(-4)}), RuntimeException);
    EXPECT_THROW(call("LIST_EXTRACT", {l, I(0)}), RuntimeException);
    EXPECT_EQ(call("LIST_EXTRACT", {N(LogicalType::list(TypeID::INT64)), I(1)}), "NULL");
    EXPECT_EQ(text(expr::subscript(lit(l), lit(I(2)))), "2");
    auto l4 = ints({1, 2, 3, 4});
    EXPECT_EQ(call("LIST_SLICE", {l4, I(2), I(3)}), "[2, 3]");
    EXPECT_EQ(call("ARRAY_SLICE", {l4, I(0), I(2)}), "[1, 2]");
    EXPECT_EQ(call("LIST_SLICE", {l4, I(-2), I(-1)}), "[3, 4]");
    EXPECT_EQ(call("LIST_SLICE", {l4, I(3), I(2)}), "[]");
    EXPECT_EQ(call("LIST_SLICE", {l4, I(2), I(10)}), "[2, 3, 4]");
    EXPECT_EQ(call("LIST_SLICE", {l4, N(TypeID::INT64), I(2)}), "NULL");
    EXPECT_EQ(text(expr::slice(lit(l4), nullptr, lit(I(2)))), "[1, 2]");
    EXPECT_EQ(text(expr::slice(lit(l4), lit(I(-2)), nullptr)), "[3, 4]");
    EXPECT_EQ(call("LIST_CONCAT", {ints({1, 2}), ints({3})}), "[1, 2, 3]");
    EXPECT_EQ(call("LIST_CAT", {ints({1}), N(LogicalType::list(TypeID::INT64))}), "NULL");
    EXPECT_EQ(call("ARRAY_CONCAT", {ints({1}), ints({2})}), "[1, 2]");
    EXPECT_EQ(call("ARRAY_CAT", {ints({1}), ints({2})}), "[1, 2]");
    EXPECT_EQ(call("+", {ints({1}), ints({2})}), "[1, 2]");
    EXPECT_EQ(call("LIST_APPEND", {ints({1, 2}), I(3)}), "[1, 2, 3]");
    EXPECT_EQ(call("ARRAY_APPEND", {ints({1}), N(TypeID::INT64)}), "NULL");
    EXPECT_EQ(call("ARRAY_PUSH_BACK", {ints({1}), I(2)}), "[1, 2]");
    EXPECT_EQ(call("LIST_PREPEND", {ints({1, 2}), I(0)}), "[0, 1, 2]");
    EXPECT_EQ(call("ARRAY_PREPEND", {ints({1}), I(0)}), "[0, 1]");
    EXPECT_EQ(call("ARRAY_PUSH_FRONT", {ints({1}), I(0)}), "[0, 1]");
    EXPECT_EQ(call("LIST_APPEND", {ints({1}), D(2.5)}), "[1.0, 2.5]");
}

TEST_F(ListTest, SearchSortReduce) {
    EXPECT_EQ(call("LIST_POSITION", {ints({1, 2, 3, 2}), I(2)}), "2");
    EXPECT_EQ(call("LIST_INDEXOF", {ints({1, 2}), I(5)}), "0");
    EXPECT_EQ(call("ARRAY_POSITION", {ints({1, 2}), I(2)}), "2");
    EXPECT_EQ(call("ARRAY_INDEXOF", {ints({1, 2}), I(2)}), "2");
    EXPECT_EQ(call("LIST_CONTAINS", {ints({1, 2}), I(2)}), "true");
    EXPECT_EQ(call("LIST_HAS", {ints({1, std::nullopt}), N(TypeID::INT64)}), "NULL");
    EXPECT_EQ(call("ARRAY_CONTAINS", {ints({1}), I(1)}), "true");
    EXPECT_EQ(call("ARRAY_HAS", {ints({1}), I(2)}), "false");
    // IN
    EXPECT_EQ(text(expr::in(lit(I(3)), lit(ints({1, std::nullopt})))), "false");
    EXPECT_EQ(text(expr::in(lit(I(1)), lit(ints({1, std::nullopt})))), "true");
    EXPECT_EQ(text(expr::in(expr::nullLiteral(), lit(ints({1})))), "NULL");
    EXPECT_EQ(text(expr::in(lit(I(1)), lit(ints({})))), "false");
    EXPECT_EQ(call("LIST_HAS_ALL", {ints({1, 2, 3}), ints({1, 3})}), "true");
    EXPECT_EQ(call("LIST_HAS_ALL", {ints({1, 2}), ints({1, std::nullopt})}), "true");
    EXPECT_EQ(call("LIST_HAS_ALL", {ints({1, 2}), ints({4})}), "false");
    EXPECT_EQ(call("LIST_SORT", {ints({3, 1, std::nullopt, 2})}), "[, 1, 2, 3]");
    EXPECT_EQ(call("LIST_SORT", {ints({3, 1, 2}), S("DESC")}), "[3, 2, 1]");
    EXPECT_EQ(call("LIST_SORT", {ints({3, 1, std::nullopt, 2}), S("ASC"), S("NULLS LAST")}), "[1, 2, 3, ]");
    EXPECT_EQ(call("LIST_REVERSE_SORT", {ints({3, 1, std::nullopt, 2})}), "[, 3, 2, 1]");
    EXPECT_EQ(call("LIST_SORT", {L(TypeID::STRING, {S("b"), S("a")})}), "[a, b]");
    EXPECT_EQ(call("LIST_SUM", {ints({1, 2, std::nullopt})}), "3");
    EXPECT_EQ(call("LIST_SUM", {L(TypeID::DOUBLE, {D(1.5), D(2)})}), "3.5");
    EXPECT_EQ(call("LIST_SUM", {ints({})}), "0");
    EXPECT_EQ(call("LIST_PRODUCT", {ints({2, 3, std::nullopt})}), "6");
    EXPECT_EQ(call("LIST_PRODUCT", {ints({})}), "1");
    EXPECT_EQ(call("LIST_DISTINCT", {ints({1, 1, std::nullopt, 2})}), "[1, 2]");
    EXPECT_EQ(call("LIST_UNIQUE", {ints({1, 1, std::nullopt, 2})}), "2");
    EXPECT_EQ(call("LIST_UNIQUE", {ints({})}), "0");
    EXPECT_EQ(call("LIST_ANY_VALUE", {ints({std::nullopt, 3, 4})}), "3");
    EXPECT_EQ(call("LIST_REVERSE", {ints({1, 2, std::nullopt})}), "[, 2, 1]");
    EXPECT_EQ(call("LIST_TO_STRING", {S(","), ints({1, std::nullopt, 2})}), "1,2");
    auto nested = LogicalType::list(LogicalType::list(TypeID::INT64));
    EXPECT_EQ(call("LIST_DISTINCT", {Value::nested(nested, {ints({1}), ints({1}), ints({2})})}), "[[1], [2]]");
    EXPECT_EQ(call("LIST_CONTAINS", {Value::nested(nested, {ints({1}), ints({2})}), ints({2})}), "true");
}

TEST_F(ListTest, LambdasAndQuantifiers) {
    const LogicalType i64(TypeID::INT64);
    auto times2 = lambda1(1, i64, [](ExprPtr x) { return fn("*", {x, lit(I(2))}); });
    EXPECT_EQ(text(fn("LIST_TRANSFORM", {lit(ints({1, 2, 3})), times2})), "[2, 4, 6]");
    auto plus1 = lambda1(1, i64, [](ExprPtr x) { return fn("+", {x, lit(I(1))}); });
    EXPECT_EQ(text(fn("LIST_TRANSFORM", {lit(ints({1, std::nullopt})), plus1})), "[2, ]");
    auto even = lambda1(2, i64, [](ExprPtr x) {
        return expr::comparison(CmpOp::EQ, fn("%", {x, lit(I(2))}), lit(I(0)));
    });
    EXPECT_EQ(text(fn("LIST_FILTER", {lit(ints({1, 2, 3, 4})), even})), "[2, 4]");
    auto gt1 = [&](uint32_t id) {
        return lambda1(id, i64, [](ExprPtr x) { return expr::comparison(CmpOp::GT, x, lit(I(1))); });
    };
    EXPECT_EQ(text(fn("LIST_FILTER", {lit(ints({1, std::nullopt, 3})), gt1(3)})), "[3]");
    auto sum = expr::lambda({4, 5}, fn("+", {expr::lambdaVar(4, i64, "a"), expr::lambdaVar(5, i64, "b")}));
    EXPECT_EQ(text(fn("LIST_REDUCE", {lit(ints({1, 2, 3})), sum})), "6");
    EXPECT_EQ(text(fn("LIST_REDUCE", {lit(ints({5})), sum})), "5");
    EXPECT_THROW(text(fn("LIST_REDUCE", {lit(ints({})), sum})), RuntimeException);
    auto digits = expr::lambda({4, 5}, fn("+", {fn("*", {expr::lambdaVar(4, i64), lit(I(10))}), expr::lambdaVar(5, i64)}));
    EXPECT_EQ(text(fn("LIST_REDUCE", {lit(ints({1, 2, 3})), digits})), "123");
    auto toA = lambda1(6, i64, [](ExprPtr) { return lit(S("a")); });
    EXPECT_EQ(text(fn("LIST_TRANSFORM", {lit(ints({1, 2})), toA})), "[a, a]");
    auto quant = [&](expr::Quantifier q, Value list, int64_t bound) {
        auto pred = expr::comparison(CmpOp::GT, expr::lambdaVar(9, i64, "x"), lit(I(bound)));
        return text(expr::quantifier(q, lit(std::move(list)), 9, pred));
    };
    EXPECT_EQ(quant(expr::Quantifier::ALL, ints({1, 2, 3}), 0), "true");
    EXPECT_EQ(quant(expr::Quantifier::ANY, ints({1, 2, 3}), 2), "true");
    EXPECT_EQ(quant(expr::Quantifier::NONE, ints({1, 2, 3}), 2), "false");
    EXPECT_EQ(quant(expr::Quantifier::SINGLE, ints({1, 2, 3}), 2), "true");
    EXPECT_EQ(quant(expr::Quantifier::ALL, ints({}), 0), "true");
    EXPECT_EQ(quant(expr::Quantifier::ANY, ints({std::nullopt, 1}), 0), "true");
    EXPECT_EQ(quant(expr::Quantifier::ALL, ints({std::nullopt, 1}), 0), "false");
    EXPECT_EQ(quant(expr::Quantifier::SINGLE, ints({1, std::nullopt}), 0), "true");
}

TEST_F(ListTest, LambdaUsesOuterColumns) {
    // [x IN list | x + c] per row, with c a column of the input: outer values are gathered per
    // element.
    const LogicalType i64(TypeID::INT64);
    auto lt = LogicalType::list(TypeID::INT64);
    auto chunk = makeChunk({{lt, {ints({1, 2}), ints({}), N(lt), ints({5})}},
        {TypeID::INT64, {I(10), I(20), I(30), I(40)}}});
    auto list = expr::column(0, lt);
    auto c = expr::column(1, TypeID::INT64);
    auto body = expr::lambda({1}, fn("+", {expr::lambdaVar(1, i64, "x"), c}));
    EXPECT_EQ(strings(eval(fn("LIST_TRANSFORM", {list, body}), chunk)), (V{"[11, 12]", "[]", "NULL", "[45]"}));
    auto pred = expr::comparison(CmpOp::LT, expr::lambdaVar(2, i64, "x"), fn("/", {c, lit(I(10))}));
    EXPECT_EQ(strings(eval(expr::quantifier(expr::Quantifier::ALL, list, 2, pred), chunk)),
        (V{"false", "true", "NULL", "false"}));
    auto red = expr::lambda({3, 4}, fn("+", {fn("+", {expr::lambdaVar(3, i64), expr::lambdaVar(4, i64)}), c}));
    EXPECT_EQ(strings(eval(fn("LIST_REDUCE", {expr::column(0, lt), red}), makeChunk({{lt, {ints({1, 2, 3}), ints({7}), N(lt)}},
        {TypeID::INT64, {I(100), I(0), I(0)}}}))), (V{"206", "7", "NULL"}));
    // Nested lambdas: [x IN outer | size([y IN x | y])]
    auto nestedType = LogicalType::list(lt);
    auto inner = fn("LIST_TRANSFORM", {expr::lambdaVar(7, lt, "x"),
                                          expr::lambda({8}, fn("*", {expr::lambdaVar(8, i64, "y"), c}))});
    auto outer = fn("LIST_TRANSFORM", {expr::column(0, nestedType), expr::lambda({7}, inner)});
    auto chunk2 = makeChunk({{nestedType, {Value::nested(nestedType, {ints({1, 2}), ints({3})})}},
        {TypeID::INT64, {I(2)}}});
    EXPECT_EQ(strings(eval(outer, chunk2)), (V{"[[2, 4], [6]]"}));
}

// Property check: LIST_SLICE and LIST_SUM on random lists equal a host computation.
TEST_F(ListTest, RandomListsMatchHost) {
    std::mt19937_64 rng(5);
    auto lt = LogicalType::list(TypeID::INT64);
    std::vector<Value> lists, from, to;
    std::vector<std::vector<int64_t>> host;
    for (int i = 0; i < 2000; i++) {
        std::vector<int64_t> v(rng() % 8);
        std::vector<Value> e;
        for (auto& x : v) {
            x = static_cast<int64_t>(rng() % 100);
            e.push_back(I(x));
        }
        host.push_back(v);
        lists.push_back(L(TypeID::INT64, e));
        from.push_back(I(static_cast<int64_t>(rng() % 12) - 5));
        to.push_back(I(static_cast<int64_t>(rng() % 12) - 5));
    }
    auto chunk = makeChunk({{lt, lists}, {TypeID::INT64, from}, {TypeID::INT64, to}});
    auto slices = eval(fn("LIST_SLICE", {expr::column(0, lt), expr::column(1, TypeID::INT64),
                                            expr::column(2, TypeID::INT64)}),
        chunk);
    auto sums = eval(fn("LIST_SUM", {expr::column(0, lt)}), chunk);
    for (size_t i = 0; i < host.size(); i++) {
        const auto n = static_cast<int64_t>(host[i].size());
        int64_t a = from[i].get<int64_t>(), b = to[i].get<int64_t>();
        a = a == 0 ? 1 : a;
        a = a < 0 ? n + a + 1 : a;
        b = b < 0 ? n + b + 1 : b;
        a = std::max<int64_t>(a, 1);
        b = std::min(b, n);
        std::string expect = "[";
        for (int64_t k = a; k <= b; k++) {
            expect += (k > a ? ", " : "") + std::to_string(host[i][k - 1]);
        }
        expect += "]";
        ASSERT_EQ(slices[i].toString(), expect) << i;
        int64_t s = 0;
        for (auto x : host[i]) {
            s += x;
        }
        ASSERT_EQ(sums[i].get<int64_t>(), s);
    }
}

} // namespace
