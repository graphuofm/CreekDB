// FN-ARR, FN-STC, FN-MAP, DT-14, DT-15, DT-16: expectations checked against the reference shell.

#include <cmath>
#include <random>

#include <gtest/gtest.h>

#include "creekdb/exception.h"
#include "test_util.h"

using namespace creekdb;
using namespace creekdb::test;

namespace {

class NestedTest : public ExprTest {
protected:
    std::string text(const ExprPtr& e) {
        auto v = eval1(e);
        return v.isNull() ? "NULL" : v.toString();
    }
    static ExprPtr arr(std::vector<double> v) {
        std::vector<ExprPtr> e;
        for (auto x : v) {
            e.push_back(lit(D(x)));
        }
        return fn("ARRAY_VALUE", e);
    }
};

using V = std::vector<std::string>;

TEST_F(NestedTest, Arrays) {
    EXPECT_EQ(text(fn("ARRAY_VALUE", {lit(I(1)), lit(I(2)), lit(I(3))})), "[1, 2, 3]");
    EXPECT_EQ(fn("ARRAY_VALUE", {lit(I(1)), lit(D(2.0))})->type, LogicalType::array(TypeID::DOUBLE, 2));
    EXPECT_EQ(text(fn("ARRAY_VALUE", {lit(I(1)), expr::nullLiteral()})), "[1, ]");
    EXPECT_EQ(text(fn("ARRAY_CROSS_PRODUCT", {arr({1, 2, 3}), arr({4, 5, 6})})), "[-3.0, 6.0, -3.0]");
    EXPECT_EQ(text(fn("ARRAY_CROSS_PRODUCT", {arr({1, 2}), arr({4, 5})})), "[0.0, 0.0]");
    EXPECT_EQ(fn("ARRAY_CROSS_PRODUCT", {fn("ARRAY_VALUE", {lit(I(1)), lit(I(2)), lit(I(3))}),
                                            fn("ARRAY_VALUE", {lit(I(4)), lit(I(5)), lit(I(6))})})
                  ->type,
        LogicalType::array(TypeID::INT64, 3));
    EXPECT_EQ(text(fn("ARRAY_COSINE_SIMILARITY", {arr({1, 2}), arr({2, 4})})), "1.0");
    EXPECT_EQ(text(fn("ARRAY_COSINE_SIMILARITY", {arr({0, 0}), arr({1, 1})})), "0.0");
    EXPECT_EQ(text(fn("ARRAY_DISTANCE", {arr({1, 2}), arr({4, 6})})), "5.0");
    EXPECT_EQ(text(fn("ARRAY_SQUARED_DISTANCE", {arr({1, 2}), arr({4, 6})})), "25.0");
    EXPECT_EQ(text(fn("ARRAY_INNER_PRODUCT", {arr({1, 2}), arr({4, 6})})), "16.0");
    EXPECT_EQ(text(fn("ARRAY_DOT_PRODUCT", {arr({1, 2}), arr({4, 6})})), "16.0");
    EXPECT_EQ(text(fn("ARRAY_INNER_PRODUCT", {lit(L(TypeID::DOUBLE, {D(1), D(2)})), lit(L(TypeID::DOUBLE, {D(3), D(4)}))})),
        "11.0");
    EXPECT_EQ(text(fn("ARRAY_INNER_PRODUCT", {fn("ARRAY_VALUE", {lit(D(1)), expr::nullLiteral()}), arr({3, 4})})), "3.0");
    auto f = [](float x) { return lit(F<float>(TypeID::FLOAT, x)); };
    EXPECT_EQ(fn("ARRAY_INNER_PRODUCT", {fn("ARRAY_VALUE", {f(1)}), fn("ARRAY_VALUE", {f(2)})})->type,
        LogicalType(TypeID::FLOAT));
    EXPECT_THROW(fn("ARRAY_INNER_PRODUCT", {fn("ARRAY_VALUE", {lit(I(1))}), fn("ARRAY_VALUE", {lit(I(2))})}),
        BinderException);
    EXPECT_THROW(fn("ARRAY_DISTANCE", {arr({1, 2}), arr({4, 6, 7})}), BinderException);
    EXPECT_THROW(text(fn("ARRAY_DISTANCE", {lit(L(TypeID::DOUBLE, {D(1)})), lit(L(TypeID::DOUBLE, {D(1), D(2)}))})),
        RuntimeException);
}

// Property check: vector functions on random embeddings equal a host computation.
TEST_F(NestedTest, RandomVectorsMatchHost) {
    std::mt19937_64 rng(9);
    std::uniform_real_distribution<double> u(-1, 1);
    const uint32_t dim = 100;
    auto at = LogicalType::array(TypeID::DOUBLE, dim);
    std::vector<Value> a, b;
    std::vector<double> dots, dists, cos;
    for (int i = 0; i < 300; i++) {
        std::vector<Value> x, y;
        double dot = 0, na = 0, nb = 0, sq = 0;
        for (uint32_t k = 0; k < dim; k++) {
            const double p = u(rng), q = u(rng);
            x.push_back(D(p));
            y.push_back(D(q));
            dot += p * q;
            na += p * p;
            nb += q * q;
            sq += (p - q) * (p - q);
        }
        a.push_back(Value::nested(at, x));
        b.push_back(Value::nested(at, y));
        dots.push_back(dot);
        dists.push_back(std::sqrt(sq));
        cos.push_back(dot / std::sqrt(na) / std::sqrt(nb));
    }
    auto chunk = makeChunk({{at, a}, {at, b}});
    auto ca = expr::column(0, at);
    auto cb = expr::column(1, at);
    auto d = eval(fn("ARRAY_INNER_PRODUCT", {ca, cb}), chunk);
    auto e = eval(fn("ARRAY_DISTANCE", {ca, cb}), chunk);
    auto c = eval(fn("ARRAY_COSINE_SIMILARITY", {ca, cb}), chunk);
    for (size_t i = 0; i < dots.size(); i++) {
        ASSERT_NEAR(d[i].get<double>(), dots[i], 1e-9);
        ASSERT_NEAR(e[i].get<double>(), dists[i], 1e-9);
        ASSERT_NEAR(c[i].get<double>(), cos[i], 1e-9);
    }
}

TEST_F(NestedTest, Structs) {
    auto st = expr::structOf({"a", "b"}, {lit(I(1)), lit(S("x"))});
    EXPECT_EQ(text(st), "{a: 1, b: x}");
    EXPECT_EQ(text(fn("STRUCT_EXTRACT", {st, lit(S("b"))})), "x");
    EXPECT_THROW(fn("STRUCT_EXTRACT", {st, lit(S("c"))}), BinderException);
    EXPECT_EQ(text(fn("STRUCT_PACK", {lit(I(1)), lit(S("x"))})), "{v1: 1, v2: x}");
    std::vector<StructField> props;
    props.emplace_back("name", TypeID::STRING);
    props.emplace_back("age", TypeID::INT64);
    auto nt = LogicalType::node(std::move(props));
    auto chunk = makeChunk({{nt, {Value::nested(nt, {Value::fixed(LogicalType(TypeID::INTERNAL_ID), int64_t{0}), S("P"), S("a"), I(1)}), N()}}});
    EXPECT_EQ(strings(eval(fn("KEYS", {expr::column(0, nt)}), chunk)), (V{"[name, age]", "NULL"}));
}

TEST_F(NestedTest, Maps) {
    auto m = fn("MAP", {lit(L(TypeID::INT64, {I(1), I(2)})), lit(L(TypeID::STRING, {S("a"), S("b")}))});
    EXPECT_EQ(m->type, LogicalType::map(TypeID::INT64, TypeID::STRING));
    EXPECT_EQ(text(m), "{1=a, 2=b}");
    EXPECT_EQ(text(fn("MAP_EXTRACT", {m, lit(I(2))})), "[b]");
    EXPECT_EQ(text(fn("ELEMENT_AT", {m, lit(I(3))})), "[]");
    EXPECT_EQ(text(expr::subscript(m, lit(I(1)))), "[a]");
    EXPECT_EQ(text(fn("CARDINALITY", {m})), "2");
    EXPECT_EQ(text(fn("MAP_KEYS", {m})), "[1, 2]");
    EXPECT_EQ(text(fn("MAP_VALUES", {m})), "[a, b]");
    EXPECT_EQ(text(fn("MAP", {lit(L(TypeID::INT64, {I(1), I(1)})), lit(L(TypeID::STRING, {S("a"), S("b")}))})),
        "{1=a, 1=b}");
    EXPECT_THROW(text(fn("MAP", {lit(L(TypeID::INT64, {I(1), I(2)})), lit(L(TypeID::STRING, {S("a")}))})),
        RuntimeException);
    // Keys from a column.
    auto mt = LogicalType::map(TypeID::STRING, TypeID::INT64);
    auto entry = mt.childType();
    auto chunk = makeChunk({{mt, {Value::nested(mt, {Value::nested(entry, {S("k"), I(1)}), Value::nested(entry, {S("j"), I(2)})}),
                                     Value::nested(mt, {}), N()}},
        {TypeID::STRING, {S("j"), S("k"), S("k")}}});
    EXPECT_EQ(strings(eval(fn("MAP_EXTRACT", {expr::column(0, mt), expr::column(1, TypeID::STRING)}), chunk)),
        (V{"[2]", "[]", "NULL"}));
    EXPECT_EQ(strings(eval(fn("MAP_KEYS", {expr::column(0, mt)}), chunk)), (V{"[k, j]", "[]", "NULL"}));
}

} // namespace
