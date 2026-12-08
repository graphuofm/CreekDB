#include <gtest/gtest.h>

#include "expression/function_registry.h"
#include "creekdb/exception.h"
#include "test_util.h"

using namespace creekdb;
using namespace creekdb::test;

namespace {

class EvaluatorTest : public ExprTest {};

using V = std::vector<std::string>;

TEST_F(EvaluatorTest, LiteralsAndColumns) {
    auto chunk = makeChunk({{TypeID::INT64, {I(1), N(), I(3)}}, {TypeID::STRING, {S("a"), S("b"), N()}}});
    EXPECT_EQ(strings(eval(expr::column(0, TypeID::INT64), chunk)), (V{"1", "NULL", "3"}));
    EXPECT_EQ(strings(eval(expr::column(1, TypeID::STRING), chunk)), (V{"a", "b", "NULL"}));
    EXPECT_EQ(strings(eval(lit(I(7)), chunk)), (V{"7", "7", "7"}));
    EXPECT_EQ(strings(eval(expr::nullLiteral(), chunk)), (V{"NULL", "NULL", "NULL"}));
    EXPECT_EQ(strings(eval(lit(L(TypeID::INT64, {I(1)})), chunk)), (V{"[1]", "[1]", "[1]"}));
}

TEST_F(EvaluatorTest, ArithmeticWithNullsAndPromotion) {
    auto chunk = makeChunk({{TypeID::INT64, {I(1), N(), I(-7)}}, {TypeID::INT32, {F<int32_t>(TypeID::INT32, 2), F<int32_t>(TypeID::INT32, 3), N()}}});
    auto a = expr::column(0, TypeID::INT64);
    auto b = expr::column(1, TypeID::INT32);
    auto sum = fn("+", {a, b});
    EXPECT_EQ(sum->type, LogicalType(TypeID::INT64));
    EXPECT_EQ(strings(eval(sum, chunk)), (V{"3", "NULL", "NULL"}));
    EXPECT_EQ(strings(eval(fn("/", {a, lit(I(2))}), chunk)), (V{"0", "NULL", "-3"}));
    EXPECT_EQ(strings(eval(fn("%", {a, lit(I(3))}), chunk)), (V{"1", "NULL", "-1"}));
    EXPECT_EQ(strings(eval(fn("-", {lit(I(10)), a}), chunk)), (V{"9", "NULL", "17"}));
    EXPECT_EQ(strings(eval(fn("*", {a, lit(D(0.5))}), chunk)), (V{"0.5", "NULL", "-3.5"}));
    EXPECT_EQ(strings(eval(fn("NEGATE", {a}), chunk)), (V{"-1", "NULL", "7"}));
    // Constant NULL argument: the whole call is NULL.
    EXPECT_EQ(strings(eval(fn("+", {a, expr::nullLiteral()}), chunk)), (V{"NULL", "NULL", "NULL"}));
}

TEST_F(EvaluatorTest, IntegerOverflowAndDivisionByZero) {
    EXPECT_THROW(eval1(fn("+", {lit(I(INT64_MAX)), lit(I(1))})), OverflowException);
    EXPECT_THROW(eval1(fn("-", {lit(I(INT64_MIN)), lit(I(1))})), OverflowException);
    EXPECT_THROW(eval1(fn("*", {lit(I(INT64_MAX / 2 + 1)), lit(I(2))})), OverflowException);
    EXPECT_THROW(eval1(fn("/", {lit(I(INT64_MIN)), lit(I(-1))})), OverflowException);
    EXPECT_THROW(eval1(fn("/", {lit(I(1)), lit(I(0))})), RuntimeException);
    EXPECT_THROW(eval1(fn("%", {lit(I(1)), lit(I(0))})), RuntimeException);
    auto i8 = lit(F<int8_t>(TypeID::INT8, 100));
    try {
        eval1(fn("+", {i8, i8}));
        FAIL();
    } catch (const OverflowException& e) {
        EXPECT_STREQ(e.what(), "Overflow error: Value 100 + 100 is not within INT8 range.");
    }
    EXPECT_THROW(eval1(fn("NEGATE", {lit(I(INT64_MIN))})), OverflowException);
    EXPECT_THROW(eval1(fn("ABS", {lit(F<int8_t>(TypeID::INT8, -128))})), OverflowException);
    // Floating point division by zero is IEEE.
    EXPECT_EQ(eval1(fn("/", {lit(D(1)), lit(D(0))})).toString(), "inf");
    // Errors come from the first failing row of a column too.
    auto chunk = makeChunk({{TypeID::INT64, {I(4), I(0), I(2)}}});
    EXPECT_THROW(eval(fn("/", {lit(I(8)), expr::column(0, TypeID::INT64)}), chunk), RuntimeException);
    // Rows that are NULL do not fail.
    auto chunk2 = makeChunk({{TypeID::INT64, {I(4), N(), I(2)}}});
    EXPECT_EQ(strings(eval(fn("/", {lit(I(8)), expr::column(0, TypeID::INT64)}), chunk2)),
        (V{"2", "NULL", "4"}));
}

TEST_F(EvaluatorTest, ThreeValuedLogic) {
    // All 9 combinations.
    std::vector<Value> l{B(true), B(true), B(true), B(false), B(false), B(false), N(TypeID::BOOL), N(TypeID::BOOL), N(TypeID::BOOL)};
    std::vector<Value> r{B(true), B(false), N(TypeID::BOOL), B(true), B(false), N(TypeID::BOOL), B(true), B(false), N(TypeID::BOOL)};
    auto chunk = makeChunk({{TypeID::BOOL, l}, {TypeID::BOOL, r}});
    auto a = expr::column(0, TypeID::BOOL);
    auto b = expr::column(1, TypeID::BOOL);
    EXPECT_EQ(strings(eval(expr::andOf(a, b), chunk)),
        (V{"true", "false", "NULL", "false", "false", "false", "NULL", "false", "NULL"}));
    EXPECT_EQ(strings(eval(expr::orOf(a, b), chunk)),
        (V{"true", "true", "true", "true", "false", "NULL", "true", "NULL", "NULL"}));
    EXPECT_EQ(strings(eval(expr::xorOf(a, b), chunk)),
        (V{"false", "true", "NULL", "true", "false", "NULL", "NULL", "NULL", "NULL"}));
    EXPECT_EQ(strings(eval(expr::notOf(a), chunk)),
        (V{"false", "false", "false", "true", "true", "true", "NULL", "NULL", "NULL"}));
    // With constants.
    EXPECT_EQ(strings(eval(expr::andOf(a, lit(B(false))), chunk)),
        (V{"false", "false", "false", "false", "false", "false", "false", "false", "false"}));
    EXPECT_EQ(strings(eval(expr::orOf(expr::nullLiteral(), b), chunk)),
        (V{"true", "NULL", "NULL", "true", "NULL", "NULL", "true", "NULL", "NULL"}));
    EXPECT_EQ(eval1(expr::notOf(expr::nullLiteral())).isNull(), true);
}

TEST_F(EvaluatorTest, ComparisonsAndIsNull) {
    auto chunk = makeChunk({{TypeID::INT64, {I(1), N(), I(3)}}, {TypeID::DOUBLE, {D(1.0), D(2.0), D(2.5)}},
        {TypeID::STRING, {S("a"), S("b"), N()}}});
    auto a = expr::column(0, TypeID::INT64);
    auto d = expr::column(1, TypeID::DOUBLE);
    auto s = expr::column(2, TypeID::STRING);
    EXPECT_EQ(strings(eval(expr::comparison(CmpOp::EQ, a, d), chunk)), (V{"true", "NULL", "false"}));
    EXPECT_EQ(strings(eval(expr::comparison(CmpOp::GT, a, d), chunk)), (V{"false", "NULL", "true"}));
    EXPECT_EQ(strings(eval(expr::comparison(CmpOp::LE, s, lit(S("a"))), chunk)), (V{"true", "false", "NULL"}));
    EXPECT_EQ(strings(eval(expr::comparison(CmpOp::NE, a, expr::nullLiteral()), chunk)), (V{"NULL", "NULL", "NULL"}));
    EXPECT_EQ(strings(eval(expr::isNull(a), chunk)), (V{"false", "true", "false"}));
    EXPECT_EQ(strings(eval(expr::isNotNull(s), chunk)), (V{"true", "true", "false"}));
    EXPECT_EQ(eval1(expr::isNull(expr::nullLiteral())).toString(), "true");
    // String literal compared with a number is cast to the number's type.
    EXPECT_EQ(eval1(expr::comparison(CmpOp::EQ, lit(I(1)), lit(S("1")))).toString(), "true");
    // Comparison functions.
    EXPECT_EQ(call("LESS_THAN", {I(1), D(1.5)}), "true");
    EXPECT_EQ(call("GREATER_THAN_EQUALS", {S("b"), S("a")}), "true");
    EXPECT_EQ(call("NOT_EQUALS", {I(1), N()}), "NULL");
}

TEST_F(EvaluatorTest, NestedComparisons) {
    auto list = [](std::vector<int64_t> v) {
        std::vector<Value> e;
        for (auto x : v) {
            e.push_back(I(x));
        }
        return lit(L(TypeID::INT64, e));
    };
    EXPECT_EQ(eval1(expr::comparison(CmpOp::EQ, list({1, 2}), list({1, 2}))).toString(), "true");
    EXPECT_EQ(eval1(expr::comparison(CmpOp::LT, list({1, 2}), list({1, 3}))).toString(), "true");
    EXPECT_EQ(eval1(expr::comparison(CmpOp::LT, list({1, 2}), list({1, 2, 0}))).toString(), "true");
    auto st = [](int64_t a, std::string b) {
        return expr::structOf({"a", "b"}, {lit(I(a)), lit(S(b))});
    };
    EXPECT_EQ(eval1(expr::comparison(CmpOp::EQ, st(1, "x"), st(1, "x"))).toString(), "true");
    EXPECT_EQ(eval1(expr::comparison(CmpOp::GT, st(2, "a"), st(1, "x"))).toString(), "true");
}

TEST_F(EvaluatorTest, CaseWhen) {
    auto chunk = makeChunk({{TypeID::INT64, {I(1), I(5), N(), I(10)}}});
    auto x = expr::column(0, TypeID::INT64);
    auto e = expr::caseWhen({{expr::comparison(CmpOp::LT, x, lit(I(3))), lit(S("small"))},
                                {expr::comparison(CmpOp::LT, x, lit(I(8))), lit(S("mid"))}},
        lit(S("big")));
    EXPECT_EQ(strings(eval(e, chunk)), (V{"small", "mid", "big", "big"}));
    auto noElse = expr::caseWhen({{expr::comparison(CmpOp::GT, x, lit(I(3))), x}}, nullptr);
    EXPECT_EQ(strings(eval(noElse, chunk)), (V{"NULL", "5", "NULL", "10"}));
    // Result type is the first THEN's type; ELSE 2.5 becomes INT64 (rounded half to even).
    auto mixed = expr::caseWhen({{lit(B(false)), lit(I(1))}}, lit(D(2.5)));
    EXPECT_EQ(mixed->type, LogicalType(TypeID::INT64));
    EXPECT_EQ(eval1(mixed).toString(), "2");
    auto simple = expr::simpleCase(x, {{lit(I(1)), lit(S("one"))}, {lit(I(10)), lit(S("ten"))}}, nullptr);
    EXPECT_EQ(strings(eval(simple, chunk)), (V{"one", "NULL", "NULL", "ten"}));
    // Like the reference, every branch is evaluated on every row.
    auto guarded = expr::caseWhen({{expr::comparison(CmpOp::NE, x, lit(I(5))), lit(I(1))}},
        fn("/", {lit(I(1)), fn("-", {x, lit(I(5))})}));
    EXPECT_THROW(eval(guarded, chunk), RuntimeException);
}

TEST_F(EvaluatorTest, ListStructAndFieldAccess) {
    auto chunk = makeChunk({{TypeID::INT64, {I(1), N(), I(3)}}, {TypeID::STRING, {S("a"), S("b"), N()}}});
    auto x = expr::column(0, TypeID::INT64);
    auto s = expr::column(1, TypeID::STRING);
    auto list = expr::list({x, lit(I(9)), x});
    EXPECT_EQ(list->type, LogicalType::list(TypeID::INT64));
    EXPECT_EQ(strings(eval(list, chunk)), (V{"[1, 9, 1]", "[, 9, ]", "[3, 9, 3]"}));
    EXPECT_EQ(strings(eval(expr::list({}), chunk)), (V{"[]", "[]", "[]"}));
    EXPECT_EQ(expr::list({lit(I(1)), lit(D(2.0))})->type, LogicalType::list(TypeID::DOUBLE));
    auto st = expr::structOf({"n", "s"}, {x, s});
    EXPECT_EQ(strings(eval(st, chunk)), (V{"{n: 1, s: a}", "{n: , s: b}", "{n: 3, s: }"}));
    EXPECT_EQ(strings(eval(expr::field(st, "S"), chunk)), (V{"a", "b", "NULL"}));
    EXPECT_THROW(expr::field(st, "zz"), BinderException);
    // Field of a NULL struct is NULL.
    std::vector<StructField> fields;
    fields.emplace_back("a", TypeID::INT64);
    auto stType = LogicalType::structOf(fields);
    auto chunk2 = makeChunk({{stType, {Value::nested(stType, {I(4)}), N(), Value::nested(stType, {N()})}}});
    EXPECT_EQ(strings(eval(expr::field(expr::column(0, stType), "a"), chunk2)), (V{"4", "NULL", "NULL"}));
    // Constant folding of a constant struct field.
    EXPECT_EQ(eval1(expr::field(expr::structOf({"k"}, {lit(I(5))}), "k")).toString(), "5");
}

TEST_F(EvaluatorTest, ParametersAndConstantFolding) {
    std::unordered_map<std::string, Value> params{{"x", I(41)}, {"s", S("12")}};
    EvalContext ctx;
    ctx.parameters = &params;
    auto e = fn("+", {expr::parameter("x", TypeID::INT64), lit(I(1))});
    auto col = evaluate(*e, cudf::table_view{}, 2, ctx);
    EXPECT_EQ(strings(toValues(col->view(), e->type)), (V{"42", "42"}));
    // A parameter bound with another type is converted.
    auto p = expr::parameter("s", TypeID::INT64);
    auto col2 = evaluate(*p, cudf::table_view{}, 1, ctx);
    EXPECT_EQ(toValues(col2->view(), p->type)[0].toString(), "12");
    EvalContext empty;
    EXPECT_THROW(evaluate(*e, cudf::table_view{}, 1, empty), RuntimeException);

    auto folded = foldConstants(fn("*", {fn("+", {lit(I(1)), lit(I(2))}), expr::column(0, TypeID::INT64)}));
    ASSERT_EQ(folded->kind, ExprKind::FUNCTION);
    EXPECT_EQ(folded->children[0]->kind, ExprKind::LITERAL);
    EXPECT_EQ(folded->children[0]->value.toString(), "3");
    // A failing constant subtree is left for run time.
    auto failing = foldConstants(fn("/", {lit(I(1)), lit(I(0))}));
    EXPECT_EQ(failing->kind, ExprKind::FUNCTION);
    // RANDOM is not folded.
    EXPECT_FALSE(fn("RANDOM", {})->isConstant());
}

TEST_F(EvaluatorTest, Registry) {
    auto& r = FunctionRegistry::instance();
    EXPECT_TRUE(r.hasScalar("ceiling"));
    EXPECT_EQ(r.canonicalName("Log10"), "LOG");
    EXPECT_THROW(fn("no_such_function", {}), BinderException);
    EXPECT_THROW(fn("ABS", {lit(S("x")), lit(I(1))}), BinderException);
    // Overload resolution: INT8 + INT16 -> INT16; UINT8 + INT8 -> INT16; INT64 + FLOAT -> FLOAT.
    EXPECT_EQ(fn("+", {lit(F<int8_t>(TypeID::INT8, 1)), lit(F<int16_t>(TypeID::INT16, 1))})->type,
        LogicalType(TypeID::INT16));
    EXPECT_EQ(fn("+", {lit(F<uint8_t>(TypeID::UINT8, 1)), lit(F<int8_t>(TypeID::INT8, 1))})->type,
        LogicalType(TypeID::INT16));
    EXPECT_EQ(fn("+", {lit(I(1)), lit(F<float>(TypeID::FLOAT, 1.f))})->type, LogicalType(TypeID::FLOAT));
    EXPECT_EQ(fn("+", {lit(I(1)), lit(D(1))})->type, LogicalType(TypeID::DOUBLE));
    // Other modules can register functions.
    ScalarFunction twice;
    twice.name = "test_twice";
    twice.params = {TypeID::INT64};
    twice.result = TypeID::INT64;
    twice.exec = [](std::vector<Operand>& args, const ExecContext& ec) {
        Operand two = Operand::constant(I(2), TypeID::INT64);
        std::vector<ExprPtr> unused;
        (void)unused;
        return evaluate(*expr::function("*", {expr::column(0, TypeID::INT64), lit(I(2))}),
            cudf::table_view({args[0].materialize(ec.numRows)}), ec.numRows, ec.eval);
    };
    r.addScalar(twice);
    EXPECT_EQ(call("TEST_TWICE", {I(21)}), "42");
    // A typed overload beats an ANY one, also when registered later and under an alias.
    auto constant = [](std::string text) {
        return [text](std::vector<Operand>&, const ExecContext& ec) {
            return makeConstantColumn(Value(text), TypeID::STRING, ec.numRows);
        };
    };
    ScalarFunction any;
    any.name = "TEST_PICK";
    any.params = {TypeID::ANY};
    any.result = TypeID::STRING;
    any.exec = constant("any");
    r.addScalar(any);
    r.addAlias("TEST_PICK_ALIAS", "TEST_PICK");
    ScalarFunction typed = any;
    typed.name = "TEST_PICK_ALIAS";
    typed.params = {TypeID::INTERVAL};
    typed.exec = constant("interval");
    r.addScalar(typed);
    EXPECT_EQ(call("TEST_PICK_ALIAS", {I(1)}), "any");
    EXPECT_EQ(eval1(fn("TEST_PICK_ALIAS", {expr::cast(lit(S("1 day")), TypeID::INTERVAL)})).toString(), "interval");
    EXPECT_EQ(eval1(fn("TEST_PICK", {expr::cast(lit(S("1 day")), TypeID::INTERVAL)})).toString(), "any");
    EXPECT_EQ(fn("test_twice", {lit(I(1))})->toString(), "TEST_TWICE(1)");
}

TEST_F(EvaluatorTest, ToStringOfExpressions) {
    auto x = expr::column(0, TypeID::INT64, "a.x");
    auto e = expr::andOf(expr::comparison(CmpOp::GT, fn("+", {x, lit(I(1))}), lit(I(10))),
        expr::isNotNull(x));
    EXPECT_EQ(e->toString(), "(((a.x + 1) > 10) AND a.x IS NOT NULL)");
    EXPECT_EQ(expr::cast(x, TypeID::STRING)->toString(), "CAST(a.x AS STRING)");
}

} // namespace

namespace {

// FN-SEQ with a fake sequence source: START 10 INCREMENT 3 MAXVALUE 20 [CYCLE] (MINVALUE 1).
class FakeSequences : public SequenceSource {
public:
    bool cycle = true;
    int64_t next = 10;
    int64_t last = 0;
    SequenceRange reserve(const std::string& name, int64_t count) override {
        if (name != "s") {
            throw CatalogException("Sequence " + name + " does not exist.");
        }
        SequenceRange r{next, 3, 1, 20, cycle};
        // Advance like the GPU does (test only: values are small).
        int64_t v = next;
        for (int64_t i = 0; i < count; i++) {
            last = v;
            v += 3;
            if (v > 20) {
                v = 1;
            }
        }
        next = v;
        return r;
    }
    int64_t current(const std::string&) override { return last; }
};

TEST_F(EvaluatorTest, Sequences) {
    FakeSequences seq;
    EvalContext ctx;
    ctx.sequences = &seq;
    auto e = fn("NEXTVAL", {lit(S("s"))});
    EXPECT_FALSE(e->isConstant());
    auto col = evaluate(*e, cudf::table_view{}, 7, ctx);
    EXPECT_EQ(strings(toValues(col->view(), TypeID::INT64)), (V{"10", "13", "16", "19", "1", "4", "7"}));
    auto cur = evaluate(*fn("CURRVAL", {lit(S("s"))}), cudf::table_view{}, 2, ctx);
    EXPECT_EQ(strings(toValues(cur->view(), TypeID::INT64)), (V{"7", "7"}));
    auto more = evaluate(*e, cudf::table_view{}, 2, ctx);
    EXPECT_EQ(strings(toValues(more->view(), TypeID::INT64)), (V{"10", "13"}));
    seq.cycle = false;
    seq.next = 19;
    EXPECT_THROW(evaluate(*e, cudf::table_view{}, 2, ctx), RuntimeException);
    EXPECT_THROW(evaluate(*fn("NEXTVAL", {lit(S("nope"))}), cudf::table_view{}, 1, ctx), CatalogException);
    EvalContext none;
    EXPECT_THROW(evaluate(*e, cudf::table_view{}, 1, none), RuntimeException);
}

} // namespace

namespace {

TEST_F(EvaluatorTest, NestedResultsThroughCaseAndCoalesce) {
    auto chunk = makeChunk({{TypeID::INT64, {I(1), I(5), N(TypeID::INT64)}}});
    auto x = expr::column(0, TypeID::INT64);
    auto big = expr::comparison(CmpOp::GT, x, lit(I(2)));
    auto e = expr::caseWhen({{big, expr::list({x, x})}}, expr::list({lit(I(0))}));
    EXPECT_EQ(strings(eval(e, chunk)), (V{"[0]", "[5, 5]", "[0]"}));
    auto s = expr::caseWhen({{big, expr::structOf({"a"}, {x})}}, nullptr);
    EXPECT_EQ(strings(eval(s, chunk)), (V{"NULL", "{a: 5}", "NULL"}));
    auto iv = expr::caseWhen({{big, expr::cast(lit(S("1 day")), TypeID::INTERVAL)}},
        expr::cast(lit(S("2 hours")), TypeID::INTERVAL));
    EXPECT_EQ(strings(eval(iv, chunk)), (V{"02:00:00", "1 day", "02:00:00"}));
    auto c = fn("COALESCE", {expr::caseWhen({{big, expr::list({x})}}, nullptr), lit(L(TypeID::INT64, {}))});
    EXPECT_EQ(strings(eval(c, chunk)), (V{"[]", "[5]", "[]"}));
    // A CASE whose branches are all NULL has type ANY.
    EXPECT_EQ(strings(eval(expr::caseWhen({{big, expr::nullLiteral()}}, nullptr), chunk)), (V{"NULL", "NULL", "NULL"}));
    // RETURN NULL IS NULL over a chunk.
    EXPECT_EQ(strings(eval(expr::isNull(expr::nullLiteral()), chunk)), (V{"true", "true", "true"}));
}

} // namespace
