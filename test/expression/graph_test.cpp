// FN-NRL, FN-PTH, EXP-15, DT-18, DT-19: node / rel / path values as STRUCT columns.

#include <gtest/gtest.h>

#include "creekdb/exception.h"
#include "test_util.h"

using namespace creekdb;
using namespace creekdb::test;

namespace {

class GraphTest : public ExprTest {
protected:
    LogicalType nodeType() {
        std::vector<StructField> props;
        props.emplace_back("name", TypeID::STRING);
        props.emplace_back("age", TypeID::INT64);
        return LogicalType::node(std::move(props));
    }
    LogicalType relType() {
        std::vector<StructField> props;
        props.emplace_back("w", TypeID::INT64);
        return LogicalType::rel(std::move(props));
    }
    static Value id(int64_t table, int64_t offset) {
        return Value::fixed(LogicalType(TypeID::INTERNAL_ID), (table << 48) | offset);
    }
    Value node(int64_t offset, const char* name, int64_t age) {
        return Value::nested(nodeType(), {id(0, offset), S("P"), S(name), I(age)});
    }
    Value rel(int64_t src, int64_t dst, int64_t offset, int64_t w) {
        return Value::nested(relType(), {id(0, src), id(0, dst), id(1, offset), S("K"), I(w)});
    }
    LogicalType pathType() { return LogicalType::path(nodeType(), relType()); }
    Value path(std::vector<Value> nodes, std::vector<Value> rels) {
        auto pt = pathType();
        return Value::nested(pt, {Value::nested(LogicalType::list(nodeType()), std::move(nodes)),
                                     Value::nested(LogicalType::list(relType()), std::move(rels))});
    }
};

using V = std::vector<std::string>;

TEST_F(GraphTest, NodeAndRelAccessors) {
    auto chunk = makeChunk({{nodeType(), {node(0, "a", 1), N(), node(1, "b", 2)}},
        {relType(), {rel(0, 1, 0, 3), rel(1, 0, 5, 4), N()}}});
    auto n = expr::column(0, nodeType());
    auto r = expr::column(1, relType());
    EXPECT_EQ(fn("ID", {n})->type, LogicalType(TypeID::INTERNAL_ID));
    EXPECT_EQ(strings(eval(fn("ID", {n}), chunk)), (V{"0:0", "NULL", "0:1"}));
    EXPECT_EQ(strings(eval(fn("ID", {r}), chunk)), (V{"1:0", "1:5", "NULL"}));
    EXPECT_EQ(strings(eval(fn("OFFSET", {fn("ID", {n})}), chunk)), (V{"0", "NULL", "1"}));
    EXPECT_EQ(strings(eval(fn("LABEL", {n}), chunk)), (V{"P", "NULL", "P"}));
    EXPECT_EQ(strings(eval(fn("LABELS", {r}), chunk)), (V{"K", "K", "NULL"}));
    // Property access is a field access.
    EXPECT_EQ(strings(eval(expr::field(n, "name"), chunk)), (V{"a", "NULL", "b"}));
    EXPECT_EQ(strings(eval(expr::field(r, "w"), chunk)), (V{"3", "4", "NULL"}));
    // Nodes compare by internal id.
    EXPECT_EQ(strings(eval(expr::comparison(CmpOp::EQ, n, n), chunk)), (V{"true", "NULL", "true"}));
    // START_NODE / END_NODE give the endpoint's id and label (from EvalContext::tableNames).
    std::vector<std::string> names{"P", "K"};
    EvalContext ctx;
    ctx.tableNames = &names;
    auto start = fn("START_NODE", {r});
    EXPECT_EQ(start->type.id(), TypeID::NODE);
    auto col = evaluate(*start, chunk, ctx);
    EXPECT_EQ(strings(toValues(col->view(), start->type)), (V{"{_ID: 0:0, _LABEL: P}", "{_ID: 0:1, _LABEL: P}", "NULL"}));
    auto end = evaluate(*fn("END_NODE", {r}), chunk, ctx);
    EXPECT_EQ(strings(toValues(end->view(), start->type)), (V{"{_ID: 0:1, _LABEL: P}", "{_ID: 0:0, _LABEL: P}", "NULL"}));
    // As values (EXP-15): printing follows Value::toString.
    EXPECT_EQ(strings(eval(expr::cast(n, TypeID::STRING), chunk))[0], "{_ID: 0:0, _LABEL: P, name: a, age: 1}");
    EXPECT_THROW(fn("ID", {lit(I(1))}), BinderException);
}

TEST_F(GraphTest, PathFunctions) {
    auto p1 = path({node(0, "a", 1), node(1, "b", 2)}, {rel(0, 1, 0, 3)});
    auto p2 = path({node(0, "a", 1), node(1, "b", 2), node(0, "a", 1)}, {rel(0, 1, 0, 3), rel(1, 0, 1, 4)});
    auto p3 = path({node(0, "a", 1), node(1, "b", 2), node(0, "a", 1), node(1, "b", 2)},
        {rel(0, 1, 0, 3), rel(1, 0, 1, 4), rel(0, 1, 0, 3)});
    auto chunk = makeChunk({{pathType(), {p1, p2, N(), p3}}});
    auto p = expr::column(0, pathType());
    EXPECT_EQ(strings(eval(fn("LENGTH", {p}), chunk)), (V{"1", "2", "NULL", "3"}));
    EXPECT_EQ(strings(eval(fn("IS_TRAIL", {p}), chunk)), (V{"true", "true", "NULL", "false"}));
    EXPECT_EQ(strings(eval(fn("IS_ACYCLIC", {p}), chunk)), (V{"true", "false", "NULL", "false"}));
    EXPECT_EQ(fn("NODES", {p})->type, LogicalType::list(nodeType()));
    EXPECT_EQ(strings(eval(fn("PROPERTIES", {fn("NODES", {p}), lit(S("name"))}), chunk)),
        (V{"[a, b]", "[a, b, a]", "NULL", "[a, b, a, b]"}));
    EXPECT_EQ(strings(eval(fn("PROPERTIES", {fn("RELS", {p}), lit(S("w"))}), chunk)),
        (V{"[3]", "[3, 4]", "NULL", "[3, 4, 3]"}));
    EXPECT_EQ(strings(eval(fn("PROPERTIES", {fn("RELATIONSHIPS", {p}), lit(S("_ID"))}), chunk))[1], "[1:0, 1:1]");
    EXPECT_THROW(fn("PROPERTIES", {fn("NODES", {p}), lit(S("nope"))}), BinderException);
    EXPECT_THROW(fn("COST", {p}), BinderException);
}

} // namespace
