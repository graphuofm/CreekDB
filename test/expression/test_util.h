#pragma once

#include <memory>
#include <string>
#include <utility>
#include <vector>

#include <gtest/gtest.h>

#include "common/cudf_types.h"
#include "common/gpu.h"
#include "expression/evaluator.h"
#include "expression/expr.h"
#include "expression/value_conversion.h"
#include "creekdb/value.h"

namespace creekdb::test {

inline void initGpu() {
    gpu::initialize(0, uint64_t{1} << 30);
}

class ExprTest : public ::testing::Test {
protected:
    void SetUp() override { initGpu(); }
};

inline Value I(int64_t v) {
    return Value(v);
}
inline Value D(double v) {
    return Value(v);
}
inline Value S(std::string v) {
    return Value(std::move(v));
}
inline Value B(bool v) {
    return Value(v);
}
inline Value N(LogicalType t = LogicalType()) {
    return Value::null(std::move(t));
}
template<typename T>
inline Value F(TypeID id, T v) {
    return Value::fixed(LogicalType(id), v);
}
inline Value L(LogicalType child, std::vector<Value> elements) {
    return Value::nested(LogicalType::list(std::move(child)), std::move(elements));
}

// A chunk with one column per (type, values) pair.
inline Chunk makeChunk(const std::vector<std::pair<LogicalType, std::vector<Value>>>& columns) {
    Chunk chunk;
    std::vector<std::unique_ptr<cudf::column>> cols;
    for (size_t i = 0; i < columns.size(); i++) {
        cols.push_back(toColumn(columns[i].second, columns[i].first));
        chunk.names.push_back("c" + std::to_string(i));
        chunk.types.push_back(columns[i].first);
    }
    chunk.table = std::make_unique<cudf::table>(std::move(cols));
    return chunk;
}

inline std::vector<Value> eval(const ExprPtr& e, const Chunk& chunk) {
    EvalContext ctx;
    auto column = evaluate(*e, chunk, ctx);
    EXPECT_EQ(column->size(), chunk.numRows());
    return toValues(column->view(), e->type);
}

// Evaluates on an input of `rows` rows without columns.
inline std::vector<Value> evalRows(const ExprPtr& e, cudf::size_type rows = 1) {
    EvalContext ctx;
    auto column = evaluate(*e, cudf::table_view{}, rows, ctx);
    return toValues(column->view(), e->type);
}

inline Value eval1(const ExprPtr& e) {
    return evalRows(e, 1).at(0);
}

inline std::vector<std::string> strings(const std::vector<Value>& values) {
    std::vector<std::string> out;
    for (const auto& v : values) {
        out.push_back(v.isNull() ? "NULL" : v.toString());
    }
    return out;
}

inline ExprPtr lit(Value v) {
    return expr::literal(std::move(v));
}

inline ExprPtr fn(std::string_view name, std::vector<ExprPtr> args) {
    return expr::function(name, std::move(args));
}

// Text of evaluating `name(args...)` on constant arguments (NULL prints as "NULL").
inline std::string call(std::string_view name, std::vector<Value> args) {
    std::vector<ExprPtr> exprs;
    for (auto& a : args) {
        exprs.push_back(lit(std::move(a)));
    }
    auto v = eval1(fn(name, std::move(exprs)));
    return v.isNull() ? "NULL" : v.toString();
}

} // namespace creekdb::test
