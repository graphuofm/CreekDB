#pragma once

#include <algorithm>
#include <string>
#include <vector>

#include <cudf/binaryop.hpp>

#include "common/gpu.h"
#include "creekdb/exception.h"
#include "processor/chunk_util.h"
#include "processor/operator/source.h"
#include "processor/physical_expr.h"
#include "processor/result_collector.h"

namespace creekdb::qtest {

using namespace creekdb::processor;

inline void initGpu() {
    gpu::initialize(0, uint64_t{1} << 30);
}

inline Value I(int64_t v) {
    return Value(v);
}
inline Value S(const char* v) {
    return Value(v);
}
inline Value N(TypeID t = TypeID::INT64) {
    return Value::null(t);
}

struct Col {
    std::string name;
    LogicalType type;
    std::vector<Value> values;
};

inline Chunk makeTestChunk(const std::vector<Col>& cols) {
    std::vector<std::unique_ptr<cudf::column>> columns;
    Chunk c;
    for (const auto& col : cols) {
        columns.push_back(makeColumn(col.values, col.type));
        c.names.push_back(col.name);
        c.types.push_back(col.type);
    }
    c.table = std::make_unique<cudf::table>(std::move(columns));
    return c;
}

inline OperatorPtr source(const std::vector<Col>& cols) {
    return TableSource::fromChunk(makeTestChunk(cols));
}

// Rows rendered as "a|b|c" (Value::toString, NULL as empty).
inline std::vector<std::string> rowsOf(const Chunk& chunk) {
    auto rows = copyTableToHost(chunk.table->view(), chunk.types);
    std::vector<std::string> out;
    for (const auto& r : rows) {
        std::string s;
        for (size_t i = 0; i < r.size(); i++) {
            s += (i ? "|" : "") + (r[i].isNull() ? std::string("NULL") : r[i].toString());
        }
        out.push_back(s);
    }
    return out;
}

inline std::vector<std::string> sorted(std::vector<std::string> v) {
    std::sort(v.begin(), v.end());
    return v;
}

inline std::vector<std::string> run(PhysicalOperator& op, ExecContext& ctx) {
    return rowsOf(collectResult(op, ctx));
}

inline std::vector<std::string> run(PhysicalOperator& op) {
    ExecContext ctx;
    return run(op, ctx);
}

// Binary comparison of a column with an INT64 constant, for tests (the expression module provides
// the real evaluator).
inline ExprPtr cmp(const std::string& column, cudf::binary_operator op, int64_t value,
    const char* text) {
    return functionExpr(column + " " + text + " " + std::to_string(value), TypeID::BOOL,
        [=](const Chunk& chunk, ExecContext&) {
            cudf::numeric_scalar<int64_t> s(value, true, gpu::stream());
            return cudf::binary_operation(chunk.table->view().column(columnIndex(chunk, column)), s,
                op, cudf::data_type{cudf::type_id::BOOL8}, gpu::stream());
        });
}

} // namespace creekdb::qtest
