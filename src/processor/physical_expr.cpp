#include "processor/physical_expr.h"

#include "creekdb/exception.h"
#include "common/gpu.h"
#include "processor/chunk_util.h"

namespace creekdb::processor {

std::unique_ptr<cudf::column> PhysicalExpr::evaluateView(cudf::table_view input, cudf::size_type rows,
    const Schema& schema, ExecContext& ctx) const {
    (void)rows;
    Chunk chunk;
    chunk.table = std::make_unique<cudf::table>(input, gpu::stream());
    chunk.names = schema.names;
    chunk.types = schema.types;
    return evaluate(chunk, ctx);
}

namespace {

class ColumnRef final : public PhysicalExpr {
public:
    ColumnRef(std::string name, LogicalType type)
        : PhysicalExpr(std::move(type)), name_(std::move(name)) {}

    std::unique_ptr<cudf::column> evaluate(const Chunk& chunk, ExecContext&) const override {
        return std::make_unique<cudf::column>(chunk.table->view().column(columnIndex(chunk, name_)),
            gpu::stream());
    }
    std::unique_ptr<cudf::column> evaluateView(cudf::table_view input, cudf::size_type,
        const Schema& schema, ExecContext&) const override {
        return std::make_unique<cudf::column>(input.column(schema.require(name_)), gpu::stream());
    }
    bool referencedColumns(std::set<std::string>& out) const override {
        out.insert(name_);
        return true;
    }
    bool canLiftToParent() const override { return true; }
    bool stable() const override { return true; }
    std::string toString() const override { return name_; }
    const std::string* columnName() const override { return &name_; }

private:
    std::string name_;
};

class Literal final : public PhysicalExpr {
public:
    explicit Literal(Value value) : PhysicalExpr(value.type()), value_(std::move(value)) {}

    std::unique_ptr<cudf::column> evaluate(const Chunk& chunk, ExecContext&) const override {
        return constantColumn(value_, chunk.numRows());
    }
    std::unique_ptr<cudf::column> evaluateView(cudf::table_view, cudf::size_type rows, const Schema&,
        ExecContext&) const override {
        return constantColumn(value_, rows);
    }
    bool referencedColumns(std::set<std::string>&) const override { return true; }
    bool canLiftToParent() const override { return true; }
    bool stable() const override { return true; }
    std::string toString() const override {
        if (value_.isNull()) {
            return "NULL";
        }
        if (value_.type().id() == TypeID::STRING) {
            return "'" + value_.toString() + "'";
        }
        return value_.toString();
    }
    const Value* constant() const override { return &value_; }

private:
    Value value_;
};

class FunctionExpr final : public PhysicalExpr {
public:
    FunctionExpr(std::string text, LogicalType type, EvalFunction f)
        : PhysicalExpr(std::move(type)), text_(std::move(text)), f_(std::move(f)) {}

    std::unique_ptr<cudf::column> evaluate(const Chunk& chunk, ExecContext& ctx) const override {
        return f_(chunk, ctx);
    }
    std::string toString() const override { return text_; }

private:
    std::string text_;
    EvalFunction f_;
};

} // namespace

ExprPtr columnRef(std::string name, LogicalType type) {
    return std::make_shared<ColumnRef>(std::move(name), std::move(type));
}

ExprPtr literal(Value value) {
    return std::make_shared<Literal>(std::move(value));
}

ExprPtr functionExpr(std::string text, LogicalType type, EvalFunction evaluate) {
    return std::make_shared<FunctionExpr>(std::move(text), std::move(type), std::move(evaluate));
}

} // namespace creekdb::processor
