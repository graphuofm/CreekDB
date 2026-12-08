#include "processor/expr_adapter.h"

#include "expression/evaluator.h"
#include "expression/function_registry.h"
#include "creekdb/exception.h"

namespace creekdb::processor {

creekdb::ExprPtr resolveColumns(const creekdb::ExprPtr& bound, const Schema& input) {
    return rewrite(bound, [&](const creekdb::ExprPtr& e) -> creekdb::ExprPtr {
        if (e->kind != creekdb::ExprKind::COLUMN) {
            return e;
        }
        auto index = input.indexOf(e->name);
        if (index < 0) {
            throw InternalException("expression " + bound->toString() + " reads column " + e->name +
                                    ", which is not in " + input.toString());
        }
        if (static_cast<uint32_t>(index) == e->index) {
            return e;
        }
        return expr::column(static_cast<uint32_t>(index), e->type, e->name);
    });
}

namespace {

class BoundExpr final : public PhysicalExpr {
public:
    BoundExpr(creekdb::ExprPtr e, int queryColumn)
        : PhysicalExpr(e->type), e_(std::move(e)), queryColumn_(queryColumn) {}

    std::unique_ptr<cudf::column> evaluate(const Chunk& chunk, ExecContext& ctx) const override {
        if (!chunk.table) {
            return run(cudf::table_view{}, 0, ctx);
        }
        return run(chunk.table->view(), chunk.numRows(), ctx);
    }
    std::unique_ptr<cudf::column> evaluateView(cudf::table_view input, cudf::size_type rows, const Schema&,
        ExecContext& ctx) const override {
        return run(input, rows, ctx);
    }
    bool referencedColumns(std::set<std::string>& out) const override {
        bool known = true;
        creekdb::visit(e_, [&](const creekdb::ExprPtr& x) {
            if (x->kind == creekdb::ExprKind::COLUMN) {
                out.insert(x->name);
            }
            known &= x->kind != creekdb::ExprKind::SUBQUERY && x->kind != creekdb::ExprKind::AGGREGATE &&
                     x->kind != creekdb::ExprKind::WINDOW;
        });
        // The batch column is read implicitly (per-query parameters).
        if (queryColumn_ >= 0) {
            out.insert(BATCH_COLUMN);
        }
        return known;
    }
    bool canLiftToParent() const override {
        if (e_->mayThrow()) {
            return false;
        }
        bool pure = true;
        creekdb::visit(e_, [&](const creekdb::ExprPtr& x) {
            pure &= x->kind != creekdb::ExprKind::FUNCTION || !(x->function->flags & creekdb::FN_VOLATILE);
        });
        return pure;
    }
    bool stable() const override {
        bool pure = true;
        creekdb::visit(e_, [&](const creekdb::ExprPtr& x) {
            pure &= x->kind != creekdb::ExprKind::FUNCTION || !(x->function->flags & creekdb::FN_VOLATILE);
        });
        return pure;
    }
    bool equalityColumns(std::string& a, std::string& b) const override {
        if (e_->kind != creekdb::ExprKind::COMPARISON || e_->cmp != creekdb::CmpOp::EQ ||
            e_->children[0]->kind != creekdb::ExprKind::COLUMN || e_->children[1]->kind != creekdb::ExprKind::COLUMN) {
            return false;
        }
        a = e_->children[0]->name;
        b = e_->children[1]->name;
        return true;
    }
    std::shared_ptr<const PhysicalExpr> rebind(const Schema& schema) const override {
        return physicalExpr(e_, schema);
    }
    std::string toString() const override { return e_->toString(); }
    const std::string* columnName() const override {
        return e_->kind == creekdb::ExprKind::COLUMN ? &e_->name : nullptr;
    }
    const Value* constant() const override {
        return e_->kind == creekdb::ExprKind::LITERAL ? &e_->value : nullptr;
    }
    const creekdb::ExprPtr* bound() const override { return &e_; }

private:
    std::unique_ptr<cudf::column> run(cudf::table_view input, cudf::size_type rows, ExecContext& ctx) const {
        EvalContext eval;
        eval.parameters = ctx.parameters;
        eval.queryColumn = queryColumn_;
        eval.queryTimestamp = ctx.queryTimestamp;
        eval.rngSeed = ctx.rngSeed;
        eval.sessionSeed = ctx.sessionSeed;
        eval.jitThreshold = ctx.jitThreshold;
        // expression hook: the row number of this chunk's first row within the execution.
        auto& seen = ctx.expressionRows[this];
        eval.rowOffset = seen;
        seen += rows;
        eval.tableNames = ctx.tableNames;
        eval.sequences = static_cast<SequenceSource*>(ctx.sequences);
        eval.checkMapKeys = ctx.checkMapKeys;
        eval.reader = ctx.reader; // temporal hook
        eval.execution = &ctx;
        auto result = creekdb::evaluate(*e_, input, rows, eval);
        ctx.rngSeed = eval.rngSeed; // SETSEED applies to the expressions evaluated after it
        return result;
    }

    creekdb::ExprPtr e_;
    int queryColumn_;
};

} // namespace

ExprPtr physicalExpr(const creekdb::ExprPtr& bound, const Schema& input) {
    // expression hook: constant subtrees are folded once per plan, not per chunk.
    return std::make_shared<BoundExpr>(foldConstants(resolveColumns(bound, input)),
        input.indexOf(BATCH_COLUMN));
}

} // namespace creekdb::processor
