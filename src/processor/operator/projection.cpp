#include "processor/operator/projection.h"

#include <algorithm>

#include "common/gpu.h"
#include "creekdb/exception.h"

namespace creekdb::processor {

static Schema projectionSchema(const std::vector<ExprPtr>& exprs, std::vector<std::string> names) {
    if (exprs.size() != names.size()) {
        throw InternalException("projection: expressions and names differ in number");
    }
    if (exprs.empty()) {
        throw InternalException("projection without columns");
    }
    Schema s;
    for (size_t i = 0; i < exprs.size(); i++) {
        s.add(std::move(names[i]), exprs[i]->type());
    }
    return s;
}

Projection::Projection(OperatorPtr child, std::vector<ExprPtr> expressions,
    std::vector<std::string> names)
    : PhysicalOperator(children(std::move(child))), expressions_(std::move(expressions)) {
    schema_ = projectionSchema(expressions_, std::move(names));
}

bool Projection::passThrough() const {
    return std::all_of(expressions_.begin(), expressions_.end(),
        [](const ExprPtr& e) { return e->columnName() || e->constant(); });
}

std::string Projection::details() const {
    std::string s;
    for (size_t i = 0; i < expressions_.size(); i++) {
        auto e = expressions_[i]->toString();
        s += (i ? ", " : "") + (e == schema_.names[i] ? e : e + " AS " + schema_.names[i]);
    }
    return s;
}

bool Projection::acceptSemiMask(const std::string& column, const std::shared_ptr<SemiMask>& mask) {
    // Only a column that is passed through names the same values below.
    int position = schema_.indexOf(column);
    if (position < 0) {
        return false;
    }
    const auto* source = expressions_[static_cast<size_t>(position)]->columnName();
    return source && child().acceptSemiMask(*source, mask);
}

bool Projection::cloneable() const {
    for (const auto& e : expressions_) {
        if (!e->stable()) {
            return false;
        }
    }
    return true;
}

OperatorPtr Projection::clonePipeline() const {
    return std::make_unique<Projection>(child().clonePipeline(), expressions_, schema_.names);
}

void Projection::openImpl(ExecContext& ctx) {
    PhysicalOperator::openImpl(ctx);
    lifted_.assign(expressions_.size(), LiftedColumn{});
}

void Projection::closeImpl() {
    lifted_.clear(); // device columns: a plan kept for later (OPS-05) must not hold them
    PhysicalOperator::closeImpl();
}

std::optional<FactorizedChunk> Projection::nextFactorizedImpl(ExecContext& ctx) {
    auto input = pullFactorized(0, ctx);
    if (!input) {
        return std::nullopt;
    }
    const auto& childSchema = child().schema();
    const int levels = input->numLevels();
    // Columns of the output per level: moved ones first, computed ones next to them.
    std::vector<std::vector<FactorColumn>> columns(static_cast<size_t>(levels));
    // Computed columns first: computing them may fill a lazy level the moved columns come from.
    for (size_t i = 0; i < expressions_.size(); i++) {
        const auto& e = *expressions_[i];
        if (e.columnName()) {
            continue;
        }
        std::set<std::string> needed;
        const bool known = e.referencedColumns(needed);
        // A pure expression of ancestor columns is computed once per ancestor row. Everything else
        // runs once per tuple (over the last level, multiplicities aside).
        int at = levels - 1;
        if (known && e.canLiftToParent()) {
            at = std::max(0, input->deepestLevel(needed));
        }
        std::shared_ptr<cudf::column> data;
        if (at < levels - 1 && lifted_[i].level == input->levelPtr(at)) {
            data = lifted_[i].data;
        } else {
            auto in = input->materialize(childSchema, known ? &needed : nullptr, at);
            data = std::shared_ptr<cudf::column>(e.evaluateView(in.table(), in.rows, childSchema, ctx));
            if (at < levels - 1) {
                lifted_[i] = {input->levelPtr(at), data};
            }
        }
        columns[static_cast<size_t>(at)].push_back({schema_.names[i], schema_.types[i], std::move(data)});
    }
    for (size_t i = 0; i < expressions_.size(); i++) {
        const auto* name = expressions_[i]->columnName();
        if (!name) {
            continue;
        }
        auto [l, c] = input->find(*name);
        if (l < 0) {
            throw InternalException("projection reads column " + *name + ", which is not in the input");
        }
        auto column = input->level(l).columns[static_cast<size_t>(c)];
        column.name = schema_.names[i];
        columns[static_cast<size_t>(l)].push_back(std::move(column));
    }
    FactorizedChunk out;
    for (int l = 0; l < levels; l++) {
        // Levels below the last may be shared: this chunk gets its own copy of the column list.
        auto level = l == levels - 1 ? input->levelPtr(l) : std::make_shared<FactorLevel>(input->level(l));
        level->columns = std::move(columns[static_cast<size_t>(l)]);
        out.addLevel(std::move(level));
    }
    return out;
}

std::optional<Chunk> Projection::nextImpl(ExecContext& ctx) {
    auto chunk = child().next(ctx);
    if (!chunk) {
        return std::nullopt;
    }
    const auto n = expressions_.size();
    std::vector<std::unique_ptr<cudf::column>> out(n);
    // How often each input column is referenced; the last reference may take the column.
    std::vector<int> inputIndex(n, -1);
    std::vector<int> uses(chunk->names.size(), 0);
    for (size_t i = 0; i < n; i++) {
        if (const auto* name = expressions_[i]->columnName()) {
            inputIndex[i] = columnIndex(*chunk, *name);
            uses[inputIndex[i]]++;
        } else {
            out[i] = expressions_[i]->evaluate(*chunk, ctx);
        }
    }
    auto columns = chunk->table->release();
    for (size_t i = 0; i < n; i++) {
        auto in = inputIndex[i];
        if (in < 0) {
            continue;
        }
        if (--uses[in] == 0) {
            out[i] = std::move(columns[in]);
        } else {
            out[i] = std::make_unique<cudf::column>(columns[in]->view(), gpu::stream());
        }
    }
    return output(std::make_unique<cudf::table>(std::move(out)));
}

} // namespace creekdb::processor
