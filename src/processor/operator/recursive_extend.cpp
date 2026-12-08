#include "processor/operator/recursive_extend.h"

#include <cudf/lists/lists_column_view.hpp>
#include <cudf/lists/reverse.hpp>

#include <algorithm>
#include <limits>
#include <new>

#include <cudf/binaryop.hpp>
#include <cudf/copying.hpp>
#include <cudf/filling.hpp>
#include <cudf/scalar/scalar.hpp>
#include <cudf/search.hpp>
#include <cudf/stream_compaction.hpp>

#include "common/gpu.h"
#include "creekdb/exception.h"
#include "processor/chunk_util.h"
#include "processor/operator/scan.h"

namespace creekdb::processor {

RecursiveExtend::RecursiveExtend(OperatorPtr child, std::string srcColumn,
    graph::RecursiveGraph graph, graph::RecursiveOptions options, graph::RecursiveIds ids,
    std::string dstName, std::string lengthName, std::string costName, std::string label)
    : PhysicalOperator(children(std::move(child))), srcColumn_(std::move(srcColumn)), graph_(graph),
      options_(options), ids_(std::move(ids)), withLength_(!lengthName.empty()),
      withCost_(!costName.empty()), label_(std::move(label)) {
    schema_ = this->child().schema();
    schema_.require(srcColumn_);
    schema_.add(std::move(dstName), TypeID::INTERNAL_ID);
    if (withLength_) {
        schema_.add(std::move(lengthName), TypeID::INT64);
    }
    if (withCost_) {
        if (!graph::RecursiveColumns::isWeighted(options_.mode)) {
            throw InternalException("path cost of an unweighted recursive pattern");
        }
        schema_.add(std::move(costName), TypeID::DOUBLE);
    }
}

void RecursiveExtend::setTargetColumn(std::string column) {
    child().schema().require(column);
    targetColumn_ = std::move(column);
}

void RecursiveExtend::trackPaths(std::string nodesName, std::string relsName) {
    options_.trackPaths = true;
    schema_.add(std::move(nodesName), LogicalType::list(TypeID::INTERNAL_ID));
    schema_.add(std::move(relsName), LogicalType::list(TypeID::INTERNAL_ID));
}

std::string RecursiveExtend::details() const {
    static const char* modes[] = {"ALL PATHS", "SHORTEST", "ALL SHORTEST", "WSHORTEST", "ALL WSHORTEST"};
    static const char* semantics[] = {"WALK", "TRAIL", "ACYCLIC"};
    std::string s = srcColumn_ + " -> " + schema_.names[child().schema().size()] + " via " + label_ +
                    " " + modes[static_cast<int>(options_.mode)];
    if (options_.mode == graph::RecursiveMode::ALL_PATHS) {
        s += std::string(" ") + semantics[static_cast<int>(options_.semantic)];
    }
    s += " " + std::to_string(options_.lowerBound) + ".." + std::to_string(options_.upperBound);
    if (!targetColumn_.empty()) {
        s += " to " + targetColumn_;
    }
    if (ranDense_) {
        s += *ranDense_ ? " [dense state]" : " [sparse state]";
    }
    return s;
}

void RecursiveExtend::openImpl(ExecContext& ctx) {
    PhysicalOperator::openImpl(ctx);
    sources_.reset();
    targets_.reset();
    flatInput_.reset();
    factorizedInput_.reset();
    classes_.clear();
    firstClassDone_ = false;
    rowLimit_ = -1; // a Limit above says it again after this
    rowsOut_ = 0;
    if (resolver_) {
        owners_.clear();
        graph_ = graph::RecursiveGraph{};
        ids_ = graph::RecursiveIds{};
        resolver_(ctx, graph_, ids_, owners_);
    }
    options_.checkInterrupt = [&ctx] { ctx.checkInterrupt(); };
    options_.deterministic = ctx.deterministic;
}

void RecursiveExtend::closeImpl() {
    sources_.reset();
    targets_.reset();
    flatInput_.reset();
    factorizedInput_.reset();
    if (resolver_) {
        // What the resolver built for this run (topologies, a unified graph, weights, masks): a cached plan
        // keeps none of it until its next run (open builds it again).
        owners_.clear();
        graph_ = graph::RecursiveGraph{};
        ids_ = graph::RecursiveIds{};
    }
    options_.checkInterrupt = nullptr; // held the run's ExecContext
    PhysicalOperator::closeImpl();
}

bool RecursiveExtend::counted() const {
    // A row may stand for several equal paths.
    return !options_.trackPaths && (options_.mode == graph::RecursiveMode::ALL_SHORTEST ||
                                       options_.mode == graph::RecursiveMode::ALL_WEIGHTED_SHORTEST ||
                                       (options_.mode == graph::RecursiveMode::ALL_PATHS &&
                                           options_.semantic == graph::PathSemantic::WALK));
}

void RecursiveExtend::startInput(std::shared_ptr<cudf::column> sources, std::shared_ptr<cudf::column> targets) {
    sources_ = std::move(sources);
    targets_ = std::move(targets);
    position_ = 0;
    sliceRows_ = sources_->size();
    classes_.clear();
    firstClassDone_ = false;
    overBudget_ = false;
}

std::unique_ptr<cudf::table> RecursiveExtend::nextPaths(ExecContext& ctx) {
    const cudf::data_type i32{cudf::type_id::INT32};
    const auto rows = sources_->size();
    while (position_ < rows) {
        ctx.checkInterrupt();
        const auto end = std::min<int64_t>(rows, static_cast<int64_t>(position_) + sliceRows_);
        auto slice = cudf::slice(sources_->view(), {position_, static_cast<cudf::size_type>(end)})[0];
        cudf::column_view targetSlice;
        if (targets_) {
            targetSlice = cudf::slice(targets_->view(), {position_, static_cast<cudf::size_type>(end)})[0];
        }
        auto options = options_;
        std::unique_ptr<cudf::column> hopMask;
        if (!classes_.empty()) {
            // Vertices of the class: local number mod n == k.
            const auto [n, k] = classes_.back();
            cudf::numeric_scalar<int64_t> zero(0, true, gpu::stream());
            auto vertices = cudf::sequence(static_cast<cudf::size_type>(graph_.forward.numSources), zero, gpu::stream());
            cudf::numeric_scalar<int64_t> mod(n, true, gpu::stream());
            auto rest = cudf::binary_operation(vertices->view(), mod, cudf::binary_operator::MOD,
                cudf::data_type{cudf::type_id::INT64}, gpu::stream());
            cudf::numeric_scalar<int64_t> want(k, true, gpu::stream());
            hopMask = cudf::binary_operation(rest->view(), want, cudf::binary_operator::EQUAL,
                cudf::data_type{cudf::type_id::BOOL8}, gpu::stream());
            options.firstHopMask = graph::MaskView{reinterpret_cast<const uint8_t*>(hopMask->view().data<bool>()),
                nullptr, hopMask->size()};
            // The zero-length path is one path: it belongs to the first class computed.
            if (firstClassDone_) {
                options.lowerBound = std::max<int64_t>(options.lowerBound, 1);
            }
        }
        // KERN-E10: rows past the parent's limit are never read. Rows of other destination tables are
        // dropped after the search, so it cannot count them; such patterns search fully.
        if (rowLimit_ >= 0 && destinationTables_.empty() && options.mode == graph::RecursiveMode::ALL_PATHS &&
            rowLimit_ - rowsOut_ <= std::numeric_limits<int32_t>::max()) {
            options.pathLimit = std::max<int64_t>(rowLimit_ - rowsOut_, 1);
        }
        if (overBudget_) {
            options.pathBudget = -1; // this class did not fit the budget: as before KERN-E10, spill to host memory
        }
        std::unique_ptr<cudf::table> paths;
        bool dense = false;
        options.usedDense = &dense;
        options.unitMultiplicity = &unitPaths_;
        try {
            paths = graph::recursiveExtend(graph_, slice, options, ids_, targets_ ? &targetSlice : nullptr);
            if (options.mode != graph::RecursiveMode::ALL_PATHS) {
                ranDense_ = dense;
            }
        } catch (const std::exception& e) {
            // Out of device memory, or past the path budget (KERN-E10): fewer rows at a time, then
            // one source's paths by first hop. The last failure is the error.
            const bool overBudget = dynamic_cast<const graph::PathBudgetExceeded*>(&e) != nullptr;
            if (dynamic_cast<const std::bad_alloc*>(&e) == nullptr && !overBudget) {
                throw;
            }
            gpu::stream().sync();
            if (end - position_ > 1) {
                sliceRows_ = static_cast<cudf::size_type>((end - position_) / 2);
                continue;
            }
            // One source: split its paths by first hop, if the mode allows it.
            if (options_.mode != graph::RecursiveMode::ALL_PATHS) {
                throw;
            }
            if (overBudget) {
                // One split into a few first-hop classes, then a class that still passes the budget runs
                // without it (pinned host memory takes the overflow, up to the host limit): at most one
                // failed search per class, not one per doubling.
                const int64_t parts = std::min<int64_t>(kBudgetClasses, graph_.forward.numSources);
                if (classes_.empty() && parts > 1) {
                    for (int64_t k = parts - 1; k >= 0; k--) {
                        classes_.emplace_back(parts, k);
                    }
                } else {
                    overBudget_ = true;
                }
                continue;
            }
            auto [n, k] = classes_.empty() ? std::make_pair(int64_t{1}, int64_t{0}) : classes_.back();
            if (n >= graph_.forward.numSources) {
                throw; // a single first hop does not fit either
            }
            if (!classes_.empty()) {
                classes_.pop_back();
            }
            classes_.emplace_back(2 * n, k + n);
            classes_.emplace_back(2 * n, k);
            continue;
        }
        overBudget_ = false; // the next class or slice tries the budget again
        bool sliceDone = true;
        if (!classes_.empty()) {
            classes_.pop_back();
            firstClassDone_ = true;
            sliceDone = classes_.empty();
        }
        const auto first = position_;
        if (sliceDone) {
            position_ = static_cast<cudf::size_type>(end);
            firstClassDone_ = false;
            // After a smaller slice worked, try larger ones again.
            if (sliceRows_ < rows && paths->num_rows() < ctx.chunkRows) {
                sliceRows_ = std::min<int64_t>(rows, static_cast<int64_t>(sliceRows_) * 2);
            }
        }
        if (!destinationTables_.empty() && paths->num_rows() > 0) {
            using C = graph::RecursiveColumns;
            std::vector<Value> allowed;
            for (auto t : destinationTables_) {
                allowed.emplace_back(t);
            }
            auto tables = tableIdsOf(paths->view().column(C::DESTINATION));
            auto set = makeColumn(allowed, TypeID::INT64);
            auto keep = cudf::contains(set->view(), tables->view(), gpu::stream());
            paths = cudf::apply_boolean_mask(paths->view(), keep->view(), gpu::stream());
        }
        if (paths->num_rows() == 0) {
            continue;
        }
        if (options.pathLimit >= 0 && repeatsRows()) {
            // KERN-E10: rows are repeated by their multiplicity further up: only the first pathLimit paths are
            // read, so the expansion stops there too.
            using C = graph::RecursiveColumns;
            auto columns = paths->release();
            auto [keep, total] = graph::clampMultiplicities(columns[C::MULTIPLICITY]->mutable_view(), options.pathLimit);
            paths = std::make_unique<cudf::table>(std::move(columns));
            if (keep < paths->num_rows()) {
                paths = std::make_unique<cudf::table>(cudf::slice(paths->view(), {0, static_cast<cudf::size_type>(keep)})[0]);
            }
            rowsOut_ += total;
        } else {
            rowsOut_ += paths->num_rows(); // rows standing for several paths count once: a lower bound
        }
        if (reversePaths_ && options_.trackPaths) {
            using C = graph::RecursiveColumns;
            auto columns = paths->release();
            for (int position : {C::nodes(options_.mode), C::edges(options_.mode)}) {
                auto& list = columns[static_cast<size_t>(position)];
                list = cudf::lists::reverse(cudf::lists_column_view(list->view()), gpu::stream());
            }
            paths = std::make_unique<cudf::table>(std::move(columns));
        }
        if (first > 0) {
            using C = graph::RecursiveColumns;
            auto columns = paths->release();
            cudf::numeric_scalar<int32_t> offset(first, true, gpu::stream());
            columns[C::SOURCE] = cudf::binary_operation(columns[C::SOURCE]->view(), offset,
                cudf::binary_operator::ADD, i32, gpu::stream());
            paths = std::make_unique<cudf::table>(std::move(columns));
        }
        return paths;
    }
    return nullptr;
}

std::optional<FactorizedChunk> RecursiveExtend::nextFactorizedImpl(ExecContext& ctx) {
    while (true) {
        if (!factorizedInput_) {
            factorizedInput_ = pullFactorized(0, ctx);
            if (!factorizedInput_) {
                return std::nullopt;
            }
            factorizedInput_->last().ensureFilled();
            startInput(factorizedInput_->columnAtLast(srcColumn_),
                targetColumn_.empty() ? nullptr : factorizedInput_->columnAtLast(targetColumn_));
        }
        auto paths = nextPaths(ctx);
        if (!paths) {
            factorizedInput_.reset();
            continue;
        }
        using C = graph::RecursiveColumns;
        auto level = std::make_shared<FactorLevel>();
        level->rows = paths->num_rows();
        auto columns = paths->release();
        auto put = [&](int position) {
            return std::shared_ptr<cudf::column>(std::move(columns[static_cast<size_t>(position)]));
        };
        size_t output = child().schema().size();
        auto add = [&](int position) {
            level->columns.push_back({schema_.names[output], schema_.types[output], put(position)});
            output++;
        };
        level->parent = put(C::SOURCE);
        add(C::DESTINATION);
        if (withLength_) {
            add(C::LENGTH);
        }
        if (withCost_) {
            add(C::COST);
        }
        if (options_.trackPaths) {
            add(C::nodes(options_.mode));
            add(C::edges(options_.mode));
        }
        if (repeatsRows()) {
            level->multiplicity = put(C::MULTIPLICITY);
        }
        FactorizedChunk out = *factorizedInput_;
        out.addLevel(std::move(level));
        return out;
    }
}

std::optional<Chunk> RecursiveExtend::nextImpl(ExecContext& ctx) {
    while (true) {
        if (!flatInput_) {
            flatInput_ = child().next(ctx);
            if (!flatInput_) {
                return std::nullopt;
            }
            auto view = flatInput_->table->view().column(columnIndex(*flatInput_, srcColumn_));
            std::shared_ptr<cudf::column> targets;
            if (!targetColumn_.empty()) {
                targets = std::make_shared<cudf::column>(
                    flatInput_->table->view().column(columnIndex(*flatInput_, targetColumn_)), gpu::stream());
            }
            startInput(std::make_shared<cudf::column>(view, gpu::stream()), std::move(targets));
        }
        auto paths = nextPaths(ctx);
        if (!paths) {
            flatInput_.reset();
            continue;
        }
        auto pv = paths->view();
        using C = graph::RecursiveColumns;
        auto gathered = gatherTable(flatInput_->table->view(), pv.column(C::SOURCE));
        auto columns = gathered->release();
        columns.push_back(std::make_unique<cudf::column>(pv.column(C::DESTINATION), gpu::stream()));
        if (withLength_) {
            columns.push_back(std::make_unique<cudf::column>(pv.column(C::LENGTH), gpu::stream()));
        }
        if (withCost_) {
            columns.push_back(std::make_unique<cudf::column>(pv.column(C::COST), gpu::stream()));
        }
        if (options_.trackPaths) {
            columns.push_back(std::make_unique<cudf::column>(pv.column(C::nodes(options_.mode)), gpu::stream()));
            columns.push_back(std::make_unique<cudf::column>(pv.column(C::edges(options_.mode)), gpu::stream()));
        }
        cudf::table out(std::move(columns));
        if (repeatsRows()) {
            return output(cudf::repeat(out.view(), pv.column(C::MULTIPLICITY), gpu::stream()));
        }
        return output(std::make_unique<cudf::table>(std::move(out)));
    }
}

} // namespace creekdb::processor
