#include "processor/operator/update.h"

#include <cudf/binaryop.hpp>
#include <cudf/column/column_factories.hpp>
#include <cudf/copying.hpp>
#include <cudf/replace.hpp>
#include <cudf/scalar/scalar.hpp>
#include <cudf/aggregation.hpp>
#include <cudf/concatenate.hpp>
#include <cudf/reduction.hpp>
#include <cudf/join/join.hpp>
#include <cudf/search.hpp>
#include <cudf/sorting.hpp>
#include <cudf/stream_compaction.hpp>
#include <cudf/unary.hpp>

#include <algorithm>
#include <functional>
#include <map>

#include "common/fast_column.h"
#include "common/gpu.h"
#include "creekdb/exception.h"
#include "graph/expand.h"
#include "processor/operator/scan.h"
#include "storage/transaction.h"

namespace creekdb::processor {

namespace {

std::unique_ptr<cudf::column> withTable(const cudf::column_view& offsets, catalog::table_id_t table) {
    return gpu::int64WithConstant(offsets, static_cast<int64_t>(table) << 48, cudf::binary_operator::BITWISE_OR);
}

// ids where their table is `table`, NULL elsewhere (all ids when there is only one table).
std::unique_ptr<cudf::column> rowsOfTable(const cudf::column_view& ids, catalog::table_id_t table,
    bool single) {
    if (single) {
        return std::make_unique<cudf::column>(ids, gpu::stream());
    }
    auto tables = tableIdsOf(ids);
    cudf::numeric_scalar<int64_t> tid(table, true, gpu::stream());
    auto mask = cudf::binary_operation(tables->view(), tid, cudf::binary_operator::EQUAL,
        cudf::data_type{cudf::type_id::BOOL8}, gpu::stream());
    cudf::numeric_scalar<int64_t> null(0, false, gpu::stream());
    return cudf::copy_if_else(ids, null, mask->view(), gpu::stream());
}

// BOOL8 per row: the row is the first with its key among the rows where `missing` holds.
std::unique_ptr<cudf::column> firstOfEachKey(const cudf::table_view& keys, const cudf::column_view& missing) {
    const auto n = keys.num_rows();
    auto rowNumber = sequenceColumn(n);
    std::vector<cudf::column_view> all(keys.begin(), keys.end());
    all.push_back(rowNumber->view());
    auto kept = cudf::apply_retention_mask(cudf::table_view(all), missing, gpu::stream());
    std::vector<cudf::size_type> keyIdx;
    for (cudf::size_type i = 0; i < keys.num_columns(); i++) {
        keyIdx.push_back(i);
    }
    auto distinct = cudf::stable_distinct(kept->view(), keyIdx, cudf::duplicate_keep_option::KEEP_FIRST,
        cudf::null_equality::EQUAL, cudf::nan_equality::ALL_EQUAL, gpu::stream());
    auto flags = boolColumn(false, n);
    cudf::numeric_scalar<bool> yes(true, true, gpu::stream());
    std::vector<std::reference_wrapper<const cudf::scalar>> source{yes};
    auto scattered = cudf::scatter(source, distinct->view().column(keys.num_columns()), cudf::table_view({flags->view()}),
        gpu::stream());
    return std::move(scattered->release()[0]);
}

// The columns of two tables of the same rows side by side (views into both).
cudf::table_view concatenated(const cudf::table_view& a, const cudf::table_view& b) {
    std::vector<cudf::column_view> columns(a.begin(), a.end());
    columns.insert(columns.end(), b.begin(), b.end());
    return cudf::table_view(columns);
}

std::vector<property_id_t> joinedIds(const std::vector<property_id_t>& a, const std::vector<property_id_t>& b) {
    auto out = a;
    out.insert(out.end(), b.begin(), b.end());
    return out;
}

// The gather maps of a left join, in the order of the left rows (matches of a row in build order).
void inLeftOrder(std::unique_ptr<cudf::column>& left, std::unique_ptr<cudf::column>& right) {
    auto sorted = cudf::sort(cudf::table_view({left->view(), right->view()}), {},
        {cudf::null_order::AFTER, cudf::null_order::AFTER}, gpu::stream());
    auto columns = sorted->release();
    left = std::move(columns[0]);
    right = std::move(columns[1]);
}

std::string joined(const std::vector<std::string>& v) {
    std::string s;
    for (const auto& x : v) {
        s += (s.empty() ? "" : ", ") + x;
    }
    return s;
}

} // namespace

storage::Transaction& UpdateOperator::writer(ExecContext& ctx) {
    if (!ctx.transaction || ctx.transaction->isReadOnly()) {
        throw TransactionException("Cannot execute write operations in a read-only transaction.");
    }
    return *ctx.transaction;
}

void UpdateOperator::openImpl(ExecContext& ctx) {
    PhysicalOperator::openImpl(ctx);
    auto input = drainChild(0, ctx);
    result_ = apply(std::move(input), ctx);
}

std::optional<Chunk> UpdateOperator::nextImpl(ExecContext&) {
    if (!result_) {
        return std::nullopt;
    }
    auto r = std::move(*result_);
    result_.reset();
    return r;
}

void UpdateOperator::closeImpl() {
    result_.reset();
    PhysicalOperator::closeImpl();
}

// ---- CREATE nodes ----------------------------------------------------------------------------

CreateNodes::CreateNodes(OperatorPtr child, catalog::table_id_t table,
    std::vector<catalog::property_id_t> properties, std::vector<ExprPtr> values, std::string idName,
    std::string label)
    : UpdateOperator(children(std::move(child))), table_(table), properties_(std::move(properties)),
      values_(std::move(values)), label_(std::move(label)) {
    schema_ = this->child().schema();
    schema_.add(std::move(idName), TypeID::INTERNAL_ID);

}

Chunk CreateNodes::apply(Chunk input, ExecContext& ctx) {
    const auto n = input.numRows();
    std::unique_ptr<cudf::column> ids;
    if (n > 0) {
        // Only with rows, like CREATE of rels and SET: a constant that cannot be evaluated ({a: 10 / 0}) used to
        // fail a statement that creates nothing (review 3: the CPU write path evaluates nothing then).
        std::vector<std::unique_ptr<cudf::column>> values;
        for (const auto& v : values_) {
            values.push_back(v->evaluate(input, ctx));
        }
        std::unique_ptr<cudf::column> offsets;
        if (properties_.empty()) {
            // storage hook: no value given; every property takes its default (SERIAL and
            // DEFAULT nextval(...) draw from their sequences).
            offsets = writer(ctx).insertNodes(table_, n);
        } else {
            std::vector<cudf::column_view> views;
            for (auto& v : values) {
                views.push_back(v->view());
            }
            offsets = writer(ctx).insertNodes(table_, properties_, cudf::table_view(views));
        }
        ids = withTable(offsets->view(), table_);
    } else {
        ids = makeEmptyColumn(TypeID::INTERNAL_ID);
    }
    auto columns = input.table->release();
    columns.push_back(std::move(ids));
    return output(std::make_unique<cudf::table>(std::move(columns)));
}

// ---- CREATE rels -----------------------------------------------------------------------------

CreateRels::CreateRels(OperatorPtr child, std::vector<RelPair> pairs, std::string srcColumn,
    std::string dstColumn, std::vector<catalog::property_id_t> properties, std::vector<ExprPtr> values,
    std::string idName, std::string label)
    : UpdateOperator(children(std::move(child))), pairs_(std::move(pairs)), src_(std::move(srcColumn)),
      dst_(std::move(dstColumn)), properties_(std::move(properties)), values_(std::move(values)),
      label_(std::move(label)) {
    schema_ = this->child().schema();
    schema_.require(src_);
    schema_.require(dst_);
    schema_.add(std::move(idName), TypeID::INTERNAL_ID);
}

// One rel per row; with several pairs every row uses the pair of its nodes' tables. Returns the
// new rels' INTERNAL_IDs in row order.
static std::unique_ptr<cudf::column> insertRelRows(storage::Transaction& txn, const std::vector<RelPair>& pairs,
    const cudf::column_view& srcIds, const cudf::column_view& dstIds,
    const std::vector<catalog::property_id_t>& properties, const std::vector<cudf::column_view>& views,
    const std::string& label) {
    const auto n = srcIds.size();
    if (pairs.size() == 1) {
        auto offsets = txn.insertRels(pairs[0].connection, srcIds, dstIds, properties,
            views.empty() ? cudf::table_view{} : cudf::table_view(views));
        return withTable(offsets->view(), pairs[0].connection);
    }
    // Rows of each pair: insert them, then put their ids back in row order.
    auto srcTables = tableIdsOf(srcIds);
    auto dstTables = tableIdsOf(dstIds);
    auto ids = constantColumn(Value::null(TypeID::INTERNAL_ID), n);
    std::unique_ptr<cudf::column> covered = boolColumn(false, n);
    const cudf::data_type b8{cudf::type_id::BOOL8};
    for (const auto& p : pairs) {
        cudf::numeric_scalar<int64_t> s(p.src, true, gpu::stream()), d(p.dst, true, gpu::stream());
        auto ms = cudf::binary_operation(srcTables->view(), s, cudf::binary_operator::EQUAL, b8, gpu::stream());
        auto md = cudf::binary_operation(dstTables->view(), d, cudf::binary_operator::EQUAL, b8, gpu::stream());
        auto mask = cudf::binary_operation(ms->view(), md->view(), cudf::binary_operator::NULL_LOGICAL_AND, b8,
            gpu::stream());
        auto rowIdx = sequenceColumn(n);
        std::vector<cudf::column_view> cols{rowIdx->view(), srcIds, dstIds};
        cols.insert(cols.end(), views.begin(), views.end());
        auto picked = cudf::apply_retention_mask(cudf::table_view(cols), mask->view(), gpu::stream());
        if (picked->num_rows() == 0) {
            continue;
        }
        auto pv = picked->view();
        std::vector<cudf::size_type> propIdx;
        for (cudf::size_type i = 3; i < pv.num_columns(); i++) {
            propIdx.push_back(i);
        }
        auto offsets = txn.insertRels(p.connection, pv.column(1), pv.column(2), properties,
            propIdx.empty() ? cudf::table_view{} : pv.select(propIdx));
        auto newIds = withTable(offsets->view(), p.connection);
        ids = std::move(cudf::scatter(cudf::table_view({newIds->view()}), pv.column(0),
            cudf::table_view({ids->view()}), gpu::stream())->release()[0]);
        covered = cudf::binary_operation(covered->view(), mask->view(), cudf::binary_operator::NULL_LOGICAL_OR,
            b8, gpu::stream());
    }
    auto all = cudf::reduce(covered->view(), *cudf::make_all_aggregation<cudf::reduce_aggregation>(),
        cudf::data_type{cudf::type_id::BOOL8}, gpu::stream());
    if (n > 0 && !static_cast<cudf::numeric_scalar<bool>&>(*all).value(gpu::stream())) {
        throw RuntimeException("Create rel " + label + ": no FROM-TO pair of the rel table connects some "
                                                       "of the rows' nodes.");
    }
    return ids;
}

Chunk CreateRels::apply(Chunk input, ExecContext& ctx) {
    const auto n = input.numRows();
    std::unique_ptr<cudf::column> ids;
    if (n > 0) {
        std::vector<std::unique_ptr<cudf::column>> values;
        std::vector<cudf::column_view> views;
        for (const auto& v : values_) {
            values.push_back(v->evaluate(input, ctx));
            views.push_back(values.back()->view());
        }
        auto view = input.table->view();
        auto srcIds = view.column(columnIndex(input, src_));
        auto dstIds = view.column(columnIndex(input, dst_));
        if (srcIds.null_count() == 0 && dstIds.null_count() == 0) {
            ids = insertRelRows(writer(ctx), pairs_, srcIds, dstIds, properties_, views, label_);
        } else {
            // OPTIONAL MATCH ... CREATE: a row with a NULL end creates no rel; its id is NULL.
            auto srcValid = cudf::is_valid(srcIds, gpu::stream());
            auto dstValid = cudf::is_valid(dstIds, gpu::stream());
            auto both = cudf::binary_operation(srcValid->view(), dstValid->view(), cudf::binary_operator::NULL_LOGICAL_AND,
                cudf::data_type{cudf::type_id::BOOL8}, gpu::stream());
            auto rowIdx = sequenceColumn(n);
            std::vector<cudf::column_view> cols{rowIdx->view(), srcIds, dstIds};
            cols.insert(cols.end(), views.begin(), views.end());
            auto picked = cudf::apply_retention_mask(cudf::table_view(cols), both->view(), gpu::stream());
            ids = constantColumn(Value::null(TypeID::INTERNAL_ID), n);
            if (picked->num_rows() > 0) {
                auto pv = picked->view();
                std::vector<cudf::column_view> pickedValues;
                for (cudf::size_type i = 3; i < pv.num_columns(); i++) {
                    pickedValues.push_back(pv.column(i));
                }
                auto newIds = insertRelRows(writer(ctx), pairs_, pv.column(1), pv.column(2), properties_, pickedValues, label_);
                ids = std::move(cudf::scatter(cudf::table_view({newIds->view()}), pv.column(0),
                    cudf::table_view({ids->view()}), gpu::stream())->release()[0]);
            }
        }
    } else {
        ids = makeEmptyColumn(TypeID::INTERNAL_ID);
    }
    auto columns = input.table->release();
    columns.push_back(std::move(ids));
    return output(std::make_unique<cudf::table>(std::move(columns)));
}

// ---- SET -------------------------------------------------------------------------------------

SetProperties::SetProperties(OperatorPtr child, std::vector<SetItem> items)
    : UpdateOperator(children(std::move(child))), items_(std::move(items)) {
    schema_ = this->child().schema();
    for (const auto& i : items_) {
        schema_.require(i.idColumn);
    }
}

std::string SetProperties::details() const {
    std::vector<std::string> parts;
    for (const auto& i : items_) {
        parts.push_back(i.column + " = " + i.value->toString());
    }
    return joined(parts);
}

Chunk SetProperties::apply(Chunk input, ExecContext& ctx) {
    if (input.numRows() == 0) {
        return input;
    }
    auto& txn = writer(ctx);
    const auto n = input.numRows();
    // OP-27 (review 3, A-M3): MERGE's ON CREATE and ON MATCH run separately. A conditioned item is evaluated over
    // the rows of its branch only: an expression of the branch a row does not take (ON CREATE SET p.a = 10 / 0 on
    // a row that matched) must not fail the statement. The CPU write path evaluates only the branch taken.
    struct Branch {
        std::unique_ptr<cudf::column> mask;   // the condition, NULL as false
        cudf::size_type count = 0;            // rows of the branch
        std::optional<Chunk> rows;            // those rows (when not all of them)
        std::unique_ptr<cudf::column> spread; // per input row: its row in `rows`, or `count` (gathers NULL)
    };
    std::map<std::string, Branch> branches;
    auto branchOf = [&](const std::string& condition) -> Branch& {
        auto it = branches.find(condition);
        if (it != branches.end()) {
            return it->second;
        }
        Branch b;
        auto cond = input.table->view().column(columnIndex(input, condition));
        b.mask = cudf::replace_nulls(cond, cudf::numeric_scalar<bool>(false, true, gpu::stream()), gpu::stream());
        auto filtered = cudf::apply_boolean_mask(input.table->view(), b.mask->view(), gpu::stream());
        b.count = filtered->num_rows();
        if (b.count > 0 && b.count < n) {
            auto positions = cudf::apply_boolean_mask(cudf::table_view({sequenceColumn(n)->view()}), b.mask->view(),
                gpu::stream());
            auto none = cudf::make_column_from_scalar(cudf::numeric_scalar<int64_t>(b.count, true, gpu::stream()), n,
                gpu::stream());
            auto order = sequenceColumn(b.count);
            b.spread = std::move(cudf::scatter(cudf::table_view({order->view()}), positions->view().column(0),
                cudf::table_view({none->view()}), gpu::stream())->release()[0]);
            b.rows = Chunk{std::move(filtered), input.names, input.types};
        }
        return branches.emplace(condition, std::move(b)).first->second;
    };
    // The items in order (S30): each one is evaluated over rows that show what the items before it wrote, so
    // SET a.x = a.x + 1, a.x = a.x * 2 does both and SET a.x = a.y, a.y = a.x leaves both with the old a.y. A
    // conditioned item without rows evaluates and writes nothing.
    auto replaceColumn = [&](cudf::size_type c, std::unique_ptr<cudf::column> column) {
        auto columns = input.table->release();
        columns[static_cast<size_t>(c)] = std::move(column);
        input.table = std::make_unique<cudf::table>(std::move(columns));
        // The rows of a branch were copied from the input before this change.
        for (auto& [condition, b] : branches) {
            if (b.rows) {
                auto filtered = cudf::apply_boolean_mask(input.table->view(), b.mask->view(), gpu::stream());
                b.rows = Chunk{std::move(filtered), input.names, input.types};
            }
        }
    };
    for (size_t k = 0; k < items_.size(); k++) {
        const auto& item = items_[k];
        std::unique_ptr<cudf::column> value;
        std::unique_ptr<cudf::column> conditioned;
        if (item.condition.empty()) {
            value = item.value->evaluate(input, ctx);
        } else {
            auto& b = branchOf(item.condition);
            if (b.count == 0) {
                continue;
            }
            if (!b.rows) {
                value = item.value->evaluate(input, ctx);
            } else {
                auto part = item.value->evaluate(*b.rows, ctx);
                value = std::move(cudf::gather(cudf::table_view({part->view()}), b.spread->view(),
                    cudf::out_of_bounds_policy::NULLIFY, gpu::stream())->release()[0]);
            }
        }
        auto ids = input.table->view().column(columnIndex(input, item.idColumn));
        if (!item.condition.empty()) {
            cudf::numeric_scalar<int64_t> null(0, false, gpu::stream());
            conditioned = cudf::copy_if_else(ids, null, branchOf(item.condition).mask->view(), gpu::stream());
            ids = conditioned->view();
        }
        for (size_t t = 0; t < item.tables.size(); t++) {
            if (item.perTable[t] == catalog::INVALID_PROPERTY_ID) {
                continue;
            }
            auto rows = rowsOfTable(ids, item.tables[t], item.tables.size() == 1);
            if (item.portion) { // temporal hook: SET ... FOR PORTION OF (TU-02)
                txn.updatePortion(item.tables[t], rows->view(), item.perTable[t], value->view(), item.portion->first,
                    item.portion->second);
                continue;
            }
            txn.updateProperty(item.tables[t], rows->view(), item.perTable[t], value->view());
        }
        // The rows show the new value (rows of tables without the property keep NULL).
        auto c = schema_.indexOf(item.column);
        if (c < 0) {
            continue;
        }
        auto current = input.table->view().column(c);
        const auto& perTable = item.perTable;
        if (std::find(perTable.begin(), perTable.end(), catalog::INVALID_PROPERTY_ID) != perTable.end()) {
            std::vector<Value> withProperty;
            for (size_t t = 0; t < perTable.size(); t++) {
                if (perTable[t] != catalog::INVALID_PROPERTY_ID) {
                    withProperty.emplace_back(static_cast<int64_t>(item.tables[t]));
                }
            }
            auto tables = tableIdsOf(ids);
            auto wanted = makeColumn(withProperty, TypeID::INT64);
            auto mask = cudf::contains(wanted->view(), tables->view(), gpu::stream());
            auto valid = cudf::is_valid(ids, gpu::stream());
            auto both = cudf::binary_operation(mask->view(), valid->view(), cudf::binary_operator::NULL_LOGICAL_AND,
                cudf::data_type{cudf::type_id::BOOL8}, gpu::stream());
            replaceColumn(c, cudf::copy_if_else(value->view(), current, both->view(), gpu::stream()));
        } else if (ids.null_count() == 0) {
            replaceColumn(c, std::move(value));
        } else {
            auto valid = cudf::is_valid(ids, gpu::stream());
            replaceColumn(c, cudf::copy_if_else(value->view(), current, valid->view(), gpu::stream()));
        }
    }
    return output(std::move(input.table));
}

// ---- DELETE ----------------------------------------------------------------------------------

DeleteRows::DeleteRows(OperatorPtr child, std::vector<DeleteItem> items, bool detach)
    : UpdateOperator(children(std::move(child))), items_(std::move(items)), detach_(detach) {
    schema_ = this->child().schema();
    for (const auto& i : items_) {
        schema_.require(i.idColumn);
    }
}

std::string DeleteRows::details() const {
    std::vector<std::string> parts;
    for (const auto& i : items_) {
        parts.push_back(i.idColumn);
    }
    return (detach_ ? "DETACH " : "") + joined(parts);
}

Chunk DeleteRows::apply(Chunk input, ExecContext& ctx) {
    if (input.numRows() == 0) {
        return input;
    }
    auto& txn = writer(ctx);
    // Rels first, so that DELETE n, r of a rel between nodes being deleted works without DETACH.
    for (int pass = 0; pass < 2; pass++) {
        for (const auto& item : items_) {
            if (item.node == (pass == 0)) {
                continue;
            }
            auto ids = input.table->view().column(columnIndex(input, item.idColumn));
            for (auto t : item.tables) {
                auto rows = rowsOfTable(ids, t, item.tables.size() == 1);
                if (item.portion) { // temporal hook: DELETE ... FOR PORTION OF (TU-03)
                    txn.deletePortion(t, rows->view(), item.portion->first, item.portion->second);
                    continue;
                }
                if (item.node) {
                    txn.deleteNodes(t, rows->view(), detach_);
                } else {
                    txn.deleteRels(t, rows->view());
                }
            }
        }
    }
    return input;
}

// ---- Sink ------------------------------------------------------------------------------------

Sink::Sink(OperatorPtr child) : PhysicalOperator(Schema{}, children(std::move(child))) {}

std::optional<Chunk> Sink::nextImpl(ExecContext& ctx) {
    while (child().next(ctx)) {
    }
    return std::nullopt;
}

} // namespace creekdb::processor

namespace creekdb::processor {

// ---- FOREACH, CALL { writes } ----------------------------------------------------------------

SideEffect::SideEffect(OperatorPtr rows, OperatorPtr effects) : PhysicalOperator(children(std::move(rows), std::move(effects))) {
    schema_ = child(0).schema();
}

void SideEffect::openImpl(ExecContext& ctx) {
    ran_ = false;
    child(1).open(ctx);
    child(0).open(ctx);
}

std::optional<Chunk> SideEffect::nextImpl(ExecContext& ctx) {
    if (!ran_) {
        while (child(1).next(ctx)) {
        }
        ran_ = true;
    }
    auto chunk = child(0).next(ctx);
    if (!chunk) {
        return std::nullopt;
    }
    return output(std::move(chunk->table));
}

// ---- MERGE nodes -----------------------------------------------------------------------------

MergeNodes::MergeNodes(OperatorPtr child, catalog::table_id_t table,
    std::vector<catalog::property_id_t> keys, std::vector<ExprPtr> values, std::vector<catalog::property_id_t> defaults,
    std::vector<ExprPtr> defaultValues, bool keyIsPrimaryKey, std::string idName, std::string createdName,
    std::string label)
    : UpdateOperator(children(std::move(child))), table_(table), keys_(std::move(keys)), defaults_(std::move(defaults)),
      values_(std::move(values)), defaultValues_(std::move(defaultValues)), primaryKey_(keyIsPrimaryKey),
      label_(std::move(label)) {
    schema_ = this->child().schema();
    schema_.add(std::move(idName), TypeID::INTERNAL_ID);
    schema_.add(std::move(createdName), TypeID::BOOL);
}

Chunk MergeNodes::apply(Chunk input, ExecContext& ctx) {
    const auto n = input.numRows();
    auto& txn = writer(ctx);
    if (n == 0) {
        auto columns = input.table->release();
        columns.push_back(makeEmptyColumn(TypeID::INTERNAL_ID));
        columns.push_back(makeEmptyColumn(TypeID::BOOL));
        return output(std::make_unique<cudf::table>(std::move(columns)));
    }
    std::vector<std::unique_ptr<cudf::column>> keyCols, defaultCols;
    std::vector<cudf::column_view> keyViews, defaultViews;
    for (const auto& v : values_) {
        keyCols.push_back(v->evaluate(input, ctx));
        keyViews.push_back(keyCols.back()->view());
    }
    for (const auto& v : defaultValues_) {
        defaultCols.push_back(v->evaluate(input, ctx));
        defaultViews.push_back(defaultCols.back()->view());
    }
    cudf::table_view keys(keyViews);
    cudf::table_view defaults(defaultViews);
    // 1. Existing nodes: per input row the matching node (several rows per input row possible).
    std::unique_ptr<cudf::table> rows;   // input rows, repeated per match
    std::unique_ptr<cudf::column> ids;   // matching node or NULL
    std::unique_ptr<cudf::table> rowKeys; // keys of those rows
    std::unique_ptr<cudf::table> rowDefaults; // their create-only defaults (W12)
    if (primaryKey_) {
        auto offsets = txn.lookupPrimaryKey(table_, keyViews[0]);
        ids = withTable(offsets->view(), table_);
        rows = std::make_unique<cudf::table>(input.table->view(), gpu::stream());
        rowKeys = std::make_unique<cudf::table>(keys, gpu::stream());
        rowDefaults = std::make_unique<cudf::table>(defaults, gpu::stream());
    } else {
        std::vector<Chunk> segments;
        std::vector<property_id_t> cols{ID_COLUMN};
        cols.insert(cols.end(), keys_.begin(), keys_.end());
        for (uint32_t s = 0; s < txn.numSegments(table_); s++) {
            segments.push_back(txn.readSegment(table_, s, cols));
        }
        Schema schema;
        schema.add("_ID", TypeID::INTERNAL_ID);
        for (size_t i = 0; i < keys_.size(); i++) {
            schema.add("k" + std::to_string(i), TypeID::ANY);
        }
        std::unique_ptr<cudf::table> existing;
        if (segments.empty()) {
            std::vector<std::unique_ptr<cudf::column>> empty;
            empty.push_back(makeEmptyColumn(TypeID::INTERNAL_ID));
            for (const auto& k : keyViews) {
                empty.push_back(cudf::empty_like(k));
            }
            existing = std::make_unique<cudf::table>(std::move(empty));
        } else {
            std::vector<cudf::table_view> views;
            for (auto& s : segments) {
                views.push_back(s.table->view());
            }
            existing = cudf::concatenate(views, gpu::stream());
        }
        std::vector<cudf::size_type> keyIdx;
        for (size_t i = 0; i < keys_.size(); i++) {
            keyIdx.push_back(static_cast<cudf::size_type>(i + 1));
        }
        auto [left, right] = cudf::left_join(keys, existing->view().select(keyIdx),
            cudf::null_equality::UNEQUAL, gpu::stream());
        auto leftCol = std::make_unique<cudf::column>(std::move(*left), rmm::device_buffer{}, 0);
        auto rightCol = std::make_unique<cudf::column>(std::move(*right), rmm::device_buffer{}, 0);
        inLeftOrder(leftCol, rightCol);
        rows = gatherTable(input.table->view(), leftCol->view());
        rowKeys = gatherTable(keys, leftCol->view());
        rowDefaults = gatherTable(defaults, leftCol->view());
        auto matched = gatherTable(existing->view().select({0}), rightCol->view(), true);
        ids = std::move(matched->release()[0]);
    }
    // 2. Rows without a match: create one node per distinct key, then bind those rows to it.
    auto created = cudf::is_null(ids->view(), gpu::stream());
    if (ids->null_count() > 0) {
        auto notFound = std::move(created);
        created = firstOfEachKey(rowKeys->view(), notFound->view());
        // The first row of each distinct key among those: its key values and its defaults are the new node.
        auto distinct = cudf::apply_retention_mask(concatenated(rowKeys->view(), rowDefaults->view()),
            created->view(), gpu::stream());
        std::vector<cudf::size_type> keyIdx;
        for (size_t i = 0; i < keys_.size(); i++) {
            keyIdx.push_back(static_cast<cudf::size_type>(i));
        }
        auto offsets = txn.insertNodes(table_, joinedIds(keys_, defaults_), distinct->view());
        auto newIds = withTable(offsets->view(), table_);
        // Every row's key in the distinct table (only matters for the created rows).
        auto [l, r] = cudf::left_join(rowKeys->view(), distinct->view().select(keyIdx), cudf::null_equality::EQUAL,
            gpu::stream());
        auto lc = std::make_unique<cudf::column>(std::move(*l), rmm::device_buffer{}, 0);
        auto rc = std::make_unique<cudf::column>(std::move(*r), rmm::device_buffer{}, 0);
        auto mapped = gatherTable(cudf::table_view({newIds->view()}), rc->view(), true);
        auto placed = cudf::scatter(mapped->view(), lc->view(), mapped->view(), gpu::stream());
        ids = cudf::copy_if_else(placed->view().column(0), ids->view(), notFound->view(), gpu::stream());
    }
    auto columns = rows->release();
    columns.push_back(std::move(ids));
    columns.push_back(std::move(created));
    return output(std::make_unique<cudf::table>(std::move(columns)));
}

// ---- MERGE rels ------------------------------------------------------------------------------

MergeRels::MergeRels(OperatorPtr child, catalog::table_id_t connection, std::string srcColumn,
    std::string dstColumn, std::vector<catalog::property_id_t> keys, std::vector<ExprPtr> values,
    std::vector<catalog::property_id_t> defaults, std::vector<ExprPtr> defaultValues, std::string idName,
    std::string createdName, std::string label)
    : UpdateOperator(children(std::move(child))), connection_(connection), src_(std::move(srcColumn)),
      dst_(std::move(dstColumn)), keys_(std::move(keys)), defaults_(std::move(defaults)), values_(std::move(values)),
      defaultValues_(std::move(defaultValues)), label_(std::move(label)) {
    schema_ = this->child().schema();
    schema_.require(src_);
    schema_.require(dst_);
    schema_.add(std::move(idName), TypeID::INTERNAL_ID);
    schema_.add(std::move(createdName), TypeID::BOOL);
}

Chunk MergeRels::apply(Chunk input, ExecContext& ctx) {
    const auto n = input.numRows();
    auto& txn = writer(ctx);
    if (n == 0) {
        auto columns = input.table->release();
        columns.push_back(makeEmptyColumn(TypeID::INTERNAL_ID));
        columns.push_back(makeEmptyColumn(TypeID::BOOL));
        return output(std::make_unique<cudf::table>(std::move(columns)));
    }
    auto view = input.table->view();
    auto src = view.column(columnIndex(input, src_));
    auto dst = view.column(columnIndex(input, dst_));
    std::vector<std::unique_ptr<cudf::column>> keyCols, defaultCols;
    std::vector<cudf::column_view> defaultViews;
    for (const auto& v : values_) {
        keyCols.push_back(v->evaluate(input, ctx));
    }
    for (const auto& v : defaultValues_) {
        defaultCols.push_back(v->evaluate(input, ctx));
        defaultViews.push_back(defaultCols.back()->view());
    }
    // Candidate rels: every rel leaving each row's src node, with its target and key properties.
    const auto* entry = txn.catalog().findRelTableOfConnection(connection_);
    const auto* conn = entry->findConnection(connection_);
    auto topology = txn.topology(connection_);
    graph::ExpandOptions options;
    options.direction = graph::Direction::FORWARD;
    options.fromTable = conn->src;
    options.toTable = conn->dst;
    options.relTable = connection_;
    auto expanded = graph::expand(*topology, src, options);
    auto keyProps = txn.gather(connection_, expanded.edge->view(), keys_).table->release();
    // Row identity, so that each input row matches only its own candidates.
    auto rowIds = sequenceColumn(n);
    auto candRows = cudf::cast(expanded.row->view(), cudf::data_type{cudf::type_id::INT64}, gpu::stream());
    std::vector<cudf::column_view> probe{rowIds->view(), dst}, build{candRows->view(), expanded.neighbor->view()};
    for (size_t i = 0; i < keyCols.size(); i++) {
        probe.push_back(keyCols[i]->view());
        build.push_back(keyProps[i]->view());
    }
    auto [left, right] = cudf::left_join(cudf::table_view(probe), cudf::table_view(build),
        cudf::null_equality::UNEQUAL, gpu::stream());
    auto leftCol = std::make_unique<cudf::column>(std::move(*left), rmm::device_buffer{}, 0);
    auto rightCol = std::make_unique<cudf::column>(std::move(*right), rmm::device_buffer{}, 0);
    inLeftOrder(leftCol, rightCol);
    auto rows = gatherTable(view, leftCol->view());
    std::vector<cudf::column_view> rowKeyViews{src, dst};
    for (auto& k : keyCols) {
        rowKeyViews.push_back(k->view());
    }
    auto rowKeys = gatherTable(cudf::table_view(rowKeyViews), leftCol->view());
    auto rowDefaults = gatherTable(cudf::table_view(defaultViews), leftCol->view());
    auto matched = gatherTable(cudf::table_view({expanded.edge->view()}), rightCol->view(), true);
    auto ids = std::move(matched->release()[0]);
    auto created = cudf::is_null(ids->view(), gpu::stream());
    if (ids->null_count() > 0) {
        auto notFound = std::move(created);
        created = firstOfEachKey(rowKeys->view(), notFound->view());
        // The first row of each distinct (src, dst, keys) among those, with its defaults (W12), is the new rel.
        auto distinct = cudf::apply_retention_mask(concatenated(rowKeys->view(), rowDefaults->view()),
            created->view(), gpu::stream());
        auto dview = distinct->view();
        std::vector<cudf::size_type> keyIdx, propIdx;
        for (cudf::size_type i = 0; i < rowKeys->num_columns(); i++) {
            keyIdx.push_back(i);
        }
        for (cudf::size_type i = 2; i < dview.num_columns(); i++) {
            propIdx.push_back(i);
        }
        auto offsets = txn.insertRels(connection_, dview.column(0), dview.column(1), joinedIds(keys_, defaults_),
            propIdx.empty() ? cudf::table_view{} : dview.select(propIdx));
        auto newIds = withTable(offsets->view(), connection_);
        auto [l, r] = cudf::left_join(rowKeys->view(), dview.select(keyIdx), cudf::null_equality::EQUAL, gpu::stream());
        auto lc = std::make_unique<cudf::column>(std::move(*l), rmm::device_buffer{}, 0);
        auto rc = std::make_unique<cudf::column>(std::move(*r), rmm::device_buffer{}, 0);
        auto mapped = gatherTable(cudf::table_view({newIds->view()}), rc->view(), true);
        auto placed = cudf::scatter(mapped->view(), lc->view(), mapped->view(), gpu::stream());
        ids = cudf::copy_if_else(placed->view().column(0), ids->view(), notFound->view(), gpu::stream());
    }
    auto columns = rows->release();
    columns.push_back(std::move(ids));
    columns.push_back(std::move(created));
    return output(std::make_unique<cudf::table>(std::move(columns)));
}

// ---- MERGE of any pattern ----------------------------------------------------------------------

MergePattern::MergePattern(OperatorPtr child, std::vector<MergeNewNode> nodes, std::vector<MergeNewRel> rels,
    std::string rowColumn, std::string createdName, std::string label)
    : UpdateOperator(children(std::move(child))), nodes_(std::move(nodes)), rels_(std::move(rels)),
      rowColumn_(std::move(rowColumn)), label_(std::move(label)) {
    schema_ = this->child().schema();
    schema_.add(std::move(createdName), TypeID::BOOL);
}

Chunk MergePattern::apply(Chunk input, ExecContext& ctx) {
    const auto n = input.numRows();
    const auto probe = nodes_.empty() ? rels_[0].idColumn : nodes_[0].idColumn;
    if (n > 1) {
        // In the input's order: the first row with a key creates, the others match.
        auto order = input.table->view().select({columnIndex(input, rowColumn_)});
        input.table = cudf::stable_sort_by_key(input.table->view(), order, {}, {}, gpu::stream());
    }
    auto view = input.table->view();
    // Rows without a match have NULL in every new id column.
    auto created = cudf::is_null(view.column(columnIndex(input, probe)), gpu::stream());
    auto missingCount = view.column(columnIndex(input, probe)).null_count();
    if (n == 0 || missingCount == 0) {
        auto columns = input.table->release();
        columns.push_back(std::move(created));
        return output(std::make_unique<cudf::table>(std::move(columns)));
    }
    auto& txn = writer(ctx);
    auto rowIdx = sequenceColumn(n);
    std::vector<cudf::column_view> withRow{rowIdx->view()};
    for (cudf::size_type c = 0; c < view.num_columns(); c++) {
        withRow.push_back(view.column(c));
    }
    auto missing = cudf::apply_retention_mask(cudf::table_view(withRow), created->view(), gpu::stream());
    std::vector<cudf::size_type> dataColumns;
    for (cudf::size_type c = 1; c < missing->num_columns(); c++) {
        dataColumns.push_back(c);
    }
    auto missingIdx = cudf::column(missing->view().column(0), gpu::stream());
    Chunk rows;
    rows.names = input.names;
    rows.types = input.types;
    rows.table = std::make_unique<cudf::table>(missing->view().select(dataColumns), gpu::stream());
    const auto m = rows.numRows();
    // Key of each row: the bound ends of its rels and all the values it creates.
    std::vector<std::vector<std::unique_ptr<cudf::column>>> nodeValues(nodes_.size()), relValues(rels_.size());
    std::vector<cudf::column_view> keys;
    auto isNewNode = [&](const std::string& column) {
        return std::any_of(nodes_.begin(), nodes_.end(), [&](const MergeNewNode& x) { return x.idColumn == column; });
    };
    for (size_t i = 0; i < nodes_.size(); i++) {
        for (const auto& v : nodes_[i].values) {
            nodeValues[i].push_back(v->evaluate(rows, ctx));
            keys.push_back(nodeValues[i].back()->view());
        }
    }
    std::vector<std::string> boundEnds;
    for (size_t i = 0; i < rels_.size(); i++) {
        for (const auto* end : {&rels_[i].srcColumn, &rels_[i].dstColumn}) {
            if (!isNewNode(*end) && std::find(boundEnds.begin(), boundEnds.end(), *end) == boundEnds.end()) {
                boundEnds.push_back(*end);
                keys.push_back(rows.table->view().column(columnIndex(rows, *end)));
            }
        }
        for (const auto& v : rels_[i].values) {
            relValues[i].push_back(v->evaluate(rows, ctx));
            keys.push_back(relValues[i].back()->view());
        }
    }
    // One group per distinct key: groupOf[row], and the first row of each group.
    std::unique_ptr<cudf::column> groupRows; // rows of `rows`: the first of each group
    std::unique_ptr<cudf::column> groupOf;   // INT32 per row of `rows`
    cudf::size_type groups = 1;
    if (keys.empty()) {
        cudf::numeric_scalar<int32_t> zero(0, true, gpu::stream());
        groupOf = cudf::make_column_from_scalar(zero, m, gpu::stream());
        groupRows = cudf::make_column_from_scalar(zero, 1, gpu::stream());
    } else {
        auto rowNumber = sequenceColumn(m);
        std::vector<cudf::column_view> all(keys);
        all.push_back(rowNumber->view());
        std::vector<cudf::size_type> keyIdx;
        for (size_t i = 0; i < keys.size(); i++) {
            keyIdx.push_back(static_cast<cudf::size_type>(i));
        }
        auto distinct = cudf::stable_distinct(cudf::table_view(all), keyIdx, cudf::duplicate_keep_option::KEEP_FIRST,
            cudf::null_equality::EQUAL, cudf::nan_equality::ALL_EQUAL, gpu::stream());
        groups = distinct->num_rows();
        auto [l, r] = cudf::inner_join(cudf::table_view(keys), distinct->view().select(keyIdx),
            cudf::null_equality::EQUAL, gpu::stream());
        auto lc = std::make_unique<cudf::column>(std::move(*l), rmm::device_buffer{}, 0);
        auto rc = std::make_unique<cudf::column>(std::move(*r), rmm::device_buffer{}, 0);
        cudf::numeric_scalar<int32_t> zero(0, true, gpu::stream());
        auto target = cudf::make_column_from_scalar(zero, m, gpu::stream());
        groupOf = std::move(cudf::scatter(cudf::table_view({rc->view()}), lc->view(),
            cudf::table_view({target->view()}), gpu::stream())->release()[0]);
        groupRows = cudf::cast(distinct->view().column(static_cast<cudf::size_type>(keys.size())),
            cudf::data_type{cudf::type_id::INT32}, gpu::stream());
    }
    auto atGroups = [&](const cudf::column_view& c) {
        return std::move(gatherTable(cudf::table_view({c}), groupRows->view())->release()[0]);
    };
    // New nodes, one per group.
    std::map<std::string, std::unique_ptr<cudf::column>> newIds;
    for (size_t i = 0; i < nodes_.size(); i++) {
        std::unique_ptr<cudf::column> offsets;
        if (nodes_[i].properties.empty()) {
            offsets = txn.insertNodes(nodes_[i].table, groups);
        } else {
            std::vector<std::unique_ptr<cudf::column>> values;
            std::vector<cudf::column_view> views;
            for (auto& v : nodeValues[i]) {
                values.push_back(atGroups(v->view()));
                views.push_back(values.back()->view());
            }
            offsets = txn.insertNodes(nodes_[i].table, nodes_[i].properties, cudf::table_view(views));
        }
        newIds[nodes_[i].idColumn] = withTable(offsets->view(), nodes_[i].table);
    }
    // New rels, one per group, between new nodes and the rows' bound ones.
    for (size_t i = 0; i < rels_.size(); i++) {
        auto end = [&](const std::string& column) {
            auto it = newIds.find(column);
            if (it != newIds.end()) {
                return std::make_unique<cudf::column>(it->second->view(), gpu::stream());
            }
            return atGroups(rows.table->view().column(columnIndex(rows, column)));
        };
        auto src = end(rels_[i].srcColumn);
        auto dst = end(rels_[i].dstColumn);
        std::vector<std::unique_ptr<cudf::column>> values;
        std::vector<cudf::column_view> views;
        for (auto& v : relValues[i]) {
            values.push_back(atGroups(v->view()));
            views.push_back(values.back()->view());
        }
        newIds[rels_[i].idColumn] = insertRelRows(txn, rels_[i].pairs, src->view(), dst->view(),
            rels_[i].properties, views, label_);
    }
    // Back to the rows: every missing row takes its group's ids; only each group's first created.
    auto firstOfGroup = boolColumn(false, m);
    {
        cudf::numeric_scalar<bool> yes(true, true, gpu::stream());
        std::vector<std::reference_wrapper<const cudf::scalar>> source{yes};
        auto scattered = cudf::scatter(source, groupRows->view(), cudf::table_view({firstOfGroup->view()}), gpu::stream());
        firstOfGroup = std::move(scattered->release()[0]);
    }
    {
        auto flags = boolColumn(false, n);
        auto scattered = cudf::scatter(cudf::table_view({firstOfGroup->view()}), missingIdx.view(),
            cudf::table_view({flags->view()}), gpu::stream());
        created = std::move(scattered->release()[0]);
    }
    auto columns = input.table->release();
    for (auto& [name, ids] : newIds) {
        auto perRow = gatherTable(cudf::table_view({ids->view()}), groupOf->view());
        auto target = columnIndex(input, name);
        auto placed = cudf::scatter(perRow->view(), missingIdx.view(), cudf::table_view({columns[target]->view()}),
            gpu::stream());
        columns[target] = std::move(placed->release()[0]);
    }
    columns.push_back(std::move(created));
    return output(std::make_unique<cudf::table>(std::move(columns)));
}

} // namespace creekdb::processor
