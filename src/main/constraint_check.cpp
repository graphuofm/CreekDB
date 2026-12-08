// CN-01..CN-03: constraints checked at the end of each writing statement (see constraint_check.h).
#include "main/constraint_check.h"

#include <algorithm>

#include <cudf/aggregation.hpp>
#include <cudf/reduction.hpp>
#include <cudf/scalar/scalar.hpp>

#include "common/gpu.h"
#include "creekdb/exception.h"
#include "parser/parser.h"
#include "processor/chunk_util.h"
#include "processor/exec_context.h"
#include "processor/expr_adapter.h"
#include "processor/storage_reader.h"

namespace creekdb::main {

namespace {

// Rows of every live row when a constraint is new or a table did not exist before the statement.
constexpr uint64_t ALL_ROWS = UINT64_MAX;

std::string lowerName(std::string s) {
    std::transform(s.begin(), s.end(), s.begin(), [](unsigned char c) { return std::tolower(c); });
    return s;
}

std::string quoted(const std::string& name) {
    std::string out = "`";
    for (char c : name) {
        out += c == '`' ? std::string("``") : std::string(1, c);
    }
    return out + "`";
}

std::vector<catalog::table_id_t> storageIds(const catalog::TableEntry& table) {
    std::vector<catalog::table_id_t> ids;
    if (table.isNode()) {
        ids.push_back(table.id);
    } else {
        for (const auto& c : table.connections) {
            ids.push_back(c.id);
        }
    }
    return ids;
}

// CN-03: the condition over the rows at `rows` of one storage table, on the GPU; FALSE anywhere throws.
void checkCondition(storage::Transaction& txn, const catalog::ConstraintDefinition& c, catalog::table_id_t storageId,
    const cudf::column_view& rows, const binder::BindOptions& options) {
    if (rows.size() == 0) {
        return;
    }
    const auto& table = txn.catalog().getTable(c.table);
    // The stored text, parsed and bound again: the binder that checked it at CREATE does the same now.
    const std::string variable = c.variable.empty() ? "_" : c.variable;
    const auto pattern = table.isRel() ? "()-[" + quoted(variable) + ":" + quoted(table.name) + "]-()"
                                       : "(" + quoted(variable) + ":" + quoted(table.name) + ")";
    auto statements = parser::parse("CREATE CONSTRAINT c FOR " + pattern + " REQUIRE CHECK (" + c.expression + ")");
    const auto& statement = statements.at(0)->as<parser::CreateIndexStatement>();
    binder::Binder binder(txn.catalog(), options);
    std::vector<catalog::property_id_t> read;
    auto condition = binder.bindRowCondition(table, c.variable, *statement.check, *statements[0], &read);
    std::vector<catalog::property_id_t> columns{storage::ID_COLUMN};
    columns.insert(columns.end(), read.begin(), read.end());
    auto chunk = txn.gather(storageId, rows, columns);
    const std::string prefix = std::string(binder::Binder::ROW_PREFIX) + ".";
    chunk.names[0] = prefix + "_ID";
    for (size_t i = 0; i < read.size(); i++) {
        chunk.names[i + 1] = prefix + table.findProperty(read[i])->name;
    }
    processor::Schema schema;
    for (size_t i = 0; i < chunk.names.size(); i++) {
        schema.add(chunk.names[i], chunk.types[i]);
    }
    processor::StorageReader reader(txn);
    processor::ExecContext ctx;
    ctx.reader = &reader;
    ctx.transaction = &txn;
    auto result = processor::physicalExpr(condition, schema)->evaluate(chunk, ctx);
    // NULL passes, as in SQL: only a FALSE fails.
    auto all = cudf::reduce(result->view(), *cudf::make_all_aggregation<cudf::reduce_aggregation>(),
        cudf::data_type{cudf::type_id::BOOL8}, gpu::stream());
    const auto& flag = static_cast<const cudf::numeric_scalar<bool>&>(*all);
    if (flag.is_valid(gpu::stream()) && !flag.value(gpu::stream())) {
        throw RuntimeException("A row of " + table.name + " violates the CHECK constraint " + c.name + ": " +
                               c.expression + ".");
    }
}

} // namespace

ConstraintBaseline constraintBaseline(const storage::Transaction& txn) {
    ConstraintBaseline b;
    const auto& catalog = txn.catalog();
    for (const auto* c : catalog.constraints()) {
        b.any = true;
        b.constraints.insert(lowerName(c->name));
        for (auto id : storageIds(catalog.getTable(c->table))) {
            b.versions.emplace(id, txn.tableVersion(id));
        }
    }
    return b;
}

void checkConstraints(storage::Transaction& txn, const ConstraintBaseline& before, const binder::BindOptions& options) {
    if (txn.isReadOnly() || !txn.isActive()) {
        return;
    }
    const auto& catalog = txn.catalog();
    const auto constraints = catalog.constraints();
    if (constraints.empty()) {
        return;
    }
    for (const auto* c : constraints) {
        const bool created = !before.constraints.count(lowerName(c->name));
        for (auto id : storageIds(catalog.getTable(c->table))) {
            uint64_t since = ALL_ROWS;
            if (!created) {
                auto it = before.versions.find(id);
                if (it != before.versions.end()) {
                    if (it->second == txn.tableVersion(id)) {
                        continue; // not written
                    }
                    since = it->second;
                }
            }
            std::vector<catalog::property_id_t> watched = c->properties;
            auto rows = txn.changedRows(id, since, watched);
            if (rows->size() == 0) {
                continue;
            }
            switch (c->kind) {
            case catalog::ConstraintKind::UNIQUE: txn.checkUnique(id, c->properties, rows->view(), c->name); break;
            case catalog::ConstraintKind::NOT_NULL: txn.checkNotNull(id, c->properties.at(0), rows->view(), c->name); break;
            case catalog::ConstraintKind::CHECK: checkCondition(txn, *c, id, rows->view(), options); break;
            }
        }
    }
}

} // namespace creekdb::main
