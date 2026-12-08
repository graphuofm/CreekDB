#include <cudf/binaryop.hpp>
#include <cudf/copying.hpp>
#include <cudf/reduction/distinct_count.hpp>
#include <cudf/sorting.hpp>
#include <cudf/stream_compaction.hpp>
#include <cudf/unary.hpp>

#include "common/gpu.h"
#include "storage/column_util.h"
#include "storage/file_reader.h"
#include "storage/npy_reader.h"
#include "storage/table_data.h"
#include "storage/table_ops.h"
#include "storage/transaction.h"
#include "storage/value_column.h"

namespace creekdb::storage {

namespace {

using cudf::size_type;

rmm::device_async_resource_ref mr() {
    return gpu::memoryResource();
}

// Properties a COPY fills by default: all but SERIAL ones, in declaration order.
std::vector<property_id_t> defaultCopyProperties(const catalog::TableEntry& entry) {
    std::vector<property_id_t> result;
    for (auto& p : entry.properties) {
        if (!p.serial) {
            result.push_back(p.id);
        }
    }
    return result;
}

std::unique_ptr<cudf::table> filterRows(const cudf::table_view& rows,
    const cudf::column_view& keep) {
    return cudf::apply_boolean_mask(rows, keep, gpu::stream(), mr());
}

// Keeps the first occurrence of each key: BOOL8 mask.
std::unique_ptr<cudf::column> firstOccurrence(const cudf::column_view& keys) {
    auto idx = sequenceColumn(0, keys.size());
    auto distinct = cudf::stable_distinct(cudf::table_view({keys, idx->view()}), {0},
        cudf::duplicate_keep_option::KEEP_FIRST, cudf::null_equality::EQUAL,
        cudf::nan_equality::ALL_EQUAL, gpu::stream(), mr());
    auto mask = boolColumn(false, keys.size());
    auto trues = boolColumn(true, distinct->num_rows());
    auto scattered = cudf::scatter(cudf::table_view({trues->view()}), distinct->view().column(1),
        cudf::table_view({mask->view()}), gpu::stream(), mr());
    return std::move(scattered->release()[0]);
}

std::unique_ptr<cudf::column> andNot(const cudf::column_view& keep, const cudf::column_view& drop) {
    auto notDrop = cudf::unary_operation(drop, cudf::unary_operator::NOT, gpu::stream(), mr());
    return cudf::binary_operation(keep, notDrop->view(), cudf::binary_operator::LOGICAL_AND,
        cudf::data_type{cudf::type_id::BOOL8}, gpu::stream(), mr());
}

} // namespace

CopyResult Transaction::copyFrom(table_id_t table, const std::vector<std::string>& files,
    const ReadOptions& options, const std::vector<property_id_t>& properties,
    table_id_t relConnection) {
    requireWrite();
    auto& entry = catalog().getTable(table);
    std::vector<std::string> paths;
    for (auto& f : files) {
        auto expanded = expandFilePattern(f);
        paths.insert(paths.end(), expanded.begin(), expanded.end());
    }
    auto props = properties.empty() ? defaultCopyProperties(entry) : properties;
    FileSchema schema;
    if (entry.isRel()) {
        auto conn = relConnection;
        if (conn == catalog::INVALID_TABLE_ID) {
            if (entry.connections.size() != 1) {
                throw CopyException("The rel table " + entry.name +
                                    " has several FROM-TO pairs: say which one to copy into.");
            }
            conn = entry.connections[0].id;
        }
        auto c = entry.findConnection(conn);
        if (!c) {
            throw CopyException("Rel table " + entry.name + " has no such FROM-TO pair.");
        }
        // A key of several columns (CY-97) takes as many columns of the file.
        auto addEnd = [&](table_id_t node, const std::string& word) {
            const auto types = catalog().getTable(node).keyTypes();
            for (size_t i = 0; i < types.size(); i++) {
                schema.names.push_back(types.size() == 1 ? word : word + "_" + std::to_string(i + 1));
                schema.types.push_back(types[i]);
            }
        };
        addEnd(c->src, "from");
        addEnd(c->dst, "to");
        relConnection = conn;
    }
    for (auto p : props) {
        auto def = entry.findProperty(p);
        schema.names.push_back(def->name);
        schema.types.push_back(def->type);
    }
    auto sp = savepoint();
    CopyResult result;
    if (options.byColumn) {
        // OP-22d: one file per column; the bytes of each go straight to the GPU.
        if (paths.size() != props.size()) {
            throw CopyException("COPY " + entry.name + " BY COLUMN expects " +
                                std::to_string(props.size()) + " files, but got " +
                                std::to_string(paths.size()) + ".");
        }
        try {
            std::vector<std::unique_ptr<cudf::column>> columns;
            std::vector<cudf::column_view> views;
            for (size_t i = 0; i < paths.size(); i++) {
                checkInterrupt();
                columns.push_back(readNpyColumn(paths[i], schema.types[i]));
                views.push_back(columns.back()->view());
                if (views.back().size() != views[0].size()) {
                    throw CopyException("Number of rows in npy files is not equal to each other: " +
                                        paths[0] + " has " + std::to_string(views[0].size()) + ", " +
                                        paths[i] + " has " + std::to_string(views.back().size()) + ".");
                }
            }
            auto r = copyRows(table, cudf::table_view(views), props, relConnection,
                options.csv.ignoreErrors, &result.warnings, paths[0]);
            result.rowsCopied = r.rowsCopied;
        } catch (...) {
            rollbackTo(sp);
            throw;
        }
        return result;
    }
    if (entry.isNode() && props.empty()) {
        // No column to copy (e.g. a SERIAL key only): one node per row of the files.
        try {
            for (auto& path : paths) {
                FileScanner scanner(path, options, nullptr, options.blockBytes);
                while (true) {
                    checkInterrupt();
                    auto read = scanner.next();
                    if (!read) {
                        break;
                    }
                    if (read->chunk.numRows() > 0) {
                        insertNodes(table, read->chunk.numRows());
                        result.rowsCopied += static_cast<uint64_t>(read->chunk.numRows());
                    }
                }
            }
        } catch (...) {
            rollbackTo(sp);
            throw;
        }
        return result;
    }
    try {
        for (auto& path : paths) {
            // Block by block: GPU memory stays bounded whatever the file size.
            FileScanner scanner(path, options, &schema, options.blockBytes);
            while (true) {
                checkInterrupt();
                auto read = scanner.next();
                if (!read) {
                    break;
                }
                result.warnings.insert(result.warnings.end(), read->warnings.begin(),
                    read->warnings.end());
                if (read->chunk.numRows() == 0) {
                    continue;
                }
                auto r = copyRows(table, read->chunk.table->view(), props, relConnection,
                    options.csv.ignoreErrors, &result.warnings, path);
                result.rowsCopied += r.rowsCopied;
            }
        }
    } catch (...) {
        rollbackTo(sp);
        throw;
    }
    return result;
}

CopyResult Transaction::copyFrom(table_id_t table, const cudf::table_view& rows,
    const std::vector<property_id_t>& properties, table_id_t relConnection, bool ignoreErrors,
    const std::string& source) {
    auto& entry = catalog().getTable(table);
    auto props = properties.empty() ? defaultCopyProperties(entry) : properties;
    auto sp = savepoint();
    try {
        // Convert the columns to the table's types first (subquery results, DataFrames).
        std::vector<LogicalType> types;
        if (entry.isRel()) {
            auto conn = relConnection == catalog::INVALID_TABLE_ID ? entry.connections.at(0)
                                                                    : *entry.findConnection(relConnection);
            for (auto node : {conn.src, conn.dst}) {
                const auto keyTypes = catalog().getTable(node).keyTypes();
                types.insert(types.end(), keyTypes.begin(), keyTypes.end());
            }
        }
        for (auto p : props) {
            types.push_back(entry.findProperty(p)->type);
        }
        if (types.size() != static_cast<size_t>(rows.num_columns())) {
            throw CopyException("COPY into " + entry.name + " expects " +
                                std::to_string(types.size()) + " columns, but got " +
                                std::to_string(rows.num_columns()) + ".");
        }
        std::vector<std::unique_ptr<cudf::column>> converted;
        for (size_t i = 0; i < types.size(); i++) {
            converted.push_back(convertColumn(rows.column(static_cast<int>(i)), types[i]));
        }
        cudf::table t(std::move(converted));
        std::vector<CopyWarning> warnings;
        auto result = copyRows(table, t.view(), props, relConnection, ignoreErrors, &warnings, source);
        result.warnings.insert(result.warnings.end(), warnings.begin(), warnings.end());
        return result;
    } catch (...) {
        rollbackTo(sp);
        throw;
    }
}

CopyResult Transaction::copyRows(table_id_t table, const cudf::table_view& input,
    const std::vector<property_id_t>& props, table_id_t relConnection, bool ignoreErrors,
    std::vector<CopyWarning>* warnings, const std::string& source) {
    auto& entry = catalog().getTable(table);
    CopyResult result;
    // tstorage hook (TK-02): tables with a time cluster by it, so segments hold time ranges and zone
    // maps cut whole segments from a time predicate. Per batch: a file is copied block by block.
    std::unique_ptr<cudf::table> clustered;
    auto rows = input;
    auto timeColumn = entry.temporal.hasEventTime() ? entry.temporal.eventTime : entry.temporal.validFrom;
    if (auto it = std::find(props.begin(), props.end(), timeColumn);
        timeColumn != catalog::INVALID_PROPERTY_ID && it != props.end() && input.num_rows() > 1) {
        auto column = static_cast<int>(it - props.begin()) + (entry.isRel() ? 2 : 0);
        clustered = cudf::stable_sort_by_key(input, cudf::table_view({input.column(column)}),
            {cudf::order::ASCENDING}, {cudf::null_order::AFTER}, gpu::stream(), mr());
        rows = clustered->view();
    }
    // One warning per skipped row, at most this many.
    constexpr size_type maxWarnings = 8192;
    auto warnRows = [&](const std::string& message, const cudf::column_view& skip, const cudf::column_view& shown,
                        const LogicalType& shownType, bool encodedKey = false) {
        if (!warnings) {
            return;
        }
        auto bad = cudf::apply_boolean_mask(cudf::table_view({shown}), skip, gpu::stream(), mr());
        for (size_type i = 0; i < bad->num_rows() && i < maxWarnings; i++) {
            const auto value = columnValue(bad->view().column(0), shownType, i).toString();
            const auto key = encodedKey ? compositeKeyText(value) : value;
            auto text = message;
            auto hole = text.find("{}");
            if (hole != std::string::npos) {
                text.replace(hole, 2, key);
            }
            warnings->push_back({source, 0, std::move(text), key});
        }
    };
    // CY-97: what the index of a key of several columns holds, for rows with those columns from `first` on.
    auto encodedKey = [&](const catalog::TableEntry& node, const cudf::table_view& from, int first) {
        std::vector<cudf::column_view> views;
        for (size_t i = 0; i < node.compositeKey.size(); i++) {
            views.push_back(from.column(first + static_cast<int>(i)));
        }
        return compositeKeyColumn(views, node.keyTypes());
    };
    if (entry.isNode() && props.empty()) {
        if (rows.num_rows() > 0) {
            insertNodes(table, rows.num_rows());
        }
        result.rowsCopied = static_cast<uint64_t>(rows.num_rows());
        return result;
    }
    if (entry.isNode()) {
        cudf::table_view batch = rows;
        std::unique_ptr<cudf::table> filtered;
        if (ignoreErrors) {
            // Skip rows whose key is NULL, repeated in the batch or already present.
            auto pkPos = std::find(props.begin(), props.end(), entry.primaryKey);
            std::unique_ptr<cudf::column> encoded;
            if (entry.hasCompositeKey()) {
                std::vector<cudf::column_view> keyViews;
                for (auto column : entry.compositeKey) {
                    auto at = std::find(props.begin(), props.end(), column);
                    if (at == props.end()) {
                        keyViews.clear();
                        break;
                    }
                    keyViews.push_back(rows.column(static_cast<int>(at - props.begin())));
                }
                if (!keyViews.empty()) {
                    encoded = compositeKeyColumn(keyViews, entry.keyTypes());
                }
            }
            if (encoded || pkPos != props.end()) {
                auto keys = encoded ? encoded->view() : rows.column(static_cast<int>(pkPos - props.begin()));
                auto valid = cudf::is_valid(keys, gpu::stream(), mr());
                auto first = firstOccurrence(keys);
                auto existing = lookupPrimaryKey(table, keys);
                auto exists = cudf::is_valid(existing->view(), gpu::stream(), mr());
                auto keep = cudf::binary_operation(valid->view(), first->view(),
                    cudf::binary_operator::LOGICAL_AND, cudf::data_type{cudf::type_id::BOOL8},
                    gpu::stream(), mr());
                keep = andNot(keep->view(), exists->view());
                filtered = filterRows(rows, keep->view());
                const LogicalType pkType = encoded ? LogicalType(TypeID::STRING) : entry.primaryKeyProperty().type;
                auto nullRows = cudf::unary_operation(valid->view(), cudf::unary_operator::NOT, gpu::stream(), mr());
                warnRows("Found NULL, which violates the non-null constraint of the primary key column.",
                    nullRows->view(), keys, pkType, encoded != nullptr);
                auto repeated = cudf::unary_operation(keep->view(), cudf::unary_operator::NOT, gpu::stream(), mr());
                repeated = andNot(repeated->view(), nullRows->view());
                warnRows("Found duplicated primary key value {}, which violates the uniqueness constraint of "
                         "the primary key column.",
                    repeated->view(), keys, pkType, encoded != nullptr);
                batch = filtered->view();
            }
        }
        insertNodes(table, props, batch);
        result.rowsCopied = static_cast<uint64_t>(batch.num_rows());
        return result;
    }
    auto conn = relConnection == catalog::INVALID_TABLE_ID ? entry.connections.at(0)
                                                            : *entry.findConnection(relConnection);
    auto& srcEnd = catalog().getTable(conn.src);
    auto& dstEnd = catalog().getTable(conn.dst);
    const int srcKeys = static_cast<int>(srcEnd.keyColumns().size()), dstKeys = static_cast<int>(dstEnd.keyColumns().size());
    std::unique_ptr<cudf::column> srcEncoded, dstEncoded;
    if (srcEnd.hasCompositeKey()) {
        srcEncoded = encodedKey(srcEnd, rows, 0);
    }
    if (dstEnd.hasCompositeKey()) {
        dstEncoded = encodedKey(dstEnd, rows, srcKeys);
    }
    const cudf::column_view srcValues = srcEncoded ? srcEncoded->view() : rows.column(0);
    const cudf::column_view dstValues = dstEncoded ? dstEncoded->view() : rows.column(srcKeys);
    const LogicalType srcType = srcEncoded ? LogicalType(TypeID::STRING) : srcEnd.primaryKeyProperty().type;
    const LogicalType dstType = dstEncoded ? LogicalType(TypeID::STRING) : dstEnd.primaryKeyProperty().type;
    auto srcOff = lookupPrimaryKey(conn.src, srcValues);
    auto dstOff = lookupPrimaryKey(conn.dst, dstValues);
    std::vector<int> propCols;
    for (int i = srcKeys + dstKeys; i < rows.num_columns(); i++) {
        propCols.push_back(i);
    }
    auto missing = srcOff->null_count() + dstOff->null_count();
    if (missing > 0) {
        auto srcFound = cudf::is_valid(srcOff->view(), gpu::stream(), mr());
        auto dstFound = cudf::is_valid(dstOff->view(), gpu::stream(), mr());
        if (!ignoreErrors) {
            auto& srcEntry = catalog().getTable(conn.src);
            auto& dstEntry = catalog().getTable(conn.dst);
            bool srcMissing = srcOff->null_count() > 0;
            auto& found = srcMissing ? srcFound : dstFound;
            auto notFound = cudf::unary_operation(found->view(), cudf::unary_operator::NOT,
                gpu::stream(), mr());
            auto keyCol = srcMissing ? srcValues : dstValues;
            auto bad = cudf::apply_boolean_mask(cudf::table_view({keyCol}), notFound->view(),
                gpu::stream(), mr());
            auto key = columnValue(bad->view().column(0), srcMissing ? srcType : dstType, 0);
            const bool composite = srcMissing ? srcEncoded != nullptr : dstEncoded != nullptr;
            throw CopyException("Unable to find primary key value " + (composite ? compositeKeyText(key.toString()) : key.toString()) +
                                " in table " + (srcMissing ? srcEntry : dstEntry).name + ".");
        }
        auto keep = cudf::binary_operation(srcFound->view(), dstFound->view(),
            cudf::binary_operator::LOGICAL_AND, cudf::data_type{cudf::type_id::BOOL8},
            gpu::stream(), mr());
        std::vector<cudf::column_view> all{srcOff->view(), dstOff->view()};
        for (auto c : propCols) {
            all.push_back(rows.column(c));
        }
        auto kept = filterRows(cudf::table_view(all), keep->view());
        auto srcMissingRows = cudf::unary_operation(srcFound->view(), cudf::unary_operator::NOT, gpu::stream(), mr());
        auto dstMissingRows = andNot(srcFound->view(), dstFound->view());
        warnRows("Unable to find primary key value {} in table " + srcEnd.name + ".", srcMissingRows->view(), srcValues, srcType, srcEncoded != nullptr);
        warnRows("Unable to find primary key value {} in table " + dstEnd.name + ".", dstMissingRows->view(), dstValues, dstType, dstEncoded != nullptr);
        auto view = kept->view();
        std::vector<cudf::column_view> propViews;
        for (int i = 2; i < view.num_columns(); i++) {
            propViews.push_back(view.column(i));
        }
        insertRels(conn.id, view.column(0), view.column(1), props, cudf::table_view(propViews));
        result.rowsCopied = static_cast<uint64_t>(view.num_rows());
        return result;
    }
    std::vector<cudf::column_view> propViews;
    for (auto c : propCols) {
        propViews.push_back(rows.column(c));
    }
    insertRels(conn.id, srcOff->view(), dstOff->view(), props, cudf::table_view(propViews));
    result.rowsCopied = static_cast<uint64_t>(rows.num_rows());
    return result;
}

} // namespace creekdb::storage
