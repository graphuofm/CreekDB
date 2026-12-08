// See host_table.h.
#include "extension/host_table.h"

#include "common/issue_ledger.h"
#include "expression/cast.h"
#include "processor/table_function.h"

namespace creekdb::extension {

bool HostTableBuilder::stagedAsText(const LogicalType& t) {
    switch (t.id()) {
    case TypeID::BOOL:
    case TypeID::INT8:
    case TypeID::INT16:
    case TypeID::INT32:
    case TypeID::INT64:
    case TypeID::UINT8:
    case TypeID::UINT16:
    case TypeID::UINT32:
    case TypeID::UINT64:
    case TypeID::FLOAT:
    case TypeID::DOUBLE:
    case TypeID::STRING:
    case TypeID::BLOB: return false;
    default: return true;
    }
}

HostTableBuilder::HostTableBuilder(processor::Schema schema) : target_(std::move(schema)) {
    for (size_t c = 0; c < target_.size(); ++c) {
        staging_.add(target_.names[c], stagedAsText(target_.types[c]) ? LogicalType(TypeID::STRING) : target_.types[c]);
    }
}

HostTableBuilder::HostTableBuilder(processor::Schema schema, std::vector<LogicalType> staging)
    : target_(std::move(schema)) {
    for (size_t c = 0; c < target_.size(); ++c) {
        staging_.add(target_.names[c], staging.at(c));
    }
}

Chunk HostTableBuilder::finish(const std::string& where) {
    ledger::cpuFallback(where, "rows of an external database are read and converted on the host (guide/09 XT-6x)",
                        {{"rows", std::to_string(rows_.size())}});
    Chunk staged = processor::chunkFromRows(staging_, rows_);
    rows_.clear();
    auto columns = staged.table->release();
    for (size_t c = 0; c < columns.size(); ++c) {
        if (staging_.types[c] != target_.types[c]) {
            columns[c] = castColumn(columns[c]->view(), staging_.types[c], target_.types[c]);
        }
    }
    return Chunk{std::make_unique<cudf::table>(std::move(columns)), target_.names, target_.types};
}

} // namespace creekdb::extension
