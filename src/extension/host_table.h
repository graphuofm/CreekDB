#pragma once

// Rows read on the host from an external database (sqlite, postgres, ...) and moved to the GPU as
// one chunk. Values arrive in a staging type: the target type for booleans, numbers, STRING and
// BLOB, STRING (the external database's text) for everything else, which is then parsed on the GPU
// by the cast from STRING (dates, timestamps, intervals, UUIDs, decimals, lists...). The host part
// is recorded in the issue ledger.

#include <string>
#include <vector>

#include "common/cudf_types.h"
#include "creekdb/value.h"
#include "processor/chunk_util.h"

namespace creekdb::extension {

class HostTableBuilder {
public:
    explicit HostTableBuilder(processor::Schema schema);
    // With explicit staging types (each the target type or STRING).
    HostTableBuilder(processor::Schema schema, std::vector<LogicalType> staging);

    // The type the values of column c must have when added (see above).
    const LogicalType& stagingType(size_t c) const { return staging_.types[c]; }
    static bool stagedAsText(const LogicalType& target);

    void addRow(std::vector<Value> row) { rows_.push_back(std::move(row)); }
    size_t numRows() const { return rows_.size(); }

    // The rows as a device chunk of the target schema. `where` names the reader for the ledger.
    Chunk finish(const std::string& where);

private:
    processor::Schema target_;
    processor::Schema staging_;
    std::vector<std::vector<Value>> rows_;
};

} // namespace creekdb::extension
