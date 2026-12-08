#pragma once

#include <string>
#include <utility>
#include <vector>

#include "catalog/catalog.h"
#include "creekdb/value.h"

namespace creekdb::storage {
class Transaction;
}

namespace creekdb::main {

// EXPORT DATABASE (guide/07 CY-74, OP-31): a directory with schema.cypher (sequences, types, tables,
// comments, macros), copy.cypher and index.cypher, and one data file per node table and per FROM-TO
// pair of each rel table (`T.parquet`, `R_A_B.parquet`). IMPORT DATABASE runs the scripts with file
// names relative to the directory. The data files are written by COPY TO and read by COPY FROM, on
// the GPU.
struct ExportPlan {
    std::string schemaScript;
    std::string copyScript;
    std::string indexScript;
    // COPY (query) TO 'file' statements, one per data file.
    std::vector<std::string> copyStatements;
};

// `options`: what COPY TO and COPY FROM share (HEADER, DELIM, ...), COPY-only `writeOptions`
// (COMPRESSION). `extension`: csv, parquet or json.
//
// `plainTemporal` (TEMPORAL='plain', TD-13): a schema and files the reference system can import, with
// time as ordinary columns: no temporal clauses; a WITHOUT OVERLAPS table's primary key is a new
// version_key column (key@start of the row), which the ends of its rels use too; a system-versioned
// table's current rows carry tx_from and tx_to. Sequences start where they stood, because the
// reference has no call to set their position; SERIAL columns start over there.
ExportPlan planExport(const storage::Transaction& txn, const std::string& directory,
    const std::string& extension, const std::vector<std::pair<std::string, Value>>& options,
    const std::vector<std::pair<std::string, Value>>& writeOptions, bool plainTemporal = false);

} // namespace creekdb::main
