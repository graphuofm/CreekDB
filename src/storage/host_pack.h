#pragma once

#include <vector>

#include "creekdb/value.h"
#include "storage/wal.h"

// CW-01, CW-03: tables of host values in the byte layout cudf::pack produces, built without the GPU. The
// CPU write path logs its rows with them (the WAL format stays the one GPU writes use: APPEND, UPDATE
// and DELETE records carry packed tables), and the delta merge uploads them in one copy per table
// (PackedTable::toDevice, then cudf::unpack), as WAL replay does.
namespace creekdb::storage {

// The types packHost handles: fixed-width numbers, BOOL, DATE, TIMESTAMP*, INTERNAL_ID, DECIMAL up to 18
// digits, INT128 and STRING. Nested and STRUCT-backed types are not (the CPU write path leaves tables with
// such columns to the GPU).
bool hostPackable(const LogicalType& type);

// `columns[i]` holds values of `types[i]` (NULL allowed), all columns the same length.
PackedTable packHost(const std::vector<LogicalType>& types, const std::vector<std::vector<Value>>& columns);

} // namespace creekdb::storage
