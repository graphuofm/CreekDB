#pragma once

#include <cstdint>
#include <map>
#include <set>
#include <string>

#include "binder/binder.h"
#include "storage/transaction.h"

// CN-01..CN-03: constraints are checked at the end of every statement that writes, against the rows it
// inserted or updated (the change log of the table versions), and against every row for a constraint the
// statement created. A violation throws RuntimeException; the connection then rolls the statement back,
// and with it an explicit transaction (as any error there). Everything runs on the GPU: UNIQUE through
// the table's sorted index, NOT NULL as a null count, CHECK as an expression over the gathered rows.
namespace creekdb::main {

struct ConstraintBaseline {
    std::map<catalog::table_id_t, uint64_t> versions; // storage id -> TableData version
    std::set<std::string> constraints;                // lower-case names
    bool any = false;                                 // the catalog had constraints
};

// Before a statement runs.
ConstraintBaseline constraintBaseline(const storage::Transaction& txn);
// After it ran in `txn`.
void checkConstraints(storage::Transaction& txn, const ConstraintBaseline& before, const binder::BindOptions& options);

} // namespace creekdb::main
