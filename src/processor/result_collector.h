#pragma once

#include "processor/physical_operator.h"

namespace creekdb::processor {

// OP-19: runs a plan to completion and keeps its result on the device as one table (the
// concatenation of every chunk the root produced; an empty table of the root's schema if none).
// Opens and closes the root.
Chunk collectResult(PhysicalOperator& root, ExecContext& ctx);

} // namespace creekdb::processor
