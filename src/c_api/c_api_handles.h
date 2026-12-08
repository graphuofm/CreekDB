#pragma once

// Definitions of the C API's value and type handles (opaque in include/creekdb/creekdb_c.h), shared by
// the implementation and its tests.
#include "creekdb/creekdb_c.h"
#include "creekdb/value.h"

struct creekdb_value {
    creekdb::Value value;
};

struct creekdb_logical_type {
    creekdb::LogicalType type;
};
