#pragma once

// Histograms of time columns for the planner (guide/10 TO-05, guide/04 PL-T15, guide/02 ST-T8): the
// quantiles of a column over a table's live rows, computed on the GPU the first time a plan needs
// them and cached per table version.

#include <cstdint>
#include <memory>
#include <optional>
#include <vector>

#include "catalog/catalog.h"
#include "creekdb/value.h"
#include "processor/graph_reader.h"

namespace creekdb::temporal {

struct TimeHistogram {
    int64_t rows = 0;    // live rows
    int64_t nonNull = 0; // rows with a value
    std::vector<int64_t> quantiles; // in the column's unit; empty when nonNull = 0

    // Fraction of the non-NULL values <= x, interpolated between quantiles.
    double cdf(int64_t x) const;
    // Number of rows with value <= x.
    double rowsAtOrBelow(int64_t x) const { return cdf(x) * static_cast<double>(nonNull); }
};

std::shared_ptr<const TimeHistogram> timeHistogram(const processor::GraphReader& reader, catalog::table_id_t table,
    catalog::property_id_t property);

// A constant time as the int64 a column of this type holds; nullopt when v is not such a value.
std::optional<int64_t> timeValueOf(const Value& v, const LogicalType& columnType);

} // namespace creekdb::temporal
