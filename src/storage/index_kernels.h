#pragma once

#include <memory>

#include <cudf/column/column.hpp>
#include <cudf/column/column_view.hpp>
#include <rmm/device_uvector.hpp>

namespace creekdb::storage {

// Key types the single-kernel lookup handles (integers, DATE, TIMESTAMP).
bool fastLookupSupported(cudf::data_type type);
// For each probe key, the offset of the equal key in `sortedKeys` (ascending, no nulls), or NULL.
// One kernel (binary search per thread) and one readback of the NULL count.
std::unique_ptr<cudf::column> fastLookup(const cudf::column_view& sortedKeys,
    const cudf::column_view& offsets, const cudf::column_view& probe);
// Position of the first non-NULL INT64 offset (table bits ignored) outside [0, limit), or -1.
// `allPlain`, when given: every non-NULL value is in [0, limit) with the table bits at zero as well.
int64_t firstOutOfRange(const cudf::column_view& offsets, uint64_t limit, bool* allPlain = nullptr);
// The same in two steps, so that other kernels and the read of their results share the wait.
class RangeCheck {
public:
    RangeCheck(const cudf::column_view& offsets, uint64_t limit);
    // As firstOutOfRange.
    int64_t finish(bool* allPlain);

private:
    rmm::device_uvector<unsigned long long> bad_;
};

} // namespace creekdb::storage
