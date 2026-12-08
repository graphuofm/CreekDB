#pragma once

#include <cstdint>
#include <memory>
#include <optional>
#include <vector>

#include <cudf/binaryop.hpp>
#include <cudf/column/column.hpp>
#include <cudf/column/column_view.hpp>
#include <cudf/table/table.hpp>
#include <cudf/table/table_view.hpp>

// Columns built by launching kernels only. Creating a cudf::scalar synchronizes the stream
// (host_vector's allocator) and passing one to cuDF reads its validity flag back to the host; on a
// shared GPU every such wait for pending work is a turn of the GPU's scheduler, about 1 ms when
// the GPU is busy. These helpers do not wait, so a small query does not pay per constant.
namespace creekdb::gpu {

// `column op value` for an INT64 column: ADD, SUB, BITWISE_AND or BITWISE_OR. Nulls are kept.
std::unique_ptr<cudf::column> int64WithConstant(const cudf::column_view& column, int64_t value,
    cudf::binary_operator op);

// INT64 column start, start + step, ...
std::unique_ptr<cudf::column> int64Sequence(int64_t start, cudf::size_type count, int64_t step = 1);

// BOOL8 column of `count` copies of `value`.
std::unique_ptr<cudf::column> boolConstant(bool value, cudf::size_type count);

// A fixed-width column of `count` rows whose bytes are all zero.
std::unique_ptr<cudf::column> zeroColumn(cudf::data_type type, cudf::size_type count);

// Sum and largest value of an INT64 column without NULLs: one kernel and one wait. The sum wraps
// like any INT64 sum; it cannot when the largest value times the rows stays below 2^63.
struct Int64Stats {
    int64_t sum = 0;
    int64_t max = 0;
};
Int64Stats int64Stats(const cudf::column_view& column);

// KERN-A1: a * b of two INT64 columns of path multiplicities (never negative), saturating at
// INT64_MAX. INT64_MAX is the "count does not fit" sentinel: it stays INT64_MAX through further
// products (except times 0) and an aggregate that meets it raises an overflow error. A row is NULL
// when either input is. No wait.
std::unique_ptr<cudf::column> saturatingProduct(const cudf::column_view& a, const cudf::column_view& b);

// KERN-A1: the total of an INT64 column of path multiplicities without NULLs (never negative), or
// nullopt when it does not fit in INT64 or a value is INT64_MAX (a count that saturated). One
// kernel and one wait; a second pass only when the largest value times the rows could pass 2^63.
std::optional<int64_t> countTotal(const cudf::column_view& column);

// GPU-B1: countTotal over many columns with one wait at the end instead of one per column. add() queues a
// kernel that adds the column's total to a device counter (no wait); take() reads it (a wait only when work is
// still running). The total saturates at INT64_MAX like countTotal: a value of INT64_MAX or a sum past it gives
// INT64_MAX.
class DeferredTotal {
public:
    DeferredTotal();
    ~DeferredTotal();
    DeferredTotal(const DeferredTotal&) = delete;
    DeferredTotal& operator=(const DeferredTotal&) = delete;
    void add(const cudf::column_view& column);
    // Something was added since the last take().
    bool pending() const { return dirty_; }
    // What was added since the last take() (0 when nothing). Issues no work besides the read, so several
    // DeferredTotals read after one stream sync wait only once.
    int64_t take();

private:
    struct State;
    std::unique_ptr<State> state_;
    bool dirty_ = false;
    int64_t taken_ = 0;
};

// GPU-B5: the rows of each partition together, partitions in ascending order, rows of one partition in input
// order. `partitionOf` is INT32 without NULLs, values in [0, partitions). Returns the INT32 gather map; offsets
// gets partitions + 1 entries (partition p is rows [offsets[p], offsets[p+1]) of the gathered table). A radix
// pass over the bits of the partition number, not a comparison sort. One wait (the offsets).
std::unique_ptr<cudf::column> stablePartitionOrder(const cudf::column_view& partitionOf, int partitions,
    std::vector<int32_t>& offsets);

// INT32 row numbers of the positive values of an INT64 column without NULLs, ascending. One wait.
std::unique_ptr<cudf::column> positiveRows(const cudf::column_view& column);

// cudf::gather (without bounds checks) of a few rows: at most one wait in all, against up to five
// per nullable or string column in cuDF. For few rows, fixed-width and string columns, and a map
// of INT32 or INT64 row numbers without NULLs; the caller checks with canGatherFast. Null when the
// strings are too long for INT32 offsets: use cuDF. `bound` above 0: map values are clamped to
// [0, bound), for a map whose check is still running; the result then only counts if it passes.
bool canGatherFast(const cudf::table_view& source, const cudf::column_view& map);
std::unique_ptr<cudf::table> gatherFast(const cudf::table_view& source, const cudf::column_view& map,
    int64_t bound = 0);

// G-10: the bytes under NULL rows are whatever the pool held before (another connection's
// values). Before a column leaves the engine as raw buffers (releaseDeviceTable, Arrow, Python)
// they are zeroed: fixed-width payloads under a NULL of the column or of an enclosing STRUCT, and
// the characters / elements that NULL string and list rows still point at are dropped. No wait
// unless a string or list column has NULLs.
std::unique_ptr<cudf::column> zeroUnderNulls(std::unique_ptr<cudf::column> column);

// True when repeatFirstRow can repeat a one-row column of this type.
bool canRepeatFirstRow(cudf::data_type type);

// `count` copies of the only row of `one`, a fixed-width column without nulls. Same type as `one`.
std::unique_ptr<cudf::column> repeatFirstRow(const cudf::column_view& one, cudf::size_type count);

} // namespace creekdb::gpu
