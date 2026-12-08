#pragma once

// GPU frontier and its operators (guide/03 TM-01..TM-12, guide/01 §5-§7).
//
// A frontier F(q, v, tau, hop, e[, a][, pv, ptau][, p1..p6]) is a set of SoA device arrays of equal
// length. Which optional columns exist is fixed for one plan execution (FrontierLayout): a for the
// COUNT semiring, pv / ptau when a step keeps its parent, a slot when a bind writes it. Every
// operator maps frontiers to frontiers and keeps the row order the CPU reference
// (test/temporal/reference/frontier_reference.h) documents, so the two can be compared row by row.
//
// Batching (guide/01 §1, ARCHITECTURE §5): column q is the query number; thousands of queries run
// as one frontier, and every per-query parameter is looked up by q in DeviceSeeds. Random numbers
// are counter-based (temporal/counter_rng.h) so a query's result does not depend on its batch
// (L7). All work runs on gpu::stream() and allocates through gpu::memoryResource().

#include <cstdint>
#include <memory>
#include <string>
#include <vector>

#include <cudf/table/table.hpp>
#include <rmm/device_uvector.hpp>

#include "common/gpu.h"
#include "temporal/plan.h"
#include "temporal/tcsr.h"

namespace creekdb::temporal {

struct FrontierLayout {
    bool annotation = false; // a
    bool parent = false;     // pv, ptau
    uint8_t slots = 0;       // bit i: slot i (p_{i+1})

    bool operator==(const FrontierLayout&) const = default;
};

// Raw pointers for kernels; absent columns are null.
struct FrontierView {
    int64_t n = 0;
    int32_t* q = nullptr;
    int32_t* v = nullptr;
    int64_t* tau = nullptr;
    int32_t* hop = nullptr;
    int64_t* e = nullptr;
    int64_t* a = nullptr;
    int32_t* pv = nullptr;
    int64_t* ptau = nullptr;
    int64_t* slot[NUM_SLOTS] = {};
};

// TM-01. Movable, not copyable (use copy()).
class Frontier {
public:
    Frontier(int64_t n, FrontierLayout layout);
    Frontier(Frontier&&) noexcept = default;
    Frontier& operator=(Frontier&&) noexcept = default;

    int64_t size() const { return static_cast<int64_t>(q.size()); }
    bool empty() const { return size() == 0; }
    const FrontierLayout& layout() const { return layout_; }
    FrontierView view();
    FrontierView view() const { return const_cast<Frontier*>(this)->view(); }

    Frontier copy() const;
    // Rows perm[0..n) of this frontier, in that order.
    Frontier gather(const rmm::device_uvector<int64_t>& perm) const;
    // Rows [begin, end).
    Frontier slice(int64_t begin, int64_t end) const;
    // The frontiers one after another; all must have the same layout.
    static Frontier concat(const std::vector<const Frontier*>& parts, FrontierLayout layout);

    // Columns q, v, tau, hop, e, then a, pv, ptau, p1..p6 when present, as a cuDF table (copies).
    std::unique_ptr<cudf::table> toTable() const;
    std::vector<std::string> columnNames() const;

    rmm::device_uvector<int32_t> q, v;
    rmm::device_uvector<int64_t> tau;
    rmm::device_uvector<int32_t> hop;
    rmm::device_uvector<int64_t> e;
    rmm::device_uvector<int64_t> a;
    rmm::device_uvector<int32_t> pv;
    rmm::device_uvector<int64_t> ptau;
    std::vector<rmm::device_uvector<int64_t>> slot; // NUM_SLOTS entries, absent ones empty

private:
    FrontierLayout layout_;
};

// TM-02: the seed list of a batch on the device. Query q starts at (v[q], tau[q]); params are the
// per-query int64 columns named in names.
struct DeviceSeeds {
    int64_t numQueries = 0;
    rmm::device_uvector<int32_t> v;
    rmm::device_uvector<int64_t> tau;
    std::vector<std::string> names;
    std::vector<rmm::device_uvector<int64_t>> params;

    DeviceSeeds();
    SeedSchema schema() const { return SeedSchema{names}; }
    const int64_t* param(const std::string& name) const; // nullptr if absent
};

// Copies a host seed table to the device. Throws RuntimeException naming the first seed whose
// vertex lies outside [0, numVertices) (EC-02, after the binder mapped primary keys).
DeviceSeeds uploadSeeds(const SeedTable& seeds, int32_t numVertices);

// From a cuDF table: column seedV (INT32 / INT64 vertex numbers), column seedTau (INT64 / INT32 /
// TIMESTAMP / DATE) and any number of named INT64-like parameter columns. Used by the query engine
// to turn the seeds list (STRUCT list or parquet file) into a batch.
DeviceSeeds seedsFromTable(const cudf::table_view& table, const std::vector<std::string>& names,
    const std::string& seedV, const std::string& seedTau, int32_t numVertices);

// seed(S): one row per query (q, v0, tau0, hop 0, e -1, a 1, pv -1, ptau 0, slots 0).
Frontier seedFrontier(const DeviceSeeds& seeds, FrontierLayout layout);

// ---- Single operators (TM-03, TM-06, TM-07, TM-08) -------------------------------------------

struct OpContext {
    const TemporalGraph* graph = nullptr;
    const DeviceSeeds* seeds = nullptr;
    // TM-11: expand reads segments in vertex order (output order unchanged).
    bool groupByVertex = false;
    // Set when an annotation sum saturates (EC-12).
    bool* saturated = nullptr;
    // TM-13: rows with the same vertex and time window share one search of the segment.
    bool shareRanges = false;
    // Counts the searches of segments made by expand (when not null).
    int64_t* segmentSearches = nullptr;
};

Frontier expandOp(const Frontier& in, const ExpandOp& op, const OpContext& ctx);
// TM-12: the number of rows expand would produce, without producing them.
int64_t expandCount(const Frontier& in, const ExpandOp& op, const OpContext& ctx);
Frontier sampleOp(const Frontier& in, const SampleOp& op, const OpContext& ctx);
// The closed time window [lo[i], hi[i]] each row of in admits under step (clip included); lo > hi
// when empty. Device arrays of in.size() entries.
void stepWindows(const Frontier& in, const Step& step, const OpContext& ctx, int64_t* lo,
    int64_t* hi);
Frontier selectOp(const Frontier& in, const SelectOp& op, const OpContext& ctx);
Frontier mergeOp(const Frontier& in, const MergeSpec& spec, const OpContext& ctx);
Frontier bindOp(Frontier in, const BindOp& op);

// ---- Plans (TM-09, TM-10, TM-12) -------------------------------------------------------------

enum class FuseKernels : uint8_t { AUTO, ON, OFF };

struct ExecOptions {
    // Check legality (guide/01 §8) before running; unchecked runs exist for the §6.3 tests only.
    bool check = true;
    // TM-12: an expand whose output would exceed this many rows runs in chunks of input rows,
    // each followed by the merge after it (0: no limit).
    int64_t maxExpandRows = 0;
    // TM-11.
    bool groupByVertex = false;
    // TM-13 / PL-T13: rows of any queries on the same vertex and window share a segment search.
    bool shareTimeSeries = false;
    // TM-14: earliest arrival in one kernel (T_REACH, T_KHOP, T_CYCLE, TEMPORAL EARLIEST; monotone rules,
    // dense state Q x V x 13 bytes <= 64 MB). AUTO: when it should move fewer bytes than the operators (fusedApplies).
    FuseKernels fuse = FuseKernels::AUTO;
};

struct ExecStats {
    int32_t iterations = 0;   // of the last fix / layered
    bool terminated = true;   // false if it stopped at maxIter with work left
    bool saturated = false;   // an annotation sum hit INT64_MAX (EC-12)
    int64_t expandChunks = 0; // chunks run by TM-12 (0 when nothing was split)
    std::vector<int32_t> lastActive; // per query, last iteration with rows (TM-10)
    int64_t segmentSearches = 0;     // of all expands (TM-13)
    int64_t expandedRows = 0;        // rows produced by all expands (TM-13)
};

FrontierLayout layoutFor(const Plan& plan);

Frontier execute(const Plan& plan, const TemporalGraph& graph, const DeviceSeeds& seeds,
    const ExecOptions& options = {}, ExecStats* stats = nullptr);

} // namespace creekdb::temporal
