#pragma once

// EE-02 / EE-03: intermediate results that are not expanded yet (guide/03 §1.3, D5).
//
// A FactorizedChunk is a chain of levels. Level 0 holds columns of its rows; every further level
// holds rows that each point to one row of the previous level ("parent row + segment offsets",
// the same structure as a CSR). One tuple of the result is one row of the last level plus its
// ancestors, repeated by the multiplicities along the chain. Columns stay on the level that
// produced them: an extend adds a level with only the neighbor and rel ids instead of copying all
// input columns per output row; a filter adds a level with no columns whose parent map is the
// selection vector (EE-02); a cross product adds a level whose rows follow by index arithmetic.
//
// Levels below the last are immutable and may be shared between chunks: the pieces of one
// expansion share their input. The last level may be lazy: its parent map and columns are computed
// when somebody needs them, and aggregates that only need segment lengths never compute them.
//
// Flattening (OP-07) gives the same rows in the same order as a flat execution would.

#include <cstdint>
#include <memory>
#include <optional>
#include <set>
#include <string>
#include <vector>

#include "common/cudf_types.h"
#include "processor/chunk_util.h"

namespace creekdb::gpu {
class DeferredTotal;
}

namespace creekdb::processor {

class FactorLevel;

// How many rows of a lazy level each row of the previous level has: rows [begin, end) of the
// previous level have counts[i - begin] rows here; the other rows have none.
struct LevelSegments {
    cudf::size_type begin = 0;
    cudf::size_type end = 0;
    std::unique_ptr<cudf::column> counts; // INT64, end - begin rows
};

// Computes a lazy level on demand.
class LazyLevel {
public:
    virtual ~LazyLevel() = default;
    // Sets level.parent and the columns with lazySlot >= 0.
    virtual void fill(FactorLevel& level) const = 0;
    virtual LevelSegments segments() const = 0;
};

struct FactorColumn {
    std::string name;
    LogicalType type;
    std::shared_ptr<cudf::column> data; // null until a lazy level is filled
    int lazySlot = -1;                  // which column the level's LazyLevel computes
};

class FactorLevel {
public:
    cudf::size_type rows = 0;
    std::vector<FactorColumn> columns;
    // INT32, rows entries: the row of the previous level each row belongs to; null at level 0
    // and until a lazy level is filled.
    std::shared_ptr<cudf::column> parent;
    // INT64, rows entries: how many identical tuples each row stands for (OP-18); null = one.
    std::shared_ptr<cudf::column> multiplicity;
    std::shared_ptr<const LazyLevel> lazy;

    void ensureFilled();
    bool isFilled() const { return lazy == nullptr; }
    int findColumn(const std::string& name) const;
};

using FactorLevelPtr = std::shared_ptr<FactorLevel>;

// Columns of a chunk over the rows of one level, by the positions of a schema; what was not asked
// for is an EMPTY placeholder that takes no memory, so expressions resolved against the schema
// run unchanged.
struct MaterializedColumns {
    std::vector<std::unique_ptr<cudf::column>> owned;
    std::vector<std::shared_ptr<cudf::column>> shared;
    std::vector<cudf::column_view> views;
    cudf::size_type rows = 0;

    cudf::table_view table() const { return cudf::table_view(views); }
    cudf::column_view column(int i) const { return views[static_cast<size_t>(i)]; }
};

class FactorizedChunk {
public:
    FactorizedChunk() = default;
    // One level holding the chunk's columns; does not copy.
    static FactorizedChunk fromFlat(Chunk chunk);

    int numLevels() const { return static_cast<int>(levels_.size()); }
    FactorLevel& level(int i) { return *levels_[static_cast<size_t>(i)]; }
    const FactorLevel& level(int i) const { return *levels_[static_cast<size_t>(i)]; }
    FactorLevel& last() { return *levels_.back(); }
    const FactorLevel& last() const { return *levels_.back(); }
    const FactorLevelPtr& levelPtr(int i) const { return levels_[static_cast<size_t>(i)]; }
    void replaceLevel(int i, FactorLevelPtr level) { levels_[static_cast<size_t>(i)] = std::move(level); }
    void addLevel(FactorLevelPtr level) { levels_.push_back(std::move(level)); }
    // Rows of the last level.
    cudf::size_type rows() const { return levels_.empty() ? 0 : levels_.back()->rows; }
    // Tuples this chunk stands for. Exact when no multiplicities are involved, otherwise computed
    // from them; a lazy last level is not filled for it.
    int64_t numTuples() const;
    // The same without a wait (GPU-B1): the count when it is known on the host; otherwise nullopt, and the
    // count is queued on `total`.
    std::optional<int64_t> numTuplesOr(gpu::DeferredTotal& total) const;
    bool hasMultiplicity() const;

    // {level, column in that level} of a column; {-1, -1} when absent.
    std::pair<int, int> find(const std::string& name) const;
    // The deepest level any of the names lives on; -1 when none (or for no names).
    int deepestLevel(const std::set<std::string>& names) const;

    // For each row of level `to` (default: the last), the row of level `from` it descends from.
    // Null means the identity (from == to). The last level is filled if it has to be.
    std::shared_ptr<cudf::column> ancestorMap(int from, int to = -1);
    // One column over the rows of the last level (shared, or gathered from an ancestor level).
    std::shared_ptr<cudf::column> columnAtLast(const std::string& name);
    // The columns of `schema` whose names are in `needed` (all when null) over the rows of level
    // `at` (default: the last), optionally through a slice [begin, end) of that level's rows.
    MaterializedColumns materialize(const Schema& schema, const std::set<std::string>* needed,
        int at = -1, std::optional<std::pair<cudf::size_type, cudf::size_type>> slice = std::nullopt);
    // INT64 weights per row of the last level: the product of the multiplicities along the chain;
    // null when every tuple counts once.
    std::shared_ptr<cudf::column> weightsAtLast();
    // The same over the rows of level `at`, not counting levels below it (for a lazy last level
    // whose segments are folded separately).
    std::shared_ptr<cudf::column> weightsAt(int at);

    // Keeps the rows of the last level where mask (BOOL8) is TRUE; NULL drops the row. Adds a
    // selection level (EE-02), composes it with one that exists, or, when few rows survive,
    // compacts the whole chain into one level.
    void applyMask(const cudf::column_view& mask, const Schema& schema);

    // All tuples as one flat chunk with the columns of schema, in order. Each output column is a
    // gather through the chain (OP-07); multiplicities repeat rows (OP-18). Consumes the chunk.
    Chunk flatten(const Schema& schema);

private:
    std::vector<FactorLevelPtr> levels_;
};

// INT32 row numbers of the rows where mask (BOOL8) is TRUE, ascending; NULL counts as false.
std::unique_ptr<cudf::column> selectedRows(const cudf::column_view& mask);

// Flattens chunks in pieces of bounded size: a chunk with multiplicities may stand for many more
// tuples than fit in one column.
class FlattenCursor {
public:
    explicit FlattenCursor(const Schema& schema) : schema_(schema) {}
    bool empty() const { return !current_; }
    void set(FactorizedChunk chunk, int64_t maxRows);
    std::optional<Chunk> next();
    // Drops what is left of the current chunk.
    void reset();

private:
    const Schema& schema_;
    std::optional<Chunk> current_;  // flat rows before repetition
    std::unique_ptr<cudf::column> weights_;
    std::vector<int64_t> scan_;
    int64_t position_ = 0, total_ = 0, maxRows_ = 0;
    cudf::size_type row_ = 0;
};

// Bytes of device memory the chunk's levels hold, each column once (OP-32, D5 measurements).
size_t factorizedBytes(const FactorizedChunk& chunk);

} // namespace creekdb::processor
