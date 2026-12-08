#pragma once

#include <cstdint>
#include <memory>
#include <optional>
#include <stdexcept>
#include <vector>

#include <cudf/column/column.hpp>
#include <cudf/column/column_view.hpp>

#include "catalog/catalog.h"
#include "common/cudf_types.h"

namespace creekdb::temporal {
struct TemporalGraph;
class ShortcutTable;
}

namespace creekdb::graph {
struct Topology;
}

namespace creekdb::processor {

using catalog::property_id_t;
using catalog::table_id_t;

// Hidden columns, addressed like properties (same values as storage::ID_COLUMN etc.).
inline constexpr property_id_t ID_COLUMN = 0xFFFFFF00;  // INTERNAL_ID of the row
inline constexpr property_id_t SRC_COLUMN = 0xFFFFFF01; // rels: INTERNAL_ID of the FROM node
inline constexpr property_id_t DST_COLUMN = 0xFFFFFF02; // rels: INTERNAL_ID of the TO node

// What the query engine reads from storage within one transaction: the subset of
// storage::Transaction used by scans, gathers, extends and the planner's estimates. Tables are
// node tables or rel FROM-TO pairs (storage ids); everything returned lives on the GPU.
class GraphReader {
public:
    virtual ~GraphReader() = default;

    virtual const catalog::Catalog& catalog() const = 0;
    virtual uint64_t numRows(table_id_t table) const = 0;
    // Offsets allocated (deleted rows included): the vertex / edge id range of a table.
    virtual uint64_t numOffsets(table_id_t table) const { return numRows(table); }
    virtual uint32_t numSegments(table_id_t table) const = 0;
    // Live rows of a segment with the given columns (property ids or hidden columns).
    virtual Chunk readSegment(table_id_t table, uint32_t segment,
        const std::vector<property_id_t>& columns) const = 0;
    // temporal hook (TE-01): every offset of a segment, deleted rows included and not copied, for a scan
    // that tests visibility in its own kernel. Empty: not available, use readSegment.
    struct SegmentColumns {
        std::vector<cudf::column_view> views;
        cudf::size_type rows = 0;
        std::shared_ptr<const void> owner; // keeps the views valid
    };
    virtual std::optional<SegmentColumns> segmentColumns(table_id_t table, uint32_t segment,
        const std::vector<property_id_t>& columns) const {
        (void)table;
        (void)segment;
        (void)columns;
        return std::nullopt;
    }
    // temporal hook (TE-01, TO-02): the system time this version of the table was rebuilt for; empty when
    // it is read from the current store as it is.
    virtual std::optional<int64_t> rebuiltAsOf(table_id_t table) const {
        (void)table;
        return std::nullopt;
    }
    // Rows at INT64 offsets / INTERNAL_IDs (NULL position: NULL row), in order.
    virtual Chunk gather(table_id_t table, const cudf::column_view& rows,
        const std::vector<property_id_t>& columns) const = 0;
    // Primary-key index: INT64 offset of the node whose key equals each key; NULL where none.
    virtual std::unique_ptr<cudf::column> lookupPrimaryKey(table_id_t nodeTable,
        const cudf::column_view& keys) const = 0;
    // tstorage hook (TD-04): for a WITHOUT OVERLAPS table, per offset the offset of its key's first
    // version: a key is one vertex to temporal paths. nullptr for other tables.
    virtual std::shared_ptr<const cudf::column> versionRepresentatives(table_id_t nodeTable) const {
        (void)nodeTable;
        return nullptr;
    }
    // tstorage hook (TK-04): every live row of each key of a WITHOUT OVERLAPS table: (position in
    // `keys` INT32, offset INT64), ordered by key position, then start of the valid time.
    virtual std::unique_ptr<cudf::table> lookupPrimaryKeyVersions(table_id_t nodeTable,
        const cudf::column_view& keys) const {
        (void)nodeTable;
        (void)keys;
        throw InternalException("This reader has no version index.");
    }
    // IX-10..IX-12: rows of the sorted index over `columns` of a node table or rel FROM-TO pair. `equal`
    // holds values of the first key columns, lower / upper bounds on the next one (null: open); a probe with
    // a NULL matches nothing. Returns (probe INT32, offset INT64), by probe (storage::Transaction::lookupIndex).
    struct IndexRange {
        cudf::table_view equal;
        const cudf::column_view* lower = nullptr;
        const cudf::column_view* upper = nullptr;
        bool lowerInclusive = true;
        bool upperInclusive = true;
        cudf::size_type numProbes = 0;
    };
    virtual std::unique_ptr<cudf::table> lookupIndex(table_id_t table, const std::vector<property_id_t>& columns,
        const IndexRange& range) const {
        (void)table;
        (void)columns;
        (void)range;
        throw InternalException("This reader has no sorted indexes.");
    }
    // CSR and CSC of a rel FROM-TO pair.
    virtual std::shared_ptr<const graph::Topology> topology(table_id_t relConnection) const = 0;
    // tstorage hook (IX-T1): the shortcut table of a pair with a temporal shortcut index, else nullptr.
    virtual std::shared_ptr<const temporal::ShortcutTable> temporalShortcuts(table_id_t relConnection) const {
        (void)relConnection;
        return nullptr;
    }
    // tstorage hook (TK-07): CSR and CSC of the rels of a pair valid at `time`, cached; nullptr: use
    // topology() and filter.
    virtual std::shared_ptr<const graph::Topology> snapshotTopology(table_id_t relConnection, const Value& time) const {
        (void)relConnection;
        (void)time;
        return nullptr;
    }
    // temporal hook (TE-01): (start, end) of each rel's valid time in the order of topology()'s CSR, or
    // CSC when backward: two INT64 columns, NULLs as +infinity. nullptr: no valid time.
    virtual std::shared_ptr<const cudf::table> validTimesInCsrOrder(table_id_t relConnection, bool backward) const {
        (void)relConnection;
        (void)backward;
        return nullptr;
    }
    // tstorage hook (TK-01): the T-CSR storage keeps with this version of a same-table rel FROM-TO pair
    // (eid = the rel's INTERNAL_ID, vertices = node offsets), weight may be INVALID_PROPERTY_ID.
    // nullptr: not available, build one.
    virtual std::shared_ptr<const temporal::TemporalGraph> temporalGraph(table_id_t relConnection,
        property_id_t time, property_id_t weight) const {
        (void)relConnection;
        (void)time;
        (void)weight;
        return nullptr;
    }
    // Identity of the table's data as this reader sees it: the same object as long as no row of
    // the table changed (copy-on-write versions). Caches derived from a table (e.g. the graph
    // module's FTS / vector indexes) keep it as a weak_ptr and rebuild when it differs; holding
    // it strongly would pin the version's data. nullptr when unknown (always rebuild).
    virtual std::shared_ptr<const void> tableVersion(table_id_t table) const {
        (void)table;
        return nullptr;
    }
    // The same identity as a number a client can keep (storage's version of the table's data: a new one
    // after every write this reader sees, never reused within the process); 0 when unknown.
    virtual uint64_t tableVersionNumber(table_id_t table) const {
        (void)table;
        return 0;
    }
    // aiwork hook: what changed in a table since the version with that number (storage::Transaction::
    // changesSince), for indexes that keep a delta instead of rebuilding (the vector index); nullopt when
    // that is not known and the index must be rebuilt.
    struct RowChanges {
        std::vector<std::pair<uint64_t, uint64_t>> inserted; // offset ranges [first, last)
        std::vector<std::shared_ptr<const cudf::column>> deleted; // INT64 offsets
        std::vector<std::pair<property_id_t, std::shared_ptr<const cudf::column>>> updated;
    };
    virtual std::optional<RowChanges> changesSince(table_id_t table, uint64_t version) const {
        (void)table;
        (void)version;
        return std::nullopt;
    }
    // Statistics of a property over the live rows of a table (planner estimates), from the zone maps:
    // no column data is read. distinctCount below is separate: it can make a pass over the column.
    struct ColumnStatistics {
        Value min, max; // NULL when unknown or unordered
        uint64_t nullCount = 0;
    };
    virtual std::optional<ColumnStatistics> columnStatistics(table_id_t table,
        property_id_t property) const {
        (void)table;
        (void)property;
        return std::nullopt;
    }
    // storage hook (GM-05): segments whose zone maps admit `property op value`; every segment when
    // unknown. op: one of the ZoneOp values below.
    enum class ZoneOp : uint8_t { EQ, NE, LT, LE, GT, GE, IS_NULL, IS_NOT_NULL };
    virtual std::vector<uint32_t> segmentsMatching(table_id_t table, property_id_t property,
        ZoneOp op, const Value& value) const {
        (void)property;
        (void)op;
        (void)value;
        std::vector<uint32_t> all(numSegments(table));
        for (uint32_t i = 0; i < all.size(); i++) {
            all[i] = i;
        }
        return all;
    }
    // storage hook (GM-08): start loading these columns of a segment into GPU memory.
    virtual void prefetch(table_id_t table, const std::vector<property_id_t>& columns,
        uint32_t segment) const {
        (void)table;
        (void)columns;
        (void)segment;
    }
    // PL-62 (from GM-01): the fraction of a property's rows whose column chunks are in GPU memory.
    virtual double residentFraction(table_id_t table, property_id_t property) const {
        (void)table;
        (void)property;
        return 1;
    }
    // temporal hook (TQ-05, TQ-12): storage::Transaction::versionsBetween / changesBetween.
    virtual Chunk versionsBetween(table_id_t table, const std::vector<property_id_t>& columns, int64_t from,
        std::optional<int64_t> to) const {
        (void)table;
        (void)columns;
        (void)from;
        (void)to;
        throw std::runtime_error("this reader keeps no history");
    }
    virtual Chunk changesBetween(table_id_t table, const std::vector<property_id_t>& columns, int64_t from, int64_t to) const {
        (void)table;
        (void)columns;
        (void)from;
        (void)to;
        throw std::runtime_error("this reader keeps no history");
    }
    // Estimated distinct values of a property (0 when unknown).
    virtual uint64_t distinctCount(table_id_t table, property_id_t property) const {
        (void)table;
        (void)property;
        return 0;
    }
};

} // namespace creekdb::processor
