#pragma once

#include <unordered_map>

#include "processor/graph_reader.h"
#include "processor/operator/semi_mask.h"
#include "processor/physical_expr.h"
#include "processor/physical_operator.h"

namespace creekdb::processor {

// One output column of a scan or gather: for each scanned table, the property it reads
// (catalog::INVALID_PROPERTY_ID when that table has no such property: the column is NULL there).
struct ScanColumn {
    std::string name;
    LogicalType type;
    std::vector<property_id_t> perTable;
};

// storage hook (GM-05): a `property op constant` conjunct of the query's predicates; segments
// whose zone maps rule it out are not read (the Filter above still applies it to every row).
struct ZoneFilter {
    std::vector<property_id_t> perTable;
    GraphReader::ZoneOp op;
    Value value;
    // tstorage hook (TK-02, TK-04): when not empty, a disjunction: a segment stays if any of these
    // admits it. `vt IS NULL OR t < vt` of a valid-time condition is one.
    std::vector<ZoneFilter> anyOf;
    // KERN-O7: `column op $k` of a batch. `value` is unused; the filter reads column `parameterColumn` of the
    // execution's parameter table and admits the segments some parameter set's value could match (EQ: those
    // within [min, max]; GT/GE: the min; LT/LE: the max). Without non-NULL values it prunes nothing.
    int parameterColumn = -1;
    LogicalType parameterType;
    // KERN-O9: `column op $k` of a single (non-batched) run. `value` is unused; the filter reads the
    // execution's value of parameter `parameterName` (ExecContext::parameters) when segments are chosen, so a
    // cached plan prunes for each execution's value. A missing or NULL value, or one of another type than
    // `parameterType`, prunes nothing.
    std::string parameterName;
};

// temporal hook (TE-01, TO-01): the scan tests rows itself over these columns before it reads any other
// column of the segment; rows that fail are never gathered. `predicate` runs over every offset of the
// segment, deleted rows included: `columns` hold the visibility columns it reads (LIVE_COLUMN or
// BASE_LIVE_COLUMN, TX_FROM, TX_TO) next to the time columns.
struct ScanRowFilter {
    std::vector<ScanColumn> columns;
    ExprPtr predicate; // over the id column and `columns`
    ExprPtr residual;  // same columns, on the rows `predicate` kept: what may raise errors; may be null
};

// OP-01: the live rows of one or more tables (a node variable's labels, or rel FROM-TO pairs),
// segment by segment. Output: idName (INTERNAL_ID, when not empty), then the columns.
// Zone maps skip segments; a semi-mask and pushed-down predicates are checked on just the columns
// they read, in that order, so the other columns are fetched only for the rows that survive.
class ScanTable final : public PhysicalOperator {
public:
    ScanTable(std::vector<table_id_t> tables, std::string idName, std::vector<ScanColumn> columns,
        std::string label, std::vector<ZoneFilter> zoneFilters = {});

    std::string name() const override { return "ScanTable"; }
    std::string details() const override;
    // OP-01: evaluate this predicate inside the scan (it is bound to the scan's schema). False when
    // the columns it reads are unknown.
    bool pushPredicate(const ExprPtr& predicate);
    bool acceptSemiMask(const std::string& column, const std::shared_ptr<SemiMask>& mask) override;
    const std::vector<table_id_t>& tables() const { return tables_; }
    const std::shared_ptr<SemiMask>& semiMask() const { return semiMask_; }
    // EE-21: the segments this scan would read in order, as (position in tables, segment).
    // `parameters`: the batch's parameter table (zone filters on parameters), or null; `values`: the
    // execution's parameter values (KERN-O9), or null.
    std::vector<std::pair<size_t, uint32_t>> morsels(const GraphReader& reader,
        const cudf::table* parameters = nullptr, const std::unordered_map<std::string, Value>* values = nullptr) const;
    // Reads just this one segment from the next open on.
    void setMorsel(size_t table, uint32_t segment);
    bool cloneable() const override;
    OperatorPtr clonePipeline() const override;
    void setRowFilter(ScanRowFilter filter) { rowFilter_ = std::move(filter); }
    void addZoneFilter(ZoneFilter filter) { zone_.push_back(std::move(filter)); }

protected:
    void openImpl(ExecContext& ctx) override;
    std::optional<Chunk> nextImpl(ExecContext& ctx) override;

private:
    std::optional<Chunk> readFiltered(const GraphReader& reader, table_id_t table, uint32_t segment,
        ExecContext& ctx);
    std::vector<ExprPtr> predicates_;
    std::set<std::string> predicateColumns_;
    std::shared_ptr<SemiMask> semiMask_;

    std::vector<table_id_t> tables_;
    bool withId_;
    std::optional<ScanRowFilter> rowFilter_;
    uint64_t segmentsRead_ = 0, segmentsTotal_ = 0; // after opening: shown by PROFILE (TO-01)
    std::vector<ScanColumn> columns_;
    std::string label_;
    std::vector<ZoneFilter> zone_;
    size_t table_ = 0;
    uint32_t segment_ = 0;           // position in segments_
    std::vector<uint32_t> segments_; // segments of the current table to read
    bool segmentsKnown_ = false;
    std::vector<uint32_t> segmentsOfTable(const GraphReader& reader, size_t position,
        const cudf::table* parameters, const std::unordered_map<std::string, Value>* values) const;
    std::optional<std::pair<size_t, uint32_t>> morsel_;
    std::string idName_;
};

// Fetches properties of the rows whose INTERNAL_IDs are in an input column (node properties after
// an extend, rel properties, lazily materialized properties). Rows whose table is not among
// `tables`, and NULL IDs, get NULLs. Output: the input columns, then the gathered columns.
class GatherProperties final : public PhysicalOperator {
public:
    GatherProperties(OperatorPtr child, std::string idColumn, std::vector<table_id_t> tables,
        std::vector<ScanColumn> columns);

    std::string name() const override { return "GatherProperties"; }
    void needRows(int64_t rows) override { child().needRows(rows); }
    std::string details() const override;
    bool cloneable() const override { return true; }
    OperatorPtr clonePipeline() const override;
    const std::string& idColumn() const { return idColumn_; }
    const std::vector<table_id_t>& tables() const { return tables_; }
    const std::vector<ScanColumn>& columns() const { return columns_; }
    bool acceptSemiMask(const std::string& column, const std::shared_ptr<SemiMask>& mask) override {
        return child().acceptSemiMask(column, mask);
    }
    bool factorizes() const override { return child().factorizes(); }
    bool readsFactorized(size_t) const override { return true; }

protected:
    void openImpl(ExecContext& ctx) override;
    std::optional<Chunk> nextImpl(ExecContext& ctx) override;
    std::optional<FactorizedChunk> nextFactorizedImpl(ExecContext& ctx) override;
    void closeImpl() override;

private:
    std::vector<std::unique_ptr<cudf::column>> gatherColumns(const GraphReader& reader,
        const cudf::column_view& ids);

    std::string idColumn_;
    std::vector<table_id_t> tables_;
    std::vector<ScanColumn> columns_;
    // The last ancestor level read and its gathered version, for the pieces that share it. Holds the
    // level: an address alone can come back as another level once the old one is freed.
    FactorLevelPtr gatheredFrom_;
    FactorLevelPtr gathered_;
};

// OP-02: primary-key index lookup. Evaluates the key expression on every input row, looks the keys
// up in the GPU hash index of each node table and appends the matching node's INTERNAL_ID; rows
// whose key matches no node (or is NULL) are dropped. One input row gives at most one output row
// per table.
class PrimaryKeyLookup final : public PhysicalOperator {
public:
    // `allVersions` (tstorage hook, TK-04), per table: a WITHOUT OVERLAPS table: one output row per
    // version of the key, by start time. Empty: no such table.
    PrimaryKeyLookup(OperatorPtr child, ExprPtr key, std::vector<table_id_t> tables, std::string idName,
        std::string label, std::vector<bool> allVersions = {});
    std::string name() const override { return "PrimaryKeyLookup"; }
    std::string details() const override;
    const ExprPtr& key() const { return key_; }

protected:
    std::optional<Chunk> nextImpl(ExecContext& ctx) override;

private:
    ExprPtr key_;
    std::vector<table_id_t> tables_;
    std::string label_;
    std::vector<bool> allVersions_;
};

// NODE / REL values (STRUCT with the fields of `type`: _ID, _LABEL, properties; rels also _SRC,
// _DST first) for a column of INTERNAL_IDs, reading properties from storage. `tables` are the node
// tables (or rel FROM-TO pairs) the ids can belong to; a property a table lacks is NULL there;
// NULL ids give NULL values. `labels` maps table ids to names. `only`, when given, lists the
// properties read: the other fields of `type` are NULL (recursive projections, CY-08).
std::unique_ptr<cudf::column> entityValues(const GraphReader& reader, const cudf::column_view& ids,
    const std::vector<table_id_t>& tables, const LogicalType& type, bool rel,
    const std::vector<std::string>& labels, const std::vector<std::string>* only = nullptr);
// The same for lists of INTERNAL_IDs: a list of values per row (offsets kept).
std::unique_ptr<cudf::column> entityLists(const GraphReader& reader, const cudf::column_view& lists,
    const std::vector<table_id_t>& tables, const LogicalType& type, bool rel,
    const std::vector<std::string>& labels, const std::vector<std::string>* only = nullptr);

// The table id (high 16 bits) of each INTERNAL_ID, as INT64; NULL stays NULL.
std::unique_ptr<cudf::column> tableIdsOf(const cudf::column_view& ids);
// STRING column: names[tableId] for each INTERNAL_ID (NULL for NULL ids and unknown tables).
std::unique_ptr<cudf::column> labelsOf(const cudf::column_view& ids,
    const std::vector<std::string>& names);

} // namespace creekdb::processor
