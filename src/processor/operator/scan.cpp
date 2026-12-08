#include "processor/operator/scan.h"

#include <algorithm>
#include <set>
#include <iterator>

#include <cudf/binaryop.hpp>
#include <cudf/column/column_factories.hpp>
#include <cudf/concatenate.hpp>
#include <cudf/copying.hpp>
#include <cudf/lists/lists_column_view.hpp>
#include <cudf/null_mask.hpp>
#include <cudf/replace.hpp>
#include <cudf/scalar/scalar.hpp>
#include <cudf/stream_compaction.hpp>

#include "common/gpu.h"
#include "common/fast_column.h"
#include "expression/cast.h"
#include "creekdb/exception.h"
#include "processor/chunk_util.h"
#include "storage/column_util.h"

namespace creekdb::processor {

namespace {

const GraphReader& readerOf(const ExecContext& ctx) {
    if (!ctx.reader) {
        throw InternalException("query reads tables but has no storage transaction");
    }
    return *ctx.reader;
}

std::unique_ptr<cudf::column> nullColumn(const LogicalType& type, cudf::size_type n) {
    return constantColumn(Value::null(type), n);
}

// One property name can have different types in different tables: the binder picked a common type
// for the column and every table's values are cast to it here.
std::unique_ptr<cudf::column> asColumnType(const GraphReader& reader, table_id_t table, property_id_t property,
    std::unique_ptr<cudf::column> c, const LogicalType& type) {
    const auto& catalog = reader.catalog();
    const auto* entry = catalog.isRelConnection(table) ? catalog.findRelTableOfConnection(table) : catalog.findTable(table);
    const auto* def = entry ? entry->findProperty(property) : nullptr;
    if (!def || def->type == type) {
        return c;
    }
    return creekdb::castColumn(c->view(), def->type, type);
}

} // namespace

std::unique_ptr<cudf::column> tableIdsOf(const cudf::column_view& ids) {
    cudf::numeric_scalar<int64_t> shift(48, true, gpu::stream());
    // Logical shift: the ids are non-negative (table ids < 2^15 in practice).
    return cudf::binary_operation(ids, shift, cudf::binary_operator::SHIFT_RIGHT_UNSIGNED,
        cudf::data_type{cudf::type_id::INT64}, gpu::stream());
}

std::unique_ptr<cudf::column> labelsOf(const cudf::column_view& ids,
    const std::vector<std::string>& names) {
    std::vector<Value> labels;
    for (const auto& n : names) {
        labels.emplace_back(n);
    }
    auto dictionary = makeColumn(labels, TypeID::STRING);
    auto tables = tableIdsOf(ids);
    if (tables->null_count() > 0) {
        // NULL ids: an out-of-range position gathers NULL (gather maps cannot hold NULLs).
        cudf::numeric_scalar<int64_t> none(-1, true, gpu::stream());
        tables = cudf::replace_nulls(tables->view(), none, gpu::stream());
    }
    auto t = gatherTable(cudf::table_view({dictionary->view()}), tables->view(), true);
    return std::move(t->release()[0]);
}

// ---- ScanTable -------------------------------------------------------------------------------

static Schema scanSchema(const std::string& idName, const std::vector<ScanColumn>& columns) {
    Schema s;
    if (!idName.empty()) {
        s.add(idName, TypeID::INTERNAL_ID);
    }
    for (const auto& c : columns) {
        s.add(c.name, c.type);
    }
    return s;
}

ScanTable::ScanTable(std::vector<table_id_t> tables, std::string idName,
    std::vector<ScanColumn> columns, std::string label, std::vector<ZoneFilter> zoneFilters)
    : PhysicalOperator(scanSchema(idName, columns), {}), tables_(std::move(tables)),
      withId_(!idName.empty()), columns_(std::move(columns)), label_(std::move(label)),
      zone_(std::move(zoneFilters)), idName_(idName) {
    for (const auto& c : columns_) {
        if (c.perTable.size() != tables_.size()) {
            throw InternalException("scan column " + c.name + " does not name a property per table");
        }
    }
    if (schema_.size() == 0) {
        throw InternalException("scan without columns");
    }
}

// Segments a zone filter admits; `all` when it cannot tell.
static std::vector<uint32_t> zoneSegments(const GraphReader& reader, table_id_t table, size_t tableIndex,
    const ZoneFilter& f, const std::vector<uint32_t>& all, const cudf::table* parameters,
    const std::unordered_map<std::string, Value>* values) {
    if (!f.anyOf.empty()) {
        std::set<uint32_t> merged;
        for (const auto& alternative : f.anyOf) {
            auto ok = zoneSegments(reader, table, tableIndex, alternative, all, parameters, values);
            merged.insert(ok.begin(), ok.end());
        }
        return std::vector<uint32_t>(merged.begin(), merged.end());
    }
    auto p = f.perTable[tableIndex];
    if (p == catalog::INVALID_PROPERTY_ID) {
        return all;
    }
    if (!f.parameterName.empty()) {
        // KERN-O9: this execution's value of the parameter; conservative when it cannot tell.
        if (!values || f.op == GraphReader::ZoneOp::NE) {
            return all;
        }
        auto it = values->find(f.parameterName);
        if (it == values->end() || it->second.isNull() || !(it->second.type() == f.parameterType)) {
            return all;
        }
        return reader.segmentsMatching(table, p, f.op, it->second);
    }
    if (f.parameterColumn < 0) {
        return reader.segmentsMatching(table, p, f.op, f.value);
    }
    // KERN-O7: a batch's parameter: the segments some parameter set could match.
    using ZoneOp = GraphReader::ZoneOp;
    if (!parameters || f.parameterColumn >= parameters->num_columns() || f.op == ZoneOp::NE) {
        return all;
    }
    std::optional<Value> lo, hi;
    for (auto& v : copyColumnToHost(parameters->view().column(f.parameterColumn), f.parameterType)) {
        if (v.isNull()) {
            continue;
        }
        if (!lo || storage::compareValues(v, *lo) < 0) {
            lo = v;
        }
        if (!hi || storage::compareValues(v, *hi) > 0) {
            hi = v;
        }
    }
    if (!lo) {
        return all; // only NULLs: nothing matches, but pruning is left to the predicate
    }
    switch (f.op) {
    case ZoneOp::GT:
    case ZoneOp::GE: return reader.segmentsMatching(table, p, f.op, *lo);
    case ZoneOp::LT:
    case ZoneOp::LE: return reader.segmentsMatching(table, p, f.op, *hi);
    case ZoneOp::EQ: {
        auto above = reader.segmentsMatching(table, p, ZoneOp::GE, *lo);
        auto below = reader.segmentsMatching(table, p, ZoneOp::LE, *hi);
        std::vector<uint32_t> both;
        std::set_intersection(above.begin(), above.end(), below.begin(), below.end(), std::back_inserter(both));
        return both;
    }
    default: return all;
    }
}

std::string ScanTable::details() const {
    std::string s = label_;
    for (size_t i = 0; i < schema_.size(); i++) {
        s += (i ? ", " : ": ") + schema_.names[i];
    }
    if (semiMask_) {
        s += "; semi-mask";
    }
    if (!zone_.empty()) {
        s += " [zone filters: " + std::to_string(zone_.size()) + "]";
    }
    if (rowFilter_) {
        s += " WHERE " + rowFilter_->predicate->toString();
        if (rowFilter_->residual) {
            s += " AND " + rowFilter_->residual->toString();
        }
    }
    if (segmentsTotal_ > 0) {
        s += " segments " + std::to_string(segmentsRead_) + "/" + std::to_string(segmentsTotal_);
    }
    return s;
}

bool ScanTable::pushPredicate(const ExprPtr& predicate) {
    std::set<std::string> columns;
    if (rowFilter_ || !predicate->referencedColumns(columns)) {
        return false;
    }
    for (const auto& c : columns) {
        if (!schema_.contains(c)) {
            return false;
        }
    }
    predicates_.push_back(predicate);
    predicateColumns_.insert(columns.begin(), columns.end());
    return true;
}

bool ScanTable::acceptSemiMask(const std::string& column, const std::shared_ptr<SemiMask>& mask) {
    if (!withId_ || schema_.names[0] != column) {
        return false;
    }
    semiMask_ = mask;
    return true;
}

// One segment with the mask and the predicates applied: first the columns they read, then the
// rest of the columns for the rows that are left. Empty optional: no row survived.
std::optional<Chunk> ScanTable::readFiltered(const GraphReader& reader, table_id_t table, uint32_t segment,
    ExecContext& ctx) {
    // Output positions of the columns read first (ids at the front, for gathering the others).
    const bool maskApplies = semiMask_ && semiMask_->ready();
    std::vector<property_id_t> firstProps{ID_COLUMN};
    std::vector<int> firstOutput{withId_ ? 0 : -1};
    std::vector<property_id_t> restProps;
    std::vector<int> restOutput;
    const int base = withId_ ? 1 : 0;
    for (size_t i = 0; i < columns_.size(); i++) {
        const auto p = columns_[i].perTable[table_];
        if (p == catalog::INVALID_PROPERTY_ID) {
            continue;
        }
        if (predicateColumns_.count(columns_[i].name)) {
            firstProps.push_back(p);
            firstOutput.push_back(base + static_cast<int>(i));
        } else {
            restProps.push_back(p);
            restOutput.push_back(base + static_cast<int>(i));
        }
    }
    auto first = reader.readSegment(table, segment, firstProps);
    const auto segmentRows = first.numRows();
    if (segmentRows == 0) {
        return std::nullopt;
    }
    auto current = first.table->release();
    cudf::size_type rows = segmentRows;
    std::unique_ptr<cudf::column> survivors; // INT32 positions in the segment; null = all
    auto keep = [&](const cudf::column_view& mask) {
        auto selected = selectedRows(mask);
        if (selected->size() == rows) {
            return;
        }
        std::vector<cudf::column_view> views;
        for (const auto& c : current) {
            views.push_back(c->view());
        }
        current = gatherTable(cudf::table_view(views), selected->view())->release();
        survivors = survivors ? std::move(gatherTable(cudf::table_view({survivors->view()}), selected->view())->release()[0])
                              : std::move(selected);
        rows = current.empty() ? 0 : current[0]->size();
    };
    if (maskApplies) {
        keep(semiMask_->test(current[0]->view())->view());
    }
    for (const auto& predicate : predicates_) {
        if (rows == 0) {
            return std::nullopt;
        }
        // Over the schema's positions; a property the table lacks is NULL.
        std::vector<std::unique_ptr<cudf::column>> nulls;
        std::vector<cudf::column_view> views(schema_.size(),
            cudf::column_view(cudf::data_type{cudf::type_id::EMPTY}, rows, nullptr, nullptr, rows));
        std::vector<std::unique_ptr<cudf::column>> casts;
        for (size_t i = 0; i < firstOutput.size(); i++) {
            if (firstOutput[i] >= 0) {
                views[static_cast<size_t>(firstOutput[i])] = current[i]->view();
                if (tables_.size() > 1 && firstOutput[i] >= base) {
                    const auto& c = columns_[static_cast<size_t>(firstOutput[i] - base)];
                    casts.push_back(asColumnType(reader, table, c.perTable[table_],
                        std::make_unique<cudf::column>(current[i]->view(), gpu::stream()), c.type));
                    views[static_cast<size_t>(firstOutput[i])] = casts.back()->view();
                }
            }
        }
        for (size_t i = 0; i < columns_.size(); i++) {
            if (columns_[i].perTable[table_] == catalog::INVALID_PROPERTY_ID &&
                predicateColumns_.count(columns_[i].name)) {
                nulls.push_back(nullColumn(columns_[i].type, rows));
                views[static_cast<size_t>(base) + i] = nulls.back()->view();
            }
        }
        auto mask = predicate->evaluateView(cudf::table_view(views), rows, schema_, ctx);
        keep(mask->view());
    }
    if (rows == 0) {
        return std::nullopt;
    }
    std::vector<std::unique_ptr<cudf::column>> rest;
    if (!restProps.empty()) {
        if (survivors && static_cast<int64_t>(rows) * 2 < segmentRows) {
            rest = reader.gather(table, current[0]->view(), restProps).table->release();
        } else {
            auto whole = reader.readSegment(table, segment, restProps);
            if (survivors) {
                rest = gatherTable(whole.table->view(), survivors->view())->release();
            } else {
                rest = whole.table->release();
            }
        }
    }
    // In schema order.
    std::vector<std::unique_ptr<cudf::column>> out(schema_.size());
    for (size_t i = 0; i < firstOutput.size(); i++) {
        if (firstOutput[i] >= 0) {
            out[static_cast<size_t>(firstOutput[i])] = std::move(current[i]);
        }
    }
    for (size_t i = 0; i < restOutput.size(); i++) {
        out[static_cast<size_t>(restOutput[i])] = std::move(rest[i]);
    }
    if (tables_.size() > 1) {
        for (size_t i = 0; i < columns_.size(); i++) {
            auto& slot = out[static_cast<size_t>(base) + i];
            if (slot) {
                slot = asColumnType(reader, table, columns_[i].perTable[table_], std::move(slot), columns_[i].type);
            }
        }
    }
    for (size_t i = 0; i < columns_.size(); i++) {
        auto& slot = out[static_cast<size_t>(base) + i];
        if (!slot) {
            slot = nullColumn(columns_[i].type, rows);
        }
    }
    return output(std::make_unique<cudf::table>(std::move(out)));
}

void ScanTable::openImpl(ExecContext&) {
    table_ = morsel_ ? morsel_->first : 0;
    segment_ = 0;
    segmentsKnown_ = false;
    segmentsRead_ = segmentsTotal_ = 0;
}

bool ScanTable::cloneable() const {
    for (const auto& p : predicates_) {
        if (!p->stable()) {
            return false;
        }
    }
    return !rowFilter_ || (rowFilter_->predicate->stable() && (!rowFilter_->residual || rowFilter_->residual->stable()));
}

OperatorPtr ScanTable::clonePipeline() const {
    auto copy = std::make_unique<ScanTable>(tables_, idName_, columns_, label_, zone_);
    copy->predicates_ = predicates_;
    copy->predicateColumns_ = predicateColumns_;
    copy->semiMask_ = semiMask_;
    copy->rowFilter_ = rowFilter_;
    return copy;
}

std::vector<uint32_t> ScanTable::segmentsOfTable(const GraphReader& reader, size_t position,
    const cudf::table* parameters, const std::unordered_map<std::string, Value>* values) const {
    // storage hook (GM-05): skip segments whose zone maps rule out a conjunct.
    const auto table = tables_[position];
    std::vector<uint32_t> segments;
    for (uint32_t s = 0; s < reader.numSegments(table); s++) {
        segments.push_back(s);
    }
    for (const auto& f : zone_) {
        auto ok = zoneSegments(reader, table, position, f, segments, parameters, values);
        std::vector<uint32_t> both;
        std::set_intersection(segments.begin(), segments.end(), ok.begin(), ok.end(), std::back_inserter(both));
        segments = std::move(both);
    }
    return segments;
}

std::vector<std::pair<size_t, uint32_t>> ScanTable::morsels(const GraphReader& reader,
    const cudf::table* parameters, const std::unordered_map<std::string, Value>* values) const {
    std::vector<std::pair<size_t, uint32_t>> out;
    for (size_t t = 0; t < tables_.size(); t++) {
        for (auto s : segmentsOfTable(reader, t, parameters, values)) {
            out.emplace_back(t, s);
        }
    }
    return out;
}

void ScanTable::setMorsel(size_t table, uint32_t segment) {
    morsel_ = std::make_pair(table, segment);
}

std::optional<Chunk> ScanTable::nextImpl(ExecContext& ctx) {
    const auto& reader = readerOf(ctx);
    while (table_ < tables_.size()) {
        auto table = tables_[table_];
        if (!segmentsKnown_) {
            segments_ = morsel_ ? std::vector<uint32_t>{morsel_->second} : segmentsOfTable(reader, table_, ctx.parameterTable.get(), ctx.parameters);
            segmentsKnown_ = true;
            segment_ = 0;
            segmentsTotal_ += reader.numSegments(table);
            segmentsRead_ += segments_.size();
        }
        if (segment_ >= segments_.size()) {
            if (morsel_) {
                return std::nullopt;
            }
            table_++;
            segmentsKnown_ = false;
            continue;
        }
        std::vector<property_id_t> props;
        if (withId_) {
            props.push_back(ID_COLUMN);
        }
        for (const auto& c : columns_) {
            if (c.perTable[table_] != catalog::INVALID_PROPERTY_ID) {
                props.push_back(c.perTable[table_]);
            }
        }
        auto seg = segments_[segment_++];
        // storage hook (GM-08): the next segment loads while this one is processed.
        if (segment_ < segments_.size()) {
            reader.prefetch(table, props, segments_[segment_]);
        }
        Chunk chunk;
        if (rowFilter_ && withId_) {
            // temporal hook (TE-01): the filter's columns first, the rest only for the rows it keeps.
            std::vector<property_id_t> head{ID_COLUMN};
            Schema headSchema;
            headSchema.add(schema_.names[0], TypeID::INTERNAL_ID);
            for (const auto& c : rowFilter_->columns) {
                head.push_back(c.perTable[table_]);
                headSchema.add(c.name, c.type);
            }
            // Every offset, not copied: visibility is part of the predicate (one kernel under EE-12).
            auto raw = reader.segmentColumns(table, seg, head);
            Chunk fallback;
            if (!raw) {
                fallback = reader.readSegment(table, seg, head);
            }
            const cudf::table_view view = raw ? cudf::table_view(raw->views) : fallback.table->view();
            const cudf::size_type rows = raw ? raw->rows : fallback.numRows();
            if (rows == 0) {
                continue;
            }
            auto keep = rowFilter_->predicate->evaluateView(view, rows, headSchema, ctx);
            std::unique_ptr<cudf::table> ids;
            if (rowFilter_->residual) {
                auto passing = cudf::apply_boolean_mask(view, keep->view(), gpu::stream());
                if (passing->num_rows() == 0) {
                    continue;
                }
                auto kept = rowFilter_->residual->evaluateView(passing->view(), passing->num_rows(), headSchema, ctx);
                ids = cudf::apply_boolean_mask(passing->view().select({0}), kept->view(), gpu::stream());
            } else {
                ids = cudf::apply_boolean_mask(view.select({0}), keep->view(), gpu::stream());
            }
            if (ids->num_rows() > 0 && semiMask_ && semiMask_->ready()) {
                ids = cudf::apply_boolean_mask(ids->view(), semiMask_->test(ids->view().column(0))->view(), gpu::stream());
            }
            if (ids->num_rows() == 0) {
                continue;
            }
            std::vector<property_id_t> rest(props.begin() + 1, props.end());
            auto gathered = rest.empty() ? Chunk{} : reader.gather(table, ids->view().column(0), rest);
            auto cols = ids->release();
            if (!rest.empty()) {
                for (auto& c : gathered.table->release()) {
                    cols.push_back(std::move(c));
                }
            }
            chunk.table = std::make_unique<cudf::table>(std::move(cols));
        } else if (!predicates_.empty() || (semiMask_ && semiMask_->ready())) {
            if (auto filtered = readFiltered(reader, table, seg, ctx)) {
                return filtered;
            }
            continue;
        } else {
            chunk = reader.readSegment(table, seg, props);
        }
        const auto n = chunk.numRows();
        if (n == 0) {
            continue;
        }
        auto read = chunk.table->release();
        std::vector<std::unique_ptr<cudf::column>> out;
        size_t next = 0;
        if (withId_) {
            out.push_back(std::move(read[next++]));
        }
        for (const auto& c : columns_) {
            if (c.perTable[table_] != catalog::INVALID_PROPERTY_ID) {
                out.push_back(tables_.size() > 1
                                  ? asColumnType(reader, table, c.perTable[table_], std::move(read[next++]), c.type)
                                  : std::move(read[next++]));
            } else {
                out.push_back(nullColumn(c.type, n));
            }
        }
        return output(std::make_unique<cudf::table>(std::move(out)));
    }
    return std::nullopt;
}

// ---- entity values ---------------------------------------------------------------------------

std::unique_ptr<cudf::column> entityValues(const GraphReader& reader, const cudf::column_view& ids,
    const std::vector<table_id_t>& tables, const LogicalType& type, bool rel,
    const std::vector<std::string>& labels, const std::vector<std::string>* only) {
    const auto n = ids.size();
    const auto& fields = type.fields();
    const size_t fixed = rel ? 4 : 2; // [_SRC, _DST,] _ID, _LABEL
    const auto& catalog = reader.catalog();
    // Per field the property id in each table (or hidden column), gathered table by table.
    std::vector<ScanColumn> cols;
    if (rel) {
        cols.push_back({"_SRC", TypeID::INTERNAL_ID, std::vector<property_id_t>(tables.size(), SRC_COLUMN)});
        cols.push_back({"_DST", TypeID::INTERNAL_ID, std::vector<property_id_t>(tables.size(), DST_COLUMN)});
    }
    for (size_t f = fixed; f < fields.size(); f++) {
        ScanColumn c{fields[f].name, *fields[f].type, {}};
        for (auto t : tables) {
            const auto* entry = rel ? catalog.findRelTableOfConnection(t) : catalog.findTable(t);
            const auto* p = entry ? entry->findProperty(fields[f].name) : nullptr;
            bool read = !only || std::any_of(only->begin(), only->end(), [&](const std::string& name) {
                return catalog::Catalog::namesEqual(name, fields[f].name);
            });
            c.perTable.push_back(p && read ? p->id : catalog::INVALID_PROPERTY_ID);
        }
        cols.push_back(std::move(c));
    }
    std::vector<std::unique_ptr<cudf::column>> gathered(cols.size());
    auto tableIds = tableIdsOf(ids);
    for (size_t t = 0; t < tables.size(); t++) {
        std::vector<property_id_t> props;
        std::vector<size_t> which;
        for (size_t c = 0; c < cols.size(); c++) {
            if (cols[c].perTable[t] != catalog::INVALID_PROPERTY_ID) {
                props.push_back(cols[c].perTable[t]);
                which.push_back(c);
            }
        }
        if (props.empty()) {
            continue;
        }
        cudf::numeric_scalar<int64_t> tid(tables[t], true, gpu::stream());
        auto mask = cudf::binary_operation(tableIds->view(), tid, cudf::binary_operator::EQUAL,
            cudf::data_type{cudf::type_id::BOOL8}, gpu::stream());
        cudf::numeric_scalar<int64_t> nullId(0, false, gpu::stream());
        auto rows = cudf::copy_if_else(ids, nullId, mask->view(), gpu::stream());
        auto part = reader.gather(tables[t], rows->view(), props).table->release();
        for (size_t i = 0; i < which.size(); i++) {
            auto c = which[i];
            part[i] = asColumnType(reader, tables[t], cols[c].perTable[t], std::move(part[i]), cols[c].type);
            gathered[c] = gathered[c] ? cudf::copy_if_else(part[i]->view(), gathered[c]->view(), mask->view(),
                                            gpu::stream())
                                      : std::move(part[i]);
        }
    }
    std::vector<std::unique_ptr<cudf::column>> children;
    size_t g = 0;
    if (rel) {
        for (; g < 2; g++) {
            children.push_back(gathered[g] ? std::move(gathered[g]) : constantColumn(Value::null(TypeID::INTERNAL_ID), n));
        }
    }
    children.push_back(std::make_unique<cudf::column>(ids, gpu::stream()));
    children.push_back(labelsOf(ids, labels));
    for (size_t f = fixed; f < fields.size(); f++, g++) {
        children.push_back(gathered[g] ? std::move(gathered[g]) : constantColumn(Value::null(*fields[f].type), n));
    }
    auto nulls = ids.null_count();
    auto bitmask = nulls > 0 ? cudf::copy_bitmask(ids, gpu::stream()) : rmm::device_buffer{};
    return cudf::make_structs_column(n, std::move(children), nulls, std::move(bitmask), gpu::stream());
}

std::unique_ptr<cudf::column> entityLists(const GraphReader& reader, const cudf::column_view& lists,
    const std::vector<table_id_t>& tables, const LogicalType& type, bool rel,
    const std::vector<std::string>& labels, const std::vector<std::string>* only) {
    // Copy first so that offsets start at 0 and the child holds exactly the rows' elements.
    cudf::column copy(lists, gpu::stream());
    auto n = copy.size();
    auto nulls = copy.null_count();
    auto contents = copy.release();
    auto offsets = std::move(contents.children[cudf::lists_column_view::offsets_column_index]);
    auto child = std::move(contents.children[cudf::lists_column_view::child_column_index]);
    auto values = entityValues(reader, child->view(), tables, type, rel, labels, only);
    return cudf::make_lists_column(n, std::move(offsets), std::move(values), nulls,
        std::move(*contents.null_mask));
}

// ---- PrimaryKeyLookup ------------------------------------------------------------------------

PrimaryKeyLookup::PrimaryKeyLookup(OperatorPtr child, ExprPtr key, std::vector<table_id_t> tables,
    std::string idName, std::string label, std::vector<bool> allVersions)
    : PhysicalOperator(children(std::move(child))), key_(std::move(key)), tables_(std::move(tables)),
      label_(std::move(label)), allVersions_(std::move(allVersions)) {
    schema_ = this->child().schema();
    schema_.add(std::move(idName), TypeID::INTERNAL_ID);
}

std::string PrimaryKeyLookup::details() const {
    return label_ + " = " + key_->toString();
}

std::optional<Chunk> PrimaryKeyLookup::nextImpl(ExecContext& ctx) {
    auto chunk = child().next(ctx);
    if (!chunk) {
        return std::nullopt;
    }
    auto keys = key_->evaluate(*chunk, ctx);
    std::vector<std::unique_ptr<cudf::table>> parts;
    const auto input = chunk->table->view();
    for (size_t t = 0; t < tables_.size(); t++) {
        const auto table = tables_[t];
        const int64_t tagBits = static_cast<int64_t>(table) << 48;
        if (!allVersions_.empty() && allVersions_[t]) {
            cudf::numeric_scalar<int64_t> tag(tagBits, true, gpu::stream());
            auto versions = readerOf(ctx).lookupPrimaryKeyVersions(table, keys->view());
            auto rows = cudf::gather(input, versions->view().column(0), cudf::out_of_bounds_policy::DONT_CHECK,
                gpu::stream());
            auto ids = cudf::binary_operation(versions->view().column(1), tag, cudf::binary_operator::BITWISE_OR,
                cudf::data_type{cudf::type_id::INT64}, gpu::stream());
            auto columns = rows->release();
            columns.push_back(std::move(ids));
            parts.push_back(std::make_unique<cudf::table>(std::move(columns)));
            continue;
        }
        auto offsets = readerOf(ctx).lookupPrimaryKey(table, keys->view());
        auto ids = gpu::int64WithConstant(offsets->view(), tagBits, cudf::binary_operator::BITWISE_OR);
        // The input rows that found a node here, with its id.
        std::vector<cudf::column_view> views(input.begin(), input.end());
        views.push_back(ids->view());
        cudf::table_view all(views);
        std::vector<cudf::size_type> keyColumn{all.num_columns() - 1};
        parts.push_back(cudf::drop_nulls(all, keyColumn, gpu::stream()));
    }
    if (parts.size() == 1) {
        return output(std::move(parts[0]));
    }
    std::vector<cudf::table_view> views;
    for (const auto& p : parts) {
        views.push_back(p->view());
    }
    return output(cudf::concatenate(views, gpu::stream()));
}

// ---- GatherProperties ------------------------------------------------------------------------

GatherProperties::GatherProperties(OperatorPtr child, std::string idColumn,
    std::vector<table_id_t> tables, std::vector<ScanColumn> columns)
    : PhysicalOperator(children(std::move(child))), idColumn_(std::move(idColumn)),
      tables_(std::move(tables)), columns_(std::move(columns)) {
    schema_ = this->child().schema();
    schema_.require(idColumn_);
    for (const auto& c : columns_) {
        if (c.perTable.size() != tables_.size()) {
            throw InternalException("gather column " + c.name + " does not name a property per table");
        }
        schema_.add(c.name, c.type);
    }
}

std::string GatherProperties::details() const {
    std::string s = idColumn_ + ":";
    for (size_t i = 0; i < columns_.size(); i++) {
        s += (i ? ", " : " ") + columns_[i].name;
    }
    return s;
}

OperatorPtr GatherProperties::clonePipeline() const {
    return std::make_unique<GatherProperties>(child().clonePipeline(), idColumn_, tables_, columns_);
}

void GatherProperties::openImpl(ExecContext& ctx) {
    PhysicalOperator::openImpl(ctx);
    gatheredFrom_.reset();
    gathered_.reset();
}

void GatherProperties::closeImpl() {
    gatheredFrom_.reset();
    gathered_.reset();
    PhysicalOperator::closeImpl();
}

std::vector<std::unique_ptr<cudf::column>> GatherProperties::gatherColumns(const GraphReader& reader,
    const cudf::column_view& ids) {
    const auto n = ids.size();
    std::vector<std::unique_ptr<cudf::column>> gathered(columns_.size());
    std::unique_ptr<cudf::column> tableIds;
    if (tables_.size() > 1) {
        tableIds = tableIdsOf(ids);
    }
    for (size_t t = 0; t < tables_.size(); t++) {
        std::vector<property_id_t> props;
        std::vector<size_t> which;
        for (size_t c = 0; c < columns_.size(); c++) {
            if (columns_[c].perTable[t] != catalog::INVALID_PROPERTY_ID) {
                props.push_back(columns_[c].perTable[t]);
                which.push_back(c);
            }
        }
        if (props.empty()) {
            continue;
        }
        if (tables_.size() == 1) {
            auto part = reader.gather(tables_[t], ids, props).table->release();
            for (size_t i = 0; i < which.size(); i++) {
                gathered[which[i]] = std::move(part[i]);
            }
            continue;
        }
        // Rows of this table only: other rows gather a NULL position.
        cudf::numeric_scalar<int64_t> tid(tables_[t], true, gpu::stream());
        auto mask = cudf::binary_operation(tableIds->view(), tid, cudf::binary_operator::EQUAL,
            cudf::data_type{cudf::type_id::BOOL8}, gpu::stream());
        cudf::numeric_scalar<int64_t> nullId(0, false, gpu::stream());
        auto rows = cudf::copy_if_else(ids, nullId, mask->view(), gpu::stream());
        auto part = reader.gather(tables_[t], rows->view(), props).table->release();
        for (size_t i = 0; i < which.size(); i++) {
            auto c = which[i];
            part[i] = asColumnType(reader, tables_[t], columns_[c].perTable[t], std::move(part[i]), columns_[c].type);
            if (!gathered[c]) {
                gathered[c] = std::move(part[i]);
            } else {
                gathered[c] = cudf::copy_if_else(part[i]->view(), gathered[c]->view(), mask->view(),
                    gpu::stream());
            }
        }
    }
    for (size_t c = 0; c < columns_.size(); c++) {
        if (!gathered[c]) {
            gathered[c] = nullColumn(columns_[c].type, n);
        }
    }
    return gathered;
}

std::optional<Chunk> GatherProperties::nextImpl(ExecContext& ctx) {
    auto chunk = child().next(ctx);
    if (!chunk) {
        return std::nullopt;
    }
    auto ids = chunk->table->view().column(columnIndex(*chunk, idColumn_));
    auto gathered = gatherColumns(readerOf(ctx), ids);
    auto columns = chunk->table->release();
    for (auto& c : gathered) {
        columns.push_back(std::move(c));
    }
    return output(std::make_unique<cudf::table>(std::move(columns)));
}

std::optional<FactorizedChunk> GatherProperties::nextFactorizedImpl(ExecContext& ctx) {
    auto chunk = pullFactorized(0, ctx);
    if (!chunk) {
        return std::nullopt;
    }
    auto [l, c] = chunk->find(idColumn_);
    if (l < 0) {
        throw InternalException("gather reads column " + idColumn_ + ", which is not in the input");
    }
    const bool lastLevel = l == chunk->numLevels() - 1;
    if (!lastLevel && gatheredFrom_ == chunk->levelPtr(l)) {
        chunk->replaceLevel(l, gathered_);
        return chunk;
    }
    auto& level = chunk->level(l);
    level.ensureFilled();
    auto ids = level.columns[static_cast<size_t>(c)].data;
    auto gathered = gatherColumns(readerOf(ctx), ids->view());
    // A level below the last may be shared with other pieces, which then reuse this version.
    auto target = lastLevel ? chunk->levelPtr(l) : std::make_shared<FactorLevel>(level);
    for (size_t i = 0; i < gathered.size(); i++) {
        target->columns.push_back({columns_[i].name, columns_[i].type,
            std::shared_ptr<cudf::column>(std::move(gathered[i]))});
    }
    if (!lastLevel) {
        gatheredFrom_ = chunk->levelPtr(l);
        gathered_ = target;
        chunk->replaceLevel(l, target);
    }
    return chunk;
}

} // namespace creekdb::processor
