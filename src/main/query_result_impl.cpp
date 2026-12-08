#include "main/query_result_impl.h"
#include "common/fast_column.h"

#include "c_api/arrow_export.h"
#include "common/datetime.h"
#include "common/gpu.h"
#include "storage/temporal_timezone.h"

#include <cudf/copying.hpp>

#include "creekdb/exception.h"
#include "processor/chunk_util.h"
#include "processor/table_function.h"

namespace creekdb {

namespace main {

std::unique_ptr<QueryResultImpl> QueryResultImpl::failure(std::string message) {
    auto r = std::make_unique<QueryResultImpl>();
    r->success = false;
    r->errorMessage = std::move(message);
    return r;
}

std::unique_ptr<QueryResultImpl> QueryResultImpl::fromChunk(Chunk chunk) {
    auto r = std::make_unique<QueryResultImpl>();
    r->names = std::move(chunk.names);
    r->types = std::move(chunk.types);
    r->device = std::move(chunk.table);
    return r;
}

uint64_t QueryResultImpl::numRows() const {
    if (released_) {
        return 0;
    }
    if (!device && hostRows_) {
        return *hostRows_;
    }
    return device ? static_cast<uint64_t>(device->num_rows()) : 0;
}

void QueryResultImpl::setHostColumns(std::vector<std::vector<Value>> columns) {
    hostRows_ = columns.empty() ? 0 : columns[0].size();
    hostColumns_ = std::move(columns);
    device.reset();
    host_.clear();
}

const std::unique_ptr<cudf::table>& QueryResultImpl::deviceTable() {
    if (!device && hostRows_ && !released_) {
        processor::Schema schema;
        for (size_t c = 0; c < names.size(); c++) {
            schema.add(names[c], types[c]);
        }
        std::vector<std::vector<Value>> rows(*hostRows_);
        for (uint64_t r = 0; r < *hostRows_; r++) {
            for (size_t c = 0; c < names.size(); c++) {
                rows[r].push_back(hostColumns_[c][r]);
            }
        }
        device = processor::chunkFromRows(schema, rows).table;
        hostRows_.reset();
        hostColumns_.clear();
    }
    return device;
}

namespace {

// The text of a time in a zone: local wall clock, TIMESTAMP_TZ with its offset.
void showInZone(Value& v, const storage::TimeZone& zone) {
    if (v.isNull()) {
        return;
    }
    const auto id = v.type().id();
    if (!v.children().empty()) {
        auto children = v.children();
        for (auto& c : children) {
            showInZone(c, zone);
        }
        v = Value::nested(v.type(), std::move(children));
        return;
    }
    int64_t perSecond = 0;
    switch (id) {
    case TypeID::TIMESTAMP:
    case TypeID::TIMESTAMP_TZ: perSecond = 1000000; break;
    case TypeID::TIMESTAMP_SEC: perSecond = 1; break;
    case TypeID::TIMESTAMP_MS: perSecond = 1000; break;
    case TypeID::TIMESTAMP_NS: perSecond = 1000000000; break;
    default: return;
    }
    const int64_t units = v.get<int64_t>();
    int64_t seconds = units / perSecond;
    if (units % perSecond != 0 && units < 0) {
        seconds--;
    }
    if (units == INT64_MIN || units == INT64_MAX) {
        return; // the infinities of a period
    }
    const int32_t offset = zone.offsetAt(seconds);
    const int64_t local = units + offset * perSecond;
    std::string text = id == TypeID::TIMESTAMP_NS ? datetime::formatTimestampNanos(local)
                                                  : datetime::formatTimestamp(local * (1000000 / perSecond));
    if (id == TypeID::TIMESTAMP_TZ) {
        const int32_t a = offset < 0 ? -offset : offset;
        char buffer[16];
        std::snprintf(buffer, sizeof(buffer), "%c%02d", offset < 0 ? '-' : '+', a / 3600);
        text += buffer;
        if (a % 3600 != 0) {
            std::snprintf(buffer, sizeof(buffer), ":%02d", (a % 3600) / 60);
            text += buffer;
        }
    }
    v.setDisplayText(std::move(text));
}

} // namespace

const std::vector<Value>& QueryResultImpl::hostBlock(uint64_t column, uint64_t block) const {
    auto key = std::make_pair(column, block);
    auto it = host_.find(key);
    if (it != host_.end()) {
        return it->second;
    }
    if (!device && hostRows_) {
        const auto begin = block * HOST_BLOCK_ROWS;
        const auto end = std::min<uint64_t>(*hostRows_, (block + 1) * HOST_BLOCK_ROWS);
        std::vector<Value> values(hostColumns_[column].begin() + static_cast<long>(begin),
            hostColumns_[column].begin() + static_cast<long>(end));
        if (displayZone) {
            for (auto& v : values) {
                showInZone(v, *displayZone); // tstorage hook (TD-10)
            }
        }
        return host_[key] = std::move(values);
    }
    // EE-35: rows still on the device are gone with a lost context; the reader gets that reason, not the error of
    // the copy that found out. Blocks already copied (above) stay readable.
    if (gpu::contextLost()) {
        throw RuntimeException(gpu::contextLostReason());
    }
    std::vector<Value> values;
    try {
        gpu::bindThread(); // a result can be read on another thread than the one that ran the query
        const auto n = static_cast<cudf::size_type>(numRows());
        const auto begin = static_cast<cudf::size_type>(block * HOST_BLOCK_ROWS);
        const auto end = static_cast<cudf::size_type>(std::min<uint64_t>(n, (block + 1) * HOST_BLOCK_ROWS));
        // cudf::slice counts the nulls of its slices: kernels and a wait for nothing when all rows are read.
        const auto whole = device->view().column(static_cast<cudf::size_type>(column));
        values = processor::copyColumnToHost(begin == 0 && end == n ? whole : cudf::slice(whole, {begin, end})[0], types[column]);
    } catch (const std::exception& e) {
        if (gpu::checkContext()) {
            throw RuntimeException(gpu::contextLostReason() + " " + e.what());
        }
        throw;
    }
    if (displayZone) {
        for (auto& v : values) {
            showInZone(v, *displayZone); // tstorage hook (TD-10)
        }
    }
    return host_[key] = std::move(values);
}

const Value& QueryResultImpl::value(uint64_t row, uint64_t column) const {
    if (column >= names.size() || row >= numRows()) {
        throw RuntimeException("Result has no value at row " + std::to_string(row) + ", column " +
                               std::to_string(column) + ".");
    }
    return hostBlock(column, row / HOST_BLOCK_ROWS)[row % HOST_BLOCK_ROWS];
}

std::string QueryResultImpl::toString() const {
    if (!success) {
        return errorMessage;
    }
    std::string s;
    const auto rows = numRows();
    for (uint64_t r = 0; r < rows; r++) {
        if (r) {
            s += '\n';
        }
        for (size_t c = 0; c < names.size(); c++) {
            if (c) {
                s += '|';
            }
            s += value(r, c).toString();
        }
    }
    return s;
}

const std::unique_ptr<cudf::table>& QueryResultImpl::exportTable() {
    deviceTable();
    if (device && !scrubbed_) {
        auto columns = device->release();
        for (auto& c : columns) {
            c = gpu::zeroUnderNulls(std::move(c));
        }
        device = std::make_unique<cudf::table>(std::move(columns));
        scrubbed_ = true;
    }
    return device;
}

std::unique_ptr<cudf::table> QueryResultImpl::releaseDevice() {
    deviceTable();
    host_.clear();
    released_ = true;
    return std::move(device);
}

} // namespace main

QueryResult::QueryResult(std::unique_ptr<main::QueryResultImpl> impl) : impl_(std::move(impl)) {}
QueryResult::~QueryResult() = default;

bool QueryResult::isSuccess() const {
    return impl_->success;
}
const std::string& QueryResult::getErrorMessage() const {
    return impl_->errorMessage;
}
uint64_t QueryResult::getNumRows() const {
    return impl_->numRows();
}
uint64_t QueryResult::getNumColumns() const {
    return impl_->names.size();
}
const std::vector<std::string>& QueryResult::getColumnNames() const {
    return impl_->names;
}
const std::vector<LogicalType>& QueryResult::getColumnTypes() const {
    return impl_->types;
}
Value QueryResult::getValue(uint64_t row, uint64_t column) const {
    return impl_->value(row, column);
}
std::string QueryResult::toString() const {
    return impl_->toString();
}
std::unique_ptr<cudf::table> QueryResult::releaseDeviceTable() {
    impl_->exportTable(); // G-10: nothing of another query under the NULLs
    return impl_->releaseDevice();
}
void QueryResult::releaseArrowDevice(ArrowSchema* outSchema, ArrowDeviceArray* outArray) {
    capi::exportArrowDevice(*this, outSchema, outArray);
}
const std::map<int64_t, std::string>& QueryResult::getBatchErrors() const {
    return impl_->batchErrors;
}
double QueryResult::getCompileTimeMs() const {
    return impl_->compileMs;
}
double QueryResult::getExecutionTimeMs() const {
    return impl_->executionMs;
}
QueryResult* QueryResult::getNextResult() const {
    return impl_->next.get();
}

} // namespace creekdb
