#pragma once

#include <cstdint>
#include <memory>
#include <string>
#include <vector>

#include <cudf/column/column.hpp>
#include <cudf/column/column_view.hpp>

// Session time zones (guide/10 TD-10): times are always stored as UTC; a zone only changes how text
// is parsed (no explicit offset: local time) and how results are shown. Host side for the display,
// GPU kernels for columns.
namespace creekdb::storage {

class TimeZone {
public:
    TimeZone(std::string name, std::vector<int64_t> transitions, std::vector<int32_t> offsets);

    const std::string& name() const { return name_; }
    // Seconds east of UTC at this UTC second.
    int32_t offsetAt(int64_t utcSeconds) const;
    // Fixed-width timestamp columns (seconds .. nanoseconds), same type out. Times in a gap or fold of
    // the local clock take the offset valid just before the transition.
    std::unique_ptr<cudf::column> utcToLocal(const cudf::column_view& times) const;
    std::unique_ptr<cudf::column> localToUtc(const cudf::column_view& times) const;

private:
    std::string name_;
    std::vector<int64_t> transitions_; // UTC seconds, ascending: offsets_[i + 1] starts there
    std::vector<int32_t> offsets_;
};

// nullptr for UTC. Takes IANA names ('Asia/Shanghai') and fixed offsets ('+08:00'). Throws
// BinderException for anything else.
std::shared_ptr<const TimeZone> findTimeZone(const std::string& name);

// The session zone of the statement running on this thread (set by the connection); nullptr = UTC.
const TimeZone* sessionTimeZone();
class SessionTimeZoneScope {
public:
    explicit SessionTimeZoneScope(const TimeZone* zone);
    ~SessionTimeZoneScope();
    SessionTimeZoneScope(const SessionTimeZoneScope&) = delete;
    SessionTimeZoneScope& operator=(const SessionTimeZoneScope&) = delete;

private:
    const TimeZone* saved_;
};

// `parsed` holds the timestamps parsed from `text` as if UTC: rows without an explicit offset are
// moved from the session zone to UTC. Without a session zone it comes back as it is.
std::unique_ptr<cudf::column> applySessionZone(std::unique_ptr<cudf::column> parsed, const cudf::column_view& text);

} // namespace creekdb::storage
