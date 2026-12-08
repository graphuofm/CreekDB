#include "storage/temporal_timezone.h"

#include <algorithm>
#include <chrono>
#include <map>
#include <mutex>

#include <cudf/copying.hpp>
#include <cudf/replace.hpp>
#include <cudf/scalar/scalar.hpp>
#include <cudf/strings/contains.hpp>
#include <cudf/strings/regex/regex_program.hpp>
#include <cudf/strings/strings_column_view.hpp>
#include <rmm/device_uvector.hpp>
#include <rmm/exec_policy.hpp>
#include <thrust/for_each.h>
#include <thrust/iterator/counting_iterator.h>

#include "common/gpu.h"
#include "creekdb/exception.h"

namespace creekdb::storage {

namespace {

thread_local const TimeZone* currentZone = nullptr;

int64_t unitsPerSecond(cudf::type_id id) {
    switch (id) {
    case cudf::type_id::TIMESTAMP_SECONDS: return 1;
    case cudf::type_id::TIMESTAMP_MILLISECONDS: return 1000;
    case cudf::type_id::TIMESTAMP_MICROSECONDS: return 1000000;
    case cudf::type_id::TIMESTAMP_NANOSECONDS: return 1000000000;
    default: throw InternalException("Time zone conversion of a column that is not a timestamp.");
    }
}

// The index of the offset in force at second s: the number of transitions at or before it.
__host__ __device__ inline int64_t offsetIndex(const int64_t* transitions, int64_t count, int64_t s) {
    int64_t lo = 0, hi = count;
    while (lo < hi) {
        const int64_t mid = lo + (hi - lo) / 2;
        if (transitions[mid] <= s) {
            lo = mid + 1;
        } else {
            hi = mid;
        }
    }
    return lo;
}

__host__ __device__ inline int64_t floorDiv(int64_t a, int64_t b) {
    const int64_t q = a / b;
    return (a % b != 0 && (a < 0) != (b < 0)) ? q - 1 : q;
}

std::unique_ptr<cudf::column> convert(const cudf::column_view& times, const std::vector<int64_t>& transitions,
    const std::vector<int32_t>& offsets, bool toLocal) {
    auto out = std::make_unique<cudf::column>(times, gpu::stream(), gpu::memoryResource());
    const int64_t units = unitsPerSecond(times.type().id());
    rmm::device_uvector<int64_t> at(transitions.size(), gpu::stream(), gpu::memoryResource());
    rmm::device_uvector<int32_t> off(offsets.size(), gpu::stream(), gpu::memoryResource());
    if (!transitions.empty()) {
        GG_CUDA_CHECK(cudaMemcpyAsync(at.data(), transitions.data(), transitions.size() * sizeof(int64_t),
            cudaMemcpyHostToDevice, gpu::stream().get()));
    }
    GG_CUDA_CHECK(cudaMemcpyAsync(off.data(), offsets.data(), offsets.size() * sizeof(int32_t),
        cudaMemcpyHostToDevice, gpu::stream().get()));
    auto mv = out->mutable_view();
    int64_t* d = mv.data<int64_t>();
    const int64_t* a = at.data();
    const int32_t* o = off.data();
    const int64_t count = static_cast<int64_t>(transitions.size());
    thrust::for_each_n(rmm::exec_policy(cudf::get_default_stream()), thrust::counting_iterator<cudf::size_type>(0), times.size(),
        [=] __device__(cudf::size_type i) {
            const int64_t v = d[i];
            const int64_t s = floorDiv(v, units);
            if (toLocal) {
                d[i] = v + o[offsetIndex(a, count, s)] * units;
            } else {
                // Offsets o[k] are in force for UTC in [a[k-1], a[k]); the offset for a local time
                // L is a k with offsetIndex(L - o[k]) == k. A fold (clocks set back) has two such k,
                // a gap (clocks set forward) none: V12 takes the pre-transition offset in both cases,
                // the smaller k (W3). L itself is within a day of the UTC instant, so the answer is
                // within a couple of transitions of offsetIndex(L).
                const int64_t guess = offsetIndex(a, count, s);
                const int64_t lo = guess >= 2 ? guess - 2 : 0;
                const int64_t hi = guess + 2 < count ? guess + 2 : count;
                int64_t consistent = -1, preGap = -1;
                for (int64_t k = lo; k <= hi; ++k) {
                    const int64_t at = offsetIndex(a, count, s - o[k]);
                    if (at == k) {
                        consistent = k;
                        break; // the smallest consistent k: pre-transition in a fold
                    }
                    // L is past transition k by the old offset but not yet by the new one: a gap.
                    if (at == k + 1 && k + 1 <= count && preGap < 0 && offsetIndex(a, count, s - o[k + 1]) == k) {
                        preGap = k;
                    }
                }
                const int64_t k = consistent >= 0 ? consistent : preGap >= 0 ? preGap : guess;
                d[i] = v - o[k] * units;
            }
        });
    gpu::stream().sync();
    return out;
}

// '+08:00', '-5', '+0530', '+5:30': seconds east of UTC. Throws for an offset that has the form but
// is out of range (M13).
bool parseFixedOffset(const std::string& name, int32_t& seconds) {
    if (name.size() < 2 || (name[0] != '+' && name[0] != '-')) {
        return false;
    }
    int hh = 0, mm = 0;
    std::string h, m;
    bool colon = false;
    for (size_t p = 1; p < name.size(); p++) {
        if (name[p] == ':') {
            if (colon) {
                return false;
            }
            colon = true;
            continue;
        }
        if (name[p] < '0' || name[p] > '9') {
            return false;
        }
        (colon ? m : h) += name[p];
    }
    if (!colon && h.size() == 4) { // +0530
        m = h.substr(2);
        h = h.substr(0, 2);
    } else if (!colon && h.size() == 3) { // +530
        m = h.substr(1);
        h = h.substr(0, 1);
    }
    if (h.empty() || h.size() > 2 || (colon && m.size() != 2) || m.size() > 2) {
        return false;
    }
    hh = std::stoi(h);
    mm = m.empty() ? 0 : std::stoi(m);
    if (hh > 14 || mm > 59) {
        throw BinderException("Time zone offset " + name + " is out of range (-14:00 to +14:00).");
    }
    seconds = (hh * 3600 + mm * 60) * (name[0] == '-' ? -1 : 1);
    return true;
}

} // namespace

TimeZone::TimeZone(std::string name, std::vector<int64_t> transitions, std::vector<int32_t> offsets)
    : name_(std::move(name)), transitions_(std::move(transitions)), offsets_(std::move(offsets)) {}

int32_t TimeZone::offsetAt(int64_t utcSeconds) const {
    return offsets_[static_cast<size_t>(offsetIndex(transitions_.data(), static_cast<int64_t>(transitions_.size()), utcSeconds))];
}

std::unique_ptr<cudf::column> TimeZone::utcToLocal(const cudf::column_view& times) const {
    return convert(times, transitions_, offsets_, true);
}

std::unique_ptr<cudf::column> TimeZone::localToUtc(const cudf::column_view& times) const {
    return convert(times, transitions_, offsets_, false);
}

std::shared_ptr<const TimeZone> findTimeZone(const std::string& name) {
    if (name.empty() || name == "UTC" || name == "utc" || name == "Etc/UTC" || name == "Z" || name == "z") {
        return nullptr;
    }
    static std::mutex mutex;
    static std::map<std::string, std::shared_ptr<const TimeZone>> cache;
    std::lock_guard lock(mutex);
    auto it = cache.find(name);
    if (it != cache.end()) {
        return it->second;
    }
    std::shared_ptr<const TimeZone> zone;
    int32_t fixed = 0;
    if (parseFixedOffset(name, fixed)) {
        zone = std::make_shared<TimeZone>(name, std::vector<int64_t>{}, std::vector<int32_t>{fixed});
    } else {
        using namespace std::chrono;
        const time_zone* tz = nullptr;
        try {
            tz = locate_zone(name);
        } catch (const std::exception&) {
            throw BinderException("Unknown time zone " + name + ".");
        }
        // The whole table, 1800 to 2200: a few hundred transitions; the kernels binary search it.
        std::vector<int64_t> at;
        std::vector<int32_t> off;
        sys_seconds t = sys_days(year(1800) / January / 1);
        const sys_seconds end = sys_days(year(2200) / January / 1);
        auto info = tz->get_info(t);
        off.push_back(static_cast<int32_t>(info.offset.count()));
        while (info.end < end) {
            t = info.end;
            info = tz->get_info(t);
            at.push_back(t.time_since_epoch().count());
            off.push_back(static_cast<int32_t>(info.offset.count()));
        }
        zone = std::make_shared<TimeZone>(name, std::move(at), std::move(off));
    }
    cache[name] = zone;
    return zone;
}

const TimeZone* sessionTimeZone() {
    return currentZone;
}

SessionTimeZoneScope::SessionTimeZoneScope(const TimeZone* zone) : saved_(currentZone) {
    currentZone = zone;
}

SessionTimeZoneScope::~SessionTimeZoneScope() {
    currentZone = saved_;
}

std::unique_ptr<cudf::column> applySessionZone(std::unique_ptr<cudf::column> parsed, const cudf::column_view& text) {
    const auto* zone = sessionTimeZone();
    if (!zone || parsed->size() == 0) {
        return parsed;
    }
    // A date, then anything, ending in Z or a +hh[:mm] offset: the text fixed its own instant.
    auto regex = cudf::strings::regex_program::create(
        "^\\s*-?[0-9]+-[0-9]+-[0-9]+.*([Zz]|[+-][0-9]+(:[0-9]+)?)\\s*$");
    auto explicitZone = cudf::strings::contains_re(cudf::strings_column_view(text), *regex, gpu::stream(),
        gpu::memoryResource());
    auto local = zone->localToUtc(parsed->view());
    // A NULL text parses to NULL either way.
    cudf::numeric_scalar<bool> no(false, true, gpu::stream(), gpu::memoryResource());
    auto mask = cudf::replace_nulls(explicitZone->view(), no, gpu::stream(), gpu::memoryResource());
    return cudf::copy_if_else(parsed->view(), local->view(), mask->view(), gpu::stream(), gpu::memoryResource());
}

} // namespace creekdb::storage
