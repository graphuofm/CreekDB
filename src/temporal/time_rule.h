#pragma once

#include <cstdint>

#include "common/gpu.h"

namespace creekdb::temporal {

// Time rules theta (spec 01 §3). Each step along an edge with time t from current time tau must
// satisfy theta_q(tau, t). The parameter is D for DEADLINE, delta for WAIT and W for BWD_WINDOW,
// and may differ per query. Non-strict mode turns "t > tau" into "t >= tau" and "t < tau" into
// "t <= tau".
enum class TimeRule : uint8_t {
    FWD = 0,
    DEADLINE = 1,
    WAIT = 2,
    BWD = 3,
    BWD_WINDOW = 4,
};

// OUT follows edges with src = v and moves to dst; IN follows edges with dst = v and moves to src.
enum class PathDirection : uint8_t {
    OUT = 0,
    IN = 1,
};

GG_HD bool isForwardRule(TimeRule rule) {
    return rule == TimeRule::FWD || rule == TimeRule::DEADLINE || rule == TimeRule::WAIT;
}

// Monotone rules allow keeping only the earliest (forward) or latest (backward) tau per (q, v)
// in the middle of an iteration (legality rule L2). WAIT and BWD_WINDOW are not monotone.
GG_HD bool isMonotoneRule(TimeRule rule) {
    return rule == TimeRule::FWD || rule == TimeRule::DEADLINE || rule == TimeRule::BWD;
}

// tau + delta and tau - W saturate at the int64 range (EC-08).
GG_HD int64_t saturatingAdd(int64_t a, int64_t b) {
    if (b > 0 && a > INT64_MAX - b) {
        return INT64_MAX;
    }
    if (b < 0 && a < INT64_MIN - b) {
        return INT64_MIN;
    }
    return a + b;
}

GG_HD int64_t saturatingSub(int64_t a, int64_t b) {
    if (b > 0 && a < INT64_MIN + b) {
        return INT64_MIN;
    }
    if (b < 0 && a > INT64_MAX + b) {
        return INT64_MAX;
    }
    return a - b;
}

// theta_q(tau, t), written exactly as the table in spec 01 §3.
GG_HD bool timeRuleAccepts(TimeRule rule, bool strict, int64_t param, int64_t tau, int64_t t) {
    switch (rule) {
    case TimeRule::FWD:
        return strict ? t > tau : t >= tau;
    case TimeRule::DEADLINE:
        return (strict ? t > tau : t >= tau) && t <= param;
    case TimeRule::WAIT:
        return (strict ? t > tau : t >= tau) && t <= saturatingAdd(tau, param);
    case TimeRule::BWD:
        return strict ? t < tau : t <= tau;
    case TimeRule::BWD_WINDOW:
        return (strict ? t < tau : t <= tau) && t >= saturatingSub(tau, param);
    }
    return false;
}

// For every rule the accepted edge times form one closed range [lo, hi], empty when lo > hi. A
// segment sorted by (t, eid) therefore answers theta with two binary searches (ST-T3).
struct TimeWindow {
    int64_t lo;
    int64_t hi;
};

GG_HD bool isEmptyWindow(TimeWindow w) {
    return w.lo > w.hi;
}

GG_HD TimeWindow timeRuleWindow(TimeRule rule, bool strict, int64_t param, int64_t tau) {
    constexpr TimeWindow empty{INT64_MAX, INT64_MIN};
    if (isForwardRule(rule)) {
        if (strict && tau == INT64_MAX) {
            return empty;
        }
        const int64_t lo = strict ? tau + 1 : tau;
        const int64_t hi = rule == TimeRule::FWD      ? INT64_MAX :
                           rule == TimeRule::DEADLINE ? param :
                                                        saturatingAdd(tau, param);
        return TimeWindow{lo, hi};
    }
    if (strict && tau == INT64_MIN) {
        return empty;
    }
    const int64_t hi = strict ? tau - 1 : tau;
    const int64_t lo = rule == TimeRule::BWD ? INT64_MIN : saturatingSub(tau, param);
    return TimeWindow{lo, hi};
}

} // namespace creekdb::temporal
