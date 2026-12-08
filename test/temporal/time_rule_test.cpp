#include <algorithm>
#include <vector>

#include <gtest/gtest.h>
#include "temporal/time_rule.h"

using namespace creekdb::temporal;

namespace {

const TimeRule ALL_RULES[] = {TimeRule::FWD, TimeRule::DEADLINE, TimeRule::WAIT, TimeRule::BWD,
    TimeRule::BWD_WINDOW};

// Boundary-heavy sample of int64 values.
std::vector<int64_t> probeValues() {
    std::vector<int64_t> v{INT64_MIN, INT64_MIN + 1, INT64_MIN + 2, -1000, -3, -2, -1, 0, 1, 2, 3,
        4, 5, 6, 7, 1000, INT64_MAX - 2, INT64_MAX - 1, INT64_MAX};
    return v;
}

} // namespace

// ST-T3 / TM-04: the closed window [lo, hi] accepts exactly the times theta accepts, for every
// rule, both strictness modes and boundary values of tau, t and the parameter (EC-07, EC-08,
// EC-13).
TEST(TemporalTimeRuleTest, WindowMatchesDefinition) {
    const auto values = probeValues();
    const std::vector<int64_t> params{0, 1, 3, 1000, INT64_MAX, INT64_MIN};
    for (auto rule : ALL_RULES) {
        for (bool strict : {true, false}) {
            for (auto param : params) {
                if ((rule == TimeRule::WAIT || rule == TimeRule::BWD_WINDOW) && param < 0) {
                    continue;
                }
                for (auto tau : values) {
                    const auto w = timeRuleWindow(rule, strict, param, tau);
                    for (auto t : values) {
                        const bool inWindow = !isEmptyWindow(w) && w.lo <= t && t <= w.hi;
                        ASSERT_EQ(inWindow, timeRuleAccepts(rule, strict, param, tau, t))
                            << "rule=" << int(rule) << " strict=" << strict
                            << " param=" << param << " tau=" << tau << " t=" << t;
                    }
                }
            }
        }
    }
}

// Spec 01 §3: a forward rule is monotone iff for tau1 <= tau2 the edges accepted at tau2 are a
// subset of those accepted at tau1 (backward rules: the mirror image). Checked by brute force
// against the classification used by the planner (rule L2).
TEST(TemporalTimeRuleTest, MonotoneClassification) {
    for (auto rule : ALL_RULES) {
        for (bool strict : {true, false}) {
            const int64_t param = rule == TimeRule::DEADLINE ? 6 : 3;
            bool monotone = true;
            for (int64_t tau1 = -2; tau1 <= 10; ++tau1) {
                for (int64_t tau2 = tau1; tau2 <= 10; ++tau2) {
                    const int64_t early = isForwardRule(rule) ? tau1 : tau2;
                    const int64_t late = isForwardRule(rule) ? tau2 : tau1;
                    for (int64_t t = -5; t <= 15; ++t) {
                        if (timeRuleAccepts(rule, strict, param, late, t) &&
                            !timeRuleAccepts(rule, strict, param, early, t)) {
                            monotone = false;
                        }
                    }
                }
            }
            EXPECT_EQ(monotone, isMonotoneRule(rule)) << "rule=" << int(rule);
        }
    }
}

TEST(TemporalTimeRuleTest, Saturation) {
    EXPECT_EQ(saturatingAdd(INT64_MAX - 1, 5), INT64_MAX);
    EXPECT_EQ(saturatingAdd(INT64_MIN + 1, -5), INT64_MIN);
    EXPECT_EQ(saturatingSub(INT64_MIN + 1, 5), INT64_MIN);
    EXPECT_EQ(saturatingSub(INT64_MAX - 1, -5), INT64_MAX);
    EXPECT_EQ(saturatingAdd(3, 4), 7);
    EXPECT_EQ(saturatingSub(3, 4), -1);
    // WAIT with tau + delta past INT64_MAX accepts everything after tau.
    EXPECT_TRUE(timeRuleAccepts(TimeRule::WAIT, true, INT64_MAX, 10, INT64_MAX));
    // EC-07: tau0 = INT64_MIN under FWD accepts every edge.
    EXPECT_TRUE(timeRuleAccepts(TimeRule::FWD, true, 0, INT64_MIN, INT64_MIN + 1));
    // EC-13: BWD with tau0 = INT64_MIN accepts nothing in strict mode.
    EXPECT_TRUE(isEmptyWindow(timeRuleWindow(TimeRule::BWD, true, 0, INT64_MIN)));
}
