#pragma once

#include <cstdint>
#include <string>
#include <vector>

#include "temporal/period.h"

namespace creekdb::temporal::reference {

// A tiny in-memory valid-time property graph, used to check the snapshot-reducible semantics of
// spec 10 (principle 2) on the hand-checked examples before any engine code exists.
struct ValidTimeNode {
    std::string name;
    period_t valid;
};

struct ValidTimeRel {
    int32_t src;
    int32_t dst;
    period_t valid;
};

struct ValidTimeGraph {
    std::vector<ValidTimeNode> nodes;
    std::vector<ValidTimeRel> rels;

    bool nodeVisibleAt(int32_t node, int64_t t) const;
    // TD-05: a relationship is visible at t iff it and both endpoints are valid at t.
    bool relVisibleAt(int32_t rel, int64_t t) const;
    // Destinations of the relationships of src visible at t (AT VALID TIME t, TQ-01).
    std::vector<std::string> neighborsAt(int32_t src, int64_t t) const;
};

// One row of a step function: value holds on the period.
struct StepRow {
    period_t valid;
    int64_t value;
    bool operator==(const StepRow& o) const {
        return periodEquals(valid, o.valid) && value == o.value;
    }
};

// Merges adjacent rows with equal values (the default of SEQUENCED, TQ-07).
std::vector<StepRow> coalesceSteps(const std::vector<StepRow>& rows);

// SEQUENCED DURING window MATCH ()-[r]->() RETURN count(*) (TQ-08), two ways:
// pointwise follows the definition (TS-V02): cut the window at every change point, evaluate the
// snapshot count once per elementary interval, then coalesce;
// sweep is the GPU-oriented algorithm (TE-08): endpoint events sorted, +1/-1 prefix sum.
std::vector<StepRow> sequencedRelCountPointwise(const ValidTimeGraph& g, period_t window);
std::vector<StepRow> sequencedRelCountSweep(const ValidTimeGraph& g, period_t window);

// TEMPORAL_DIFF on relationships (TQ-11): 1 added, 0 persisted, -1 removed between snapshots t1
// and t2; relationships visible in neither snapshot are omitted.
struct DiffRow {
    int32_t rel;
    int32_t diff;
    bool operator==(const DiffRow&) const = default;
};
std::vector<DiffRow> temporalRelDiff(const ValidTimeGraph& g, int64_t t1, int64_t t2);

// Versions of one entity's property under SQL:2011 application-time semantics (TU-01 to TU-03).
struct Version {
    period_t valid;
    int64_t value;
    bool operator==(const Version& o) const {
        return periodEquals(valid, o.valid) && value == o.value;
    }
};

// SET ... FOR PORTION OF VALID TIME FROM portion.start TO portion.end: every version overlapping
// the portion is split, and only the overlapping part takes the new value. Versions are never
// merged automatically, even when neighbours end up with equal values.
std::vector<Version> updateForPortionOf(const std::vector<Version>& versions, period_t portion,
    int64_t value);
// DELETE ... FOR PORTION OF VALID TIME: removes only the overlapping parts.
std::vector<Version> deleteForPortionOf(const std::vector<Version>& versions, period_t portion);
// Value of the property at time t, or false if no version covers t.
bool valueAt(const std::vector<Version>& versions, int64_t t, int64_t& value);

} // namespace creekdb::temporal::reference
