#include "valid_time_model.h"

#include <algorithm>
#include <utility>

namespace creekdb::temporal::reference {

bool ValidTimeGraph::nodeVisibleAt(int32_t node, int64_t t) const {
    return periodContainsPoint(nodes[node].valid, t);
}

bool ValidTimeGraph::relVisibleAt(int32_t rel, int64_t t) const {
    const auto& r = rels[rel];
    return periodContainsPoint(r.valid, t) && nodeVisibleAt(r.src, t) && nodeVisibleAt(r.dst, t);
}

std::vector<std::string> ValidTimeGraph::neighborsAt(int32_t src, int64_t t) const {
    std::vector<std::string> result;
    for (int32_t i = 0; i < static_cast<int32_t>(rels.size()); ++i) {
        if (rels[i].src == src && relVisibleAt(i, t)) {
            result.push_back(nodes[rels[i].dst].name);
        }
    }
    std::sort(result.begin(), result.end());
    return result;
}

std::vector<StepRow> coalesceSteps(const std::vector<StepRow>& rows) {
    std::vector<StepRow> result;
    for (auto& row : rows) {
        if (!result.empty() && result.back().value == row.value &&
            result.back().valid.end == row.valid.start) {
            result.back().valid.end = row.valid.end;
        } else {
            result.push_back(row);
        }
    }
    return result;
}

std::vector<StepRow> sequencedRelCountPointwise(const ValidTimeGraph& g, period_t window) {
    std::vector<int64_t> cuts{window.start, window.end};
    auto addCut = [&](int64_t t) {
        if (window.start < t && t < window.end) {
            cuts.push_back(t);
        }
    };
    for (auto& n : g.nodes) {
        addCut(n.valid.start);
        addCut(n.valid.end);
    }
    for (auto& r : g.rels) {
        addCut(r.valid.start);
        addCut(r.valid.end);
    }
    std::sort(cuts.begin(), cuts.end());
    cuts.erase(std::unique(cuts.begin(), cuts.end()), cuts.end());
    std::vector<StepRow> rows;
    for (size_t i = 0; i + 1 < cuts.size(); ++i) {
        int64_t count = 0;
        for (int32_t r = 0; r < static_cast<int32_t>(g.rels.size()); ++r) {
            count += g.relVisibleAt(r, cuts[i]);
        }
        rows.push_back(StepRow{period_t{cuts[i], cuts[i + 1]}, count});
    }
    return coalesceSteps(rows);
}

std::vector<StepRow> sequencedRelCountSweep(const ValidTimeGraph& g, period_t window) {
    std::vector<std::pair<int64_t, int64_t>> events;
    for (auto& r : g.rels) {
        period_t effective = window;
        if (!periodIntersect(effective, r.valid, effective) ||
            !periodIntersect(effective, g.nodes[r.src].valid, effective) ||
            !periodIntersect(effective, g.nodes[r.dst].valid, effective)) {
            continue;
        }
        events.emplace_back(effective.start, +1);
        events.emplace_back(effective.end, -1);
    }
    std::sort(events.begin(), events.end());
    std::vector<StepRow> rows;
    int64_t value = 0;
    int64_t segmentStart = window.start;
    size_t i = 0;
    while (i < events.size()) {
        const int64_t t = events[i].first;
        if (t > segmentStart) {
            rows.push_back(StepRow{period_t{segmentStart, t}, value});
            segmentStart = t;
        }
        for (; i < events.size() && events[i].first == t; ++i) {
            value += events[i].second;
        }
    }
    if (segmentStart < window.end) {
        rows.push_back(StepRow{period_t{segmentStart, window.end}, value});
    }
    return coalesceSteps(rows);
}

std::vector<DiffRow> temporalRelDiff(const ValidTimeGraph& g, int64_t t1, int64_t t2) {
    std::vector<DiffRow> result;
    for (int32_t r = 0; r < static_cast<int32_t>(g.rels.size()); ++r) {
        const bool before = g.relVisibleAt(r, t1);
        const bool after = g.relVisibleAt(r, t2);
        if (before || after) {
            result.push_back(DiffRow{r, before && after ? 0 : (after ? 1 : -1)});
        }
    }
    return result;
}

namespace {

std::vector<Version> sortedByStart(std::vector<Version> versions) {
    std::sort(versions.begin(), versions.end(),
        [](const Version& a, const Version& b) { return a.valid.start < b.valid.start; });
    return versions;
}

} // namespace

std::vector<Version> updateForPortionOf(const std::vector<Version>& versions, period_t portion,
    int64_t value) {
    std::vector<Version> result;
    for (auto& v : versions) {
        period_t common{};
        if (!periodIntersect(v.valid, portion, common)) {
            result.push_back(v);
            continue;
        }
        period_t rest[2];
        const int n = periodMinus(v.valid, portion, rest);
        for (int i = 0; i < n; ++i) {
            result.push_back(Version{rest[i], v.value});
        }
        result.push_back(Version{common, value});
    }
    return sortedByStart(std::move(result));
}

std::vector<Version> deleteForPortionOf(const std::vector<Version>& versions, period_t portion) {
    std::vector<Version> result;
    for (auto& v : versions) {
        period_t rest[2];
        const int n = periodMinus(v.valid, portion, rest);
        for (int i = 0; i < n; ++i) {
            result.push_back(Version{rest[i], v.value});
        }
    }
    return sortedByStart(std::move(result));
}

bool valueAt(const std::vector<Version>& versions, int64_t t, int64_t& value) {
    for (auto& v : versions) {
        if (periodContainsPoint(v.valid, t)) {
            value = v.value;
            return true;
        }
    }
    return false;
}

} // namespace creekdb::temporal::reference
