// Metamorphic properties of the GPU temporal queries (guide/06 TS-T03): seed permutation, time
// shift, adding edges, strict vs non-strict, k vs k + 1.
#include <map>
#include <numeric>
#include <random>

#include "gpu_test_util.h"
#include "temporal/table_functions.h"
#include "temporal_test_util.h"

using namespace creekdb;
using namespace creekdb::temporal;
using namespace creekdb::temporal::testing;
namespace ref = creekdb::temporal::reference;

namespace {

class TemporalMetamorphicTest : public GpuTest {};

// (q, node) -> (arrival, hops) of an arrival-shaped result; or (q, node) -> count.
std::map<std::pair<int64_t, int64_t>, std::pair<int64_t, int64_t>> byNode(const TableResult& r) {
    auto col = [&](int c) {
        auto v = r.table->view().column(c);
        std::vector<int64_t> out(v.size());
        if (v.type().id() == cudf::type_id::INT32) {
            auto h = toHost(v.data<int32_t>(), v.size());
            std::copy(h.begin(), h.end(), out.begin());
        } else {
            out = toHost(v.data<int64_t>(), v.size());
        }
        return out;
    };
    auto q = col(0), v = col(1), a = col(2);
    std::vector<int64_t> h(q.size(), 0);
    if (r.table->num_columns() > 3) {
        h = col(3);
    }
    std::map<std::pair<int64_t, int64_t>, std::pair<int64_t, int64_t>> m;
    for (size_t i = 0; i < q.size(); ++i) {
        m[{q[i], v[i]}] = {a[i], h[i]};
    }
    return m;
}

SeedTable seeds(std::mt19937_64& rng, int32_t n, int numQ, int64_t shift = 0) {
    SeedTable s;
    std::vector<int64_t> dl;
    for (int q = 0; q < numQ; ++q) {
        s.add(static_cast<int32_t>(rng() % n), static_cast<int64_t>(rng() % 22) - 1 + shift);
        dl.push_back(s.tau[q] + static_cast<int64_t>(rng() % 12));
    }
    s.setParam("deadline", dl);
    s.setParamAll("delta", 3);
    return s;
}

} // namespace

TEST_F(TemporalMetamorphicTest, Properties) {
    std::mt19937_64 rng(31);
    for (int iter = 0; iter < 60; ++iter) {
        auto hg = randomGraph(rng, 20, 60, 20);
        auto g = deviceGraph(hg);
        const int numQ = 12;
        auto s = seeds(rng, hg.numVertices, numQ);
        auto ds = uploadSeeds(s, hg.numVertices);
        const PathOptions dl{TimeRule::DEADLINE};
        auto base = byNode(tReach(g, ds, dl));

        // Seed permutation: query q becomes perm[q].
        std::vector<int> perm(numQ);
        std::iota(perm.begin(), perm.end(), 0);
        std::shuffle(perm.begin(), perm.end(), rng);
        SeedTable p;
        std::vector<int64_t> pdl(numQ), pdelta(numQ, 3);
        for (int q = 0; q < numQ; ++q) {
            p.add(0, 0);
        }
        for (int q = 0; q < numQ; ++q) {
            p.v[perm[q]] = s.v[q];
            p.tau[perm[q]] = s.tau[q];
            pdl[perm[q]] = s.params[0][q];
        }
        p.setParam("deadline", pdl);
        p.setParam("delta", pdelta);
        auto permuted = byNode(tReach(g, uploadSeeds(p, hg.numVertices), dl));
        std::map<std::pair<int64_t, int64_t>, std::pair<int64_t, int64_t>> back;
        for (auto& [k, v] : permuted) {
            const auto q = std::find(perm.begin(), perm.end(), k.first) - perm.begin();
            back[{q, k.second}] = v;
        }
        ASSERT_EQ(back, base);

        // Time shift: every edge, seed time and deadline + 1000 shifts arrivals by 1000.
        auto shifted = hg;
        for (auto& e : shifted.edges) {
            e.t += 1000;
        }
        SeedTable sh = s;
        for (auto& t : sh.tau) {
            t += 1000;
        }
        for (auto& d : sh.params[0]) {
            d += 1000;
        }
        auto gs = deviceGraph(shifted);
        auto shiftedResult = byNode(tReach(gs, uploadSeeds(sh, hg.numVertices), dl));
        ASSERT_EQ(shiftedResult.size(), base.size());
        for (auto& [k, v] : base) {
            ASSERT_EQ(shiftedResult.at(k).first, v.first + 1000);
            ASSERT_EQ(shiftedResult.at(k).second, v.second);
        }
        auto waitBase = byNode(tReachWait(g, ds, PathDirection::OUT));
        auto waitShifted = byNode(tReachWait(gs, uploadSeeds(sh, hg.numVertices), PathDirection::OUT));
        ASSERT_EQ(waitShifted.size(), waitBase.size());

        // Adding edges never removes a reachable vertex nor delays an earliest arrival, and never
        // lowers a path count.
        auto more = hg;
        for (int i = 0; i < 10; ++i) {
            more.edges.push_back({static_cast<int32_t>(rng() % hg.numVertices),
                static_cast<int32_t>(rng() % hg.numVertices), static_cast<int64_t>(rng() % 21),
                static_cast<int64_t>(more.edges.size()), 1.0});
        }
        auto gm = deviceGraph(more);
        auto bigger = byNode(tReach(gm, ds, dl));
        for (auto& [k, v] : base) {
            ASSERT_TRUE(bigger.contains(k));
            ASSERT_LE(bigger.at(k).first, v.first);
        }
        auto counts = byNode(tCountPaths(g, ds, 3));
        auto moreCounts = byNode(tCountPaths(gm, ds, 3));
        for (auto& [k, v] : counts) {
            ASSERT_GE(moreCounts.at(k).first, v.first);
        }

        // Strict is a subset of non-strict, never earlier.
        auto loose = byNode(tReach(g, ds, PathOptions{TimeRule::DEADLINE, PathDirection::OUT, false}));
        for (auto& [k, v] : base) {
            ASSERT_TRUE(loose.contains(k));
            ASSERT_LE(loose.at(k).first, v.first);
        }

        // k hops is a subset of k + 1 hops, never earlier.
        for (int k = 1; k <= 4; ++k) {
            auto a = byNode(tKHop(g, ds, k));
            auto b = byNode(tKHop(g, ds, k + 1));
            for (auto& [key, v] : a) {
                ASSERT_TRUE(b.contains(key));
                ASSERT_LE(b.at(key).first, v.first);
            }
        }
    }
}
