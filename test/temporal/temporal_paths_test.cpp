// Temporal variable-length patterns (guide/10 TP-01): every path of minHops..maxHops edges under a
// time rule with WALK / TRAIL / ACYCLIC semantics, against R1's walk enumeration.
#include <random>
#include <set>

#include <cudf/lists/lists_column_view.hpp>

#include "creekdb/exception.h"
#include "gpu_test_util.h"
#include "temporal/queries.h"
#include "temporal/temporal_paths.h"
#include "temporal_test_util.h"

using namespace creekdb;
using namespace creekdb::temporal;
using namespace creekdb::temporal::testing;
namespace ref = creekdb::temporal::reference;

namespace {

class TemporalPathEnumerationTest : public GpuTest {};

using PathKey = std::tuple<int64_t, std::vector<int64_t>, std::vector<int64_t>, std::vector<int64_t>>;

std::vector<int64_t> asI64(cudf::column_view c) {
    if (c.type().id() == cudf::type_id::INT32) {
        auto h = toHost(c.data<int32_t>(), c.size());
        return std::vector<int64_t>(h.begin(), h.end());
    }
    return toHost(c.data<int64_t>(), c.size());
}

std::vector<std::vector<int64_t>> lists(cudf::column_view c) {
    cudf::lists_column_view lv(c);
    auto off = toHost(lv.offsets().data<int32_t>(), c.size() + 1);
    auto child = asI64(lv.child());
    std::vector<std::vector<int64_t>> out(c.size());
    for (cudf::size_type i = 0; i < c.size(); ++i) {
        out[i].assign(child.begin() + off[i], child.begin() + off[i + 1]);
    }
    return out;
}

std::multiset<PathKey> gpuPaths(const TableResult& r) {
    auto q = asI64(r.table->view().column(0));
    auto node = asI64(r.table->view().column(1));
    auto hops = asI64(r.table->view().column(3));
    auto nodes = lists(r.table->view().column(4));
    auto rels = lists(r.table->view().column(5));
    auto times = lists(r.table->view().column(6));
    std::multiset<PathKey> out;
    for (size_t i = 0; i < q.size(); ++i) {
        EXPECT_EQ(nodes[i].back(), node[i]);
        EXPECT_EQ(static_cast<int64_t>(rels[i].size()), hops[i]);
        out.insert({q[i], nodes[i], rels[i], times[i]});
    }
    return out;
}

} // namespace

TEST_F(TemporalPathEnumerationTest, MatchesR1) {
    std::mt19937_64 rng(77);
    for (int iter = 0; iter < 80; ++iter) {
        auto hg = randomGraph(rng, 8, 25, 10);
        auto g = deviceGraph(hg);
        SeedTable s;
        std::vector<int64_t> dl;
        for (int q = 0; q < 4; ++q) {
            s.add(static_cast<int32_t>(rng() % hg.numVertices), static_cast<int64_t>(rng() % 10) - 1);
            dl.push_back(s.tau[q] + 4 + static_cast<int64_t>(rng() % 8));
        }
        s.setParam("deadline", dl);
        s.setParamAll("delta", 3);
        auto ds = uploadSeeds(s, hg.numVertices);
        const TimeRule rules[] = {TimeRule::FWD, TimeRule::DEADLINE, TimeRule::WAIT, TimeRule::BWD};
        const TimeRule rule = rules[iter % 4];
        const auto dir = rng() % 2 ? PathDirection::OUT : PathDirection::IN;
        const bool strict = rng() % 3 != 0;
        const int32_t minHops = static_cast<int32_t>(rng() % 2);
        const int32_t maxHops = minHops + 1 + static_cast<int32_t>(rng() % 3);
        for (auto sem : {PathSemantics::WALK, PathSemantics::TRAIL, PathSemantics::ACYCLIC}) {
            std::multiset<PathKey> expect;
            for (int32_t q = 0; q < 4; ++q) {
                const int64_t param = rule == TimeRule::DEADLINE ? dl[q] : 3;
                ref::enumerateWalks(hg, ref::PathRule{rule, strict, param, dir}, ref::Seed{s.v[q], s.tau[q]},
                    maxHops, [&](const ref::Walk& w) {
                        if (w.hops() < minHops) {
                            return;
                        }
                        std::vector<int64_t> nodes, rels, times;
                        std::set<int64_t> seenV, seenE;
                        bool ok = true;
                        for (auto& st : w.states) {
                            nodes.push_back(st.v);
                            ok = ok && (sem != PathSemantics::ACYCLIC || seenV.insert(st.v).second);
                        }
                        for (auto& e : w.edges) {
                            rels.push_back(e.eid);
                            times.push_back(e.t);
                            ok = ok && (sem != PathSemantics::TRAIL || seenE.insert(e.eid).second);
                        }
                        if (ok) {
                            expect.insert({q, nodes, rels, times});
                        }
                    });
            }
            auto r = temporalPaths(g, ds, queryStep(rule, dir, strict), minHops, maxHops, sem);
            ASSERT_EQ(gpuPaths(r), expect) << "graph " << iter << " semantics " << int(sem);
        }
    }
}

// G0: the 1..3-hop time-respecting paths from (0, 0) are the QY-08 example's eight paths.
TEST_F(TemporalPathEnumerationTest, G0Example) {
    auto g = deviceGraph(ref::fixtureG0());
    auto r = temporalPaths(g, uploadSeeds(oneSeed(0, 0), 5), queryStep(TimeRule::FWD, PathDirection::OUT),
        1, 3, PathSemantics::WALK);
    EXPECT_EQ(r.table->num_rows(), 9); // 1 + 1 + 2 + 2 + 3 paths ending at v0..v4
    auto acyclic = temporalPaths(g, uploadSeeds(oneSeed(0, 0), 5), queryStep(TimeRule::FWD, PathDirection::OUT),
        1, 3, PathSemantics::ACYCLIC);
    EXPECT_EQ(acyclic.table->num_rows(), 8); // 0->1->3->0 revisits v0
    EXPECT_THROW(temporalPaths(g, uploadSeeds(oneSeed(0, 0), 5), queryStep(TimeRule::FWD, PathDirection::OUT),
                     1, 3, PathSemantics::WALK, 4),
        RuntimeException);
}
