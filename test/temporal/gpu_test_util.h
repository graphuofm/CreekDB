#pragma once

#include <cstdint>
#include <vector>

#include <gtest/gtest.h>
#include <rmm/device_uvector.hpp>

#include "common/gpu.h"
#include "reference/frontier_reference.h"
#include "reference/temporal_graph.h"
#include "temporal/frontier.h"
#include "temporal/tcsr.h"

namespace creekdb::temporal::testing {

// Every GPU test caps device memory at 1 GiB: the GPU is shared.
class GpuTest : public ::testing::Test {
protected:
    void SetUp() override { gpu::initialize(0, uint64_t{1} << 30); }
};

template<typename T>
rmm::device_uvector<T> toDevice(const std::vector<T>& host) {
    rmm::device_uvector<T> v(host.size(), gpu::stream(), gpu::memoryResource());
    if (!host.empty()) {
        GG_CUDA_CHECK(cudaMemcpyAsync(v.data(), host.data(), host.size() * sizeof(T),
            cudaMemcpyHostToDevice, gpu::stream().get()));
    }
    gpu::stream().sync();
    return v;
}

template<typename T>
std::vector<T> toHost(const T* device, size_t n) {
    std::vector<T> h(n);
    if (n) {
        GG_CUDA_CHECK(cudaMemcpyAsync(h.data(), device, n * sizeof(T), cudaMemcpyDeviceToHost,
            gpu::stream().get()));
    }
    gpu::stream().sync();
    return h;
}

template<typename T>
std::vector<T> toHost(const rmm::device_uvector<T>& d) {
    return toHost(d.data(), d.size());
}

template<typename F>
auto edgeColumn(const reference::TemporalGraph& g, F f) {
    std::vector<decltype(f(reference::TemporalEdge{}))> out;
    for (auto& e : g.edges) {
        out.push_back(f(e));
    }
    return out;
}

// Device edge list of a reference graph.
struct DeviceEdges {
    rmm::device_uvector<int32_t> src, dst;
    rmm::device_uvector<int64_t> ts, eid;
    rmm::device_uvector<float> w;

    explicit DeviceEdges(const reference::TemporalGraph& g)
        : src(toDevice(edgeColumn(g, [](const reference::TemporalEdge& e) { return e.src; }))),
          dst(toDevice(edgeColumn(g, [](const reference::TemporalEdge& e) { return e.dst; }))),
          ts(toDevice(edgeColumn(g, [](const reference::TemporalEdge& e) { return e.t; }))),
          eid(toDevice(edgeColumn(g, [](const reference::TemporalEdge& e) { return e.eid; }))),
          w(toDevice(edgeColumn(g,
              [](const reference::TemporalEdge& e) { return static_cast<float>(e.w); }))) {}

    TemporalEdgeListView view(bool weighted = false) const {
        return TemporalEdgeListView{src.data(), dst.data(), ts.data(), eid.data(),
            weighted ? w.data() : nullptr, static_cast<int64_t>(src.size())};
    }
};

inline TemporalGraph deviceGraph(const reference::TemporalGraph& g, bool weighted = false) {
    DeviceEdges e(g);
    return buildTemporalGraph(e.view(weighted), g.numVertices);
}

// Device frontier <-> reference rows.
inline std::vector<reference::FrontierRow> hostRows(const Frontier& f) {
    const auto l = f.layout();
    auto q = toHost(f.q), v = toHost(f.v), hop = toHost(f.hop);
    auto tau = toHost(f.tau), e = toHost(f.e);
    auto a = toHost(f.a), ptau = toHost(f.ptau);
    auto pv = toHost(f.pv);
    std::vector<std::vector<int64_t>> slots;
    for (int s = 0; s < NUM_SLOTS; ++s) {
        slots.push_back(toHost(f.slot[s]));
    }
    std::vector<reference::FrontierRow> rows(f.size());
    for (int64_t i = 0; i < f.size(); ++i) {
        auto& r = rows[i];
        r.q = q[i];
        r.v = v[i];
        r.tau = tau[i];
        r.hop = hop[i];
        r.e = e[i];
        r.a = l.annotation ? a[i] : 1;
        r.pv = l.parent ? pv[i] : -1;
        r.ptau = l.parent ? ptau[i] : 0;
        for (int s = 0; s < NUM_SLOTS; ++s) {
            r.slot[s] = ((l.slots >> s) & 1) ? slots[s][i] : 0;
        }
    }
    return rows;
}

inline Frontier deviceFrontier(const std::vector<reference::FrontierRow>& rows, FrontierLayout l) {
    Frontier f(static_cast<int64_t>(rows.size()), l);
    auto col = [&](auto get) {
        std::vector<decltype(get(rows[0]))> out;
        for (auto& r : rows) {
            out.push_back(get(r));
        }
        return toDevice(out);
    };
    using R = reference::FrontierRow;
    if (rows.empty()) {
        return f;
    }
    f.q = col([](const R& r) { return r.q; });
    f.v = col([](const R& r) { return r.v; });
    f.tau = col([](const R& r) { return r.tau; });
    f.hop = col([](const R& r) { return r.hop; });
    f.e = col([](const R& r) { return r.e; });
    if (l.annotation) {
        f.a = col([](const R& r) { return r.a; });
    }
    if (l.parent) {
        f.pv = col([](const R& r) { return r.pv; });
        f.ptau = col([](const R& r) { return r.ptau; });
    }
    for (int s = 0; s < NUM_SLOTS; ++s) {
        if ((l.slots >> s) & 1) {
            f.slot[s] = col([s](const R& r) { return r.slot[s]; });
        }
    }
    return f;
}

// Row-by-row equality on the columns the layout has. Returns the first difference, or "".
inline std::string diffRows(const std::vector<reference::FrontierRow>& gpu,
    const std::vector<reference::FrontierRow>& cpu, FrontierLayout l) {
    if (gpu.size() != cpu.size()) {
        return "row count " + std::to_string(gpu.size()) + " vs " + std::to_string(cpu.size());
    }
    for (size_t i = 0; i < gpu.size(); ++i) {
        const auto& x = gpu[i];
        const auto& y = cpu[i];
        bool same = x.q == y.q && x.v == y.v && x.tau == y.tau && x.hop == y.hop && x.e == y.e;
        same = same && (!l.annotation || x.a == y.a);
        same = same && (!l.parent || (x.pv == y.pv && x.ptau == y.ptau));
        for (int s = 0; s < NUM_SLOTS; ++s) {
            same = same && (!((l.slots >> s) & 1) || x.slot[s] == y.slot[s]);
        }
        if (!same) {
            return "row " + std::to_string(i) + ": gpu " + reference::toString(x) + " cpu " +
                   reference::toString(y);
        }
    }
    return "";
}

} // namespace creekdb::temporal::testing
