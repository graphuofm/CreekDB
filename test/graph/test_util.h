#pragma once

#include <algorithm>
#include <cstdint>
#include <filesystem>
#include <stdexcept>
#include <string>
#include <random>
#include <tuple>
#include <vector>

#include <gtest/gtest.h>
#include <unistd.h>

#include <cudf/column/column.hpp>
#include <cudf/column/column_view.hpp>
#include <rmm/device_uvector.hpp>

#include "common/gpu.h"
#include "graph/csr.h"

namespace creekdb::graph::test {

inline void initGpu() {
    gpu::initialize(0, uint64_t{1} << 30);
}

// A new directory (mkdtemp) under the system's temporary directory, removed at the end of the scope.
class TempDir {
public:
    explicit TempDir(const std::string& name) {
        std::string pattern = (std::filesystem::temp_directory_path() / ("creekdb_" + name + "_XXXXXX")).string();
        if (::mkdtemp(pattern.data()) == nullptr) {
            throw std::runtime_error("cannot create a temporary directory");
        }
        path_ = pattern;
    }
    ~TempDir() {
        std::error_code ignored;
        std::filesystem::remove_all(path_, ignored);
    }
    TempDir(const TempDir&) = delete;
    TempDir& operator=(const TempDir&) = delete;
    const std::filesystem::path& path() const { return path_; }

private:
    std::filesystem::path path_;
};

class GraphTest : public ::testing::Test {
protected:
    void SetUp() override { initGpu(); }
};

template <typename T>
rmm::device_uvector<T> toDevice(const std::vector<T>& host) {
    rmm::device_uvector<T> v(host.size(), gpu::stream(), gpu::memoryResource());
    if (!host.empty()) {
        GG_CUDA_CHECK(cudaMemcpyAsync(v.data(), host.data(), host.size() * sizeof(T),
            cudaMemcpyHostToDevice, gpu::stream().get()));
    }
    gpu::stream().sync();
    return v;
}

template <typename T>
std::vector<T> toHost(const T* data, size_t n) {
    std::vector<T> host(n);
    if (n > 0) {
        GG_CUDA_CHECK(cudaMemcpyAsync(host.data(), data, n * sizeof(T), cudaMemcpyDeviceToHost,
            gpu::stream().get()));
    }
    gpu::stream().sync();
    return host;
}

template <typename T>
std::vector<T> toHost(const rmm::device_uvector<T>& v) {
    return toHost(v.data(), v.size());
}

template <typename T>
std::unique_ptr<cudf::column> toColumn(const std::vector<T>& host) {
    auto v = toDevice(host);
    return std::make_unique<cudf::column>(std::move(v), rmm::device_buffer{}, 0);
}

template <typename T>
std::vector<T> columnToHost(cudf::column_view c) {
    return toHost(c.data<T>(), c.size());
}

struct HostEdge {
    int64_t src, dst, id;
};

struct HostGraph {
    int64_t numFrom = 0, numTo = 0;
    std::vector<HostEdge> edges;
    std::vector<int64_t> src() const {
        std::vector<int64_t> v;
        for (auto& e : edges) v.push_back(e.src);
        return v;
    }
    std::vector<int64_t> dst() const {
        std::vector<int64_t> v;
        for (auto& e : edges) v.push_back(e.dst);
        return v;
    }
    std::vector<int64_t> ids() const {
        std::vector<int64_t> v;
        for (auto& e : edges) v.push_back(e.id);
        return v;
    }
};

// Random multigraph with self-loops, isolated vertices and skewed degrees.
inline HostGraph randomGraph(int64_t numFrom, int64_t numTo, int64_t numEdges, uint32_t seed,
    bool shuffledIds = true) {
    std::mt19937_64 rng(seed);
    HostGraph g;
    g.numFrom = numFrom;
    g.numTo = numTo;
    std::vector<int64_t> ids(numEdges);
    for (int64_t i = 0; i < numEdges; i++) ids[i] = i;
    if (shuffledIds) std::shuffle(ids.begin(), ids.end(), rng);
    for (int64_t i = 0; i < numEdges; i++) {
        // Skew: half of the edges come out of the first few vertices.
        int64_t s = (rng() % 2 == 0) ? int64_t(rng() % std::max<int64_t>(1, numFrom / 16 + 1))
                                     : int64_t(rng() % numFrom);
        s = std::min(s, numFrom - 1);
        int64_t d = int64_t(rng() % numTo);
        g.edges.push_back({s, d, ids[i]});
    }
    return g;
}

// Host CSR reference: per source, (neighbor, id) sorted.
struct HostCsr {
    std::vector<int64_t> offsets, indices, edgeIds;
};

inline HostCsr hostCsr(int64_t numSources, std::vector<std::tuple<int64_t, int64_t, int64_t>> e) {
    std::stable_sort(e.begin(), e.end(), [](auto& a, auto& b) {
        return std::tie(std::get<0>(a), std::get<1>(a)) < std::tie(std::get<0>(b), std::get<1>(b));
    });
    HostCsr c;
    c.offsets.assign(numSources + 1, 0);
    for (auto& [s, d, id] : e) {
        c.offsets[s + 1]++;
        c.indices.push_back(d);
        c.edgeIds.push_back(id);
    }
    for (int64_t v = 0; v < numSources; v++) c.offsets[v + 1] += c.offsets[v];
    return c;
}

inline HostCsr toHost(const Csr& csr) {
    HostCsr h;
    h.offsets = toHost(csr.offsets());
    h.indices = toHost(csr.indices());
    h.edgeIds = toHost(csr.edgeIds());
    return h;
}

// Device topology of a host graph (via the GPU builder).
inline Topology deviceTopology(const HostGraph& g) {
    auto s = toDevice(g.src());
    auto d = toDevice(g.dst());
    auto i = toDevice(g.ids());
    EdgeListView edges{s.data(), d.data(), i.data(), static_cast<int64_t>(g.edges.size())};
    auto t = buildTopology(edges, g.numFrom, g.numTo);
    gpu::stream().sync();
    return t;
}

} // namespace creekdb::graph::test
