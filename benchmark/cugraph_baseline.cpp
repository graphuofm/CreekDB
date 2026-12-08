// BM-07 baseline: the same algorithms through libcugraph directly, without our engine. Reads the
// edge list, removes duplicates on the host (not timed), builds cuGraph's own graph objects through
// create_graph_from_edgelist and times each algorithm call. The times to compare with the engine's
// CALL are algo_ms; building is reported on its own, so the comparison favours cuGraph.
//
//   cugraph_baseline <edges.csv: src,dst[,weight]> <out.tsv> [--runs n] [--gpu-memory bytes]
//
// Semantics that differ from the engine's (Kuzu's), which the report says:
//   PageRank: cuGraph redistributes the rank of vertices without out-edges; Kuzu does not. Same
//             damping 0.85, tolerance 1e-7, at most 20 iterations.
//   K-core:   core_number on the symmetrized simple graph, self-loops excluded, INOUT; the engine's
//             counts parallel edges and both directions of the stored multigraph.
//   Louvain:  cuGraph's; the partition differs from run to run and system to system, the modularity
//             is printed instead.
#include <algorithm>
#include <chrono>
#include <cstdio>
#include <fstream>
#include <map>
#include <numeric>
#include <optional>
#include <string>
#include <unordered_map>
#include <vector>

#include <cuda_runtime.h>

#include <cugraph/algorithms.hpp>
#include <cugraph/graph.hpp>
#include <cugraph/graph_functions.hpp>
#include <raft/core/handle.hpp>
#include <raft/random/rng_state.hpp>
#include <rmm/device_uvector.hpp>
#include <rmm/mr/cuda_memory_resource.hpp>
#include <rmm/mr/per_device_resource.hpp>
#include <rmm/mr/pool_memory_resource.hpp>

namespace {

using Clock = std::chrono::steady_clock;

double msSince(Clock::time_point t0) {
    return std::chrono::duration<double, std::milli>(Clock::now() - t0).count();
}

double median(std::vector<double> v) {
    std::sort(v.begin(), v.end());
    return v.empty() ? -1 : v[v.size() / 2];
}

rmm::device_uvector<int64_t> toDevice(const std::vector<int64_t>& host, raft::handle_t const& handle) {
    rmm::device_uvector<int64_t> d(host.size(), handle.get_stream());
    cudaMemcpyAsync(d.data(), host.data(), host.size() * sizeof(int64_t), cudaMemcpyHostToDevice, handle.get_stream().get());
    handle.sync_stream();
    return d;
}

std::vector<int64_t> toHost(rmm::device_uvector<int64_t> const& d, raft::handle_t const& handle) {
    std::vector<int64_t> h(d.size());
    cudaMemcpyAsync(h.data(), d.data(), d.size() * sizeof(int64_t), cudaMemcpyDeviceToHost, handle.get_stream().get());
    handle.sync_stream();
    return h;
}

template <bool transposed>
auto build(raft::handle_t const& handle, const std::vector<int64_t>& src, const std::vector<int64_t>& dst,
    int64_t n, bool symmetric) {
    std::vector<int64_t> all(static_cast<size_t>(n));
    std::iota(all.begin(), all.end(), int64_t{0});
    std::optional<rmm::device_uvector<int64_t>> vertices(toDevice(all, handle));
    auto s = toDevice(src, handle);
    auto d = toDevice(dst, handle);
    std::vector<cugraph::arithmetic_device_uvector_t> properties;
    auto [graph, edgeProperties, renumber] = cugraph::create_graph_from_edgelist<int64_t, int64_t, transposed, false>(
        handle, std::move(vertices), std::move(s), std::move(d), std::move(properties),
        cugraph::graph_properties_t{symmetric, false}, false);
    (void)edgeProperties;
    (void)renumber;
    return std::move(graph);
}

// Louvain needs weights: all 1, as the engine's unweighted CALL means.
auto buildWeighted(raft::handle_t const& handle, const std::vector<int64_t>& src, const std::vector<int64_t>& dst, int64_t n) {
    std::vector<int64_t> all(static_cast<size_t>(n));
    std::iota(all.begin(), all.end(), int64_t{0});
    std::optional<rmm::device_uvector<int64_t>> vertices(toDevice(all, handle));
    auto s = toDevice(src, handle);
    auto d = toDevice(dst, handle);
    std::vector<double> ones(src.size(), 1.0);
    rmm::device_uvector<double> weights(ones.size(), handle.get_stream());
    cudaMemcpyAsync(weights.data(), ones.data(), ones.size() * sizeof(double), cudaMemcpyHostToDevice, handle.get_stream().get());
    handle.sync_stream();
    std::vector<cugraph::arithmetic_device_uvector_t> properties;
    properties.emplace_back(std::move(weights));
    auto [graph, edgeProperties, renumber] = cugraph::create_graph_from_edgelist<int64_t, int64_t, false, false>(
        handle, std::move(vertices), std::move(s), std::move(d), std::move(properties),
        cugraph::graph_properties_t{true, false}, false);
    (void)renumber;
    return std::make_pair(std::move(graph), std::move(std::get<cugraph::edge_property_t<int64_t, double>>(edgeProperties[0])));
}

// Sizes of the groups of a labelling: count and the largest.
std::string groupSummary(const std::vector<int64_t>& labels) {
    std::unordered_map<int64_t, int64_t> sizes;
    for (auto l : labels) {
        sizes[l]++;
    }
    int64_t largest = 0;
    for (auto& [l, c] : sizes) {
        largest = std::max(largest, c);
    }
    return std::to_string(sizes.size()) + " groups, largest " + std::to_string(largest);
}

} // namespace

int main(int argc, char** argv) {
    if (argc < 3) {
        std::fprintf(stderr, "usage: cugraph_baseline <edges.csv> <out.tsv> [--runs n] [--gpu-memory bytes]\n");
        return 2;
    }
    int runs = 3;
    uint64_t gpuMemory = uint64_t{4} << 30;
    for (int i = 3; i + 1 < argc; i += 2) {
        std::string a = argv[i];
        if (a == "--runs") {
            runs = std::stoi(argv[i + 1]);
        } else if (a == "--gpu-memory") {
            gpuMemory = std::stoull(argv[i + 1]);
        }
    }
    // Edge list, host side, not timed.
    std::vector<std::pair<int64_t, int64_t>> edges;
    {
        FILE* f = std::fopen(argv[1], "r");
        if (!f) {
            std::fprintf(stderr, "cannot read %s\n", argv[1]);
            return 2;
        }
        char line[256];
        while (std::fgets(line, sizeof(line), f)) {
            char* end;
            int64_t a = std::strtoll(line, &end, 10);
            if (end == line) {
                continue;
            }
            int64_t b = std::strtoll(end + 1, nullptr, 10);
            edges.emplace_back(a, b);
        }
        std::fclose(f);
    }
    int64_t n = 0;
    for (auto& [a, b] : edges) {
        n = std::max({n, a + 1, b + 1});
    }
    std::sort(edges.begin(), edges.end());
    const size_t before = edges.size();
    edges.erase(std::unique(edges.begin(), edges.end()), edges.end());
    std::fprintf(stderr, "%lld vertices, %zu edges (%zu duplicates dropped)\n", static_cast<long long>(n), edges.size(), before - edges.size());
    std::vector<int64_t> src, dst, tsrc, tdst, ssrc, sdst;
    src.reserve(edges.size());
    dst.reserve(edges.size());
    for (auto& [a, b] : edges) {
        src.push_back(a);
        dst.push_back(b);
    }
    {
        // Symmetric and simple without self-loops: what the engine hands to WCC and what core_number
        // needs.
        std::vector<std::pair<int64_t, int64_t>> sym;
        sym.reserve(edges.size() * 2);
        for (auto& [a, b] : edges) {
            if (a != b) {
                sym.emplace_back(a, b);
                sym.emplace_back(b, a);
            }
        }
        std::sort(sym.begin(), sym.end());
        sym.erase(std::unique(sym.begin(), sym.end()), sym.end());
        ssrc.reserve(sym.size());
        sdst.reserve(sym.size());
        for (auto& [a, b] : sym) {
            ssrc.push_back(a);
            sdst.push_back(b);
        }
    }
    edges.clear();
    edges.shrink_to_fit();

    rmm::mr::cuda_memory_resource cuda;
    rmm::mr::pool_memory_resource pool(cuda, gpuMemory, gpuMemory);
    rmm::mr::set_current_device_resource(pool);
    raft::handle_t handle;

    std::ofstream out(argv[2]);
    out << "algorithm\tbuild_ms\talgo_ms\truns\tcheck\tnote\n";
    auto report = [&](const char* name, double buildMs, const std::vector<double>& times, const std::string& check, const char* note) {
        out << name << "\t" << buildMs << "\t" << median(times) << "\t" << times.size() << "\t" << check << "\t" << note << "\n";
        out.flush();
        std::fprintf(stderr, "%s: build %.1f ms, algo median %.1f ms; %s\n", name, buildMs, median(times), check.c_str());
    };

    {
        auto t0 = Clock::now();
        auto graph = build<true>(handle, src, dst, n, false);
        const double buildMs = msSince(t0);
        auto view = graph.view();
        std::vector<double> times;
        std::string check;
        for (int r = 0; r < runs + 1; r++) {
            t0 = Clock::now();
            auto [ranks, meta] = cugraph::pagerank<int64_t, int64_t, double, double, false>(handle, view, std::nullopt, std::nullopt,
                std::nullopt, std::nullopt, 0.85, 1e-7, size_t{20}, false);
            handle.sync_stream();
            const double ms = msSince(t0);
            if (r > 0) {
                times.push_back(ms);
            }
            check = std::to_string(meta.number_of_iterations_) + " iterations";
        }
        report("page_rank", buildMs, times, check, "redistributes dangling rank; the engine follows Kuzu and does not");
    }
    {
        auto t0 = Clock::now();
        auto graph = build<false>(handle, ssrc, sdst, n, true);
        const double buildMs = msSince(t0);
        auto view = graph.view();
        {
            std::vector<double> times;
            std::string check;
            for (int r = 0; r < runs + 1; r++) {
                rmm::device_uvector<int64_t> labels(static_cast<size_t>(n), handle.get_stream());
                t0 = Clock::now();
                cugraph::weakly_connected_components(handle, view, labels.data());
                handle.sync_stream();
                const double ms = msSince(t0);
                if (r > 0) {
                    times.push_back(ms);
                }
                check = groupSummary(toHost(labels, handle));
            }
            report("wcc", buildMs, times, check, "");
        }
        {
            std::vector<double> times;
            std::string check;
            for (int r = 0; r < runs + 1; r++) {
                rmm::device_uvector<int64_t> core(static_cast<size_t>(n), handle.get_stream());
                t0 = Clock::now();
                cugraph::core_number(handle, view, core.data(), cugraph::k_core_degree_type_t::OUT);
                handle.sync_stream();
                const double ms = msSince(t0);
                if (r > 0) {
                    times.push_back(ms);
                }
                auto h = toHost(core, handle);
                check = "max core " + std::to_string(*std::max_element(h.begin(), h.end()));
            }
            report("k_core", buildMs, times, check, "symmetric simple graph; the engine's degree counts the stored multigraph both ways");
        }
    }
    {
        auto t0 = Clock::now();
        auto [weighted, weights] = buildWeighted(handle, ssrc, sdst, n);
        const double buildMs = msSince(t0);
        auto weightedView = weighted.view();
        std::vector<double> times;
        std::string check;
        for (int r = 0; r < std::max(runs, 1) + 1; r++) {
            rmm::device_uvector<int64_t> clustering(static_cast<size_t>(n), handle.get_stream());
            raft::random::RngState rng(42);
            t0 = Clock::now();
            auto [levels, modularity] = cugraph::louvain<int64_t, int64_t, double, false>(handle, std::ref(rng), weightedView, weights.view(),
                clustering.data(), size_t{20}, 1e-7, 1.0);
            handle.sync_stream();
            const double ms = msSince(t0);
            if (r > 0) {
                times.push_back(ms);
            }
            check = "modularity " + std::to_string(modularity) + ", " + groupSummary(toHost(clustering, handle));
        }
        report("louvain", buildMs, times, check, "weight 1, at most 20 levels");
    }
    {
        auto t0 = Clock::now();
        auto graph = build<false>(handle, src, dst, n, false);
        const double buildMs = msSince(t0);
        auto view = graph.view();
        std::vector<double> times;
        std::string check;
        for (int r = 0; r < runs + 1; r++) {
            t0 = Clock::now();
            auto labels = cugraph::strongly_connected_components(handle, view);
            handle.sync_stream();
            const double ms = msSince(t0);
            if (r > 0) {
                times.push_back(ms);
            }
            check = groupSummary(toHost(labels, handle));
        }
        report("scc", buildMs, times, check, "");
    }
    return 0;
}
