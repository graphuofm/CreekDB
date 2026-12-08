// TK-08, ST-T5: new events into an existing T-CSR without touching the order of what is there. When
// every new edge of a vertex comes at or after the last one the vertex already has (both directions),
// the new edges go to the ends of the segments: one pass over the edges, no sort of the old ones.
#include <rmm/exec_policy.hpp>
#include <thrust/for_each.h>
#include <thrust/iterator/counting_iterator.h>
#include <thrust/logical.h>

#include "common/gpu.h"
#include "storage/temporal_store.h"
#include "temporal/tcsr.h"

namespace creekdb::storage {

namespace {

auto policy() {
    return rmm::exec_policy(cudf::get_default_stream());
}

bool inOrder(const temporal::TemporalCsr& old, const temporal::TemporalCsr& added) {
    const auto a = old.view();
    const auto b = added.view();
    return thrust::all_of(policy(), thrust::counting_iterator<int32_t>(0),
        thrust::counting_iterator<int32_t>(std::min(a.numVertices, b.numVertices)), [=] __device__(int32_t v) {
            const int64_t last = a.rowPtr[v + 1];
            const int64_t first = b.rowPtr[v];
            // New edges have larger rel offsets: an equal time keeps (ts, eid) order.
            return last == a.rowPtr[v] || first == b.rowPtr[v + 1] || a.ts[last - 1] <= b.ts[first];
        });
}

temporal::TemporalCsr mergeDirection(const temporal::TemporalCsr& old, const temporal::TemporalCsr& added,
    int32_t numVertices) {
    const auto a = old.view();
    const auto b = added.view();
    const bool weighted = a.w != nullptr || b.w != nullptr;
    temporal::TemporalCsr out(numVertices, a.numEdges + b.numEdges, weighted);
    int64_t* rowPtr = out.rowPtr().data();
    int32_t* nbr = out.nbr().data();
    int64_t* ts = out.ts().data();
    int64_t* eid = out.eid().data();
    float* w = weighted ? out.w().data() : nullptr;
    const int32_t oldV = a.numVertices;
    thrust::for_each_n(policy(), thrust::counting_iterator<int32_t>(0), numVertices + 1, [=] __device__(int32_t v) {
        rowPtr[v] = a.rowPtr[v <= oldV ? v : oldV] + b.rowPtr[v];
    });
    // The vertex of an old edge: the last v with rowPtr[v] <= position.
    thrust::for_each_n(policy(), thrust::counting_iterator<int64_t>(0), a.numEdges, [=] __device__(int64_t i) {
        int64_t lo = 0, hi = oldV;
        while (hi - lo > 1) {
            const int64_t mid = lo + (hi - lo) / 2;
            if (a.rowPtr[mid] <= i) {
                lo = mid;
            } else {
                hi = mid;
            }
        }
        const int64_t to = i + b.rowPtr[lo];
        nbr[to] = a.nbr[i];
        ts[to] = a.ts[i];
        eid[to] = a.eid[i];
        if (w) {
            w[to] = a.w ? a.w[i] : 1.0f;
        }
    });
    thrust::for_each_n(policy(), thrust::counting_iterator<int64_t>(0), b.numEdges, [=] __device__(int64_t j) {
        int64_t lo = 0, hi = b.numVertices;
        while (hi - lo > 1) {
            const int64_t mid = lo + (hi - lo) / 2;
            if (b.rowPtr[mid] <= j) {
                lo = mid;
            } else {
                hi = mid;
            }
        }
        const int64_t to = j + a.rowPtr[lo + 1 <= oldV ? lo + 1 : oldV];
        nbr[to] = b.nbr[j];
        ts[to] = b.ts[j];
        eid[to] = b.eid[j];
        if (w) {
            w[to] = b.w ? b.w[j] : 1.0f;
        }
    });
    gpu::stream().sync();
    return out;
}

} // namespace

std::shared_ptr<temporal::TemporalGraph> appendToTemporalGraph(const temporal::TemporalGraph& old,
    const temporal::TemporalGraph& added) {
    if (!inOrder(old.out, added.out) || !inOrder(old.in, added.in)) {
        return nullptr;
    }
    auto result = std::make_shared<temporal::TemporalGraph>();
    result->out = mergeDirection(old.out, added.out, added.numVertices());
    result->in = mergeDirection(old.in, added.in, added.numVertices());
    return result;
}

} // namespace creekdb::storage
