// Jaccard / overlap / Sorensen / cosine similarity of vertex pairs (graph/own_basic.h).

#include "graph/own_basic.h"

#include <thrust/for_each.h>
#include <thrust/iterator/counting_iterator.h>

#include "graph/detail/device_utils.cuh"

namespace creekdb::graph::own {

using namespace detail;

namespace {

// Number of common elements of the sorted lists a[0, na) and b[0, nb) (no duplicates): each element
// of the shorter list is searched in the longer one, from where the previous search ended.
__device__ int64_t commonCount(const int64_t* a, int64_t na, const int64_t* b, int64_t nb) {
    if (na > nb) {
        const int64_t* t = a;
        a = b;
        b = t;
        int64_t tn = na;
        na = nb;
        nb = tn;
    }
    int64_t common = 0;
    int64_t lo = 0;
    for (int64_t i = 0; i < na && lo < nb; i++) {
        int64_t x = a[i];
        int64_t hi = nb;
        while (lo < hi) {
            int64_t mid = lo + (hi - lo) / 2;
            if (b[mid] < x) lo = mid + 1; else hi = mid;
        }
        if (lo < nb && b[lo] == x) {
            common++;
            lo++;
        }
    }
    return common;
}

} // namespace

void similarity(const CsrView& g, Similarity kind, const int64_t* first, const int64_t* second,
    int64_t numPairs, double* values) {
    if (numPairs == 0) return;
    const int k = static_cast<int>(kind);
    thrust::for_each(policy(), thrust::make_counting_iterator<int64_t>(0),
        thrust::make_counting_iterator<int64_t>(numPairs), [=] __device__(int64_t i) {
            int64_t u = first[i], v = second[i];
            int64_t du = g.degree(u), dv = g.degree(v);
            double c = static_cast<double>(commonCount(g.indices + g.begin(u), du, g.indices + g.begin(v), dv));
            double a = static_cast<double>(du), b = static_cast<double>(dv);
            double value = 0.0;
            switch (k) {
            case static_cast<int>(Similarity::JACCARD):
                value = a + b - c > 0 ? c / (a + b - c) : 0.0;
                break;
            case static_cast<int>(Similarity::OVERLAP):
                value = (a < b ? a : b) > 0 ? c / (a < b ? a : b) : 0.0;
                break;
            case static_cast<int>(Similarity::SORENSEN):
                value = a + b > 0 ? 2.0 * c / (a + b) : 0.0;
                break;
            default:
                // cuGraph's cosine without weights: the vectors are restricted to the common neighbors.
                value = c > 0 ? c / (sqrt(c) * sqrt(c)) : 0.0;
                break;
            }
            values[i] = value;
        });
}

} // namespace creekdb::graph::own
