#pragma once

#include <cstdint>
#include <memory>

#include <cudf/column/column.hpp>
#include <cudf/column/column_view.hpp>
#include <rmm/device_buffer.hpp>

#include "temporal/tcsr.h"

// GPU encodings for time data. Encoding and decoding are kernels; decode(encode(x)) is bit-identical.
//   Time columns (TK-05): each value as the zigzag difference from the row before, bit-packed; NULL
//     (+infinity of a valid-to column) is the sentinel code 0, so it takes no null mask.
//   T-CSR (ST-T7): vertices renumbered by falling degree, so the segment lengths are a sorted run and
//     short lists sit together; degrees, neighbours and rel ids bit-packed, each segment's times as
//     differences from its previous edge.
namespace creekdb::storage {

struct DeltaColumn {
    cudf::data_type type{cudf::type_id::EMPTY};
    cudf::size_type size = 0;
    int64_t first = 0; // the first valid value: differences run from it
    uint8_t width = 0;
    rmm::device_buffer packed;
    size_t bytes() const { return packed.size(); }
};

// INT64-like and 32-bit time columns (INT64, INT32, TIMESTAMP*, DATE). Other types, and columns with
// a difference the codes cannot hold: nullptr.
std::unique_ptr<DeltaColumn> encodeTimeDelta(const cudf::column_view& column);
std::unique_ptr<cudf::column> decodeTimeDelta(const DeltaColumn& encoded);
std::unique_ptr<cudf::column> decodeTimeDelta(cudf::data_type type, cudf::size_type size, uint8_t width, int64_t first,
    const void* packed);

struct CompressedTemporalCsr {
    int32_t numVertices = 0;
    int64_t numEdges = 0;
    bool weighted = false;
    uint8_t degreeWidth = 0, nbrWidth = 0, timeWidth = 0, eidWidth = 0;
    int64_t eidBase = 0;
    rmm::device_buffer order;     // int32: old vertex number at each new position
    rmm::device_buffer degrees;   // packed
    rmm::device_buffer firstTime; // int64 per vertex, new order
    rmm::device_buffer nbr;       // packed
    rmm::device_buffer time;      // packed differences within a segment
    rmm::device_buffer eid;       // packed differences from eidBase
    rmm::device_buffer weights;   // float, as they are
    size_t bytes() const {
        return order.size() + degrees.size() + firstTime.size() + nbr.size() + time.size() + eid.size() + weights.size();
    }
};

std::unique_ptr<CompressedTemporalCsr> compressTemporalCsr(const temporal::TemporalCsr& csr);
temporal::TemporalCsr decompressTemporalCsr(const CompressedTemporalCsr& compressed);

struct CompressedTemporalGraph {
    std::unique_ptr<CompressedTemporalCsr> out, in;
    size_t bytes() const { return out->bytes() + in->bytes(); }
};

} // namespace creekdb::storage
