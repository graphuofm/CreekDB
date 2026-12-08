#include "storage/csv_tokenizer.h"

#include <thrust/binary_search.h>
#include <thrust/count.h>
#include <thrust/copy.h>
#include <thrust/execution_policy.h>
#include <thrust/for_each.h>
#include <thrust/iterator/counting_iterator.h>
#include <thrust/scan.h>
#include <thrust/transform.h>

#include <cudf/column/column_factories.hpp>
#include <cudf/null_mask.hpp>
#include <cudf/transform.hpp>
#include <rmm/device_uvector.hpp>
#include <rmm/exec_policy.hpp>

#include "common/gpu.h"
#include "creekdb/exception.h"

namespace creekdb::storage {

namespace {

using cudf::size_type;

constexpr int64_t CHUNK = 128;
constexpr int BLOCK = 256;
constexpr uint8_t OUT = 0, IN = 1, ESC = 2;
constexpr uint8_t IDENTITY = 0 | (1 << 2) | (2 << 4);

rmm::device_async_resource_ref mr() {
    return gpu::memoryResource();
}

auto policy() {
    return rmm::exec_policy_nosync(gpu::stream(), mr());
}

int gridFor(int64_t n) {
    return static_cast<int>((n + BLOCK - 1) / BLOCK);
}

struct Dialect {
    char delimiter;
    char quote;
    char escape;
    // Escaping something other than the quote or the escape character: a row error when ESCAPE was
    // given or nothing is sniffed; otherwise the escape character is an ordinary character there.
    bool strictEscape = false;
};

__device__ inline uint8_t step(uint8_t s, char c, Dialect d) {
    if (s == OUT) {
        return c == d.quote ? IN : OUT;
    }
    if (s == IN) {
        if (c == d.escape && d.escape != d.quote) {
            return ESC;
        }
        return c == d.quote ? OUT : IN;
    }
    return IN;
}

// For each chunk, the state reached from each start state, 2 bits per start state.
__global__ void chunkMaps(const char* data, int64_t size, int64_t numChunks, Dialect d,
    uint8_t* maps) {
    auto k = static_cast<int64_t>(blockIdx.x) * blockDim.x + threadIdx.x;
    if (k >= numChunks) {
        return;
    }
    uint8_t s0 = OUT, s1 = IN, s2 = ESC;
    auto end = min(size, (k + 1) * CHUNK);
    for (auto i = k * CHUNK; i < end; i++) {
        char c = data[i];
        s0 = step(s0, c, d);
        s1 = step(s1, c, d);
        s2 = step(s2, c, d);
    }
    maps[k] = static_cast<uint8_t>(s0 | (s1 << 2) | (s2 << 4));
}

struct Compose {
    // First a, then b.
    __device__ uint8_t operator()(uint8_t a, uint8_t b) const {
        uint8_t r = 0;
        for (int s = 0; s < 3; s++) {
            auto mid = (a >> (2 * s)) & 3;
            r |= static_cast<uint8_t>(((b >> (2 * mid)) & 3) << (2 * s));
        }
        return r;
    }
};

// Pass 1 (positions == nullptr): counts row ends and delimiters outside quotes per chunk.
// Pass 2: writes their positions.
__global__ void findSeparators(const char* data, int64_t size, bool final, int64_t numChunks, Dialect d,
    const uint8_t* prefix, int64_t* rowCounts, int64_t* delimCounts, const int64_t* rowOffsets,
    const int64_t* delimOffsets, int64_t* rowEnds, int64_t* delims) {
    auto k = static_cast<int64_t>(blockIdx.x) * blockDim.x + threadIdx.x;
    if (k >= numChunks) {
        return;
    }
    uint8_t s = prefix[k] & 3; // the file starts outside quotes
    auto end = min(size, (k + 1) * CHUNK);
    int64_t rows = 0, dels = 0;
    for (auto i = k * CHUNK; i < end; i++) {
        char c = data[i];
        if (s == OUT) {
            // A carriage return alone ends a row too (at the end of a block it may be half of \r\n).
            const bool bareReturn = c == '\r' && (i + 1 < size ? data[i + 1] != '\n' : final);
            if (c == '\n' || bareReturn) {
                if (rowEnds) {
                    rowEnds[rowOffsets[k] + rows] = i;
                }
                rows++;
            } else if (c == d.delimiter) {
                if (delims) {
                    delims[delimOffsets[k] + dels] = i;
                }
                dels++;
            }
        }
        s = step(s, c, d);
    }
    // The first pass is the one with counters: rowEnds is also null in the second pass when there
    // are no rows (an empty file, a block without a line end).
    if (rowCounts) {
        rowCounts[k] = rows;
        delimCounts[k] = dels;
    }
}

__global__ void fieldSpans(const char* data, size_type numRows, int numColumns,
    const int64_t* rowStart, const int64_t* rowEnd, const int64_t* delims, const int64_t* first,
    const int64_t* last, int64_t* fieldStart, int64_t* fieldEnd, int32_t* fieldCount,
    uint8_t* bad) {
    auto r = static_cast<size_type>(blockIdx.x * blockDim.x + threadIdx.x);
    if (r >= numRows) {
        return;
    }
    auto count = static_cast<int32_t>(last[r] - first[r] + 1);
    fieldCount[r] = count;
    // A delimiter that ends the line adds no value (as in the reference): "a,b," has two fields.
    const bool trailing = numColumns > 0 && count == numColumns + 1 &&
                          delims[first[r] + numColumns - 1] + 1 == rowEnd[r];
    bad[r] = count != numColumns && !trailing;
    for (int c = 0; c < numColumns; c++) {
        auto idx = static_cast<int64_t>(c) * numRows + r;
        if (bad[r]) {
            fieldStart[idx] = fieldEnd[idx] = -1;
            continue;
        }
        fieldStart[idx] = c == 0 ? rowStart[r] : delims[first[r] + c - 1] + 1;
        fieldEnd[idx] = c == numColumns - 1 && !trailing ? rowEnd[r] : delims[first[r] + c];
    }
}

// Unquoted, unescaped length of a field; -1 when its quotes are malformed. `out` may be null.
__device__ int64_t unescape(const char* data, int64_t s, int64_t e, Dialect d, char* out) {
    if (e <= s || data[s] != d.quote) {
        if (out) {
            for (auto i = s; i < e; i++) {
                out[i - s] = data[i];
            }
        }
        return e - s;
    }
    if (e - s < 2 || data[e - 1] != d.quote) {
        return -1;
    }
    int64_t len = 0;
    for (auto i = s + 1; i < e - 1; i++) {
        char c = data[i];
        if (c == d.escape && d.escape != d.quote && i + 1 < e - 1) {
            const char next = data[i + 1];
            if (next == d.quote || next == d.escape) {
                c = next;
                i++;
            } else if (d.strictEscape) {
                return -1;
            }
        } else if (c == d.quote) {
            if (i + 1 < e - 1 && data[i + 1] == d.quote) {
                i++;
            } else {
                return -1;
            }
        }
        if (out) {
            out[len] = c;
        }
        len++;
    }
    return len;
}

__device__ bool isNullString(const char* data, int64_t s, int64_t e, const char* nulls,
    const int32_t* nullOffsets, int numNulls) {
    for (int k = 0; k < numNulls; k++) {
        auto len = nullOffsets[k + 1] - nullOffsets[k];
        if (len != e - s) {
            continue;
        }
        bool same = true;
        for (int i = 0; i < len && same; i++) {
            same = nulls[nullOffsets[k] + i] == data[s + i];
        }
        if (same) {
            return true;
        }
    }
    return false;
}

__global__ void fieldSizes(const char* data, size_type numRows, const int64_t* fieldStart,
    const int64_t* fieldEnd, Dialect d, const char* nulls, const int32_t* nullOffsets,
    int numNulls, int32_t* sizes, uint8_t* valid, uint8_t* bad) {
    auto r = static_cast<size_type>(blockIdx.x * blockDim.x + threadIdx.x);
    if (r >= numRows) {
        return;
    }
    sizes[r] = 0;
    valid[r] = 0;
    auto s = fieldStart[r], e = fieldEnd[r];
    if (s < 0) {
        return;
    }
    bool quoted = e > s && data[s] == d.quote;
    if (!quoted && (e == s || isNullString(data, s, e, nulls, nullOffsets, numNulls))) {
        return;
    }
    // A NULL string counts inside quotes too (CSV files that quote every field).
    if (quoted && e - s > 2 && data[e - 1] == d.quote &&
        isNullString(data, s + 1, e - 1, nulls, nullOffsets, numNulls)) {
        return;
    }
    auto len = unescape(data, s, e, d, nullptr);
    if (len < 0) {
        bad[r] = 1;
        return;
    }
    // A quoted empty field ("") is NULL too when the empty string is a NULL string (default).
    if (len == 0 && isNullString(data, s, s, nulls, nullOffsets, numNulls)) {
        return;
    }
    if (len > INT32_MAX) { // M-4: never cut a length; the write pass uses the full field
        bad[r] = 1;
        return;
    }
    sizes[r] = static_cast<int32_t>(len);
    valid[r] = 1;
}

__global__ void fieldWrite(const char* data, size_type numRows, const int64_t* fieldStart,
    const int64_t* fieldEnd, Dialect d, const int64_t* offsets, const uint8_t* valid, char* out) {
    auto r = static_cast<size_type>(blockIdx.x * blockDim.x + threadIdx.x);
    if (r >= numRows || !valid[r]) {
        return;
    }
    unescape(data, fieldStart[r], fieldEnd[r], d, out + offsets[r]);
}

__global__ void delimiterStats(const char* data, int64_t size, bool final, char quote, char escape,
    const char* candidates, int numCandidates, int32_t* stats) {
    int k = threadIdx.x;
    if (k >= numCandidates) {
        return;
    }
    Dialect d{candidates[k], quote, escape};
    uint8_t s = OUT;
    int32_t fields = 1, lo = INT32_MAX, hi = 0, lines = 0;
    bool empty = true;
    for (int64_t i = 0; i < size && lines < 100; i++) {
        char c = data[i];
        if (s == OUT) {
            if (c == '\n') {
                if (!empty) {
                    lo = min(lo, fields);
                    hi = max(hi, fields);
                    lines++;
                }
                fields = 1;
                empty = true;
                s = step(s, c, d);
                continue;
            }
            if (c == d.delimiter) {
                fields++;
            }
        }
        if (c != '\r') {
            empty = false;
        }
        s = step(s, c, d);
    }
    if (final && !empty && lines < 100) {
        lo = min(lo, fields);
        hi = max(hi, fields);
    }
    stats[2 * k] = lo;
    stats[2 * k + 1] = hi;
}

// Position of the first byte that is not part of a well-formed UTF-8 sequence, else INT64_MAX.
__global__ void utf8Kernel(const unsigned char* data, int64_t size, unsigned long long* first) {
    auto i = static_cast<int64_t>(blockIdx.x) * blockDim.x + threadIdx.x;
    if (i >= size) {
        return;
    }
    auto c = data[i];
    bool bad = false;
    if (c >= 0x80) {
        if (c < 0xC0) {
            // A continuation byte must follow a lead byte that covers it.
            bool covered = false;
            for (int back = 1; back <= 3 && i - back >= 0; back++) {
                auto p = data[i - back];
                if (p >= 0x80 && p < 0xC0) {
                    continue;
                }
                int len = p >= 0xF0 ? 4 : p >= 0xE0 ? 3 : p >= 0xC2 ? 2 : 0;
                covered = len > back;
                break;
            }
            bad = !covered;
        } else if (c < 0xC2 || c > 0xF4) {
            bad = true; // overlong lead byte or beyond U+10FFFF
        } else {
            int len = c >= 0xF0 ? 4 : c >= 0xE0 ? 3 : 2;
            for (int k = 1; k < len && !bad; k++) {
                bad = i + k >= size || data[i + k] < 0x80 || data[i + k] >= 0xC0;
            }
        }
    }
    if (bad) {
        atomicMin(first, static_cast<unsigned long long>(i));
    }
}

} // namespace

int64_t firstInvalidUtf8(const rmm::device_buffer& data, int64_t size) {
    size = std::min<int64_t>(size, static_cast<int64_t>(data.size()));
    if (size <= 0) {
        return -1;
    }
    rmm::device_uvector<unsigned long long> first(1, gpu::stream(), mr());
    unsigned long long none = ~0ull;
    GG_CUDA_CHECK(cudaMemcpyAsync(first.data(), &none, sizeof(none), cudaMemcpyHostToDevice,
        gpu::stream().get()));
    utf8Kernel<<<gridFor(size), BLOCK, 0, gpu::stream().get()>>>(
        static_cast<const unsigned char*>(data.data()), size, first.data());
    GG_CUDA_CHECK(cudaGetLastError());
    unsigned long long result = 0;
    GG_CUDA_CHECK(cudaMemcpyAsync(&result, first.data(), sizeof(result), cudaMemcpyDeviceToHost,
        gpu::stream().get()));
    gpu::stream().sync();
    return result == ~0ull ? -1 : static_cast<int64_t>(result);
}

int64_t countNewlines(const rmm::device_buffer& data, int64_t size) {
    auto p = static_cast<const char*>(data.data());
    return thrust::count(policy(), p, p + size, '\n');
}

char detectDelimiter(const rmm::device_buffer& buffer, CsvOptions& options, int expected, bool final) {
    constexpr char candidates[] = {',', '|', ';', '\t'};
    constexpr int n = 4;
    auto size = std::min<int64_t>(static_cast<int64_t>(buffer.size()), 64 << 10);
    rmm::device_uvector<char> dCandidates(n, gpu::stream(), mr());
    rmm::device_uvector<int32_t> stats(2 * n, gpu::stream(), mr());
    GG_CUDA_CHECK(cudaMemcpyAsync(dCandidates.data(), candidates, n, cudaMemcpyHostToDevice,
        gpu::stream().get()));
    // The most fields found consistently on every sampled line, with this quote character.
    auto consistent = [&](char quote, char& delimiter) {
        delimiterStats<<<1, 32, 0, gpu::stream().get()>>>(static_cast<const char*>(buffer.data()),
            size, final && size == static_cast<int64_t>(buffer.size()), quote, options.escape,
            dCandidates.data(), n, stats.data());
        GG_CUDA_CHECK(cudaGetLastError());
        int32_t host[2 * n];
        GG_CUDA_CHECK(cudaMemcpyAsync(host, stats.data(), sizeof(host), cudaMemcpyDeviceToHost,
            gpu::stream().get()));
        gpu::stream().sync();
        int32_t bestCount = 1;
        for (int k = 0; k < n; k++) {
            auto lo = host[2 * k], hi = host[2 * k + 1];
            if (lo != hi) {
                continue;
            }
            if (expected > 0) {
                if (hi == expected) {
                    delimiter = candidates[k];
                    return hi;
                }
            } else if (hi > bestCount) {
                delimiter = candidates[k];
                bestCount = hi;
            }
        }
        return expected > 0 ? 0 : bestCount;
    };
    char best = ',';
    // A file that starts with ' is quoted with ', whatever else would also split it evenly.
    if (!options.quoteGiven && size > 0) {
        char firstByte = 0;
        GG_CUDA_CHECK(cudaMemcpyAsync(&firstByte, buffer.data(), 1, cudaMemcpyDeviceToHost, gpu::stream().get()));
        gpu::stream().sync();
        if (firstByte == '\'' && consistent('\'', best) >= std::max(expected, 1)) {
            options.quote = '\'';
            return best;
        }
        best = ',';
    }
    const auto found = consistent(options.quote, best);
    // Nothing fits with the default quote: fields may be quoted with ' instead, when no QUOTE is given.
    if (!options.quoteGiven && found < (expected > 0 ? expected : 2)) {
        char other = ',';
        if (consistent('\'', other) >= std::max(expected, 2)) {
            options.quote = '\'';
            return other;
        }
    }
    return best;
}

CsvFields tokenizeCsv(const rmm::device_buffer& buffer, const CsvOptions& options,
    int numColumns, bool final) {
    auto data = static_cast<const char*>(buffer.data());
    auto size = static_cast<int64_t>(buffer.size());
    Dialect d{options.delimiter.value_or(','), options.quote, options.escape,
        options.escapeGiven || !options.autoDetect};
    CsvFields result;
    auto numChunks = std::max<int64_t>(1, (size + CHUNK - 1) / CHUNK);

    // 1. Quote state at each chunk start.
    rmm::device_uvector<uint8_t> maps(numChunks, gpu::stream(), mr());
    rmm::device_uvector<uint8_t> prefix(numChunks, gpu::stream(), mr());
    chunkMaps<<<gridFor(numChunks), BLOCK, 0, gpu::stream().get()>>>(data, size, numChunks, d,
        maps.data());
    GG_CUDA_CHECK(cudaGetLastError());
    thrust::exclusive_scan(policy(), maps.begin(), maps.end(), prefix.begin(), IDENTITY, Compose{});

    // 2. Row ends and delimiters outside quotes.
    rmm::device_uvector<int64_t> rowCounts(numChunks, gpu::stream(), mr());
    rmm::device_uvector<int64_t> delimCounts(numChunks, gpu::stream(), mr());
    findSeparators<<<gridFor(numChunks), BLOCK, 0, gpu::stream().get()>>>(data, size, final, numChunks, d,
        prefix.data(), rowCounts.data(), delimCounts.data(), nullptr, nullptr, nullptr, nullptr);
    GG_CUDA_CHECK(cudaGetLastError());
    rmm::device_uvector<int64_t> rowOffsets(numChunks + 1, gpu::stream(), mr());
    rmm::device_uvector<int64_t> delimOffsets(numChunks + 1, gpu::stream(), mr());
    GG_CUDA_CHECK(cudaMemsetAsync(rowOffsets.data(), 0, sizeof(int64_t), gpu::stream().get()));
    GG_CUDA_CHECK(cudaMemsetAsync(delimOffsets.data(), 0, sizeof(int64_t), gpu::stream().get()));
    thrust::inclusive_scan(policy(), rowCounts.begin(), rowCounts.end(), rowOffsets.begin() + 1);
    thrust::inclusive_scan(policy(), delimCounts.begin(), delimCounts.end(),
        delimOffsets.begin() + 1);
    int64_t numEnds = 0, numDelims = 0;
    GG_CUDA_CHECK(cudaMemcpyAsync(&numEnds, rowOffsets.data() + numChunks, 8,
        cudaMemcpyDeviceToHost, gpu::stream().get()));
    GG_CUDA_CHECK(cudaMemcpyAsync(&numDelims, delimOffsets.data() + numChunks, 8,
        cudaMemcpyDeviceToHost, gpu::stream().get()));
    char lastChar = '\n';
    if (size > 0) {
        GG_CUDA_CHECK(cudaMemcpyAsync(&lastChar, data + size - 1, 1, cudaMemcpyDeviceToHost,
            gpu::stream().get()));
    }
    uint8_t lastPrefix = IDENTITY, lastMap = IDENTITY;
    GG_CUDA_CHECK(cudaMemcpyAsync(&lastPrefix, prefix.data() + numChunks - 1, 1,
        cudaMemcpyDeviceToHost, gpu::stream().get()));
    GG_CUDA_CHECK(cudaMemcpyAsync(&lastMap, maps.data() + numChunks - 1, 1, cudaMemcpyDeviceToHost,
        gpu::stream().get()));
    gpu::stream().sync();
    // A last line without a newline, or ending inside quotes (where a newline does not end a row;
    // the row is then malformed), still forms a row.
    const uint8_t endState = (lastMap >> (2 * (lastPrefix & 3))) & 3;
    bool extra = final && size > 0 && ((lastChar != '\n' && lastChar != '\r') || endState != OUT);
    auto totalRows = numEnds + (extra ? 1 : 0);
    rmm::device_uvector<int64_t> ends(totalRows, gpu::stream(), mr());
    rmm::device_uvector<int64_t> delims(numDelims, gpu::stream(), mr());
    findSeparators<<<gridFor(numChunks), BLOCK, 0, gpu::stream().get()>>>(data, size, final, numChunks, d,
        prefix.data(), nullptr, nullptr, rowOffsets.data(), delimOffsets.data(), ends.data(),
        delims.data());
    GG_CUDA_CHECK(cudaGetLastError());
    if (extra) {
        GG_CUDA_CHECK(cudaMemcpyAsync(ends.data() + numEnds, &size, 8, cudaMemcpyHostToDevice,
            gpu::stream().get()));
    }

    // 3. Rows: [previous end + 1, end) without a trailing '\r'; empty lines dropped.
    rmm::device_uvector<int64_t> allStart(totalRows, gpu::stream(), mr());
    rmm::device_uvector<int64_t> allEnd(totalRows, gpu::stream(), mr());
    {
        auto e = ends.data();
        auto st = allStart.data();
        auto en = allEnd.data();
        thrust::for_each_n(policy(), thrust::counting_iterator<int64_t>(0), totalRows,
            [=] __device__(int64_t r) {
                auto s = r == 0 ? 0 : e[r - 1] + 1;
                auto f = e[r];
                if (f > s && data[f - 1] == '\r') {
                    f--;
                }
                st[r] = s;
                en[r] = f;
            });
    }
    // Empty lines are skipped, except in single-column files, where they are rows holding one
    // empty (NULL) field, as in the reference.
    rmm::device_uvector<int64_t> keep(totalRows, gpu::stream(), mr());
    bool keepBlank = numColumns == 1;
    auto keptEnd = thrust::copy_if(policy(), thrust::counting_iterator<int64_t>(0),
        thrust::counting_iterator<int64_t>(totalRows), keep.begin(),
        [st = allStart.data(), en = allEnd.data(), keepBlank] __device__(int64_t r) {
            return keepBlank || en[r] > st[r];
        });
    auto numRows = static_cast<size_type>(keptEnd - keep.begin());
    result.numRows = numRows;
    result.linesConsumed = totalRows;
    if (final || numEnds == 0) {
        result.bytesConsumed = final ? size : 0;
    } else {
        int64_t lastEnd = 0;
        GG_CUDA_CHECK(cudaMemcpyAsync(&lastEnd, ends.data() + numEnds - 1, 8,
            cudaMemcpyDeviceToHost, gpu::stream().get()));
        gpu::stream().sync();
        result.bytesConsumed = lastEnd + 1;
    }
    rmm::device_uvector<int64_t> rowStart(numRows, gpu::stream(), mr());
    rmm::device_uvector<int64_t> rowEnd(numRows, gpu::stream(), mr());
    rmm::device_uvector<int64_t> line(numRows, gpu::stream(), mr());
    {
        auto k = keep.data();
        auto st = allStart.data(), en = allEnd.data();
        auto rs = rowStart.data(), re = rowEnd.data(), ln = line.data();
        thrust::for_each_n(policy(), thrust::counting_iterator<size_type>(0), numRows,
            [=] __device__(size_type i) {
                rs[i] = st[k[i]];
                re[i] = en[k[i]];
                ln[i] = k[i] + 1;
            });
    }

    // 4. Fields per row.
    rmm::device_uvector<int64_t> first(numRows, gpu::stream(), mr());
    rmm::device_uvector<int64_t> last(numRows, gpu::stream(), mr());
    thrust::lower_bound(policy(), delims.begin(), delims.end(), rowStart.begin(), rowStart.end(),
        first.begin());
    thrust::lower_bound(policy(), delims.begin(), delims.end(), rowEnd.begin(), rowEnd.end(),
        last.begin());
    if (numColumns == 0) {
        if (numRows == 0) {
            numColumns = 1;
        } else {
            int64_t f = 0, l = 0;
            GG_CUDA_CHECK(cudaMemcpyAsync(&f, first.data(), 8, cudaMemcpyDeviceToHost,
                gpu::stream().get()));
            GG_CUDA_CHECK(cudaMemcpyAsync(&l, last.data(), 8, cudaMemcpyDeviceToHost,
                gpu::stream().get()));
            gpu::stream().sync();
            numColumns = static_cast<int>(l - f + 1);
        }
    }
    rmm::device_uvector<int64_t> fieldStart(static_cast<size_t>(numRows) * numColumns,
        gpu::stream(), mr());
    rmm::device_uvector<int64_t> fieldEnd(static_cast<size_t>(numRows) * numColumns,
        gpu::stream(), mr());
    rmm::device_uvector<int32_t> fieldCount(numRows, gpu::stream(), mr());
    rmm::device_uvector<uint8_t> bad(numRows, gpu::stream(), mr());
    if (numRows > 0) {
        fieldSpans<<<gridFor(numRows), BLOCK, 0, gpu::stream().get()>>>(data, numRows, numColumns,
            rowStart.data(), rowEnd.data(), delims.data(), first.data(), last.data(),
            fieldStart.data(), fieldEnd.data(), fieldCount.data(), bad.data());
        GG_CUDA_CHECK(cudaGetLastError());
    }

    // 5. One strings column per CSV column.
    std::string nullChars;
    std::vector<int32_t> nullOffsets{0};
    for (auto& s : options.nullStrings) {
        nullChars += s;
        nullOffsets.push_back(static_cast<int32_t>(nullChars.size()));
    }
    rmm::device_uvector<char> dNulls(std::max<size_t>(1, nullChars.size()), gpu::stream(), mr());
    rmm::device_uvector<int32_t> dNullOffsets(nullOffsets.size(), gpu::stream(), mr());
    GG_CUDA_CHECK(cudaMemcpyAsync(dNulls.data(), nullChars.data(), nullChars.size(),
        cudaMemcpyHostToDevice, gpu::stream().get()));
    GG_CUDA_CHECK(cudaMemcpyAsync(dNullOffsets.data(), nullOffsets.data(), nullOffsets.size() * 4,
        cudaMemcpyHostToDevice, gpu::stream().get()));
    auto numNulls = static_cast<int>(options.nullStrings.size());
    // Sizes, validity, offsets and null masks of all columns first, then one readback of every
    // column's total size and null count, then the character data.
    auto cells = static_cast<int64_t>(numRows) * numColumns;
    rmm::device_uvector<int32_t> sizes(cells, gpu::stream(), mr());
    rmm::device_uvector<uint8_t> valid(cells, gpu::stream(), mr());
    std::vector<rmm::device_uvector<int64_t>> offsets;
    auto words = cudf::bitmask_allocation_size_bytes(numRows) / sizeof(cudf::bitmask_type);
    rmm::device_uvector<cudf::bitmask_type> masks(words * numColumns, gpu::stream(), mr());
    rmm::device_uvector<int64_t> totals(2 * numColumns, gpu::stream(), mr()); // size, nulls
    GG_CUDA_CHECK(cudaMemsetAsync(totals.data(), 0, totals.size() * 8, gpu::stream().get()));
    for (int c = 0; c < numColumns; c++) {
        auto fs = fieldStart.data() + static_cast<int64_t>(c) * numRows;
        auto fe = fieldEnd.data() + static_cast<int64_t>(c) * numRows;
        auto sz = sizes.data() + static_cast<int64_t>(c) * numRows;
        auto vd = valid.data() + static_cast<int64_t>(c) * numRows;
        if (numRows > 0) {
            fieldSizes<<<gridFor(numRows), BLOCK, 0, gpu::stream().get()>>>(data, numRows, fs, fe,
                d, dNulls.data(), dNullOffsets.data(), numNulls, sz, vd, bad.data());
            GG_CUDA_CHECK(cudaGetLastError());
        }
        offsets.emplace_back(numRows + 1, gpu::stream(), mr());
        auto& off = offsets.back();
        GG_CUDA_CHECK(cudaMemsetAsync(off.data(), 0, 8, gpu::stream().get()));
        thrust::inclusive_scan(policy(), sz, sz + numRows, off.begin() + 1,
            cuda::std::plus<int64_t>{});
        auto mask = masks.data() + words * c;
        auto tot = totals.data() + 2 * c;
        auto offData = off.data();
        auto n = numRows;
        thrust::for_each_n(policy(), thrust::counting_iterator<int64_t>(0),
            static_cast<int64_t>(words), [=] __device__(int64_t w) {
                cudf::bitmask_type word = 0;
                int nulls = 0;
                for (int b = 0; b < 32; b++) {
                    auto r = w * 32 + b;
                    if (r < n) {
                        if (vd[r]) {
                            word |= cudf::bitmask_type{1} << b;
                        } else {
                            nulls++;
                        }
                    }
                }
                mask[w] = word;
                if (nulls) {
                    atomicAdd(reinterpret_cast<unsigned long long*>(tot + 1),
                        static_cast<unsigned long long>(nulls));
                }
                if (w == 0) {
                    tot[0] = offData[n];
                }
            });
    }
    std::vector<int64_t> hostTotals(2 * numColumns);
    GG_CUDA_CHECK(cudaMemcpyAsync(hostTotals.data(), totals.data(), totals.size() * 8,
        cudaMemcpyDeviceToHost, gpu::stream().get()));
    gpu::stream().sync();
    for (int c = 0; c < numColumns; c++) {
        auto total = hostTotals[2 * c];
        auto nulls = static_cast<size_type>(hostTotals[2 * c + 1]);
        auto fs = fieldStart.data() + static_cast<int64_t>(c) * numRows;
        auto fe = fieldEnd.data() + static_cast<int64_t>(c) * numRows;
        auto vd = valid.data() + static_cast<int64_t>(c) * numRows;
        auto& off = offsets[c];
        rmm::device_buffer chars(static_cast<size_t>(total), gpu::stream(), mr());
        if (numRows > 0) {
            fieldWrite<<<gridFor(numRows), BLOCK, 0, gpu::stream().get()>>>(data, numRows, fs, fe,
                d, off.data(), vd, static_cast<char*>(chars.data()));
            GG_CUDA_CHECK(cudaGetLastError());
        }
        rmm::device_buffer mask{0, gpu::stream(), mr()};
        if (nulls > 0) {
            mask = rmm::device_buffer(masks.data() + words * c, words * sizeof(cudf::bitmask_type),
                gpu::stream(), mr());
        }
        std::unique_ptr<cudf::column> offsetsCol;
        if (total < INT32_MAX) {
            rmm::device_uvector<int32_t> off32(numRows + 1, gpu::stream(), mr());
            thrust::transform(policy(), off.begin(), off.end(), off32.begin(),
                [] __device__(int64_t v) { return static_cast<int32_t>(v); });
            offsetsCol = std::make_unique<cudf::column>(std::move(off32), rmm::device_buffer{}, 0);
        } else {
            offsetsCol = std::make_unique<cudf::column>(std::move(off), rmm::device_buffer{}, 0);
        }
        result.columns.push_back(cudf::make_strings_column(numRows, std::move(offsetsCol),
            std::move(chars), nulls, std::move(mask)));
    }
    result.badRow = std::make_unique<cudf::column>(cudf::data_type{cudf::type_id::BOOL8}, numRows,
        bad.release(), rmm::device_buffer{}, 0);
    result.fieldCount = std::make_unique<cudf::column>(std::move(fieldCount), rmm::device_buffer{}, 0);
    result.line = std::make_unique<cudf::column>(std::move(line), rmm::device_buffer{}, 0);
    gpu::stream().sync();
    return result;
}

} // namespace creekdb::storage
