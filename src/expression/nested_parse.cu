// FN-CST: STRING -> LIST / ARRAY / MAP / STRUCT on the GPU. Each level is split into element
// substrings by a per-row scanner (brackets, braces and quotes nest), the substrings are cast to
// the element type recursively with castColumn, and the nested column is assembled around them.
// Formats: [e1, e2, ...], {k1=v1, ...} for maps, {name: value, ...} for structs (any field order,
// missing fields NULL); empty elements and NULL are NULL.

#include <cudf/column/column_factories.hpp>
#include <cudf/lists/count_elements.hpp>
#include <cudf/lists/lists_column_view.hpp>
#include <cudf/lists/stream_compaction.hpp>
#include <rmm/device_uvector.hpp>
#include <rmm/exec_policy.hpp>
#include <thrust/scan.h>

#include "common/cudf_types.h"
#include "expression/cast.h"
#include "expression/detail/kernels.cuh"
#include "expression/detail/strings.cuh"
#include "expression/value_conversion.h"
#include "creekdb/exception.h"

namespace creekdb {

namespace {

struct Segment {
    const char* data;
    int32_t len;
};

__device__ void trimSpan(const char*& b, const char*& e) {
    kernels::trim(b, e);
}

__device__ bool hasChar(const char* p, const char* e, char c) {
    for (; p < e; p++) {
        if (*p == c) {
            return true;
        }
    }
    return false;
}

// Calls f(begin, end) for every top-level element between the outer delimiters of [b, e).
// Returns false when the text is malformed.
template<typename F>
__device__ bool scanElements(const char* b, const char* e, char open, char close, F f) {
    trimSpan(b, e);
    if (e - b < 2 || *b != open || e[-1] != close) {
        return false;
    }
    b++;
    e--;
    const char* p = b;
    const char* start = b;
    int depth = 0;
    char quote = 0;
    char previous = 0;
    bool any = false;
    for (; p < e; p++) {
        const char c = *p;
        if (quote) {
            if (c == quote) {
                quote = 0;
            }
            continue;
        }
        // In a list a quote opens only where a value starts (ca's is a plain string); in the fields
        // of a struct or map anywhere.
        const bool valueStart = open == '{' || previous == 0 || previous == '[' || previous == '{' ||
                                previous == '(' || previous == ',' || previous == '=' || previous == ':';
        if (c != ' ') {
            previous = c;
        }
        if ((c == '"' || c == '\'') && valueStart) {
            // At the top of a list a quote that nothing closes is a plain character, as in the reference.
            if (open != '[' || depth != 0 || hasChar(p + 1, e, c)) {
                quote = c;
            }
        } else if (c == '[' || c == '{' || c == '(') {
            depth++;
        } else if (c == ']' || c == '}' || c == ')') {
            if (--depth < 0) {
                return false;
            }
        } else if (c == ',' && depth == 0) {
            f(start, p);
            start = p + 1;
            any = true;
        }
    }
    if (depth != 0 || quote) {
        return false;
    }
    // The last element; "[]" (only white space inside) has none.
    const char* lb = start;
    const char* le = e;
    trimSpan(lb, le);
    if (any || lb < le) {
        f(start, e);
    }
    return true;
}

// Position of the first top-level `sep` in [b, e), or e.
__device__ const char* findTopLevel(const char* b, const char* e, char sep) {
    int depth = 0;
    char quote = 0;
    for (const char* p = b; p < e; p++) {
        const char c = *p;
        if (quote) {
            if (c == quote) {
                quote = 0;
            }
            continue;
        }
        if (c == '"' || c == '\'') {
            quote = c;
        } else if (c == '[' || c == '{' || c == '(') {
            depth++;
        } else if (c == ']' || c == '}' || c == ')') {
            depth--;
        } else if (c == sep && depth == 0) {
            return p;
        }
    }
    return e;
}

// Element texts -> STRING column; "" and NULL (any case) are NULL.
struct SegmentStrings {
    const Segment* segs;
    __device__ int length(cudf::size_type i) const {
        const char* b = segs[i].data;
        if (!b) {
            return -1;
        }
        const char* e = b + segs[i].len;
        trimSpan(b, e);
        if (b == e || kernels::equalsLower(b, e, "null")) {
            return -1;
        }
        return static_cast<int>(e - b);
    }
    __device__ void write(cudf::size_type i, char* out) const {
        const char* b = segs[i].data;
        const char* e = b + segs[i].len;
        trimSpan(b, e);
        memcpy(out, b, e - b);
    }
};

std::unique_ptr<cudf::column> segmentStrings(const rmm::device_uvector<Segment>& segs) {
    return kernels::makeStrings(static_cast<cudf::size_type>(segs.size()), SegmentStrings{segs.data()});
}

[[noreturn]] void malformed(cudf::column_view v, const LogicalType& to, int64_t row) {
    throw ConversionException("Cast failed. " +
                              toValue(v, TypeID::STRING, static_cast<cudf::size_type>(row)).toString() +
                              " is not in " + to.toString() + " range.");
}

// LIST / ARRAY / MAP: elements of every row.
std::unique_ptr<cudf::column> parseList(cudf::column_view v, const LogicalType& to) {
    const auto n = v.size();
    auto in = kernels::strColumn(v);
    const bool isMap = to.id() == TypeID::MAP;
    const char open = isMap ? '{' : '[';
    const char close = isMap ? '}' : ']';
    rmm::device_uvector<int64_t> counts(static_cast<size_t>(n) + 1, gpu::stream(), gpu::memoryResource());
    auto* c = counts.data();
    kernels::ErrorFlag flag;
    auto err = flag.ref();
    auto [mask, nulls] = kernels::makeValidity(n, [=] __device__(cudf::size_type i) {
        c[i] = 0;
        if (!in.valid(i)) {
            return false;
        }
        const auto s = in[i];
        int64_t k = 0;
        bool entries = true; // a map's element has a key and a value
        const bool wellFormed = scanElements(s.data(), s.data() + s.size_bytes(), open, close, [&](const char* b, const char* e) {
            k++;
            entries = entries && (!isMap || findTopLevel(b, e, '=') != e);
        });
        if (!wellFormed || !entries) {
            err.raise(i);
            return false;
        }
        c[i] = k;
        return true;
    });
    if (auto e = flag.check()) {
        malformed(v, to, e->row);
    }
    GG_CUDA_CHECK(cudaMemsetAsync(c + n, 0, sizeof(int64_t), gpu::stream().get()));
    thrust::exclusive_scan(rmm::exec_policy_nosync(gpu::stream(), gpu::memoryResource()), c, c + n + 1, c);
    int64_t total = 0;
    GG_CUDA_CHECK(cudaMemcpyAsync(&total, c + n, sizeof(int64_t), cudaMemcpyDeviceToHost, gpu::stream().get()));
    gpu::stream().sync();
    if (total > std::numeric_limits<int32_t>::max()) { // M-20: before the offsets are cut to INT32
        throw ConversionException("Cast failed: the lists hold more than 2^31-1 elements in all.");
    }
    rmm::device_uvector<Segment> keys(total, gpu::stream(), gpu::memoryResource());
    rmm::device_uvector<Segment> values(isMap ? total : 0, gpu::stream(), gpu::memoryResource());
    auto* ks = keys.data();
    auto* vs = values.data();
    auto offsets = cudf::make_numeric_column(cudf::data_type{cudf::type_id::INT32}, n + 1,
        cudf::mask_state::UNALLOCATED, gpu::stream(), gpu::memoryResource());
    auto* off = offsets->mutable_view().data<int32_t>();
    kernels::forEach(static_cast<int64_t>(n) + 1, [=] __device__(int64_t i) {
        off[i] = static_cast<int32_t>(c[i]);
        if (i == n || !in.valid(static_cast<cudf::size_type>(i))) {
            return;
        }
        const auto s = in[static_cast<cudf::size_type>(i)];
        int64_t k = c[i];
        scanElements(s.data(), s.data() + s.size_bytes(), open, close,
            [&](const char* b, const char* e) {
                if (isMap) {
                    const char* eq = findTopLevel(b, e, '=');
                    ks[k] = Segment{b, static_cast<int32_t>(eq - b)};
                    vs[k] = eq < e ? Segment{eq + 1, static_cast<int32_t>(e - eq - 1)} : Segment{nullptr, 0};
                } else {
                    ks[k] = Segment{b, static_cast<int32_t>(e - b)};
                }
                k++;
            });
    });
    std::unique_ptr<cudf::column> child;
    if (isMap) {
        const auto& entry = to.childType();
        std::vector<std::unique_ptr<cudf::column>> fields;
        auto keyText = segmentStrings(keys);
        auto valueText = segmentStrings(values);
        fields.push_back(castColumn(keyText->view(), TypeID::STRING, *entry.fields()[0].type));
        if (fields[0]->null_count() > 0) {
            throw ConversionException("Map does not allow null as key.");
        }
        fields.push_back(castColumn(valueText->view(), TypeID::STRING, *entry.fields()[1].type));
        child = cudf::make_structs_column(static_cast<cudf::size_type>(total), std::move(fields), 0,
            rmm::device_buffer{}, gpu::stream(), gpu::memoryResource());
    } else {
        auto text = segmentStrings(keys);
        child = castColumn(text->view(), TypeID::STRING, to.childType());
    }
    auto result = cudf::make_lists_column(n, std::move(offsets), std::move(child), nulls, std::move(mask));
    if (isMap && total > 0) {
        // Each row's keys against its distinct keys, as COPY does.
        cudf::lists_column_view lists(result->view());
        const cudf::column_view keyLists(cudf::data_type{cudf::type_id::LIST}, n, nullptr, result->view().null_mask(),
            result->null_count(), 0, {lists.offsets(), lists.child().child(0)});
        auto distinct = cudf::lists::distinct(cudf::lists_column_view(keyLists), cudf::null_equality::EQUAL,
            cudf::nan_equality::ALL_EQUAL, cudf::duplicate_keep_option::KEEP_ANY, gpu::stream(), gpu::memoryResource());
        auto all = cudf::lists::count_elements(cudf::lists_column_view(keyLists), gpu::stream(), gpu::memoryResource());
        auto unique = cudf::lists::count_elements(cudf::lists_column_view(distinct->view()), gpu::stream(), gpu::memoryResource());
        auto a = kernels::inColumn<int32_t>(all->view());
        auto u = kernels::inColumn<int32_t>(unique->view());
        kernels::ErrorFlag repeated;
        auto mark = repeated.ref();
        kernels::forEach(n, [=] __device__(int64_t i) {
            const auto row = static_cast<cudf::size_type>(i);
            if (a.valid(row) && a[row] != u[row]) {
                mark.raise(row);
            }
        });
        if (repeated.check()) {
            throw ConversionException("Map does not allow duplicate keys.");
        }
    }
    if (to.id() == TypeID::ARRAY) {
        // Delegate the size check to the LIST -> ARRAY cast.
        auto asList = LogicalType::list(to.childType());
        return castColumn(result->view(), asList, to);
    }
    return result;
}

// STRUCT: one substring per target field, found by name.
std::unique_ptr<cudf::column> parseStruct(cudf::column_view v, const LogicalType& to) {
    const auto n = v.size();
    auto in = kernels::strColumn(v);
    const auto& fields = to.fields();
    const auto numFields = static_cast<int>(fields.size());
    // Field names (lower case) packed for the device.
    std::string names;
    std::vector<int32_t> nameOffsets{0};
    for (const auto& f : fields) {
        for (char ch : f.name) {
            names += static_cast<char>(std::tolower(static_cast<unsigned char>(ch)));
        }
        nameOffsets.push_back(static_cast<int32_t>(names.size()));
    }
    rmm::device_buffer dNames(names.data(), names.size(), gpu::stream(), gpu::memoryResource());
    rmm::device_buffer dOffsets(nameOffsets.data(), nameOffsets.size() * sizeof(int32_t), gpu::stream(),
        gpu::memoryResource());
    const char* nm = static_cast<const char*>(dNames.data());
    const int32_t* no = static_cast<const int32_t*>(dOffsets.data());
    rmm::device_uvector<Segment> segs(static_cast<size_t>(n) * numFields, gpu::stream(), gpu::memoryResource());
    auto* sg = segs.data();
    kernels::ErrorFlag flag;
    auto err = flag.ref();
    auto [mask, nulls] = kernels::makeValidity(n, [=] __device__(cudf::size_type i) {
        for (int f = 0; f < numFields; f++) {
            sg[static_cast<int64_t>(f) * n + i] = Segment{nullptr, 0};
        }
        if (!in.valid(i)) {
            return false;
        }
        const auto s = in[i];
        bool ok = true;
        const bool wellFormed = scanElements(s.data(), s.data() + s.size_bytes(), '{', '}',
            [&](const char* b, const char* e) {
                const char* colon = findTopLevel(b, e, ':');
                if (colon == e) {
                    ok = false;
                    return;
                }
                const char* kb = b;
                const char* ke = colon;
                trimSpan(kb, ke);
                for (int f = 0; f < numFields; f++) {
                    const int len = no[f + 1] - no[f];
                    if (ke - kb != len) {
                        continue;
                    }
                    bool same = true;
                    for (int j = 0; j < len && same; j++) {
                        same = kernels::lower(kb[j]) == nm[no[f] + j];
                    }
                    if (same) {
                        sg[static_cast<int64_t>(f) * n + i] =
                            Segment{colon + 1, static_cast<int32_t>(e - colon - 1)};
                        return;
                    }
                }
                ok = false; // unknown field
            });
        if (!wellFormed || !ok) {
            err.raise(i);
            return false;
        }
        return true;
    });
    if (auto e = flag.check()) {
        malformed(v, to, e->row);
    }
    std::vector<std::unique_ptr<cudf::column>> children;
    const auto childTypes = structChildTypes(to);
    for (int f = 0; f < numFields; f++) {
        auto text = kernels::makeStrings(n, SegmentStrings{sg + static_cast<int64_t>(f) * n});
        children.push_back(castColumn(text->view(), TypeID::STRING, childTypes[f]));
    }
    return cudf::make_structs_column(n, std::move(children), nulls, std::move(mask), gpu::stream(),
        gpu::memoryResource());
}

} // namespace

std::unique_ptr<cudf::column> parseNested(cudf::column_view strings, const LogicalType& to) {
    switch (to.id()) {
    case TypeID::LIST:
    case TypeID::ARRAY:
    case TypeID::MAP: return parseList(strings, to);
    case TypeID::STRUCT: return parseStruct(strings, to);
    default: throw NotImplementedException("Casting STRING to " + to.toString() + " is not supported.");
    }
}

namespace {

struct BracedListText {
    cudf::column_device_view d;
    bool wrap;

    __device__ int64_t encode(cudf::size_type i, char* out) const {
        const auto str = d.element<cudf::string_view>(i);
        const char* p = str.data();
        const char* e = p + str.size_bytes();
        while (p < e && *p == ' ') {
            p++;
        }
        while (e > p && e[-1] == ' ') {
            e--;
        }
        // One bracket group around everything: the list's own brackets.
        if (p < e && *p == '[') {
            int depth = 0;
            const char* q = p;
            for (; q < e; q++) {
                depth += *q == '[' ? 1 : *q == ']' ? -1 : 0;
                if (depth == 0) {
                    break;
                }
            }
            if (q == e - 1) {
                p++;
                e--;
            }
        }
        int64_t n = 0; // up to 3x the input (one pair of brackets per element)
        auto put = [&](char c) {
            if (out) {
                out[n] = c;
            }
            n++;
        };
        put('[');
        for (const char* q = p; p < e || q == p;) {
            int depth = 0;
            const char* r = q;
            for (; r < e; r++) {
                depth += (*r == '[' || *r == '{') ? 1 : (*r == ']' || *r == '}') ? -1 : 0;
                if (*r == ';' && depth == 0) {
                    break;
                }
            }
            const bool bare = wrap && r > q && *q != '[';
            if (bare) {
                put('[');
            }
            for (const char* c = q; c < r; c++) {
                put(*c);
            }
            if (bare) {
                put(']');
            }
            if (r >= e) {
                break;
            }
            put(',');
            q = r + 1;
        }
        put(']');
        return n;
    }
    __device__ int64_t length(cudf::size_type i) const { return d.is_null(i) ? int64_t{-1} : encode(i, nullptr); }
    __device__ void write(cudf::size_type i, char* out) const { encode(i, out); }
};

} // namespace

std::unique_ptr<cudf::column> bracedListText(cudf::column_view text, bool wrapElements) {
    auto d = kernels::deviceView(text);
    return kernels::makeStrings(text.size(), BracedListText{*d, wrapElements});
}

} // namespace creekdb
