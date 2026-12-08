// JSON functions (guide/09 XT-41). Parsing functions run one thread per document over the
// device scanner of json_device.cuh; JSON_CONTAINS, JSON_STRUCTURE and JSON_MERGE_PATCH work on
// per-document node tapes (json_tape.cuh); serialization (TO_JSON and friends) is composed from
// cuDF string operations and small kernels. All of it runs on the GPU.
//
// JSON values are STRINGs (guide/09 XT-40: stored as strings); functions return normalized JSON
// text as the reference does.
#include <cudf/column/column_factories.hpp>
#include <cudf/copying.hpp>
#include <cudf/lists/lists_column_view.hpp>
#include <cudf/null_mask.hpp>
#include <cudf/replace.hpp>
#include <cudf/scalar/scalar.hpp>
#include <cudf/strings/combine.hpp>
#include <cudf/strings/strings_column_view.hpp>
#include <cudf/structs/structs_column_view.hpp>
#include <cudf/table/table_view.hpp>
#include <rmm/device_uvector.hpp>
#include <rmm/exec_policy.hpp>
#include <thrust/scan.h>

#include <optional>
#include <string>
#include <vector>

#include "expression/cast.h"
#include <limits>
#include <thrust/functional.h>
#include <thrust/reduce.h>
#include "expression/detail/kernels.cuh"
#include "expression/detail/strings.cuh"
#include "extension/json/json_device.cuh"
#include "extension/json/json_functions.h"
#include "extension/json/json_tape.cuh"
#include "creekdb/exception.h"

namespace creekdb::json {

namespace {

using cudf::size_type;
using kernels::StrIn;

std::unique_ptr<cudf::column> allNullStrings(size_type n) {
    return cudf::make_column_from_scalar(cudf::string_scalar("", false, gpu::stream(), gpu::memoryResource()), n,
                                         gpu::stream(), gpu::memoryResource());
}

void raiseMalformed(kernels::ErrorFlag& flag, const char* function) {
    if (auto e = flag.check()) {
        throw RuntimeException(std::string(function) + ": malformed JSON in row " + std::to_string(e->row) + ".");
    }
}

// ------------------------------------------------------------------------------- path parsing

struct HostPath {
    std::vector<PathStep> steps;
    std::string text;
};

void addStep(HostPath& p, const std::string& key) {
    PathStep s{static_cast<int32_t>(p.text.size()), static_cast<int32_t>(key.size()), -1};
    if (!key.empty() && key.size() < 19 && key.find_first_not_of("0123456789") == std::string::npos) {
        s.index = std::stoll(key);
    }
    p.text += key;
    p.steps.push_back(s);
}

// "$", "$.a.b", "$.a[1]", "$['a b']", or "a/1/b"; an integer selects an array element.
HostPath parsePath(const Value& v) {
    HostPath p;
    if (v.type().isInteger()) {
        __int128 i = 0;
        switch (v.type().id()) {
        case TypeID::INT8: i = v.get<int8_t>(); break;
        case TypeID::INT16: i = v.get<int16_t>(); break;
        case TypeID::INT32: i = v.get<int32_t>(); break;
        case TypeID::UINT8: i = v.get<uint8_t>(); break;
        case TypeID::UINT16: i = v.get<uint16_t>(); break;
        case TypeID::UINT32: i = v.get<uint32_t>(); break;
        case TypeID::UINT64: i = v.get<uint64_t>(); break;
        default: i = v.get<int64_t>();
        }
        addStep(p, std::to_string(static_cast<int64_t>(i)));
        return p;
    }
    const std::string s = v.str();
    if (s.empty() || s[0] != '$') {
        size_t start = s.size() > 0 && s[0] == '/' ? 1 : 0;
        while (start <= s.size()) {
            const size_t slash = s.find('/', start);
            addStep(p, s.substr(start, slash == std::string::npos ? std::string::npos : slash - start));
            if (slash == std::string::npos) {
                break;
            }
            start = slash + 1;
        }
        return p;
    }
    size_t i = 1;
    auto bad = [&] { return BinderException("Invalid JSON path: " + s); };
    while (i < s.size()) {
        if (s[i] == '.') {
            ++i;
            if (i < s.size() && s[i] == '"') {
                const size_t close = s.find('"', i + 1);
                if (close == std::string::npos) {
                    throw bad();
                }
                addStep(p, s.substr(i + 1, close - i - 1));
                i = close + 1;
                continue;
            }
            size_t end = i;
            while (end < s.size() && s[end] != '.' && s[end] != '[') {
                ++end;
            }
            if (end == i) {
                throw bad();
            }
            addStep(p, s.substr(i, end - i));
            i = end;
        } else if (s[i] == '[') {
            const size_t close = s.find(']', i);
            if (close == std::string::npos) {
                throw bad();
            }
            std::string inside = s.substr(i + 1, close - i - 1);
            if (inside.size() >= 2 && (inside.front() == '\'' || inside.front() == '"') && inside.back() == inside.front()) {
                inside = inside.substr(1, inside.size() - 2);
            } else if (inside.empty() || inside.find_first_not_of("0123456789") != std::string::npos) {
                throw bad();
            }
            addStep(p, inside);
            i = close + 1;
        } else {
            throw bad();
        }
    }
    return p;
}

// The path on the device, alive with the object.
struct PathOnDevice {
    rmm::device_uvector<PathStep> steps;
    rmm::device_uvector<char> text;
    DevicePath view;

    explicit PathOnDevice(const HostPath& p)
        : steps(p.steps.size(), gpu::stream(), gpu::memoryResource()),
          text(p.text.size(), gpu::stream(), gpu::memoryResource()) {
        if (!p.steps.empty()) {
            GG_CUDA_CHECK(cudaMemcpyAsync(steps.data(), p.steps.data(), p.steps.size() * sizeof(PathStep),
                                          cudaMemcpyHostToDevice, gpu::stream().get()));
        }
        if (!p.text.empty()) {
            GG_CUDA_CHECK(cudaMemcpyAsync(text.data(), p.text.data(), p.text.size(), cudaMemcpyHostToDevice,
                                          gpu::stream().get()));
        }
        view = DevicePath{steps.data(), static_cast<int>(p.steps.size()), text.data()};
    }
};

const Value& constantPath(const Operand& op, const char* function) {
    if (!op.isConstant()) {
        throw NotImplementedException(std::string(function) + ": the path must be a constant.");
    }
    return op.value();
}

// --------------------------------------------------------------------------- parsing functions

std::unique_ptr<cudf::column> jsonValid(std::vector<Operand>& args, const ExecContext& ec) {
    auto a = kernels::strArg(args[0]);
    const StrIn in = a.in;
    return kernels::map<bool>(cudf::data_type{cudf::type_id::BOOL8}, ec.numRows,
                              [in] __device__(size_type i, bool& out) {
                                  if (!in.valid(i)) {
                                      return false;
                                  }
                                  const auto s = in[i];
                                  const char* vb;
                                  const char* ve;
                                  out = parseDocument(s.data(), s.data() + s.size_bytes(), vb, ve);
                                  return true;
                              });
}

// Rows of `in` as normalized JSON of the value at `path` (null when absent).
struct ExtractWriter {
    StrIn in;
    DevicePath path;
    kernels::ErrorRef error;

    __device__ bool locate(size_type i, const char*& vb, const char*& ve) const {
        if (!in.valid(i)) {
            return false;
        }
        const auto s = in[i];
        if (!parseDocument(s.data(), s.data() + s.size_bytes(), vb, ve)) {
            error.raise(i);
            return false;
        }
        return navigate(vb, ve, path);
    }
    __device__ int64_t length(size_type i) const {
        const char* vb;
        const char* ve;
        return locate(i, vb, ve) ? writeValue(vb, ve, nullptr) : int64_t{-1};
    }
    __device__ void write(size_type i, char* out) const {
        const char* vb;
        const char* ve;
        if (locate(i, vb, ve)) {
            writeValue(vb, ve, out);
        }
    }
};

std::unique_ptr<cudf::column> extractColumn(const Operand& doc, const HostPath& path, size_type n,
    const char* function) {
    auto a = kernels::strArg(doc);
    PathOnDevice p(path);
    kernels::ErrorFlag flag;
    auto out = kernels::makeStrings(n, ExtractWriter{a.in, p.view, flag.ref()});
    raiseMalformed(flag, function);
    return out;
}

std::unique_ptr<cudf::column> jsonNormalize(std::vector<Operand>& args, const ExecContext& ec) {
    return extractColumn(args[0], HostPath{}, ec.numRows, "JSON");
}

std::unique_ptr<cudf::column> jsonExtract(std::vector<Operand>& args, const ExecContext& ec) {
    const Value& path = constantPath(args[1], "JSON_EXTRACT");
    if (path.isNull()) {
        return allNullStrings(ec.numRows);
    }
    return extractColumn(args[0], parsePath(path), ec.numRows, "JSON_EXTRACT");
}

std::unique_ptr<cudf::column> jsonArrayLength(std::vector<Operand>& args, const ExecContext& ec) {
    auto a = kernels::strArg(args[0]);
    const StrIn in = a.in;
    std::optional<PathOnDevice> path;
    if (args.size() > 1) {
        path.emplace(parsePath(constantPath(args[1], "JSON_ARRAY_LENGTH")));
    }
    const DevicePath p = path ? path->view : DevicePath{};
    kernels::ErrorFlag flag;
    const auto error = flag.ref();
    auto out = kernels::map<uint32_t>(cudf::data_type{cudf::type_id::UINT32}, ec.numRows,
                                      [in, p, error] __device__(size_type i, uint32_t& out) {
                                          if (!in.valid(i)) {
                                              return false;
                                          }
                                          const auto s = in[i];
                                          const char* vb;
                                          const char* ve;
                                          if (!parseDocument(s.data(), s.data() + s.size_bytes(), vb, ve)) {
                                              error.raise(i);
                                              return false;
                                          }
                                          if (!navigate(vb, ve, p)) {
                                              return false;
                                          }
                                          out = 0;
                                          if (*vb != '[') {
                                              return true;
                                          }
                                          const char* q = skipWs(vb + 1, ve);
                                          while (*q != ']') {
                                              q = skipWs(skipValue(q, ve), ve);
                                              ++out;
                                              if (*q == ',') {
                                                  q = skipWs(q + 1, ve);
                                              }
                                          }
                                          return true;
                                      });
    raiseMalformed(flag, "JSON_ARRAY_LENGTH");
    return out;
}

// JSON_TYPE: OBJECT, ARRAY, VARCHAR, BOOLEAN, NULL, UBIGINT, BIGINT, DOUBLE.
struct TypeWriter {
    StrIn in;
    DevicePath path;
    kernels::ErrorRef error;

    __device__ const char* name(size_type i) const {
        if (!in.valid(i)) {
            return nullptr;
        }
        const auto s = in[i];
        const char* vb;
        const char* ve;
        if (!parseDocument(s.data(), s.data() + s.size_bytes(), vb, ve)) {
            error.raise(i);
            return nullptr;
        }
        if (!navigate(vb, ve, path)) {
            return nullptr;
        }
        switch (*vb) {
        case '{': return "OBJECT";
        case '[': return "ARRAY";
        case '"': return "VARCHAR";
        case 't':
        case 'f': return "BOOLEAN";
        case 'n': return "NULL";
        default:
            for (const char* q = vb; q < ve; ++q) {
                if (*q == '.' || *q == 'e' || *q == 'E') {
                    return "DOUBLE";
                }
            }
            return *vb == '-' ? "BIGINT" : "UBIGINT";
        }
    }
    __device__ int length(size_type i) const {
        const char* n = name(i);
        if (n == nullptr) {
            return -1;
        }
        int len = 0;
        while (n[len]) {
            ++len;
        }
        return len;
    }
    __device__ void write(size_type i, char* out) const {
        const char* n = name(i);
        for (int k = 0; n && n[k]; ++k) {
            out[k] = n[k];
        }
    }
};

std::unique_ptr<cudf::column> jsonType(std::vector<Operand>& args, const ExecContext& ec) {
    auto a = kernels::strArg(args[0]);
    std::optional<PathOnDevice> path;
    if (args.size() > 1) {
        path.emplace(parsePath(constantPath(args[1], "JSON_TYPE")));
    }
    kernels::ErrorFlag flag;
    auto out = kernels::makeStrings(ec.numRows, TypeWriter{a.in, path ? path->view : DevicePath{}, flag.ref()});
    raiseMalformed(flag, "JSON_TYPE");
    return out;
}

// Calls visit(k, key) for the keys of row i's top-level object; k counts from listOffsets[i].
template <typename V>
__device__ void forEachKey(const StrIn& in, const int32_t* listOffsets, size_type i, V visit) {
    if (!in.valid(i) || listOffsets[i] == listOffsets[i + 1]) {
        return;
    }
    const auto s = in[i];
    const char* vb;
    const char* ve;
    parseDocument(s.data(), s.data() + s.size_bytes(), vb, ve);
    const char* q = skipWs(vb + 1, ve);
    int32_t k = listOffsets[i];
    while (*q == '"') {
        visit(k++, q);
        q = skipWs(skipValue(skipWs(skipWs(skipString(q, ve), ve) + 1, ve), ve), ve);
        if (*q == ',') {
            q = skipWs(q + 1, ve);
        }
    }
}

// JSON_KEYS: the keys of a top-level object as STRING[] ([] for other values).
std::unique_ptr<cudf::column> jsonKeys(std::vector<Operand>& args, const ExecContext& ec) {
    const size_type n = ec.numRows;
    auto a = kernels::strArg(args[0]);
    const StrIn in = a.in;
    kernels::ErrorFlag flag;
    const auto error = flag.ref();
    // Pass 1: keys per row (validity of the list = validity of the input).
    rmm::device_uvector<int32_t> offsets(static_cast<size_t>(n) + 1, gpu::stream(), gpu::memoryResource());
    int32_t* counts = offsets.data();
    auto [mask, nulls] = kernels::makeValidity(n, [=] __device__(size_type i) {
        counts[i] = 0;
        if (!in.valid(i)) {
            return false;
        }
        const auto s = in[i];
        const char* vb;
        const char* ve;
        if (!parseDocument(s.data(), s.data() + s.size_bytes(), vb, ve)) {
            error.raise(i);
            return false;
        }
        if (*vb == '{') {
            const char* q = skipWs(vb + 1, ve);
            int32_t c = 0;
            while (*q == '"') {
                ++c;
                q = skipWs(skipValue(skipWs(skipWs(skipString(q, ve), ve) + 1, ve), ve), ve);
                if (*q == ',') {
                    q = skipWs(q + 1, ve);
                }
            }
            counts[i] = c;
        }
        return true;
    });
    raiseMalformed(flag, "JSON_KEYS");
    if (n == 0) {
        return cudf::make_empty_column(cudf::type_id::LIST);
    }
    // 64-bit totals before the INT32 scans (a constant document repeats its keys on every row).
    auto fitsInt32 = [](const int32_t* first, int64_t count) {
        return thrust::reduce(rmm::exec_policy(gpu::stream(), gpu::memoryResource()), first, first + count, int64_t{0},
                   thrust::plus<int64_t>()) <= std::numeric_limits<int32_t>::max();
    };
    if (!fitsInt32(counts, n)) {
        throw RuntimeException("JSON_KEYS: more than 2^31-1 keys in one column.");
    }
    GG_CUDA_CHECK(cudaMemsetAsync(counts + n, 0, sizeof(int32_t), gpu::stream().get()));
    thrust::exclusive_scan(rmm::exec_policy_nosync(gpu::stream(), gpu::memoryResource()), counts, counts + n + 1, counts);
    int32_t keys = 0;
    GG_CUDA_CHECK(cudaMemcpyAsync(&keys, counts + n, sizeof(int32_t), cudaMemcpyDeviceToHost, gpu::stream().get()));
    gpu::stream().sync();
    const int32_t* listOffsets = offsets.data();
    // Pass 2: the decoded length of every key; pass 3: the bytes.
    rmm::device_uvector<int32_t> keyOffsets(static_cast<size_t>(keys) + 1, gpu::stream(), gpu::memoryResource());
    int32_t* ko = keyOffsets.data();
    kernels::forEach(n, [=] __device__(int64_t i) {
        forEachKey(in, listOffsets, static_cast<size_type>(i),
                   [&](int32_t k, const char* key) { ko[k] = decodeString(key, nullptr); });
    });
    if (!fitsInt32(ko, keys)) {
        throw RuntimeException("String column larger than 2 GiB.");
    }
    GG_CUDA_CHECK(cudaMemsetAsync(ko + keys, 0, sizeof(int32_t), gpu::stream().get()));
    thrust::exclusive_scan(rmm::exec_policy_nosync(gpu::stream(), gpu::memoryResource()), ko, ko + keys + 1, ko);
    int32_t bytes = 0;
    GG_CUDA_CHECK(cudaMemcpyAsync(&bytes, ko + keys, sizeof(int32_t), cudaMemcpyDeviceToHost, gpu::stream().get()));
    gpu::stream().sync();
    rmm::device_buffer chars(static_cast<size_t>(bytes), gpu::stream(), gpu::memoryResource());
    char* c = static_cast<char*>(chars.data());
    kernels::forEach(n, [=] __device__(int64_t i) {
        forEachKey(in, listOffsets, static_cast<size_type>(i),
                   [&](int32_t k, const char* key) { decodeString(key, c + ko[k]); });
    });
    auto keyOffsetsColumn = std::make_unique<cudf::column>(std::move(keyOffsets), rmm::device_buffer{}, 0);
    auto child = cudf::make_strings_column(keys, std::move(keyOffsetsColumn), std::move(chars), 0, {});
    auto listOffsetsColumn = std::make_unique<cudf::column>(std::move(offsets), rmm::device_buffer{}, 0);
    return cudf::make_lists_column(n, std::move(listOffsetsColumn), std::move(child), nulls, std::move(mask));
}

// ------------------------------------------------------------------------------- serialization

struct WrapWriter {
    StrIn in;
    const char* pre;
    int preLen;
    const char* suf;
    int sufLen;
    __device__ int64_t length(size_type i) const {
        return in.valid(i) ? static_cast<int64_t>(preLen) + in[i].size_bytes() + sufLen : int64_t{-1};
    }
    __device__ void write(size_type i, char* out) const {
        const auto s = in[i];
        for (int k = 0; k < preLen; ++k) {
            out[k] = pre[k];
        }
        for (int k = 0; k < s.size_bytes(); ++k) {
            out[preLen + k] = s.data()[k];
        }
        for (int k = 0; k < sufLen; ++k) {
            out[preLen + s.size_bytes() + k] = suf[k];
        }
    }
};

// Wraps every row: prefix + row + suffix (nulls stay null).
std::unique_ptr<cudf::column> wrap(cudf::column_view strings, const std::string& prefix, const std::string& suffix) {
    const std::string both = prefix + suffix;
    rmm::device_uvector<char> text(both.size(), gpu::stream(), gpu::memoryResource());
    if (!both.empty()) {
        GG_CUDA_CHECK(cudaMemcpyAsync(text.data(), both.data(), both.size(), cudaMemcpyHostToDevice, gpu::stream().get()));
    }
    return kernels::makeStrings(strings.size(), WrapWriter{kernels::strColumn(strings), text.data(),
                                                  static_cast<int>(prefix.size()), text.data() + prefix.size(),
                                                  static_cast<int>(suffix.size())});
}

struct QuoteWriter {
    StrIn in;
    __device__ int64_t length(size_type i) const {
        if (!in.valid(i)) {
            return -1;
        }
        const auto s = in[i];
        return 2 + escapeBytes(s.data(), s.size_bytes(), nullptr);
    }
    __device__ void write(size_type i, char* out) const {
        const auto s = in[i];
        out[0] = '"';
        const int64_t n = escapeBytes(s.data(), s.size_bytes(), out + 1);
        out[n + 1] = '"';
    }
};

// A strings column as quoted, escaped JSON strings.
std::unique_ptr<cudf::column> quote(cudf::column_view strings) {
    return kernels::makeStrings(strings.size(), QuoteWriter{kernels::strColumn(strings)});
}

template <typename T> struct NumberWriter {
    kernels::In<T> in;
    __device__ int length(size_type i) const { return in.valid(i) ? text(i, nullptr) : -1; }
    __device__ void write(size_type i, char* out) const { text(i, out); }
    __device__ int text(size_type i, char* out) const {
        const T v = in[i];
        if constexpr (std::is_same_v<T, bool>) {
            const char* t = v ? "true" : "false";
            int n = 0;
            for (; t[n]; ++n) {
                if (out) {
                    out[n] = t[n];
                }
            }
            return n;
        } else if constexpr (std::is_floating_point_v<T>) {
            return formatDouble(static_cast<double>(v), out);
        } else if constexpr (std::is_signed_v<T>) {
            return formatSigned(static_cast<int64_t>(v), out);
        } else {
            return formatUnsigned(static_cast<uint64_t>(v), out);
        }
    }
};

template <typename T> std::unique_ptr<cudf::column> numbers(cudf::column_view col) {
    return kernels::makeStrings(col.size(), NumberWriter<T>{kernels::inColumn<T>(col)});
}

struct InternalIdWriter {
    kernels::In<int64_t> in;
    __device__ int text(size_type i, char* out) const {
        const auto id = static_cast<uint64_t>(in[i]);
        int len = 0;
        auto put = [&](const char* s) {
            for (; *s; ++s, ++len) {
                if (out) {
                    out[len] = *s;
                }
            }
        };
        put("{\"offset\":");
        len += formatUnsigned(id & ((uint64_t{1} << 48) - 1), out ? out + len : nullptr);
        put(",\"table\":");
        len += formatUnsigned(id >> 48, out ? out + len : nullptr);
        put("}");
        return len;
    }
    __device__ int length(size_type i) const { return in.valid(i) ? text(i, nullptr) : -1; }
    __device__ void write(size_type i, char* out) const { text(i, out); }
};

std::unique_ptr<cudf::column> internalIds(cudf::column_view col) {
    return kernels::makeStrings(col.size(), InternalIdWriter{kernels::inColumn<int64_t>(col)});
}

std::unique_ptr<cudf::column> serialize(cudf::column_view col, const LogicalType& type);

// Row-wise concatenation of string columns with a separator (one column: a copy).
std::unique_ptr<cudf::column> joinColumns(const std::vector<cudf::column_view>& columns, const char* separator) {
    if (columns.size() == 1) {
        return std::make_unique<cudf::column>(columns[0], gpu::stream(), gpu::memoryResource());
    }
    return cudf::strings::concatenate(cudf::table_view(columns),
                                      cudf::string_scalar(separator, true, gpu::stream(), gpu::memoryResource()),
                                      cudf::string_scalar("null", true, gpu::stream(), gpu::memoryResource()),
                                      cudf::strings::separator_on_nulls::YES, gpu::stream(), gpu::memoryResource());
}

// Nested values: a NULL element is the JSON literal null.
std::unique_ptr<cudf::column> serializeElement(cudf::column_view col, const LogicalType& type) {
    auto s = serialize(col, type);
    if (s->null_count() == 0) {
        return s;
    }
    return cudf::replace_nulls(s->view(), cudf::string_scalar("null", true, gpu::stream(), gpu::memoryResource()),
                               gpu::stream(), gpu::memoryResource());
}

std::unique_ptr<cudf::column> joinLists(cudf::column_view lists, std::unique_ptr<cudf::column> elements,
    const char* open, const char* close) {
    // A list column with the same offsets and validity whose elements are the JSON texts.
    cudf::lists_column_view lv(lists);
    auto offsets = std::make_unique<cudf::column>(lv.offsets(), gpu::stream(), gpu::memoryResource());
    auto rebuilt = cudf::make_lists_column(lists.size(), std::move(offsets), std::move(elements), lists.null_count(),
                                           cudf::copy_bitmask(lists, gpu::stream(), gpu::memoryResource()));
    auto joined = cudf::strings::join_list_elements(
        cudf::lists_column_view(rebuilt->view()), cudf::string_scalar(",", true, gpu::stream(), gpu::memoryResource()),
        cudf::string_scalar("null", true, gpu::stream(), gpu::memoryResource()),
        cudf::strings::separator_on_nulls::YES, cudf::strings::output_if_empty_list::EMPTY_STRING, gpu::stream(),
        gpu::memoryResource());
    return wrap(joined->view(), open, close);
}

// One string per row: "name":json(field) for every field, joined by ',' and wrapped in {}.
std::unique_ptr<cudf::column> objectOf(size_type rows, const std::vector<std::string>& names,
    std::vector<std::unique_ptr<cudf::column>> fieldJson) {
    if (names.empty()) {
        return cudf::make_column_from_scalar(cudf::string_scalar("{}", true, gpu::stream(), gpu::memoryResource()),
                                             rows, gpu::stream(), gpu::memoryResource());
    }
    std::vector<std::unique_ptr<cudf::column>> parts;
    for (size_t f = 0; f < names.size(); ++f) {
        std::string key = "\"";
        for (const char c : names[f]) {
            key += c == '"' ? std::string("\\\"") : c == '\\' ? std::string("\\\\") : std::string(1, c);
        }
        key += "\":";
        parts.push_back(wrap(fieldJson[f]->view(), key, ""));
    }
    std::vector<cudf::column_view> views;
    for (const auto& p : parts) {
        views.push_back(p->view());
    }
    return wrap(joinColumns(views, ",")->view(), "{", "}");
}

std::unique_ptr<cudf::column> serialize(cudf::column_view col, const LogicalType& type) {
    switch (type.id()) {
    case TypeID::ANY: return allNullStrings(col.size());
    case TypeID::BOOL: return numbers<bool>(col);
    case TypeID::INT8: return numbers<int8_t>(col);
    case TypeID::INT16: return numbers<int16_t>(col);
    case TypeID::INT32: return numbers<int32_t>(col);
    case TypeID::INT64: return numbers<int64_t>(col);
    case TypeID::UINT8: return numbers<uint8_t>(col);
    case TypeID::UINT16: return numbers<uint16_t>(col);
    case TypeID::UINT32: return numbers<uint32_t>(col);
    case TypeID::UINT64: return numbers<uint64_t>(col);
    case TypeID::FLOAT: return numbers<float>(col);
    case TypeID::DOUBLE: return numbers<double>(col);
    case TypeID::INTERNAL_ID: return internalIds(col);
    case TypeID::JSON: return std::make_unique<cudf::column>(col, gpu::stream(), gpu::memoryResource());
    case TypeID::STRING:
    case TypeID::UUID: return quote(col);
    case TypeID::LIST:
    case TypeID::ARRAY: {
        std::unique_ptr<cudf::column> owned;
        if (col.offset() != 0) {
            owned = std::make_unique<cudf::column>(col, gpu::stream(), gpu::memoryResource());
            col = owned->view();
        }
        cudf::lists_column_view lv(col);
        return joinLists(col, serializeElement(lv.child(), type.childType()), "[", "]");
    }
    case TypeID::MAP: {
        std::unique_ptr<cudf::column> owned;
        if (col.offset() != 0) {
            owned = std::make_unique<cudf::column>(col, gpu::stream(), gpu::memoryResource());
            col = owned->view();
        }
        cudf::lists_column_view lv(col);
        cudf::structs_column_view entries(lv.child());
        const auto& entryType = type.childType(); // STRUCT(key, value)
        const auto& keyType = *entryType.fields()[0].type;
        const auto& valueType = *entryType.fields()[1].type;
        auto keyView = entries.get_sliced_child(0, gpu::stream());
        std::unique_ptr<cudf::column> keyText;
        if (keyType.id() == TypeID::STRING) {
            keyText = quote(keyView);
        } else {
            auto asString = keyType.id() == TypeID::BOOL || keyType.isNumeric() ? serialize(keyView, keyType)
                                                                                 : castColumn(keyView, keyType, LogicalType(TypeID::STRING));
            keyText = quote(asString->view());
        }
        auto value = serializeElement(entries.get_sliced_child(1, gpu::stream()), valueType);
        auto pairs = cudf::strings::concatenate(cudf::table_view({keyText->view(), value->view()}),
                                                cudf::string_scalar(":", true, gpu::stream(), gpu::memoryResource()),
                                                cudf::string_scalar("null", true, gpu::stream(), gpu::memoryResource()),
                                                cudf::strings::separator_on_nulls::YES, gpu::stream(), gpu::memoryResource());
        return joinLists(col, std::move(pairs), "{", "}");
    }
    case TypeID::STRUCT:
    case TypeID::NODE:
    case TypeID::REL:
    case TypeID::PATH: {
        cudf::structs_column_view sv(col);
        std::vector<std::string> names;
        std::vector<std::unique_ptr<cudf::column>> fields;
        const auto& defs = type.fields();
        for (size_type f = 0; f < sv.num_children() && static_cast<size_t>(f) < defs.size(); ++f) {
            names.push_back(defs[static_cast<size_t>(f)].name);
            fields.push_back(serializeElement(sv.get_sliced_child(f, gpu::stream()), *defs[static_cast<size_t>(f)].type));
        }
        auto out = objectOf(col.size(), names, std::move(fields));
        if (col.null_count() > 0) {
            out->set_null_mask(cudf::copy_bitmask(col, gpu::stream(), gpu::memoryResource()), col.null_count());
        }
        return out;
    }
    default: {
        // DATE, TIMESTAMP, INTERVAL, DECIMAL, BLOB, PERIOD: their text, as a JSON string.
        auto text = castColumn(col, type, LogicalType(TypeID::STRING));
        return quote(text->view());
    }
    }
}

std::unique_ptr<cudf::column> toJson(std::vector<Operand>& args, const ExecContext& ec) {
    return serialize(args[0].materialize(ec.numRows), args[0].type());
}

std::unique_ptr<cudf::column> jsonArray(std::vector<Operand>& args, const ExecContext& ec) {
    if (args.empty()) {
        return cudf::make_column_from_scalar(cudf::string_scalar("[]", true, gpu::stream(), gpu::memoryResource()),
                                             ec.numRows, gpu::stream(), gpu::memoryResource());
    }
    std::vector<std::unique_ptr<cudf::column>> parts;
    std::vector<cudf::column_view> views;
    for (auto& a : args) {
        parts.push_back(serializeElement(a.materialize(ec.numRows), a.type()));
        views.push_back(parts.back()->view());
    }
    return wrap(joinColumns(views, ",")->view(), "[", "]");
}

std::unique_ptr<cudf::column> jsonObject(std::vector<Operand>& args, const ExecContext& ec) {
    if (args.empty()) {
        return cudf::make_column_from_scalar(cudf::string_scalar("{}", true, gpu::stream(), gpu::memoryResource()),
                                             ec.numRows, gpu::stream(), gpu::memoryResource());
    }
    std::vector<std::unique_ptr<cudf::column>> parts;
    std::vector<cudf::column_view> views;
    for (size_t i = 0; i + 1 < args.size(); i += 2) {
        auto key = args[i].materialize(ec.numRows);
        if (key.null_count() > 0) {
            throw RuntimeException("JSON_OBJECT: keys cannot be NULL.");
        }
        auto keyText = quote(key);
        auto value = serializeElement(args[i + 1].materialize(ec.numRows), args[i + 1].type());
        parts.push_back(cudf::strings::concatenate(cudf::table_view({keyText->view(), value->view()}),
                                                   cudf::string_scalar(":", true, gpu::stream(), gpu::memoryResource()),
                                                   cudf::string_scalar("null", true, gpu::stream(), gpu::memoryResource()),
                                                   cudf::strings::separator_on_nulls::YES, gpu::stream(),
                                                   gpu::memoryResource()));
        views.push_back(parts.back()->view());
    }
    return wrap(joinColumns(views, ",")->view(), "{", "}");
}

// ------------------------------------------------------------------------- functions over tapes

// The tapes of one document argument: one per row, or a single one for a constant. A row whose
// document is malformed gets no nodes (its row is reported only if it is really used, see
// raiseUnparsed); so does a NULL.
struct TapeView {
    StrIn in;
    const TapeNode* nodes;
    const int64_t* offsets;

    __device__ int64_t docRow(size_type i) const { return in.constant ? 0 : i; }
    __device__ const char* doc(size_type i) const { return in[i].data(); }
    __device__ const char* docEnd(size_type i) const { return in[i].data() + in[i].size_bytes(); }
    __device__ int64_t first(size_type i) const { return offsets[docRow(i)]; }
    __device__ const TapeNode* tape(size_type i) const { return nodes + first(i); }
    __device__ int32_t count(size_type i) const {
        const int64_t r = docRow(i);
        return static_cast<int32_t>(offsets[r + 1] - offsets[r]);
    }
};

// An exclusive scan of sizes[0, n) into sizes[0, n]; returns the total.
int64_t scanSizes(rmm::device_uvector<int64_t>& sizes) {
    const size_t n = sizes.size() - 1;
    GG_CUDA_CHECK(cudaMemsetAsync(sizes.data() + n, 0, sizeof(int64_t), gpu::stream().get()));
    thrust::exclusive_scan(rmm::exec_policy_nosync(gpu::stream(), gpu::memoryResource()), sizes.begin(), sizes.end(),
        sizes.begin());
    return sizes.element(n, gpu::stream());
}

class DocTapes {
public:
    DocTapes(const StrIn& in, size_type n)
        : in_(in), offsets_(static_cast<size_t>(in.constant ? 1 : n) + 1, gpu::stream(), gpu::memoryResource()),
          nodes_(0, gpu::stream(), gpu::memoryResource()) {
        build();
    }
    // Public because nvcc does not allow extended lambdas in private functions or constructors.
    void build() {
        const StrIn in = in_;
        const int64_t docs = static_cast<int64_t>(offsets_.size()) - 1;
        int64_t* sizes = offsets_.data();
        const StrIn input = in;
        kernels::forEach(docs, [=] __device__(int64_t r) {
            sizes[r] = 0;
            const size_type row = static_cast<size_type>(r);
            if (!input.valid(row)) {
                return;
            }
            const auto s = input[row];
            const char* vb;
            const char* ve;
            if (parseDocument(s.data(), s.data() + s.size_bytes(), vb, ve)) {
                sizes[r] = buildTape(s.data(), vb, ve, nullptr);
            }
        });
        nodes_.resize(static_cast<size_t>(scanSizes(offsets_)), gpu::stream());
        TapeNode* nodes = nodes_.data();
        const int64_t* offsets = offsets_.data();
        kernels::forEach(docs, [=] __device__(int64_t r) {
            if (offsets[r + 1] == offsets[r]) {
                return;
            }
            const auto s = input[static_cast<size_type>(r)];
            const char* vb;
            const char* ve;
            parseDocument(s.data(), s.data() + s.size_bytes(), vb, ve);
            buildTape(s.data(), vb, ve, nodes + offsets[r]);
        });
    }
    TapeView view() const { return TapeView{in_, nodes_.data(), offsets_.data()}; }
    size_t numNodes() const { return nodes_.size(); }
    int64_t numDocs() const { return static_cast<int64_t>(offsets_.size()) - 1; }

private:
    StrIn in_;
    rmm::device_uvector<int64_t> offsets_;
    rmm::device_uvector<TapeNode> nodes_;
};

// A row whose arguments are all non-NULL needs every document to have parsed.
void raiseUnparsed(size_type n, const TapeView& a, const TapeView& b, const char* function) {
    kernels::ErrorFlag flag;
    const kernels::ErrorRef error = flag.ref();
    kernels::forEach(n, [=] __device__(int64_t r) {
        const size_type i = static_cast<size_type>(r);
        if (a.in.valid(i) && b.in.valid(i) && (a.count(i) == 0 || b.count(i) == 0)) {
            error.raise(r);
        }
    });
    raiseMalformed(flag, function);
}

// The scratch of JSON_CONTAINS (two bits per haystack node x needle node pair of a row) is bounded:
// rows run in batches whose tables fit this many bytes, and a row whose own table does not fit is
// an error that says why rather than an out-of-memory failure deep in the allocator.
constexpr int64_t CONTAINS_SCRATCH_BYTES = int64_t{256} << 20;

std::unique_ptr<cudf::column> jsonContains(std::vector<Operand>& args, const ExecContext& ec) {
    auto ha = kernels::strArg(args[0]);
    auto na = kernels::strArg(args[1]);
    const size_type n = ec.numRows;
    DocTapes haystacks(ha.in, n);
    DocTapes needles(na.in, n);
    const TapeView h = haystacks.view();
    const TapeView nd = needles.view();
    raiseUnparsed(n, h, nd, "JSON_CONTAINS");
    // Words of scratch per row, read back to plan the batches.
    rmm::device_uvector<int64_t> words(static_cast<size_t>(n), gpu::stream(), gpu::memoryResource());
    int64_t* sizes = words.data();
    kernels::forEach(n, [=] __device__(int64_t r) {
        const size_type i = static_cast<size_type>(r);
        sizes[r] = h.in.valid(i) && nd.in.valid(i) ? containsWords(h.count(i), nd.count(i)) : 0;
    });
    std::vector<int64_t> hostWords(static_cast<size_t>(n));
    if (n > 0) {
        GG_CUDA_CHECK(cudaMemcpyAsync(hostWords.data(), words.data(), static_cast<size_t>(n) * sizeof(int64_t),
                                      cudaMemcpyDeviceToHost, gpu::stream().get()));
        GG_CUDA_CHECK(cudaStreamSynchronize(gpu::stream().get()));
    }
    constexpr int64_t capWords = CONTAINS_SCRATCH_BYTES / 8;
    int64_t largest = 0;
    for (size_type i = 0; i < n; ++i) {
        if (hostWords[static_cast<size_t>(i)] > largest) {
            largest = hostWords[static_cast<size_t>(i)];
        }
        if (hostWords[static_cast<size_t>(i)] > capWords) {
            throw RuntimeException("JSON_CONTAINS: row " + std::to_string(i) + " compares a haystack and a needle of " +
                                   std::to_string(hostWords[static_cast<size_t>(i)] * 32 / 1000000) +
                                   " million node pairs, which needs " +
                                   std::to_string(hostWords[static_cast<size_t>(i)] * 8 >> 20) +
                                   " MiB of scratch memory; the limit is " + std::to_string(CONTAINS_SCRATCH_BYTES >> 20) +
                                   " MiB per row. Compare a smaller needle or a smaller document.");
        }
    }
    // Batches of consecutive rows whose tables together fit the budget; one buffer for all of them.
    std::vector<std::pair<size_type, size_type>> batches;
    std::vector<int64_t> hostOffsets(static_cast<size_t>(n));
    int64_t buffer = 0;
    for (size_type b = 0; b < n;) {
        size_type e = b;
        int64_t used = 0;
        while (e < n && used + hostWords[static_cast<size_t>(e)] <= capWords) {
            hostOffsets[static_cast<size_t>(e)] = used;
            used += hostWords[static_cast<size_t>(e)];
            ++e;
        }
        if (e == b) { // cannot happen: every row fits the cap
            ++e;
        }
        batches.emplace_back(b, e);
        buffer = std::max(buffer, used);
        b = e;
    }
    rmm::device_uvector<uint64_t> bits(static_cast<size_t>(buffer), gpu::stream(), gpu::memoryResource());
    rmm::device_uvector<int64_t> offsets(static_cast<size_t>(n), gpu::stream(), gpu::memoryResource());
    if (n > 0) {
        GG_CUDA_CHECK(cudaMemcpyAsync(offsets.data(), hostOffsets.data(), static_cast<size_t>(n) * sizeof(int64_t),
                                      cudaMemcpyHostToDevice, gpu::stream().get()));
    }
    auto result = cudf::make_fixed_width_column(cudf::data_type{cudf::type_id::BOOL8}, n, cudf::mask_state::UNALLOCATED,
                                                gpu::stream(), gpu::memoryResource());
    bool* out = result->mutable_view().data<bool>();
    const int64_t* first = offsets.data();
    uint64_t* table = bits.data();
    for (const auto& [b, e] : batches) {
        int64_t used = 0;
        for (size_type i = b; i < e; ++i) {
            used += hostWords[static_cast<size_t>(i)];
        }
        if (used > 0) {
            GG_CUDA_CHECK(cudaMemsetAsync(table, 0, static_cast<size_t>(used) * sizeof(uint64_t), gpu::stream().get()));
        }
        const size_type start = b;
        kernels::forEach(e - b, [=] __device__(int64_t r) {
            const size_type i = start + static_cast<size_type>(r);
            out[i] = h.in.valid(i) && nd.in.valid(i) &&
                     ContainsTable{h.doc(i), h.tape(i), h.count(i), nd.doc(i), nd.tape(i), nd.count(i), table + first[i]}
                         .run();
        });
    }
    auto [mask, nulls] = kernels::makeValidity(n, [=] __device__(size_type i) { return h.in.valid(i) && nd.in.valid(i); });
    result->set_null_mask(std::move(mask), nulls);
    return result;
}

struct StructureWriter {
    TapeView docs;
    const ShapeNode* shapes;
    int64_t factor;

    __device__ int64_t length(size_type i) const {
        return docs.in.valid(i) ? writeShape(docs.doc(i), shapes + docs.first(i) * factor, nullptr) : int64_t{-1};
    }
    __device__ void write(size_type i, char* out) const {
        writeShape(docs.doc(i), shapes + docs.first(i) * factor, out);
    }
};

std::unique_ptr<cudf::column> jsonStructure(std::vector<Operand>& args, const ExecContext& ec) {
    auto a = kernels::strArg(args[0]);
    const size_type n = ec.numRows;
    DocTapes tapes(a.in, n);
    const TapeView docs = tapes.view();
    raiseUnparsed(n, docs, docs, "JSON_STRUCTURE");
    rmm::device_uvector<ShapeFrame> frames(tapes.numNodes(), gpu::stream(), gpu::memoryResource());
    // One shape per node is enough unless a document repeats member names; then try with more room.
    for (int64_t factor = 1;; factor *= 4) {
        rmm::device_uvector<ShapeNode> shapes(tapes.numNodes() * static_cast<size_t>(factor), gpu::stream(),
                                              gpu::memoryResource());
        ShapeNode* sp = shapes.data();
        ShapeFrame* fp = frames.data();
        kernels::ErrorFlag tooSmall;
        const kernels::ErrorRef overflow = tooSmall.ref();
        kernels::forEach(tapes.numDocs(), [=] __device__(int64_t r) {
            const size_type row = static_cast<size_type>(r);
            const int32_t nodes = docs.count(row);
            if (nodes > 0 && !buildShapes(docs.doc(row), docs.tape(row), sp + docs.first(row) * factor,
                                          nodes * factor, fp + docs.first(row))) {
                overflow.raise(r);
            }
        });
        if (!tooSmall.check()) {
            return kernels::makeStrings(n, StructureWriter{docs, sp, factor});
        }
    }
}

struct MergeWriter {
    TapeView targets;
    TapeView patches;
    const int32_t* targetOf;
    const int64_t* first;

    __device__ int64_t emit(size_type i, char* out) const {
        const char* pd = patches.doc(i);
        const TapeNode* p = patches.tape(i);
        if (pd[p[0].begin] != '{') { // a patch that is not an object replaces the target
            return writeValue(pd + p[0].begin, pd + p[0].end, out);
        }
        return writeMerge(targets.doc(i), targets.docEnd(i), targets.tape(i), pd, patches.docEnd(i), p,
                          targetOf + first[i], out);
    }
    __device__ int64_t length(size_type i) const {
        return targets.in.valid(i) && patches.in.valid(i) ? emit(i, nullptr) : int64_t{-1};
    }
    __device__ void write(size_type i, char* out) const { emit(i, out); }
};

std::unique_ptr<cudf::column> jsonMergePatch(std::vector<Operand>& args, const ExecContext& ec) {
    auto ta = kernels::strArg(args[0]);
    auto pa = kernels::strArg(args[1]);
    const size_type n = ec.numRows;
    DocTapes targetTapes(ta.in, n);
    DocTapes patchTapes(pa.in, n);
    const TapeView t = targetTapes.view();
    const TapeView p = patchTapes.view();
    raiseUnparsed(n, t, p, "JSON_MERGE_PATCH");
    // One entry per patch node of each row (a constant patch merges with a different target per row).
    rmm::device_uvector<int64_t> offsets(static_cast<size_t>(n) + 1, gpu::stream(), gpu::memoryResource());
    int64_t* sizes = offsets.data();
    kernels::forEach(n, [=] __device__(int64_t r) {
        const size_type i = static_cast<size_type>(r);
        sizes[r] = t.in.valid(i) && p.in.valid(i) ? p.count(i) : 0;
    });
    const int64_t entries = scanSizes(offsets);
    rmm::device_uvector<int32_t> targetOf(static_cast<size_t>(entries), gpu::stream(), gpu::memoryResource());
    int32_t* to = targetOf.data();
    const int64_t* first = offsets.data();
    kernels::forEach(n, [=] __device__(int64_t r) {
        const size_type i = static_cast<size_type>(r);
        if (t.in.valid(i) && p.in.valid(i)) {
            matchMergeTargets(t.doc(i), t.tape(i), p.doc(i), p.tape(i), p.count(i), to + first[i]);
        }
    });
    return kernels::makeStrings(n, MergeWriter{t, p, to, first});
}

ScalarFunction fn(std::string name, std::vector<TypeID> params, TypeID result, ScalarExecFn exec,
    uint32_t flags = FN_MAY_THROW) {
    ScalarFunction f;
    f.name = std::move(name);
    f.params = std::move(params);
    f.result = result;
    f.exec = std::move(exec);
    f.flags = flags;
    return f;
}

// Any argument types, result JSON (serializers).
ScalarFunction anyToString(std::string name, std::vector<TypeID> params, bool varArgs, ScalarExecFn exec) {
    ScalarFunction f = fn(std::move(name), std::move(params), TypeID::JSON, std::move(exec), FN_SPECIAL_NULLS);
    f.varArgs = varArgs;
    f.bind = [](const std::vector<ExprPtr>& args) {
        BindResult r;
        for (const auto& a : args) {
            r.argTypes.push_back(a->type);
        }
        r.resultType = LogicalType(TypeID::JSON);
        return r;
    };
    return f;
}

} // namespace

std::unique_ptr<cudf::column> toJsonColumn(cudf::column_view column, const LogicalType& type) {
    return serialize(column, type);
}

std::unique_ptr<cudf::column> rowObjects(const cudf::table_view& table, const std::vector<std::string>& names,
    const std::vector<LogicalType>& types) {
    std::vector<std::unique_ptr<cudf::column>> fields;
    for (size_type c = 0; c < table.num_columns(); ++c) {
        fields.push_back(serializeElement(table.column(c), types.at(static_cast<size_t>(c))));
    }
    return objectOf(table.num_rows(), names, std::move(fields));
}

void registerJsonFunctions(FunctionRegistry& r) {
    using T = TypeID;
    r.addScalar(fn("JSON_VALID", {T::STRING}, T::BOOL, jsonValid, FN_DEFAULT));
    r.addScalar(fn("JSON", {T::STRING}, T::JSON, jsonNormalize));
    r.addScalar(fn("JSON_EXTRACT", {T::STRING, T::STRING}, T::JSON, jsonExtract));
    r.addScalar(fn("JSON_EXTRACT", {T::STRING, T::INT64}, T::JSON, jsonExtract));
    r.addScalar(fn("JSON_ARRAY_LENGTH", {T::STRING}, T::UINT32, jsonArrayLength));
    r.addScalar(fn("JSON_ARRAY_LENGTH", {T::STRING, T::STRING}, T::UINT32, jsonArrayLength));
    r.addScalar(fn("JSON_TYPE", {T::STRING}, T::STRING, jsonType));
    r.addScalar(fn("JSON_TYPE", {T::STRING, T::STRING}, T::STRING, jsonType));

    ScalarFunction keys = fn("JSON_KEYS", {T::STRING}, T::ANY, jsonKeys);
    keys.bind = [](const std::vector<ExprPtr>&) {
        return BindResult{{LogicalType(TypeID::STRING)}, LogicalType::list(LogicalType(TypeID::STRING)), nullptr};
    };
    r.addScalar(keys);

    for (const char* name : {"TO_JSON", "JSON_QUOTE", "CAST_TO_JSON"}) {
        ScalarFunction f = anyToString(name, {T::ANY}, false, toJson);
        // A NULL argument gives NULL; nested NULLs become null.
        f.flags = FN_DEFAULT;
        r.addScalar(f);
    }
    ScalarFunction arrayToJson = anyToString("ARRAY_TO_JSON", {T::LIST}, false, toJson);
    arrayToJson.flags = FN_DEFAULT;
    r.addScalar(arrayToJson);
    ScalarFunction rowToJson = anyToString("ROW_TO_JSON", {T::STRUCT}, false, toJson);
    rowToJson.flags = FN_DEFAULT;
    r.addScalar(rowToJson);
    r.addScalar(anyToString("JSON_ARRAY", {T::ANY}, true, jsonArray));
    ScalarFunction object = anyToString("JSON_OBJECT", {T::ANY}, true, jsonObject);
    auto anyBind = object.bind;
    object.bind = [anyBind](const std::vector<ExprPtr>& args) {
        if (args.size() % 2 != 0) {
            throw BinderException("JSON_OBJECT needs key, value pairs.");
        }
        BindResult r = anyBind(args);
        for (size_t i = 0; i < args.size(); i += 2) {
            r.argTypes[i] = LogicalType(TypeID::STRING);
        }
        return r;
    };
    object.flags = FN_SPECIAL_NULLS | FN_MAY_THROW;
    r.addScalar(object);

    r.addScalar(fn("JSON_CONTAINS", {T::STRING, T::STRING}, T::BOOL, jsonContains));
    r.addScalar(fn("JSON_STRUCTURE", {T::STRING}, T::STRING, jsonStructure));
    r.addScalar(fn("JSON_MERGE_PATCH", {T::STRING, T::STRING}, T::JSON, jsonMergePatch));
}

} // namespace creekdb::json
