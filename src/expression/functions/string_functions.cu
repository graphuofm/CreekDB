// FN-STR, EXP-06: string functions. cuDF strings / regex where they fit, own kernels for
// character-based slicing, padding and Levenshtein distance. Semantics follow the reference
// (checked with its shell): positions count UTF-8 characters, LEVENSHTEIN counts bytes.

#include <cudf/column/column_factories.hpp>
#include <cudf/binaryop.hpp>
#include <cudf/copying.hpp>
#include <cudf/stream_compaction.hpp>
#include <cudf/lists/count_elements.hpp>
#include <cudf/lists/extract.hpp>
#include <cudf/lists/gather.hpp>
#include <cudf/lists/lists_column_view.hpp>
#include <cudf/lists/stream_compaction.hpp>
#include <cudf/replace.hpp>
#include <cudf/strings/attributes.hpp>
#include <cudf/strings/capitalize.hpp>
#include <cudf/strings/case.hpp>
#include <cudf/strings/combine.hpp>
#include <cudf/binaryop.hpp>
#include <cudf/strings/attributes.hpp>
#include <cudf/strings/contains.hpp>
#include <cudf/strings/extract.hpp>
#include <cudf/strings/find.hpp>
#include <cudf/strings/findall.hpp>
#include <cudf/strings/regex/regex_program.hpp>
#include <cudf/strings/repeat_strings.hpp>
#include <cudf/strings/replace_re.hpp>
#include <cudf/strings/reverse.hpp>
#include <cudf/strings/split/split.hpp>
#include <cudf/strings/split/split_re.hpp>
#include <cudf/strings/strip.hpp>
#include <cudf/unary.hpp>
#include <rmm/exec_policy.hpp>
#include <thrust/functional.h>
#include <thrust/iterator/counting_iterator.h>
#include <thrust/scan.h>
#include <thrust/transform_reduce.h>

#include "common/cudf_types.h"
#include "expression/cast.h"
#include "expression/detail/eval_internal.h"
#include "expression/detail/kernels.cuh"
#include "expression/detail/lists.cuh"
#include "expression/detail/strings.cuh"
#include "expression/functions/builtin.h"
#include "expression/value_conversion.h"
#include "creekdb/exception.h"

namespace creekdb {

namespace {

const auto S = TypeID::STRING;
const auto N = TypeID::INT64;

cudf::strings_column_view strings(const Operand& op, cudf::size_type n) {
    return cudf::strings_column_view(op.materialize(n));
}

cudf::string_scalar stringScalar(const Operand& op) {
    return cudf::string_scalar(op.value().str(), true, gpu::stream(), gpu::memoryResource());
}

// ---------------------------------------------------------------------------------------------
// Case, trim, reverse, repeat

template<int KIND>
std::unique_ptr<cudf::column> simple(std::vector<Operand>& args, const ExecContext& ec) {
    auto s = strings(args[0], ec.numRows);
    auto mr = gpu::memoryResource();
    auto st = gpu::stream();
    cudf::string_scalar space(" ", true, st);
    switch (KIND) {
    case 0: return cudf::strings::to_lower(s, st, mr);
    case 1: return cudf::strings::to_upper(s, st, mr);
    case 2: return cudf::strings::capitalize(s, cudf::string_scalar("", true, st), st, mr);
    case 3: return cudf::strings::strip(s, cudf::strings::side_type::BOTH, space, st, mr);
    case 4: return cudf::strings::strip(s, cudf::strings::side_type::LEFT, space, st, mr);
    case 5: return cudf::strings::strip(s, cudf::strings::side_type::RIGHT, space, st, mr);
    default: return cudf::strings::reverse(s, st, mr);
    }
}

// REPEAT's result size, checked in 64 bits before libcudf sizes the rows in 32 (M-1 class: a
// row of len * count >= 2^31 bytes wraps inside repeat_strings).
void checkRepeatSize(cudf::column_view s, kernels::In<int64_t> k) {
    if (s.size() == 0) {
        return;
    }
    const auto in = kernels::strColumn(s);
    const int64_t limit = kernels::MAX_STRING_ROW_BYTES;
    const int64_t total = thrust::transform_reduce(
        rmm::exec_policy_nosync(gpu::stream(), gpu::memoryResource()),
        thrust::counting_iterator<cudf::size_type>(0), thrust::counting_iterator<cudf::size_type>(s.size()),
        [=] __device__(cudf::size_type i) -> int64_t {
            if (!in.valid(i) || !k.valid(i) || k[i] <= 0) {
                return 0;
            }
            const int64_t len = in[i].size_bytes();
            if (len == 0) {
                return 0;
            }
            // len < 2^31, so the quotient test keeps the product inside 64 bits.
            return k[i] > limit / len ? limit + 1 : len * k[i];
        },
        int64_t{0}, thrust::plus<int64_t>());
    if (total > limit) {
        throw RuntimeException("String column larger than 2 GiB.");
    }
}

std::unique_ptr<cudf::column> repeat(std::vector<Operand>& args, const ExecContext& ec) {
    auto s = strings(args[0], ec.numRows);
    if (!(args[1].isConstant() && args[1].value().isNull())) {
        checkRepeatSize(s.parent(), kernels::in<int64_t>(args[1]));
    }
    if (args[1].isConstant()) {
        const auto k = args[1].value().get<int64_t>();
        return cudf::strings::repeat_strings(s,
            static_cast<cudf::size_type>(std::clamp<int64_t>(k, 0, INT32_MAX)), gpu::stream(),
            gpu::memoryResource());
    }
    auto k = kernels::in<int64_t>(args[1]);
    auto counts = kernels::map<int32_t>(cudf::data_type{cudf::type_id::INT32}, ec.numRows,
        [=] __device__(cudf::size_type i, int32_t& out) {
            if (!k.valid(i)) {
                return false;
            }
            const int64_t v = k[i];
            out = static_cast<int32_t>(v < 0 ? 0 : (v > INT32_MAX ? INT32_MAX : v));
            return true;
        });
    return cudf::strings::repeat_strings(s, counts->view(), gpu::stream(), gpu::memoryResource());
}

// ---------------------------------------------------------------------------------------------
// Character slices: SUBSTRING, LEFT, RIGHT, ARRAY_EXTRACT, LIST_EXTRACT / LIST_SLICE on strings.

enum SliceMode : int { M_SUBSTRING, M_LEFT, M_RIGHT, M_ARRAY_EXTRACT, M_LIST_EXTRACT, M_LIST_SLICE };

struct CharSlice {
    kernels::StrIn s;
    kernels::In<int64_t> a, b;
    int mode;
    kernels::ErrorRef err;

    // Character range [begin, end) of row i; false for NULL.
    __device__ bool range(cudf::size_type i, int64_t& begin, int64_t& end) const {
        if (!s.valid(i) || !a.valid(i) || (mode == M_SUBSTRING || mode == M_LIST_SLICE ? !b.valid(i) : false)) {
            return false;
        }
        const auto str = s[i];
        const int64_t n = str.length();
        const int64_t x = a[i];
        begin = end = 0;
        switch (mode) {
        case M_SUBSTRING: {
            const int64_t len = b[i];
            if (x >= 1 && len >= 1 && x <= n) {
                begin = x - 1;
                end = len > n - begin ? n : begin + len;
            }
            break;
        }
        case M_LEFT:
            begin = 0;
            end = x >= 0 ? (x < n ? x : n) : (n + x > 0 ? n + x : 0);
            break;
        case M_RIGHT:
            end = n;
            // x > -n instead of -x < n: -INT64_MIN wraps (M-16).
            begin = x >= 0 ? (x < n ? n - x : 0) : (x > -n ? -x : n);
            break;
        case M_ARRAY_EXTRACT:
        case M_LIST_EXTRACT:
            // One character; 0 gives ''. Before the start gives the first character. Past the end,
            // ARRAY_EXTRACT gives the last character and x[i] gives ''.
            if (n > 0 && x != 0 && (mode == M_ARRAY_EXTRACT || x <= n)) {
                begin = x > 0 ? (x <= n ? x : n) - 1 : (x >= -n ? n + x : 0);
                end = begin + 1;
            }
            break;
        default: { // M_LIST_SLICE: 1-based inclusive [x, y]; 0 means 1, negative counts from the end
            int64_t from = x == 0 ? 1 : x;
            int64_t to = b[i];
            from = from < 0 ? n + from + 1 : from;
            to = to < 0 ? n + to + 1 : to;
            if (from < 1) {
                from = 1;
            }
            if (to > n) {
                to = n;
            }
            if (from <= to) {
                begin = from - 1;
                end = to;
            }
            break;
        }
        }
        return true;
    }
    __device__ int length(cudf::size_type i) const {
        int64_t begin, end;
        if (!range(i, begin, end)) {
            return -1;
        }
        const auto str = s[i];
        return str.byte_offset(static_cast<cudf::size_type>(end)) -
               str.byte_offset(static_cast<cudf::size_type>(begin));
    }
    __device__ void write(cudf::size_type i, char* out) const {
        int64_t begin, end;
        range(i, begin, end);
        const auto str = s[i];
        const auto b0 = str.byte_offset(static_cast<cudf::size_type>(begin));
        const auto b1 = str.byte_offset(static_cast<cudf::size_type>(end));
        memcpy(out, str.data() + b0, b1 - b0);
    }
};

template<int MODE>
std::unique_ptr<cudf::column> charSlice(std::vector<Operand>& args, const ExecContext& ec) {
    auto s = kernels::strArg(args[0]);
    kernels::ErrorFlag flag;
    CharSlice f{s.in, kernels::in<int64_t>(args[1]),
        args.size() > 2 ? kernels::in<int64_t>(args[2]) : kernels::inConstant<int64_t>(true, 0), MODE,
        flag.ref()};
    auto result = kernels::makeStrings(ec.numRows, f);
    if (flag.check()) {
        throw RuntimeException("List extract takes 1-based position.");
    }
    return result;
}

// LPAD / RPAD: pad with `fill` repeated to `n` characters; longer strings are cut to n.
struct Pad {
    kernels::StrIn s, fill;
    kernels::In<int64_t> width;
    bool left;

    __device__ bool valid(cudf::size_type i) const {
        return s.valid(i) && fill.valid(i) && width.valid(i);
    }
    // 64 bits, never reduced: makeStrings rejects a row above 2^31-1 bytes before write() runs
    // (M-1: the length used to wrap to a small buffer while write() used the full count).
    __device__ int64_t length(cudf::size_type i) const {
        if (!valid(i)) {
            return -1;
        }
        const auto str = s[i];
        const auto f = fill[i];
        const int64_t n = width[i];
        const int64_t len = str.length();
        if (n <= 0) {
            return 0;
        }
        if (n <= len || f.size_bytes() == 0) {
            return str.byte_offset(static_cast<cudf::size_type>(n < len ? n : len));
        }
        if (n > kernels::MAX_STRING_ROW_BYTES) {
            // At least one byte per character: over the limit whatever the fill is, and the
            // products below stay inside 64 bits.
            return kernels::MAX_STRING_ROW_BYTES + 1;
        }
        const int64_t padChars = n - len;
        const int64_t fl = f.length();
        const int64_t whole = padChars / fl;
        const int64_t rest = padChars % fl;
        return static_cast<int64_t>(str.size_bytes()) + whole * static_cast<int64_t>(f.size_bytes()) +
               static_cast<int64_t>(f.byte_offset(static_cast<cudf::size_type>(rest)));
    }
    __device__ void write(cudf::size_type i, char* out) const {
        const auto str = s[i];
        const auto f = fill[i];
        const int64_t n = width[i];
        const int64_t len = str.length();
        if (n <= len || f.size_bytes() == 0) {
            const auto bytes = str.byte_offset(static_cast<cudf::size_type>(n < len ? n : len));
            memcpy(out, str.data(), bytes);
            return;
        }
        const int64_t padChars = n - len;
        const int64_t fl = f.length();
        const int64_t whole = padChars / fl;
        const int64_t rest = padChars % fl;
        const auto restBytes = f.byte_offset(static_cast<cudf::size_type>(rest));
        auto writePad = [&](char* p) {
            for (int64_t k = 0; k < whole; k++) {
                memcpy(p, f.data(), f.size_bytes());
                p += f.size_bytes();
            }
            memcpy(p, f.data(), restBytes);
            return p + restBytes;
        };
        if (left) {
            char* p = writePad(out);
            memcpy(p, str.data(), str.size_bytes());
        } else {
            memcpy(out, str.data(), str.size_bytes());
            writePad(out + str.size_bytes());
        }
    }
};

template<bool LEFT>
std::unique_ptr<cudf::column> pad(std::vector<Operand>& args, const ExecContext& ec) {
    auto s = kernels::strArg(args[0]);
    auto fill = kernels::strArg(args[2]);
    return kernels::makeStrings(ec.numRows, Pad{s.in, fill.in, kernels::in<int64_t>(args[1]), LEFT});
}

// ---------------------------------------------------------------------------------------------
// Search

template<int KIND>
std::unique_ptr<cudf::column> search(std::vector<Operand>& args, const ExecContext& ec) {
    auto s = strings(args[0], ec.numRows);
    auto st = gpu::stream();
    auto mr = gpu::memoryResource();
    if (args[1].isConstant()) {
        auto t = stringScalar(args[1]);
        switch (KIND) {
        case 0: return cudf::strings::starts_with(s, t, st, mr);
        case 1: return cudf::strings::ends_with(s, t, st, mr);
        default: return cudf::strings::contains(s, t, st, mr); // an empty string is in every string (D13)
        }
    }
    auto t = strings(args[1], ec.numRows);
    switch (KIND) {
    case 0: return cudf::strings::starts_with(s, t, st, mr);
    case 1: return cudf::strings::ends_with(s, t, st, mr);
    default: return cudf::strings::contains(s, t, st, mr);
    }
}

// ---------------------------------------------------------------------------------------------
// Concatenation

std::unique_ptr<cudf::column> concat(std::vector<Operand>& args, const ExecContext& ec) {
    const auto n = ec.numRows;
    if (args.empty()) {
        return makeConstantColumn(Value(""), S, n);
    }
    std::vector<std::unique_ptr<cudf::column>> owned;
    std::vector<cudf::column_view> views;
    for (auto& a : args) {
        if (a.type().id() == TypeID::STRING || a.type().id() == TypeID::ANY) {
            if (a.type().id() == TypeID::ANY) {
                owned.push_back(makeNullColumn(S, n));
                views.push_back(owned.back()->view());
            } else {
                views.push_back(a.materialize(n));
            }
        } else {
            owned.push_back(castColumn(a.materialize(n), a.type(), S));
            views.push_back(owned.back()->view());
        }
    }
    if (views.size() == 1) {
        auto col = std::make_unique<cudf::column>(views[0], gpu::stream(), gpu::memoryResource());
        return cudf::replace_nulls(col->view(), cudf::string_scalar("", true, gpu::stream()),
            gpu::stream(), gpu::memoryResource());
    }
    // NULL arguments count as empty strings.
    return cudf::strings::concatenate(cudf::table_view(views),
        cudf::string_scalar("", true, gpu::stream()), cudf::string_scalar("", true, gpu::stream()),
        cudf::strings::separator_on_nulls::YES, gpu::stream(), gpu::memoryResource());
}

std::unique_ptr<cudf::column> concatWs(std::vector<Operand>& args, const ExecContext& ec) {
    const auto n = ec.numRows;
    if (args[0].isNullConstant()) {
        return makeNullColumn(S, n);
    }
    std::vector<cudf::column_view> views;
    for (size_t i = 1; i < args.size(); i++) {
        views.push_back(args[i].materialize(n));
    }
    if (views.empty()) {
        return makeConstantColumn(Value(""), S, n);
    }
    std::unique_ptr<cudf::column> result;
    if (views.size() == 1) {
        result = std::make_unique<cudf::column>(views[0], gpu::stream(), gpu::memoryResource());
        result = cudf::replace_nulls(result->view(), cudf::string_scalar("", true, gpu::stream()),
            gpu::stream(), gpu::memoryResource());
    } else if (args[0].isConstant()) {
        // NULL values are skipped together with their separator.
        result = cudf::strings::concatenate(cudf::table_view(views), stringScalar(args[0]),
            cudf::string_scalar("", true, gpu::stream()), cudf::strings::separator_on_nulls::NO,
            gpu::stream(), gpu::memoryResource());
        result = cudf::replace_nulls(result->view(), cudf::string_scalar("", true, gpu::stream()),
            gpu::stream(), gpu::memoryResource());
    } else {
        result = cudf::strings::concatenate(cudf::table_view(views),
            cudf::strings_column_view(args[0].view()), cudf::string_scalar("", false, gpu::stream()),
            cudf::string_scalar("", true, gpu::stream()), cudf::strings::separator_on_nulls::NO,
            gpu::stream(), gpu::memoryResource());
        result = cudf::replace_nulls(result->view(), cudf::string_scalar("", true, gpu::stream()),
            gpu::stream(), gpu::memoryResource());
    }
    if (!args[0].isConstant()) {
        mergeNulls(result, {args[0].view()});
    }
    return result;
}


std::unique_ptr<cudf::column> plus(std::vector<Operand>& args, const ExecContext& ec) {
    const auto n = ec.numRows;
    return cudf::strings::concatenate(
        cudf::table_view({args[0].materialize(n), args[1].materialize(n)}),
        cudf::string_scalar("", true, gpu::stream()), cudf::string_scalar("", false, gpu::stream()),
        cudf::strings::separator_on_nulls::YES, gpu::stream(), gpu::memoryResource());
}

// ---------------------------------------------------------------------------------------------
// Regular expressions (cuDF's GPU regex engine). Patterns must be the same for every row.

const std::string& constantPattern(const Operand& op, const char* fn) {
    if (!op.isConstant()) {
        throw NotImplementedException(std::string(fn) +
                                      " with a pattern that differs between rows is not supported.");
    }
    return op.value().str();
}

using StringFn = std::unique_ptr<cudf::column> (*)(std::vector<Operand>&, const ExecContext&);

// Runs `f` once per distinct combination of the arguments `fixed` (patterns, separators...) that
// differ between rows, with those arguments as constants, and keeps each run's result on its
// rows. All work stays on the GPU; the host only loops over the distinct values.
std::unique_ptr<cudf::column> perDistinct(std::vector<Operand>& args, const ExecContext& ec,
    const std::vector<size_t>& fixed, StringFn f) {
    const auto n = ec.numRows;
    std::vector<size_t> columns;
    std::vector<cudf::column_view> views;
    for (auto i : fixed) {
        if (i < args.size() && !args[i].isConstant()) {
            columns.push_back(i);
            views.push_back(args[i].view());
        }
    }
    std::vector<cudf::size_type> keys(views.size());
    for (size_t k = 0; k < keys.size(); k++) {
        keys[k] = static_cast<cudf::size_type>(k);
    }
    auto distinct = cudf::distinct(cudf::table_view(views), keys, cudf::duplicate_keep_option::KEEP_ANY,
        cudf::null_equality::EQUAL, cudf::nan_equality::ALL_EQUAL, gpu::stream(), gpu::memoryResource());
    std::vector<std::vector<Value>> combos(distinct->num_columns());
    for (int k = 0; k < distinct->num_columns(); k++) {
        combos[k] = toValues(distinct->view().column(k), args[columns[k]].type());
    }
    auto result = makeNullColumn(ec.resultType(), n);
    const auto count = distinct->num_rows();
    for (cudf::size_type d = 0; d < count; d++) {
        std::vector<Operand> local;
        bool anyNull = false;
        std::unique_ptr<cudf::column> rows; // rows whose arguments equal this combination
        for (size_t i = 0; i < args.size(); i++) {
            local.push_back(args[i].isConstant() ? Operand::constant(args[i].value(), args[i].type())
                                                 : Operand::borrowed(args[i].view(), args[i].type()));
        }
        for (size_t k = 0; k < columns.size(); k++) {
            const auto& v = combos[k][d];
            anyNull |= v.isNull();
            local[columns[k]] = Operand::constant(v, args[columns[k]].type());
            auto eq = compareOperands(Operand::borrowed(args[columns[k]].view(), args[columns[k]].type()),
                local[columns[k]], CmpOp::EQ, n);
            if (rows) {
                rows = cudf::binary_operation(rows->view(), eq->view(),
                    cudf::binary_operator::NULL_LOGICAL_AND, cudf::data_type{cudf::type_id::BOOL8},
                    gpu::stream(), gpu::memoryResource());
            } else {
                rows = std::move(eq);
            }
        }
        if (anyNull) {
            continue; // NULL pattern -> NULL result
        }
        auto part = f(local, ec);
        result = cudf::copy_if_else(part->view(), result->view(), rows->view(), gpu::stream(),
            gpu::memoryResource());
    }
    return result;
}

bool allConstant(const std::vector<Operand>& args, const std::vector<size_t>& fixed) {
    for (auto i : fixed) {
        if (i < args.size() && !args[i].isConstant()) {
            return false;
        }
    }
    return true;
}

std::unique_ptr<cudf::strings::regex_program> compile(const std::string& pattern,
    cudf::strings::regex_flags flags = cudf::strings::regex_flags::DEFAULT) {
    try {
        return cudf::strings::regex_program::create(pattern, flags);
    } catch (const std::exception& e) {
        throw RuntimeException("Invalid regular expression " + pattern + ": " + e.what());
    }
}

std::unique_ptr<cudf::column> regexFullMatch(std::vector<Operand>& args, const ExecContext& ec) {
    if (!allConstant(args, {1})) {
        return perDistinct(args, ec, {1}, regexFullMatch);
    }
    auto prog = compile("^(?:" + constantPattern(args[1], "REGEXP_FULL_MATCH") + ")$");
    return cudf::strings::contains_re(strings(args[0], ec.numRows), *prog, gpu::stream(),
        gpu::memoryResource());
}

std::unique_ptr<cudf::column> regexMatches(std::vector<Operand>& args, const ExecContext& ec) {
    if (!allConstant(args, {1})) {
        return perDistinct(args, ec, {1}, regexMatches);
    }
    auto prog = compile(constantPattern(args[1], "REGEXP_MATCHES"));
    return cudf::strings::contains_re(strings(args[0], ec.numRows), *prog, gpu::stream(),
        gpu::memoryResource());
}

// Shifts back-references \k in a replacement by `by`; true if there were any.
bool shiftBackrefs(const std::string& in, int by, std::string& out) {
    bool any = false;
    out.clear();
    for (size_t i = 0; i < in.size(); i++) {
        if (in[i] == '\\' && i + 1 < in.size() && std::isdigit(static_cast<unsigned char>(in[i + 1]))) {
            size_t j = i + 1;
            int k = 0;
            while (j < in.size() && std::isdigit(static_cast<unsigned char>(in[j]))) {
                k = k * 10 + (in[j] - '0');
                j++;
            }
            out += "\\" + std::to_string(k + by);
            i = j - 1;
            any = true;
        } else {
            out += in[i];
        }
    }
    return any;
}

std::unique_ptr<cudf::column> regexReplace(std::vector<Operand>& args, const ExecContext& ec) {
    if (!allConstant(args, {1, 2, 3})) {
        return perDistinct(args, ec, {1, 2, 3}, regexReplace);
    }
    const auto& pattern = constantPattern(args[1], "REGEXP_REPLACE");
    if (!args[2].isConstant()) {
        throw NotImplementedException("REGEXP_REPLACE with a replacement that differs between rows is not supported.");
    }
    bool global = false;
    if (args.size() > 3) {
        const auto& opt = constantPattern(args[3], "REGEXP_REPLACE");
        if (opt != "g") {
            throw RuntimeException("regexp_replace can only support global replace option: g.");
        }
        global = true;
    }
    auto s = strings(args[0], ec.numRows);
    const auto& replacement = args[2].value().str();
    std::string shifted;
    const bool backrefs = shiftBackrefs(replacement, global ? 0 : 1, shifted);
    if (!backrefs) {
        auto prog = compile(pattern);
        return cudf::strings::replace_re(s, *prog, cudf::string_scalar(replacement, true, gpu::stream()),
            global ? std::nullopt : std::optional<cudf::size_type>(1), gpu::stream(),
            gpu::memoryResource());
    }
    if (global) {
        auto prog = compile(pattern);
        return cudf::strings::replace_with_backrefs(s, *prog, replacement, gpu::stream(),
            gpu::memoryResource());
    }
    // First match only: anchor at the start and keep the prefix in group 1.
    auto prog = compile("^(.*?)(?:" + pattern + ")", cudf::strings::regex_flags::DOTALL);
    return cudf::strings::replace_with_backrefs(s, *prog, "\\1" + shifted, gpu::stream(),
        gpu::memoryResource());
}

int64_t groupArg(std::vector<Operand>& args, size_t i) {
    if (args.size() <= i) {
        return 0;
    }
    if (!args[i].isConstant()) {
        throw NotImplementedException("A regex group index that differs between rows is not supported.");
    }
    return args[i].value().get<int64_t>();
}

std::unique_ptr<cudf::column> regexExtract(std::vector<Operand>& args, const ExecContext& ec) {
    if (!allConstant(args, {1, 2})) {
        return perDistinct(args, ec, {1, 2}, regexExtract);
    }
    const auto& pattern = constantPattern(args[1], "REGEXP_EXTRACT");
    const auto group = groupArg(args, 2);
    auto wrapped = compile("(" + pattern + ")");
    if (group < 0 || group >= static_cast<int64_t>(wrapped->groups_count())) {
        throw RuntimeException("Regex match group index is out of range");
    }
    auto s = strings(args[0], ec.numRows);
    auto table = cudf::strings::extract(s, *wrapped, gpu::stream(), gpu::memoryResource());
    auto cols = table->release();
    auto result = std::move(cols[static_cast<size_t>(group)]);
    // No match is an empty string; NULL input stays NULL.
    result = cudf::replace_nulls(result->view(), cudf::string_scalar("", true, gpu::stream()),
        gpu::stream(), gpu::memoryResource());
    mergeNulls(result, {s.parent()});
    return result;
}

// The pattern with its capture groups turned into plain groups: findall returns the first capture
// group when there is one, and group 0 means the whole match.
std::string withoutCaptures(const std::string& pattern) {
    std::string out;
    bool inClass = false;
    for (size_t i = 0; i < pattern.size(); i++) {
        const char c = pattern[i];
        out += c;
        if (c == '\\' && i + 1 < pattern.size()) {
            out += pattern[++i];
        } else if (inClass) {
            inClass = c != ']';
        } else if (c == '[') {
            inClass = true;
            if (i + 1 < pattern.size() && pattern[i + 1] == '^') {
                out += pattern[++i];
            }
            if (i + 1 < pattern.size() && pattern[i + 1] == ']') {
                out += pattern[++i];
            }
        } else if (c == '(' && (i + 1 >= pattern.size() || pattern[i + 1] != '?')) {
            out += "?:";
        }
    }
    return out;
}

// True when the pattern can match without consuming anything.
bool matchesEmptyString(const cudf::strings::regex_program& prog) {
    auto text = cudf::make_column_from_scalar(cudf::string_scalar("", true, gpu::stream()), 1,
        gpu::stream(), gpu::memoryResource());
    auto hit = cudf::strings::contains_re(cudf::strings_column_view(text->view()), prog, gpu::stream(),
        gpu::memoryResource());
    auto first = cudf::get_element(hit->view(), 0, gpu::stream(), gpu::memoryResource());
    return static_cast<cudf::numeric_scalar<bool>&>(*first).value(gpu::stream());
}

std::unique_ptr<cudf::column> regexExtractAll(std::vector<Operand>& args, const ExecContext& ec) {
    if (!allConstant(args, {1, 2})) {
        return perDistinct(args, ec, {1, 2}, regexExtractAll);
    }
    // findall never returns from an empty pattern: use one that matches the same empty strings.
    auto pattern = constantPattern(args[1], "REGEXP_EXTRACT_ALL");
    if (pattern.empty()) {
        pattern = "()";
    }
    const auto group = groupArg(args, 2);
    auto s = strings(args[0], ec.numRows);
    if (group == 0) {
        auto prog = compile(withoutCaptures(pattern));
        return cudf::strings::findall(s, *prog, gpu::stream(), gpu::memoryResource());
    }
    auto prog = compile(pattern);
    const auto groups = static_cast<int64_t>(prog->groups_count());
    if (group < 0 || group > groups) {
        throw RuntimeException("Regex match group index is out of range");
    }
    // extract_all_record walks off its output on zero-width matches (illegal device address).
    // findall handles them: take the whole matches, then the group out of each match.
    if (matchesEmptyString(*prog)) {
        auto whole = compile(withoutCaptures(pattern));
        auto matches = cudf::strings::findall(s, *whole, gpu::stream(), gpu::memoryResource());
        auto view = matches->view();
        auto texts = kernels::listElements(view);
        auto extracted = cudf::strings::extract(cudf::strings_column_view(texts), *prog, gpu::stream(),
            gpu::memoryResource());
        auto columns = extracted->release();
        auto values = cudf::replace_nulls(columns[static_cast<size_t>(group - 1)]->view(),
            cudf::string_scalar("", true, gpu::stream()), gpu::stream(), gpu::memoryResource());
        return kernels::withElements(view, std::move(values));
    }
    // extract_all_record lists every group of every match: keep entries j with j % groups ==
    // group - 1.
    auto all = cudf::strings::extract_all_record(s, *prog, gpu::stream(), gpu::memoryResource());
    auto allView = all->view();
    auto elements = kernels::listElements(allView);
    auto parents = kernels::parentRows(allView);
    const int32_t* o = kernels::listOffsets(allView);
    const int32_t* parent = parents->view().data<int32_t>();
    const auto g = groups;
    const auto want = group - 1;
    auto keep = kernels::map<bool>(cudf::data_type{cudf::type_id::BOOL8}, elements.size(),
        [=] __device__(cudf::size_type j, bool& out) {
            out = ((j + o[0] - o[parent[j]]) % g) == want;
            return true;
        });
    auto mask = kernels::withElements(allView,
        std::make_unique<cudf::column>(keep->view(), gpu::stream(), gpu::memoryResource()));
    auto result = cudf::lists::apply_boolean_mask(cudf::lists_column_view(allView),
        cudf::lists_column_view(mask->view()), gpu::stream(), gpu::memoryResource());
    // Groups that did not take part in a match come back NULL: the reference gives "".
    auto res = result->view();
    auto values = std::make_unique<cudf::column>(kernels::listElements(res), gpu::stream(),
        gpu::memoryResource());
    values = cudf::replace_nulls(values->view(), cudf::string_scalar("", true, gpu::stream()),
        gpu::stream(), gpu::memoryResource());
    return kernels::withElements(res, std::move(values));
}

std::unique_ptr<cudf::column> regexSplit(std::vector<Operand>& args, const ExecContext& ec) {
    if (!allConstant(args, {1})) {
        return perDistinct(args, ec, {1}, regexSplit);
    }
    auto s = strings(args[0], ec.numRows);
    const auto splitPattern = constantPattern(args[1], "REGEXP_SPLIT_TO_ARRAY");
    if (splitPattern.empty()) {
        throw RuntimeException("REGEXP_SPLIT_TO_ARRAY needs a non-empty pattern.");
    }
    auto prog = compile(splitPattern);
    auto parts = cudf::strings::split_record_re(s, *prog, -1, gpu::stream(), gpu::memoryResource());
    // An empty string splits into no parts.
    auto view = parts->view();
    auto elements = kernels::listElements(view);
    auto ein = kernels::strColumn(elements);
    auto keep = kernels::map<bool>(cudf::data_type{cudf::type_id::BOOL8}, elements.size(),
        [=] __device__(cudf::size_type j, bool& out) {
            out = !ein.valid(j) || ein[j].size_bytes() > 0;
            return true;
        });
    auto mask = kernels::withElements(view,
        std::make_unique<cudf::column>(keep->view(), gpu::stream(), gpu::memoryResource()));
    return cudf::lists::apply_boolean_mask(cudf::lists_column_view(view),
        cudf::lists_column_view(mask->view()), gpu::stream(), gpu::memoryResource());
}

// STRING_SPLIT: empty parts are dropped, except the last one: 'ab;' splits into ['ab', ''], ';' and '' into
// [''] (as the reference).
std::unique_ptr<cudf::column> stringSplit(std::vector<Operand>& args, const ExecContext& ec) {
    if (!allConstant(args, {1})) {
        return perDistinct(args, ec, {1}, stringSplit);
    }
    auto s = strings(args[0], ec.numRows);
    const auto& sep = args[1].value().str();
    std::unique_ptr<cudf::column> parts;
    if (sep.empty()) {
        auto prog = compile("[\\s\\S]");
        parts = cudf::strings::findall(s, *prog, gpu::stream(), gpu::memoryResource());
    } else {
        parts = cudf::strings::split_record(s, cudf::string_scalar(sep, true, gpu::stream()), -1,
            gpu::stream(), gpu::memoryResource());
    }
    auto view = parts->view();
    auto elements = kernels::listElements(view);
    auto ein = kernels::strColumn(elements);
    auto parents = kernels::parentRows(view);
    const int32_t* parent = parents->view().data<int32_t>();
    const int32_t* o = kernels::listOffsets(view);
    auto keep = kernels::map<bool>(cudf::data_type{cudf::type_id::BOOL8}, elements.size(),
        [=] __device__(cudf::size_type j, bool& out) {
            const bool last = j + o[0] == o[parent[j] + 1] - 1;
            out = !ein.valid(j) || ein[j].size_bytes() > 0 || last;
            return true;
        });
    auto mask = kernels::withElements(view,
        std::make_unique<cudf::column>(keep->view(), gpu::stream(), gpu::memoryResource()));
    return cudf::lists::apply_boolean_mask(cudf::lists_column_view(view),
        cudf::lists_column_view(mask->view()), gpu::stream(), gpu::memoryResource());
}

std::unique_ptr<cudf::column> splitPart(std::vector<Operand>& args, const ExecContext& ec) {
    if (!allConstant(args, {1})) {
        return perDistinct(args, ec, {1}, splitPart);
    }
    auto s = strings(args[0], ec.numRows);
    // An empty delimiter splits into characters, as STRING_SPLIT does.
    std::unique_ptr<cudf::column> parts;
    if (args[1].value().str().empty()) {
        auto prog = compile("[\\s\\S]");
        parts = cudf::strings::findall(s, *prog, gpu::stream(), gpu::memoryResource());
    } else {
        parts = cudf::strings::split_record(s, stringScalar(args[1]), -1, gpu::stream(),
            gpu::memoryResource());
    }
    auto k = kernels::in<int64_t>(args[2]);
    // 1-based part; out of range -> "" (NULL from lists::extract_list_element).
    auto index = kernels::map<int32_t>(cudf::data_type{cudf::type_id::INT32}, ec.numRows,
        [=] __device__(cudf::size_type i, int32_t& out) {
            const int64_t v = k.valid(i) ? k[i] : 0;
            out = v >= 1 && v <= INT32_MAX ? static_cast<int32_t>(v - 1) : INT32_MAX;
            return true;
        });
    auto result = cudf::lists::extract_list_element(cudf::lists_column_view(parts->view()),
        index->view(), gpu::stream(), gpu::memoryResource());
    result = cudf::replace_nulls(result->view(), cudf::string_scalar("", true, gpu::stream()),
        gpu::stream(), gpu::memoryResource());
    std::vector<cudf::column_view> nulls{s.parent()};
    if (!args[2].isConstant()) {
        nulls.push_back(args[2].view());
    }
    mergeNulls(result, nulls);
    return result;
}

// LEVENSHTEIN over bytes; one DP row per string pair in a scratch buffer.
std::unique_ptr<cudf::column> levenshtein(std::vector<Operand>& args, const ExecContext& ec) {
    auto a = kernels::strArg(args[0]);
    auto b = kernels::strArg(args[1]);
    const auto n = ec.numRows;
    rmm::device_uvector<int64_t> offsets(static_cast<size_t>(n) + 1, gpu::stream(), gpu::memoryResource());
    auto* off = offsets.data();
    auto ai = a.in, bi = b.in;
    kernels::forEach(n, [=] __device__(int64_t i) {
        const auto row = static_cast<cudf::size_type>(i);
        off[i] = ai.valid(row) && bi.valid(row) ? bi[row].size_bytes() + 1 : 0;
    });
    GG_CUDA_CHECK(cudaMemsetAsync(off + n, 0, sizeof(int64_t), gpu::stream().get()));
    thrust::exclusive_scan(rmm::exec_policy_nosync(gpu::stream(), gpu::memoryResource()), off,
        off + n + 1, off);
    int64_t total = 0;
    GG_CUDA_CHECK(cudaMemcpyAsync(&total, off + n, sizeof(int64_t), cudaMemcpyDeviceToHost,
        gpu::stream().get()));
    gpu::stream().sync();
    rmm::device_uvector<int32_t> scratch(static_cast<size_t>(total), gpu::stream(), gpu::memoryResource());
    auto* row = scratch.data();
    return kernels::map<int64_t>(cudf::data_type{cudf::type_id::INT64}, n,
        [=] __device__(cudf::size_type i, int64_t& out) {
            if (!ai.valid(i) || !bi.valid(i)) {
                return false;
            }
            const auto x = ai[i];
            const auto y = bi[i];
            int32_t* d = row + off[i];
            const int m = y.size_bytes();
            for (int j = 0; j <= m; j++) {
                d[j] = j;
            }
            for (int k = 1; k <= x.size_bytes(); k++) {
                int32_t prev = d[0];
                d[0] = k;
                for (int j = 1; j <= m; j++) {
                    const int32_t cur = d[j];
                    const int32_t cost = x.data()[k - 1] == y.data()[j - 1] ? 0 : 1;
                    int32_t v = prev + cost;
                    v = d[j] + 1 < v ? d[j] + 1 : v;
                    v = d[j - 1] + 1 < v ? d[j - 1] + 1 : v;
                    d[j] = v;
                    prev = cur;
                }
            }
            out = d[m];
            return true;
        });
}

std::unique_ptr<cudf::column> internalId(std::vector<Operand>& args, const ExecContext& ec) {
    auto t = kernels::in<int64_t>(args[0]);
    auto o = kernels::in<int64_t>(args[1]);
    return kernels::map<int64_t>(cudf::data_type{cudf::type_id::INT64}, ec.numRows,
        [=] __device__(cudf::size_type i, int64_t& out) {
            if (!t.valid(i) || !o.valid(i)) {
                return false;
            }
            out = static_cast<int64_t>((static_cast<uint64_t>(t[i]) << 48) |
                                       (static_cast<uint64_t>(o[i]) & ((uint64_t{1} << 48) - 1)));
            return true;
        });
}

std::unique_ptr<cudf::column> stringSize(std::vector<Operand>& args, const ExecContext& ec) {
    auto counts = cudf::strings::count_characters(strings(args[0], ec.numRows), gpu::stream(),
        gpu::memoryResource());
    return cudf::cast(counts->view(), cudf::data_type{cudf::type_id::INT64}, gpu::stream(),
        gpu::memoryResource());
}

} // namespace

void registerStringFunctions(FunctionRegistry& r) {
    r.addScalar(makeFunction("LOWER", {S}, S, simple<0>));
    r.addAlias("TOLOWER", "LOWER");
    r.addAlias("LCASE", "LOWER");
    r.addScalar(makeFunction("UPPER", {S}, S, simple<1>));
    r.addAlias("UCASE", "UPPER");
    r.addAlias("TOUPPER", "UPPER");
    r.addScalar(makeFunction("INITCAP", {S}, S, simple<2>));
    r.addScalar(makeFunction("TRIM", {S}, S, simple<3>));
    r.addScalar(makeFunction("LTRIM", {S}, S, simple<4>));
    r.addScalar(makeFunction("RTRIM", {S}, S, simple<5>));
    r.addScalar(makeFunction("REVERSE", {S}, S, simple<6>));
    r.addScalar(makeFunction("REPEAT", {S, N}, S, repeat));
    r.addScalar(makeFunction("SUBSTRING", {S, N, N}, S, charSlice<M_SUBSTRING>));
    r.addAlias("SUBSTR", "SUBSTRING");
    r.addScalar(makeFunction("LEFT", {S, N}, S, charSlice<M_LEFT>));
    r.addScalar(makeFunction("RIGHT", {S, N}, S, charSlice<M_RIGHT>));
    r.addScalar(makeFunction("ARRAY_EXTRACT", {S, N}, S, charSlice<M_ARRAY_EXTRACT>));
    r.addScalar(makeFunction("LPAD", {S, N, S}, S, pad<true>));
    r.addScalar(makeFunction("RPAD", {S, N, S}, S, pad<false>));
    r.addScalar(makeFunction("STARTS_WITH", {S, S}, TypeID::BOOL, search<0>));
    r.addAlias("PREFIX", "STARTS_WITH");
    r.addScalar(makeFunction("ENDS_WITH", {S, S}, TypeID::BOOL, search<1>));
    r.addAlias("SUFFIX", "ENDS_WITH");
    r.addScalar(makeFunction("CONTAINS", {S, S}, TypeID::BOOL, search<2>));

    ScalarFunction concatFn;
    concatFn.name = "CONCAT";
    concatFn.params = {TypeID::ANY};
    concatFn.varArgs = true;
    concatFn.flags = FN_SPECIAL_NULLS;
    concatFn.bind = [](const std::vector<ExprPtr>& args) {
        std::vector<LogicalType> types;
        for (const auto& a : args) {
            types.push_back(a->type);
        }
        return BindResult{types, LogicalType(S), nullptr};
    };
    concatFn.exec = concat;
    r.addScalar(concatFn);
    ScalarFunction ws = makeFunction("CONCAT_WS", {TypeID::ANY}, S, concatWs, FN_SPECIAL_NULLS);
    ws.varArgs = true;
    ws.bind = [](const std::vector<ExprPtr>& args) {
        if (args.size() < 2) {
            throw BinderException("CONCAT_WS expects at least two parameters.");
        }
        BindResult b;
        for (const auto& a : args) {
            if (a->type.id() != S && a->type.id() != TypeID::ANY) {
                throw BinderException("CONCAT_WS expects strings, got " + a->type.toString() + ".");
            }
            b.argTypes.push_back(LogicalType(S));
        }
        b.resultType = LogicalType(S);
        return b;
    };
    r.addScalar(ws);
    // + concatenates strings: DATE + DATE and 1 + 'x' must not land here through text.
    ScalarFunction stringPlus = makeFunction("+", {S, S}, S, plus);
    stringPlus.bind = [](const std::vector<ExprPtr>& args) {
        for (const auto& a : args) {
            if (a->type.id() != S && a->type.id() != TypeID::ANY) {
                throw BinderException("Cannot add " + args[0]->type.toString() + " and " + args[1]->type.toString() + ".");
            }
        }
        return BindResult{{LogicalType(S), LogicalType(S)}, LogicalType(S), nullptr};
    };
    r.addScalar(stringPlus);

    r.addScalar(makeFunction("REGEXP_FULL_MATCH", {S, S}, TypeID::BOOL, regexFullMatch, FN_MAY_THROW));
    r.addScalar(makeFunction("REGEXP_MATCHES", {S, S}, TypeID::BOOL, regexMatches, FN_MAY_THROW));
    r.addScalar(makeFunction("REGEXP_REPLACE", {S, S, S}, S, regexReplace, FN_MAY_THROW));
    r.addScalar(makeFunction("REGEXP_REPLACE", {S, S, S, S}, S, regexReplace, FN_MAY_THROW));
    r.addScalar(makeFunction("REGEXP_EXTRACT", {S, S}, S, regexExtract, FN_MAY_THROW));
    r.addScalar(makeFunction("REGEXP_EXTRACT", {S, S, N}, S, regexExtract, FN_MAY_THROW));
    auto listOfStrings = [](TypeID) { return LogicalType::list(TypeID::STRING); };
    for (auto params : {std::vector<TypeID>{S, S}, std::vector<TypeID>{S, S, N}}) {
        ScalarFunction fn = makeFunction("REGEXP_EXTRACT_ALL", params, TypeID::ANY, regexExtractAll,
            FN_MAY_THROW);
        fn.bind = [listOfStrings](const std::vector<ExprPtr>& args) {
            BindResult b;
            for (size_t i = 0; i < args.size(); i++) {
                b.argTypes.push_back(i < 2 ? LogicalType(S) : LogicalType(N));
            }
            b.resultType = listOfStrings(S);
            return b;
        };
        r.addScalar(fn);
    }
    for (const char* name : {"REGEXP_SPLIT_TO_ARRAY", "STRING_SPLIT"}) {
        ScalarFunction fn = makeFunction(name, {S, S}, TypeID::ANY,
            std::string(name) == "STRING_SPLIT" ? ScalarExecFn(stringSplit) : ScalarExecFn(regexSplit),
            FN_MAY_THROW);
        fn.bind = [](const std::vector<ExprPtr>&) {
            return BindResult{{LogicalType(S), LogicalType(S)}, LogicalType::list(S), nullptr};
        };
        r.addScalar(fn);
    }
    r.addAlias("STR_SPLIT", "STRING_SPLIT");
    r.addAlias("STRING_TO_ARRAY", "STRING_SPLIT");
    r.addScalar(makeFunction("SPLIT_PART", {S, S, N}, S, splitPart, FN_MAY_THROW));
    r.addScalar(makeFunction("LEVENSHTEIN", {S, S}, N, levenshtein));
    r.addScalar(makeFunction("INTERNAL_ID", {N, N}, TypeID::INTERNAL_ID, internalId));
    r.addScalar(makeFunction("SIZE", {S}, N, stringSize));
    // x[i] / x[a:b] on strings (the list overloads are in list_functions.cu).
    r.addScalar(makeFunction("LIST_EXTRACT", {S, N}, S, charSlice<M_LIST_EXTRACT>, FN_MAY_THROW));
    r.addScalar(makeFunction("LIST_SLICE", {S, N, N}, S, charSlice<M_LIST_SLICE>));
    r.addScalar(makeFunction("ARRAY_SLICE", {S, N, N}, S, charSlice<M_LIST_SLICE>));
}

} // namespace creekdb
