#include "storage/file_reader.h"
#include "common/limits.h"

#include <cudf/binaryop.hpp>
#include <cudf/copying.hpp>
#include <cudf/strings/combine.hpp>
#include <cudf/strings/strings_column_view.hpp>

#include <glob.h>

#include <algorithm>
#include <cstring>
#include <filesystem>
#include <fstream>

#include <cudf/binaryop.hpp>
#include <cudf/concatenate.hpp>
#include <cudf/copying.hpp>
#include <cudf/io/detail/codec.hpp>
#include <cudf/io/parquet.hpp>
#include <cudf/reduction.hpp>
#include <cudf/stream_compaction.hpp>
#include <cudf/unary.hpp>
#include <cudf/utilities/traits.hpp>

#include "common/gpu.h"
#include "common/issue_ledger.h"
#include "creekdb/exception.h"
#include <cudf/strings/case.hpp>
#include <cudf/strings/strip.hpp>

#include "expression/cast.h"
#include "extension/json/json_file.h"
#include "extension/remote_files.h"
#include "storage/column_util.h"
#include "storage/csv_tokenizer.h"
#include "storage/npy_reader.h"
#include "storage/text_parse.h"
#include "storage/transfer.h"
#include "storage/value_column.h"

namespace fs = std::filesystem;

namespace creekdb::storage {

namespace {

using cudf::size_type;

constexpr size_t MAX_WARNINGS = 8192;

rmm::device_async_resource_ref mr() {
    return gpu::memoryResource();
}

bool endsWith(const std::string& s, const std::string& suffix) {
    if (s.size() < suffix.size()) {
        return false;
    }
    return std::equal(suffix.rbegin(), suffix.rend(), s.rbegin(),
        [](char a, char b) { return std::tolower(a) == std::tolower(b); });
}

// OP-22b: a whole .gz / .zst file, decompressed on the host (a single stream has no parallelism
// for the GPU to use; the rows are parsed on the GPU afterwards).
std::vector<uint8_t> decompressFile(const std::string& path) {
    std::ifstream in(path, std::ios::binary);
    if (!in) {
        throw CopyException("Cannot open file " + path + ".");
    }
    std::vector<uint8_t> packed((std::istreambuf_iterator<char>(in)), std::istreambuf_iterator<char>());
    ledger::cpuFallback("storage::FileScanner", "CSV file decompressed on the host",
        {{"file", path}, {"compressed bytes", std::to_string(packed.size())}});
    auto type = endsWith(path, ".gz") ? cudf::io::compression_type::GZIP
                                      : cudf::io::compression_type::ZSTD;
    // M-12 (and F-16 for local files): the expanded size is whatever the file says, so the
    // output buffer is ours and never larger than the host memory limit. It starts from a guess
    // and doubles; a stream that does not end inside the limit is refused.
    const uint64_t limit = gpu::hostOverflow().limit;
    uint64_t guess = std::max<uint64_t>(uint64_t{1} << 20, packed.size() * 4);
    if (type == cudf::io::compression_type::GZIP && packed.size() >= 4) {
        uint32_t isize = 0; // size mod 2^32 as the writer recorded it: a hint only
        std::memcpy(&isize, packed.data() + packed.size() - 4, 4);
        guess = std::max<uint64_t>(guess, uint64_t{isize} + 64);
    }
    guess = std::min(guess, limit);
    std::string lastError;
    for (uint64_t size = guess;; size = std::min(size * 2, limit)) {
        std::vector<uint8_t> out;
        try {
            out.resize(size);
            const size_t written = cudf::io::detail::decompress(type,
                cudf::host_span<const uint8_t>(packed.data(), packed.size()),
                cudf::host_span<uint8_t>(out.data(), out.size()));
            out.resize(written);
            out.shrink_to_fit();
            return out;
        } catch (const std::bad_alloc&) {
            throw CopyException("Cannot decompress file " + path + ": not enough host memory for " +
                                std::to_string(size) + " bytes.");
        } catch (const std::exception& e) {
            lastError = e.what();
        }
        if (size >= limit) {
            throw CopyException("Cannot decompress file " + path + ": it is damaged, or it expands to more than the host memory limit (" +
                                std::to_string(limit) + " bytes). " + lastError);
        }
    }
}

std::unique_ptr<cudf::column> orColumns(const cudf::column_view& a, const cudf::column_view& b) {
    return cudf::binary_operation(a, b, cudf::binary_operator::LOGICAL_OR,
        cudf::data_type{cudf::type_id::BOOL8}, gpu::stream(), mr());
}

size_type countTrue(const cudf::column_view& mask) {
    if (mask.size() == 0) {
        return 0;
    }
    auto agg = cudf::make_sum_aggregation<cudf::reduce_aggregation>();
    auto s = cudf::reduce(mask, *agg, cudf::data_type{cudf::type_id::INT64}, gpu::stream(), mr());
    return static_cast<size_type>(
        static_cast<cudf::numeric_scalar<int64_t>&>(*s).value(gpu::stream()));
}

cudf::column_view sliceRows(const cudf::column_view& c, size_type begin, size_type end) {
    return cudf::slice(c, {begin, end}, gpu::stream())[0];
}

// Rows of `mask` that are true: INT32 row indices (at most `limit`).
std::vector<size_type> trueRows(const cudf::column_view& mask, size_t limit) {
    auto iota = sequenceColumn(0, mask.size());
    auto hits = cudf::apply_boolean_mask(cudf::table_view({iota->view()}), mask, gpu::stream(), mr());
    auto all = int64ToHost(hits->view().column(0));
    std::vector<size_type> rows;
    for (size_t i = 0; i < all.size() && i < limit; i++) {
        rows.push_back(static_cast<size_type>(all[i]));
    }
    return rows;
}

bool parsesCleanly(const cudf::column_view& text, const LogicalType& type) {
    auto r = parseText(cudf::strings_column_view(text), type);
    return r.numErrors == 0;
}

// ---- sniffing: the type of a column from a sample of its text (AUTO_DETECT, CY-35). The sample
// (at most SAMPLE_SIZE rows) is read on the host: this is metadata for the plan, not row work. The
// type is then checked by parsing the sample on the GPU.

std::vector<std::string> sampleStrings(const cudf::column_view& text) {
    const std::string separator(1, '\x1f'), missing(1, '\x1e');
    cudf::string_scalar sep(separator, true, gpu::stream()), na(missing, true, gpu::stream());
    auto joined = cudf::strings::join_strings(cudf::strings_column_view(text), sep, na, gpu::stream(), mr());
    auto scalar = cudf::get_element(joined->view(), 0, gpu::stream());
    const auto all = static_cast<cudf::string_scalar&>(*scalar).to_string(gpu::stream());
    std::vector<std::string> out;
    size_t start = 0;
    while (start <= all.size()) {
        auto end = all.find(separator, start);
        auto piece = all.substr(start, end == std::string::npos ? std::string::npos : end - start);
        if (piece != missing) {
            out.push_back(std::move(piece));
        }
        if (end == std::string::npos) {
            break;
        }
        start = end + 1;
    }
    return out;
}

std::string_view trimmed(std::string_view s) {
    while (!s.empty() && std::isspace(static_cast<unsigned char>(s.front()))) {
        s.remove_prefix(1);
    }
    while (!s.empty() && std::isspace(static_cast<unsigned char>(s.back()))) {
        s.remove_suffix(1);
    }
    return s;
}

std::vector<std::string_view> splitTopLevel(std::string_view body, char separator) {
    std::vector<std::string_view> parts;
    int depth = 0;
    char quote = 0;
    size_t start = 0;
    for (size_t i = 0; i < body.size(); i++) {
        char c = body[i];
        if (quote) {
            if (c == '\\') {
                i++;
            } else if (c == quote) {
                quote = 0;
            }
        } else if (c == '\'' || c == '"') {
            quote = c;
        } else if (c == '[' || c == '{' || c == '(') {
            depth++;
        } else if (c == ']' || c == '}' || c == ')') {
            depth--;
        } else if (c == separator && depth == 0) {
            parts.push_back(body.substr(start, i - start));
            start = i + 1;
        }
    }
    parts.push_back(body.substr(start));
    return parts;
}

size_t findTopLevel(std::string_view s, char wanted) {
    int depth = 0;
    char quote = 0;
    for (size_t i = 0; i < s.size(); i++) {
        char c = s[i];
        if (quote) {
            if (c == quote) {
                quote = 0;
            }
        } else if (c == '\'' || c == '"') {
            quote = c;
        } else if (c == '[' || c == '{' || c == '(') {
            depth++;
        } else if (c == ']' || c == '}' || c == ')') {
            depth--;
        } else if (c == wanted && depth == 0) {
            return i;
        }
    }
    return std::string_view::npos;
}

bool allDigits(std::string_view s) {
    return !s.empty() && std::all_of(s.begin(), s.end(), [](unsigned char c) { return std::isdigit(c); });
}

// yyyy<sep>m<sep>d with the same separator; how many characters it takes, 0 if it is no date.
size_t dateLength(std::string_view s) {
    size_t i = 0;
    while (i < s.size() && std::isdigit(static_cast<unsigned char>(s[i]))) {
        i++;
    }
    if (i < 1 || i > 6 || i >= s.size()) {
        return 0;
    }
    const char sep = s[i];
    if (sep != '-' && sep != '/' && sep != '\\' && sep != ' ') {
        return 0;
    }
    size_t m = ++i;
    while (i < s.size() && std::isdigit(static_cast<unsigned char>(s[i]))) {
        i++;
    }
    if (i == m || i - m > 2 || i >= s.size() || s[i] != sep) {
        return 0;
    }
    size_t d = ++i;
    while (i < s.size() && std::isdigit(static_cast<unsigned char>(s[i]))) {
        i++;
    }
    return i == d || i - d > 2 ? 0 : i;
}

bool looksLikeUuid(std::string_view s) {
    if (s.size() != 36) {
        return false;
    }
    for (size_t i = 0; i < s.size(); i++) {
        const bool dash = i == 8 || i == 13 || i == 18 || i == 23;
        if (dash ? s[i] != '-' : !std::isxdigit(static_cast<unsigned char>(s[i]))) {
            return false;
        }
    }
    return true;
}

// <number> <word> ...: checked for real by the GPU parser.
bool looksLikeInterval(std::string_view s) {
    size_t i = 0;
    int pairs = 0;
    while (i < s.size()) {
        while (i < s.size() && s[i] == ' ') {
            i++;
        }
        if (i < s.size() && (s[i] == '-' || s[i] == '+')) {
            i++;
        }
        size_t digits = i;
        while (i < s.size() && std::isdigit(static_cast<unsigned char>(s[i]))) {
            i++;
        }
        if (digits == i) {
            return false;
        }
        // A time part: hh:mm:ss[.ffffff].
        if (i < s.size() && s[i] == ':') {
            int fields = 0;
            while (i < s.size() && s[i] == ':') {
                i++;
                size_t two = i;
                while (i < s.size() && std::isdigit(static_cast<unsigned char>(s[i]))) {
                    i++;
                }
                if (i - two != 2) {
                    return false;
                }
                fields++;
            }
            if (fields != 2) {
                return false;
            }
            if (i < s.size() && s[i] == '.') {
                i++;
                while (i < s.size() && std::isdigit(static_cast<unsigned char>(s[i]))) {
                    i++;
                }
            }
            pairs++;
            while (i < s.size() && s[i] == ' ') {
                i++;
            }
            continue;
        }
        while (i < s.size() && s[i] == ' ') {
            i++;
        }
        size_t word = i;
        while (i < s.size() && std::isalpha(static_cast<unsigned char>(s[i]))) {
            i++;
        }
        if (word == i) {
            return false;
        }
        pairs++;
        while (i < s.size() && s[i] == ' ') {
            i++;
        }
    }
    return pairs > 0;
}

LogicalType scalarTypeOf(std::string_view s) {
    if (s.size() == 4 || s.size() == 5) {
        std::string l(s);
        std::transform(l.begin(), l.end(), l.begin(), [](unsigned char c) { return std::tolower(c); });
        if (l == "true" || l == "false") {
            return TypeID::BOOL;
        }
    }
    auto body = s;
    if (!body.empty() && (body[0] == '-' || body[0] == '+')) {
        body.remove_prefix(1);
    }
    if (body.size() == 3 || body.size() == 8) {
        std::string l(body);
        std::transform(l.begin(), l.end(), l.begin(), [](unsigned char c) { return std::tolower(c); });
        if (l == "inf" || l == "nan" || l == "infinity") {
            return TypeID::DOUBLE;
        }
    }
    if (allDigits(body)) {
        return body.size() <= 18 ? LogicalType(TypeID::INT64)
                                 : body.size() <= 38 ? LogicalType(TypeID::INT128) : LogicalType(TypeID::DOUBLE);
    }
    auto dot = body.find('.');
    if (dot != std::string_view::npos && body.size() > 1) {
        auto whole = body.substr(0, dot);
        auto fraction = body.substr(dot + 1);
        if ((whole.empty() || allDigits(whole)) && (fraction.empty() || allDigits(fraction))) {
            const auto wholeDigits = std::max<size_t>(whole.size(), 1);
            if (wholeDigits + fraction.size() <= 38) {
                return LogicalType::decimal(static_cast<uint8_t>(wholeDigits + fraction.size()),
                    static_cast<uint8_t>(fraction.size()));
            }
            return TypeID::DOUBLE;
        }
    }
    if (!body.empty() && (std::isdigit(static_cast<unsigned char>(body[0])) || body[0] == '.') &&
        body.find_first_of("eE") != std::string_view::npos && body.find_first_not_of("0123456789.eE+-") == std::string_view::npos) {
        return TypeID::DOUBLE;
    }
    if (looksLikeUuid(s)) {
        return TypeID::UUID;
    }
    if (auto n = dateLength(s)) {
        if (n == s.size()) {
            return TypeID::DATE;
        }
        if ((s[n] == ' ' || s[n] == 'T') && n + 1 < s.size() && std::isdigit(static_cast<unsigned char>(s[n + 1])) &&
            s.find(':', n) != std::string_view::npos) {
            return TypeID::TIMESTAMP;
        }
    }
    if (looksLikeInterval(s)) {
        return TypeID::INTERVAL;
    }
    return TypeID::STRING;
}

LogicalType mergeSniffed(const LogicalType& a, const LogicalType& b) {
    if (a == b || b.id() == TypeID::ANY) {
        return a;
    }
    if (a.id() == TypeID::ANY) {
        return b;
    }
    const auto x = a.id(), y = b.id();
    auto isNumber = [](TypeID t) { return t == TypeID::INT64 || t == TypeID::INT128 || t == TypeID::DECIMAL || t == TypeID::DOUBLE; };
    if (x == TypeID::DECIMAL && y == TypeID::DECIMAL) {
        const auto scale = std::max(a.scale(), b.scale());
        const auto whole = std::max(a.precision() - a.scale(), b.precision() - b.scale());
        if (whole + scale <= 38) {
            return LogicalType::decimal(static_cast<uint8_t>(whole + scale), static_cast<uint8_t>(scale));
        }
        return TypeID::DOUBLE;
    }
    if (isNumber(x) && isNumber(y)) {
        return x == TypeID::INT128 && y == TypeID::INT64 ? a
               : x == TypeID::INT64 && y == TypeID::INT128 ? b
                                                           : LogicalType(TypeID::DOUBLE);
    }
    if ((x == TypeID::DATE && y == TypeID::TIMESTAMP) || (x == TypeID::TIMESTAMP && y == TypeID::DATE)) {
        return TypeID::TIMESTAMP;
    }
    if (x == TypeID::LIST && y == TypeID::LIST) {
        return LogicalType::list(mergeSniffed(a.childType(), b.childType()));
    }
    if (x == TypeID::STRUCT && y == TypeID::STRUCT) {
        auto fields = a.fields();
        for (const auto& f : b.fields()) {
            bool found = false;
            for (auto& g : fields) {
                if (g.name == f.name) {
                    g = StructField(g.name, mergeSniffed(*g.type, *f.type));
                    found = true;
                }
            }
            if (!found) {
                fields.push_back(f);
            }
        }
        return LogicalType::structOf(std::move(fields));
    }
    if (x == TypeID::MAP && y == TypeID::MAP) {
        const auto& p = a.childType().fields();
        const auto& q = b.childType().fields();
        return LogicalType::map(mergeSniffed(*p[0].type, *q[0].type), mergeSniffed(*p[1].type, *q[1].type));
    }
    return TypeID::STRING;
}

// `depth` is the nesting of `text` inside the cell. A cell nested deeper than
// limits::MAX_SNIFFED_NESTING is read as STRING: the guessed type drives recursive parsers, and the
// nesting comes from file content alone (M-9).
LogicalType sniffedValueType(std::string_view text, size_t depth = 0) {
    if (depth == 0) {
        size_t open = 0, deepest = 0;
        for (const char c : text) {
            if (c == '[' || c == '{') {
                deepest = std::max(deepest, ++open);
            } else if ((c == ']' || c == '}') && open > 0) {
                --open;
            }
        }
        if (deepest > limits::MAX_SNIFFED_NESTING) {
            return TypeID::STRING;
        }
    } else if (depth > limits::MAX_SNIFFED_NESTING) {
        return TypeID::STRING;
    }
    // NULL says nothing about the type: [42.0, NULL, inf] is a list of DOUBLE.
    {
        auto bare = text;
        while (!bare.empty() && bare.front() == ' ') {
            bare.remove_prefix(1);
        }
        while (!bare.empty() && bare.back() == ' ') {
            bare.remove_suffix(1);
        }
        std::string l(bare);
        std::transform(l.begin(), l.end(), l.begin(), [](unsigned char c) { return std::tolower(c); });
        if (l == "null") {
            return TypeID::ANY;
        }
    }
    auto s = trimmed(text);
    if (s.empty()) {
        return TypeID::ANY;
    }
    if (s.front() == '[' && s.back() == ']') {
        auto body = trimmed(s.substr(1, s.size() - 2));
        LogicalType element = TypeID::ANY;
        if (!body.empty()) {
            for (auto e : splitTopLevel(body, ',')) {
                element = mergeSniffed(element, sniffedValueType(e, depth + 1));
            }
        }
        return LogicalType::list(element);
    }
    if (s.front() == '{' && s.back() == '}') {
        auto body = trimmed(s.substr(1, s.size() - 2));
        if (body.empty()) {
            return LogicalType::map(TypeID::ANY, TypeID::ANY);
        }
        auto parts = splitTopLevel(body, ',');
        bool allMap = true, allStruct = true;
        for (auto part : parts) {
            allMap &= findTopLevel(part, '=') != std::string_view::npos;
            allStruct &= findTopLevel(part, ':') != std::string_view::npos;
        }
        if (allMap) {
            LogicalType key = TypeID::ANY, value = TypeID::ANY;
            for (auto part : parts) {
                auto at = findTopLevel(part, '=');
                key = mergeSniffed(key, sniffedValueType(part.substr(0, at), depth + 1));
                value = mergeSniffed(value, sniffedValueType(part.substr(at + 1), depth + 1));
            }
            return LogicalType::map(key, value);
        }
        if (allStruct) {
            std::vector<StructField> fields;
            for (auto part : parts) {
                auto at = findTopLevel(part, ':');
                auto name = trimmed(part.substr(0, at));
                if (name.size() >= 2 && (name.front() == '\'' || name.front() == '"') && name.back() == name.front()) {
                    name = name.substr(1, name.size() - 2);
                }
                fields.emplace_back(std::string(name), sniffedValueType(part.substr(at + 1), depth + 1));
            }
            return LogicalType::structOf(std::move(fields));
        }
        return TypeID::STRING;
    }
    return scalarTypeOf(s);
}

LogicalType withoutAny(const LogicalType& t) {
    switch (t.id()) {
    case TypeID::ANY: return TypeID::STRING;
    case TypeID::LIST: return LogicalType::list(withoutAny(t.childType()));
    case TypeID::MAP: {
        const auto& f = t.childType().fields();
        return LogicalType::map(withoutAny(*f[0].type), withoutAny(*f[1].type));
    }
    case TypeID::STRUCT: {
        std::vector<StructField> fields;
        for (const auto& f : t.fields()) {
            fields.emplace_back(f.name, withoutAny(*f.type));
        }
        return LogicalType::structOf(std::move(fields));
    }
    default: return t;
    }
}

LogicalType sniffType(const cudf::column_view& text) {
    if (text.size() == 0 || text.null_count() == text.size()) {
        return TypeID::STRING;
    }
    LogicalType type = TypeID::ANY;
    for (const auto& value : sampleStrings(text)) {
        type = mergeSniffed(type, sniffedValueType(value));
        if (type.id() == TypeID::STRING) {
            return type;
        }
    }
    type = withoutAny(type);
    if (type.id() == TypeID::STRING || parsesCleanly(text, type)) {
        return type;
    }
    if (type.id() == TypeID::DECIMAL && parsesCleanly(text, TypeID::DOUBLE)) {
        return TypeID::DOUBLE;
    }
    return TypeID::STRING;
}

struct CsvSource {
    CsvFields fields;
    size_type firstRow = 0; // after header and SKIP
    std::vector<std::string> header;
};

// Whether row 0 looks like a header: some column with a non-text type fails to parse there while
// the following rows parse.
bool looksLikeHeader(const CsvFields& fields, const std::vector<LogicalType>& types, size_type sample) {
    if (fields.numRows == 0) {
        return false;
    }
    auto sampleEnd = std::min<size_type>(fields.numRows, 1 + sample);
    for (size_t c = 0; c < types.size() && c < fields.columns.size(); c++) {
        auto id = types[c].id();
        if (id == TypeID::STRING || id == TypeID::BLOB) {
            continue;
        }
        auto first = sliceRows(fields.columns[c]->view(), 0, 1);
        if (parsesCleanly(first, types[c])) {
            continue;
        }
        if (sampleEnd == 1 || parsesCleanly(sliceRows(fields.columns[c]->view(), 1, sampleEnd), types[c])) {
            return true;
        }
    }
    return false;
}

std::string lineError(const std::string& path, int64_t line, const std::string& message) {
    return "Error in file " + path + " on line " + std::to_string(line) + ": " + message;
}

// What carries over from one CSV block to the next.
struct CsvState {
    FileSchema schema;
    bool haveSchema = false;
    bool firstBlock = true;
    uint64_t pendingSkip = 0;
    int64_t lineBase = 0;
};

FileReadResult processCsvBlock(const std::string& path, const CsvOptions& csv, CsvFields& fields,
    CsvState& st) {
    auto numColumns = static_cast<int>(fields.columns.size());
    bool header = st.firstBlock && csv.header.value_or(false);
    bool detectHeader = st.firstBlock && !csv.header.has_value() && csv.autoDetect;
    auto& schema = st.schema;
    const auto sample = static_cast<size_type>(std::min<uint64_t>(std::max<uint64_t>(csv.sampleSize, 1),
        std::numeric_limits<size_type>::max() / 2));
    if (!st.haveSchema && !csv.autoDetect) {
        schema.types.assign(numColumns, LogicalType(TypeID::STRING));
    } else if (!st.haveSchema) {
        // Sniff types from the rows after the first, then decide whether the first is a header.
        auto begin = std::min<size_type>(fields.numRows, 1);
        auto end = std::min<size_type>(fields.numRows, begin + sample);
        for (int c = 0; c < numColumns; c++) {
            schema.types.push_back(sniffType(sliceRows(fields.columns[c]->view(), begin, end)));
        }
        if (detectHeader) {
            header = looksLikeHeader(fields, schema.types, sample);
            detectHeader = false;
        }
        if (!header) {
            auto sampleEnd = std::min<size_type>(fields.numRows, sample);
            for (int c = 0; c < numColumns; c++) {
                schema.types[c] = sniffType(sliceRows(fields.columns[c]->view(), 0, sampleEnd));
            }
        }
    }
    if (!st.haveSchema) {
        for (int c = 0; c < numColumns; c++) {
            std::string name = "column" + std::to_string(c);
            if (header && fields.numRows > 0) {
                auto v = columnValue(fields.columns[c]->view(), TypeID::STRING, 0);
                if (!v.isNull() && !v.str().empty()) {
                    name = v.str();
                }
                // A header can give the type: a:INT64,b:STRING[].
                if (auto colon = name.find(':'); colon != std::string::npos && colon > 0) {
                    try {
                        schema.types[static_cast<size_t>(c)] = parseTypeName(name.substr(colon + 1));
                        name = name.substr(0, colon);
                    } catch (const BinderException&) {
                    }
                }
            }
            schema.names.push_back(name);
        }
        st.haveSchema = true;
    }

    // Parse every row once; the header decision then only looks at the parse errors: the first
    // row is a header when some non-text column fails there and nowhere else.
    std::vector<std::unique_ptr<cudf::column>> parsedAll;
    std::vector<std::unique_ptr<cudf::column>> errorsAll;
    for (int c = 0; c < numColumns; c++) {
        if (!canParse(schema.types[c])) {
            throw CopyException("Cannot read values of type " + schema.types[c].toString() +
                                " from CSV file " + path + ".");
        }
        auto id = schema.types[c].id();
        // The text NULL in a column that is not text is NULL (as in the reference).
        std::unique_ptr<cudf::column> withNulls;
        auto source = fields.columns[c]->view();
        if (id != TypeID::STRING && id != TypeID::BLOB) {
            // In any case and with spaces around it (as in the reference).
            auto folded = cudf::strings::to_lower(cudf::strings_column_view(source), gpu::stream());
            auto stripped = cudf::strings::strip(cudf::strings_column_view(folded->view()),
                cudf::strings::side_type::BOTH, cudf::string_scalar("", true, gpu::stream()), gpu::stream());
            cudf::string_scalar nullText("null", true, gpu::stream()), none("", false, gpu::stream());
            auto isNullText = cudf::binary_operation(stripped->view(), nullText, cudf::binary_operator::EQUAL,
                cudf::data_type{cudf::type_id::BOOL8}, gpu::stream());
            withNulls = cudf::copy_if_else(none, source, isNullText->view(), gpu::stream());
            source = withNulls->view();
        }
        // LIST_UNBRACED: a;b;c is the list [a,b,c].
        std::unique_ptr<cudf::column> braced;
        if (csv.listUnbraced && id == TypeID::LIST) {
            braced = bracedListText(source, schema.types[c].childType().id() == TypeID::LIST);
            source = braced->view();
        }
        auto r = parseText(cudf::strings_column_view(source), schema.types[c]);
        // (A file of one row has no data to tell a header from: that row is data, and its errors stay.)
        if (detectHeader && fields.numRows > 1 && r.numErrors == 1 && id != TypeID::STRING && id != TypeID::BLOB &&
            fields.numRows > 0 && columnValue(r.errors->view(), TypeID::BOOL, 0).get<uint8_t>()) {
            header = true;
        }
        parsedAll.push_back(std::move(r.column));
        errorsAll.push_back(std::move(r.errors));
    }
    size_type first = header && fields.numRows > 0 ? 1 : 0;
    auto skipHere = static_cast<size_type>(
        std::min<uint64_t>(st.pendingSkip, static_cast<uint64_t>(fields.numRows - first)));
    st.pendingSkip -= static_cast<uint64_t>(skipHere);
    first += skipHere;
    st.firstBlock = false;
    auto sliceAll = [&](std::vector<std::unique_ptr<cudf::column>>& cols) {
        if (first == 0) {
            return std::move(cols);
        }
        std::vector<std::unique_ptr<cudf::column>> out;
        for (auto& c : cols) {
            out.push_back(copyColumn(sliceRows(c->view(), first, fields.numRows)));
        }
        return out;
    };
    auto parsed = sliceAll(parsedAll);
    auto errors = sliceAll(errorsAll);

    FileReadResult result;
    std::unique_ptr<cudf::column> rowError =
        copyColumn(sliceRows(fields.badRow->view(), first, fields.numRows));
    for (auto& e : errors) {
        rowError = orColumns(rowError->view(), e->view());
    }
    auto numBad = countTrue(rowError->view());
    if (numBad > 0) {
        auto badRows = trueRows(rowError->view(), csv.ignoreErrors ? MAX_WARNINGS : 1);
        auto lines = int64ToHost(sliceRows(fields.line->view(), first, fields.numRows));
        // Messages for the reported rows (at most MAX_WARNINGS, host side).
        for (auto r : badRows) {
            auto row = r + first;
            std::string message;
            auto bad = columnValue(fields.badRow->view(), TypeID::BOOL, row).get<uint8_t>();
            if (bad) {
                auto count = columnValue(fields.fieldCount->view(), TypeID::INT32, row).get<int32_t>();
                message = count == numColumns
                              ? "quote should be followed by end of value, end of row or another "
                                "quote."
                              : "expected " + std::to_string(numColumns) + " values per row, but got " +
                                    std::to_string(count) + ".";
            } else {
                for (int c = 0; c < numColumns; c++) {
                    if (columnValue(errors[c]->view(), TypeID::BOOL, r).get<uint8_t>()) {
                        auto text = columnValue(fields.columns[c]->view(), TypeID::STRING, row);
                        message = "Conversion exception: Cast failed. Could not convert \"" +
                                  text.str() + "\" to " + schema.types[c].toString() + ".";
                        break;
                    }
                }
            }
            auto line = st.lineBase + lines[r];
            if (!csv.ignoreErrors) {
                throw CopyException(lineError(path, line, message));
            }
            std::string record;
            for (int c = 0; c < numColumns; c++) {
                const auto field = columnValue(fields.columns[c]->view(), TypeID::STRING, row);
                record += (c ? std::string(1, csv.delimiter.value_or(',')) : std::string()) +
                          (field.isNull() ? std::string() : field.str());
            }
            result.warnings.push_back({path, static_cast<uint64_t>(line), message,
                record.size() > 256 ? record.substr(0, 256) + "..." : record});
        }
        auto keep = cudf::unary_operation(rowError->view(), cudf::unary_operator::NOT,
            gpu::stream(), mr());
        std::vector<cudf::column_view> views;
        for (auto& p : parsed) {
            views.push_back(p->view());
        }
        auto kept = cudf::apply_boolean_mask(cudf::table_view(views), keep->view(), gpu::stream(),
            mr());
        parsed = kept->release();
        result.rowsSkipped = static_cast<uint64_t>(numBad);
    }
    st.lineBase += fields.linesConsumed;
    result.chunk.table = std::make_unique<cudf::table>(std::move(parsed));
    result.chunk.names = schema.names;
    result.chunk.types = schema.types;
    return result;
}

std::optional<LogicalType> fromCudf(const cudf::column_view& col,
    const cudf::io::column_name_info* info) {
    using cudf::type_id;
    switch (col.type().id()) {
    case type_id::BOOL8: return LogicalType(TypeID::BOOL);
    case type_id::INT8: return LogicalType(TypeID::INT8);
    case type_id::INT16: return LogicalType(TypeID::INT16);
    case type_id::INT32: return LogicalType(TypeID::INT32);
    case type_id::INT64: return LogicalType(TypeID::INT64);
    case type_id::UINT8: return LogicalType(TypeID::UINT8);
    case type_id::UINT16: return LogicalType(TypeID::UINT16);
    case type_id::UINT32: return LogicalType(TypeID::UINT32);
    case type_id::UINT64: return LogicalType(TypeID::UINT64);
    case type_id::FLOAT32: return LogicalType(TypeID::FLOAT);
    case type_id::FLOAT64: return LogicalType(TypeID::DOUBLE);
    case type_id::STRING: return LogicalType(TypeID::STRING);
    case type_id::TIMESTAMP_DAYS: return LogicalType(TypeID::DATE);
    case type_id::TIMESTAMP_SECONDS:
    case type_id::TIMESTAMP_MILLISECONDS:
    case type_id::TIMESTAMP_MICROSECONDS:
    case type_id::TIMESTAMP_NANOSECONDS: return LogicalType(TypeID::TIMESTAMP);
    case type_id::DECIMAL32: return LogicalType::decimal(9, static_cast<uint8_t>(-col.type().scale()));
    case type_id::DECIMAL64: return LogicalType::decimal(18, static_cast<uint8_t>(-col.type().scale()));
    case type_id::DECIMAL128: return LogicalType::decimal(38, static_cast<uint8_t>(-col.type().scale()));
    case type_id::LIST: {
        auto child = fromCudf(col.child(1), info && info->children.size() > 1 ? &info->children[1] : nullptr);
        if (!child) {
            return std::nullopt;
        }
        return LogicalType::list(*child);
    }
    case type_id::STRUCT: {
        std::vector<StructField> fields;
        for (int i = 0; i < col.num_children(); i++) {
            auto childInfo = info && static_cast<size_t>(i) < info->children.size() ? &info->children[i] : nullptr;
            auto t = fromCudf(col.child(i), childInfo);
            if (!t) {
                return std::nullopt;
            }
            fields.emplace_back(childInfo ? childInfo->name : "f" + std::to_string(i), *t);
        }
        return LogicalType::structOf(std::move(fields));
    }
    default: return std::nullopt;
    }
}

// Converts one table read from a Parquet file to the schema (or derives the schema).
FileReadResult convertParquet(const std::string& path, std::unique_ptr<cudf::table> table,
    const cudf::io::table_metadata& metadata, const FileSchema* schema) {
    auto columns = table->release();
    FileReadResult result;
    if (schema && schema->types.size() != columns.size()) {
        throw CopyException("Error in file " + path + ": expected " +
                            std::to_string(schema->types.size()) + " columns, but got " +
                            std::to_string(columns.size()) + ".");
    }
    std::vector<std::unique_ptr<cudf::column>> out;
    for (size_t i = 0; i < columns.size(); i++) {
        auto info = i < metadata.schema_info.size() ? &metadata.schema_info[i] : nullptr;
        if (schema) {
            std::unique_ptr<cudf::column> errors;
            auto converted = convertColumn(columns[i]->view(), schema->types[i], &errors);
            if (errors && countTrue(errors->view()) > 0) {
                throw CopyException("Error in file " + path + ": column " +
                                    (info ? info->name : std::to_string(i)) +
                                    " has values that cannot be converted to " +
                                    schema->types[i].toString() + ".");
            }
            out.push_back(std::move(converted));
            result.chunk.names.push_back(schema->names.size() > i ? schema->names[i]
                                                                  : (info ? info->name : ""));
            result.chunk.types.push_back(schema->types[i]);
        } else {
            auto type = fromCudf(columns[i]->view(), info);
            if (!type) {
                throw CopyException("Unsupported Parquet column type in " + path + ".");
            }
            out.push_back(convertColumn(columns[i]->view(), *type));
            result.chunk.names.push_back(info ? info->name : "column" + std::to_string(i));
            result.chunk.types.push_back(*type);
        }
    }
    result.chunk.table = std::make_unique<cudf::table>(std::move(out));
    return result;
}

} // namespace

FileFormat formatOf(const std::string& path, FileFormat requested) {
    if (requested != FileFormat::AUTO) {
        return requested;
    }
    if (endsWith(path, ".parquet") || endsWith(path, ".pq")) {
        return FileFormat::PARQUET;
    }
    if (endsWith(path, ".npy")) {
        return FileFormat::NPY;
    }
    if (json::isJsonPath(path)) {
        return FileFormat::JSON;
    }
    return FileFormat::CSV;
}

std::unique_ptr<cudf::column> convertColumn(const cudf::column_view& column,
    const LogicalType& type, std::unique_ptr<cudf::column>* errors) {
    if (hasLayout(column, type)) {
        return copyColumn(column);
    }
    if (column.type().id() == cudf::type_id::STRING && type.id() != TypeID::STRING) {
        auto r = parseText(cudf::strings_column_view(column), type);
        if (errors) {
            *errors = std::move(r.errors);
        }
        return std::move(r.column);
    }
    auto target = toCudfType(type);
    if (cudf::is_fixed_width(column.type()) && cudf::is_fixed_width(target) &&
        cudf::is_supported_cast(column.type(), target)) {
        return cudf::cast(column, target, gpu::stream(), mr());
    }
    // Other conversions (e.g. numbers to STRING keys) through the engine's GPU CAST.
    if (auto from = fromCudf(column, nullptr)) {
        try {
            return castColumn(column, *from, type);
        } catch (const Exception&) {
            // fall through: same layout under another logical type
        }
    }
    return conformToType(copyColumn(column), type);
}

struct FileScanner::Impl {
    std::string path;
    ReadOptions options;
    FileFormat format;
    uint64_t blockBytes;
    std::optional<FileSchema> given;
    // CSV
    std::ifstream in;
    std::vector<uint8_t> decompressed; // the file's bytes, for .gz and .zst
    size_t decompressedAt = 0;
    uint64_t remaining = 0;    // bytes of the file not read yet
    std::vector<char> pending; // bytes of an incomplete last row, carried to the next block
    bool eof = false;
    CsvState csv;
    // Parquet
    std::unique_ptr<cudf::io::chunked_parquet_reader> parquet;
    bool parquetDone = false;
    // NPY, JSON: one block, the whole file.
    bool wholeFileDone = false;
};

FileScanner::FileScanner(std::string path, ReadOptions options, const FileSchema* schema,
    uint64_t blockBytes)
    : impl_(std::make_unique<Impl>()) {
    auto& s = *impl_;
    s.path = extension::localPath(path); // URLs: downloaded by the file system of their scheme
    s.options = std::move(options);
    s.format = formatOf(path, s.options.format);
    s.blockBytes = std::max<uint64_t>(blockBytes, 1024);
    if (schema) {
        s.given = *schema;
        s.csv.schema = *schema;
        s.csv.haveSchema = true;
    }
    s.csv.pendingSkip = s.options.csv.skip;
    if (!fs::exists(s.path)) {
        throw CopyException("No file found that matches the pattern: " + s.path + ".");
    }
    if (s.format == FileFormat::PARQUET) {
        auto opts = cudf::io::parquet_reader_options::builder(cudf::io::source_info{s.path}).build();
        s.parquet = std::make_unique<cudf::io::chunked_parquet_reader>(s.blockBytes,
            s.blockBytes * 2, opts, gpu::stream(), mr());
    } else if (s.format == FileFormat::NPY || s.format == FileFormat::JSON) {
        // Read in next().
    } else if (endsWith(path, ".gz") || endsWith(path, ".zst")) {
        s.decompressed = decompressFile(s.path);
        s.remaining = s.decompressed.size();
    } else {
        s.in.open(s.path, std::ios::binary);
        if (!s.in) {
            throw CopyException("Cannot open file " + s.path + ".");
        }
        s.remaining = fs::file_size(s.path);
    }
}

FileScanner::~FileScanner() = default;

std::optional<FileReadResult> FileScanner::next() {
    auto& s = *impl_;
    if (s.format == FileFormat::PARQUET) {
        // The first call returns even an empty file's (empty) table, so the schema is known.
        if (s.parquetDone) {
            return std::nullopt;
        }
        auto read = s.parquet->read_chunk();
        s.parquetDone = !s.parquet->has_next();
        return convertParquet(s.path, std::move(read.tbl), read.metadata,
            s.given ? &*s.given : nullptr);
    }
    if (s.format == FileFormat::NPY || s.format == FileFormat::JSON) {
        if (s.wholeFileDone) {
            return std::nullopt;
        }
        s.wholeFileDone = true;
        FileReadResult result;
        if (s.format == FileFormat::NPY) {
            if (s.given && s.given->types.size() != 1) {
                throw CopyException("Error in file " + s.path + ": an npy file holds one column, but " +
                                    std::to_string(s.given->types.size()) + " are expected.");
            }
            auto header = readNpyHeader(s.path);
            std::vector<std::unique_ptr<cudf::column>> columns;
            columns.push_back(s.given ? readNpyColumn(s.path, s.given->types[0])
                                      : readNpyColumn(s.path, header));
            result.chunk.table = std::make_unique<cudf::table>(std::move(columns));
            result.chunk.names = {s.given ? s.given->names[0] : "column0"};
            result.chunk.types = {s.given ? s.given->types[0] : header.columnType()};
        } else if (s.given) {
            json::JsonSchema schema{s.given->names, s.given->types};
            result.chunk = json::readJsonFile(s.path, &schema);
        } else {
            result.chunk = json::readJsonFile(s.path);
        }
        s.csv.schema = FileSchema{result.chunk.names, result.chunk.types};
        s.csv.haveSchema = true;
        return result;
    }
    while (true) {
        if (s.eof && s.pending.empty() && !s.csv.firstBlock) {
            return std::nullopt;
        }
        // Read the next block after the carried-over bytes.
        auto have = s.pending.size();
        if (!s.eof) {
            auto want = std::max<uint64_t>(s.blockBytes, have * 2) - std::min<uint64_t>(have, s.blockBytes);
            want = std::min(want, s.remaining);
            // M-4: one block is tokenized with 32-bit field sizes, so it never grows past 2^31-1
            // bytes. The block only grows when a single row does not fit in it.
            constexpr uint64_t MAX_BLOCK = std::numeric_limits<int32_t>::max();
            if (have >= MAX_BLOCK) {
                throw CopyException("Error in file " + s.path +
                                    ": one row (or one quoted value) is longer than 2 GiB.");
            }
            want = std::min(want, MAX_BLOCK - have);
            s.pending.resize(have + want);
            size_t got = 0;
            if (s.in.is_open()) {
                s.in.read(s.pending.data() + have, static_cast<std::streamsize>(want));
                got = static_cast<size_t>(s.in.gcount());
            } else {
                std::memcpy(s.pending.data() + have, s.decompressed.data() + s.decompressedAt, want);
                s.decompressedAt += want;
                got = want;
            }
            s.pending.resize(have + got);
            s.remaining -= got;
            s.eof = s.remaining == 0 || got == 0;
        }
        // A UTF-8 byte order mark is not data.
        if (s.csv.firstBlock && s.pending.size() >= 3 && static_cast<unsigned char>(s.pending[0]) == 0xEF &&
            static_cast<unsigned char>(s.pending[1]) == 0xBB && static_cast<unsigned char>(s.pending[2]) == 0xBF) {
            s.pending.erase(s.pending.begin(), s.pending.begin() + 3);
        }
        int numColumns = s.csv.haveSchema ? static_cast<int>(s.csv.schema.types.size()) : 0;
        // A one-column table cannot have a delimiter: one before the end of the file ends the value.
        if (s.eof && numColumns == 1 && !s.pending.empty() && s.pending.back() == s.options.csv.delimiter.value_or(',')) {
            s.pending.pop_back();
        }
        rmm::device_buffer buffer(s.pending.size(), gpu::stream(), mr());
        TransferEngine::instance().upload(s.pending.data(), s.pending.size(), buffer.data());
        if (!s.options.csv.delimiter) {
            s.options.csv.delimiter = s.options.csv.autoDetect
                                          ? detectDelimiter(buffer, s.options.csv, numColumns, s.eof)
                                          : ',';
        }
        auto fields = tokenizeCsv(buffer, s.options.csv, numColumns, s.eof);
        if (!s.eof && fields.bytesConsumed == 0) {
            continue; // not even one complete row yet: read a bigger block
        }
        // Text must be UTF-8 (an error even with IGNORE_ERRORS, as in the reference).
        auto bad = firstInvalidUtf8(buffer, s.eof ? static_cast<int64_t>(buffer.size())
                                                    : fields.bytesConsumed);
        if (bad >= 0) {
            auto line = s.csv.lineBase + countNewlines(buffer, bad) + 1;
            throw CopyException(lineError(s.path, line, "Invalid UTF8-encoded string."));
        }
        s.pending.erase(s.pending.begin(), s.pending.begin() + fields.bytesConsumed);
        if (!s.csv.haveSchema && fields.numRows == 0 && !s.eof) {
            continue;
        }
        return processCsvBlock(s.path, s.options.csv, fields, s.csv);
    }
}

const FileSchema* FileScanner::schema() const {
    return impl_->csv.haveSchema ? &impl_->csv.schema : nullptr;
}

FileReadResult readFile(const std::string& path, const ReadOptions& options,
    const FileSchema* schema) {
    FileScanner scanner(path, options, schema, UINT64_MAX / 4);
    std::vector<FileReadResult> parts;
    while (auto r = scanner.next()) {
        parts.push_back(std::move(*r));
    }
    if (parts.size() == 1) {
        return std::move(parts[0]);
    }
    FileReadResult result;
    std::vector<cudf::table_view> views;
    for (auto& p : parts) {
        views.push_back(p.chunk.table->view());
        result.warnings.insert(result.warnings.end(), p.warnings.begin(), p.warnings.end());
        result.rowsSkipped += p.rowsSkipped;
    }
    if (parts.empty()) {
        throw InternalException("readFile: no block");
    }
    result.chunk.table = cudf::concatenate(views, gpu::stream(), mr());
    result.chunk.names = parts[0].chunk.names;
    result.chunk.types = parts[0].chunk.types;
    return result;
}

FileSchema sniffFile(const std::string& path, const ReadOptions& options) {
    // The first block is enough.
    FileScanner scanner(path, options, nullptr, uint64_t{4} << 20);
    auto first = scanner.next();
    if (!first) {
        return {};
    }
    return FileSchema{first->chunk.names, first->chunk.types};
}

std::vector<std::string> expandFilePattern(const std::string& pattern) {
    if (extension::isRemotePath(pattern)) {
        auto files = extension::expandPattern(pattern);
        if (files.empty()) {
            throw CopyException("No file found that matches the pattern: " + pattern + ".");
        }
        return files;
    }
    if (pattern.find_first_of("*?[") == std::string::npos) {
        if (!fs::exists(pattern)) {
            throw CopyException("No file found that matches the pattern: " + pattern + ".");
        }
        return {pattern};
    }
    glob_t g{};
    std::vector<std::string> files;
    if (::glob(pattern.c_str(), 0, nullptr, &g) == 0) {
        for (size_t i = 0; i < g.gl_pathc; i++) {
            files.emplace_back(g.gl_pathv[i]);
        }
    }
    ::globfree(&g);
    if (files.empty()) {
        throw CopyException("No file found that matches the pattern: " + pattern + ".");
    }
    std::sort(files.begin(), files.end());
    return files;
}

} // namespace creekdb::storage
