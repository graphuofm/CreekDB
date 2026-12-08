// JSON files on the GPU (guide/09 XT-42). See json_file.h.
#include <cudf/column/column_factories.hpp>
#include <cudf/copying.hpp>
#include <cudf/io/json.hpp>
#include <cudf/reduction.hpp>
#include <cudf/scalar/scalar.hpp>
#include <cudf/strings/combine.hpp>
#include <cudf/strings/strings_column_view.hpp>
#include <cudf/unary.hpp>

#include <algorithm>
#include <cctype>
#include <filesystem>
#include <fstream>

#include "common/gpu.h"
#include "expression/cast.h"
#include "extension/json/json_file.h"
#include "extension/json/json_functions.h"
#include "creekdb/exception.h"

namespace creekdb::json {

namespace {

std::string lower(std::string s) {
    std::transform(s.begin(), s.end(), s.begin(), [](unsigned char c) { return std::tolower(c); });
    return s;
}

// The type JSON_STRUCTURE gives a column of integers in [lo, hi] (json_host.cpp's unify of the
// smallest and largest value).
LogicalType integerType(int64_t lo, uint64_t hi, bool hiIsUnsigned) {
    auto unsignedBits = [](uint64_t v) { return v <= UINT8_MAX ? 8 : v <= UINT16_MAX ? 16 : v <= UINT32_MAX ? 32 : 64; };
    auto signedBits = [](int64_t v) { return v >= INT8_MIN ? 8 : v >= INT16_MIN ? 16 : v >= INT32_MIN ? 32 : 64; };
    int bits;
    bool isSigned = lo < 0;
    if (!isSigned) {
        bits = unsignedBits(hi);
    } else {
        bits = signedBits(lo);
        if (hiIsUnsigned || static_cast<int64_t>(hi) >= 0) {
            bits = std::max(bits, unsignedBits(hi) * 2);
        }
    }
    if (bits > 64) {
        return LogicalType(TypeID::DOUBLE);
    }
    if (isSigned) {
        return LogicalType(bits == 8 ? TypeID::INT8 : bits == 16 ? TypeID::INT16 : bits == 32 ? TypeID::INT32 : TypeID::INT64);
    }
    return LogicalType(bits == 8 ? TypeID::UINT8 : bits == 16 ? TypeID::UINT16 : bits == 32 ? TypeID::UINT32 : TypeID::UINT64);
}

struct Adopted {
    std::unique_ptr<cudf::column> column;
    LogicalType type;
};

// A column of libcudf's JSON reader as an engine column: integers narrowed, nested columns rebuilt
// from their adopted children.
Adopted adopt(std::unique_ptr<cudf::column> column, const cudf::io::column_name_info* info) {
    const auto id = column->type().id();
    const auto rows = column->size();
    switch (id) {
    case cudf::type_id::INT8:
    case cudf::type_id::INT16:
    case cudf::type_id::INT32:
    case cudf::type_id::INT64:
    case cudf::type_id::UINT8:
    case cudf::type_id::UINT16:
    case cudf::type_id::UINT32:
    case cudf::type_id::UINT64: {
        const bool isUnsigned = id == cudf::type_id::UINT8 || id == cudf::type_id::UINT16 ||
                                id == cudf::type_id::UINT32 || id == cudf::type_id::UINT64;
        if (column->null_count() == rows) {
            // M-11: declared INT64, so it must be laid out as INT64 (libcudf gives an all-NULL
            // column a 1-byte type; readers of the declared type would run past its buffer).
            if (id != cudf::type_id::INT64) {
                column = cudf::cast(column->view(), cudf::data_type{cudf::type_id::INT64}, gpu::stream(),
                                    gpu::memoryResource());
            }
            return {std::move(column), LogicalType(TypeID::INT64)};
        }
        auto wide = cudf::cast(column->view(), cudf::data_type{isUnsigned ? cudf::type_id::UINT64 : cudf::type_id::INT64},
                               gpu::stream(), gpu::memoryResource());
        auto [mn, mx] = cudf::minmax(wide->view(), gpu::stream(), gpu::memoryResource());
        LogicalType type;
        if (isUnsigned) {
            auto lo = static_cast<cudf::numeric_scalar<uint64_t>*>(mn.get())->value(gpu::stream());
            auto hi = static_cast<cudf::numeric_scalar<uint64_t>*>(mx.get())->value(gpu::stream());
            (void)lo;
            type = integerType(0, hi, true);
        } else {
            auto lo = static_cast<cudf::numeric_scalar<int64_t>*>(mn.get())->value(gpu::stream());
            auto hi = static_cast<cudf::numeric_scalar<int64_t>*>(mx.get())->value(gpu::stream());
            type = integerType(lo, static_cast<uint64_t>(hi), false);
        }
        return {cudf::cast(column->view(), toCudfType(type), gpu::stream(), gpu::memoryResource()), type};
    }
    case cudf::type_id::FLOAT32:
    case cudf::type_id::FLOAT64:
        if (id == cudf::type_id::FLOAT32) {
            column = cudf::cast(column->view(), cudf::data_type{cudf::type_id::FLOAT64}, gpu::stream(),
                                gpu::memoryResource());
        }
        return {std::move(column), LogicalType(TypeID::DOUBLE)};
    case cudf::type_id::BOOL8: return {std::move(column), LogicalType(TypeID::BOOL)};
    case cudf::type_id::STRING: return {std::move(column), LogicalType(TypeID::STRING)};
    case cudf::type_id::LIST: {
        const auto nulls = column->null_count();
        auto contents = column->release();
        auto element = adopt(std::move(contents.children[1]),
                             info && info->children.size() > 1 ? &info->children[1] : nullptr);
        auto rebuilt = cudf::make_lists_column(rows, std::move(contents.children[0]), std::move(element.column), nulls,
                                               std::move(*contents.null_mask));
        return {std::move(rebuilt), LogicalType::list(element.type)};
    }
    case cudf::type_id::STRUCT: {
        const auto nulls = column->null_count();
        auto contents = column->release();
        std::vector<std::unique_ptr<cudf::column>> children;
        std::vector<StructField> fields;
        for (size_t c = 0; c < contents.children.size(); ++c) {
            const auto* childInfo = info && c < info->children.size() ? &info->children[c] : nullptr;
            auto child = adopt(std::move(contents.children[c]), childInfo);
            fields.emplace_back(childInfo ? childInfo->name : "field" + std::to_string(c), child.type);
            children.push_back(std::move(child.column));
        }
        auto rebuilt = cudf::make_structs_column(rows, std::move(children), nulls, std::move(*contents.null_mask),
                                                 gpu::stream(), gpu::memoryResource());
        return {std::move(rebuilt), LogicalType::structOf(std::move(fields))};
    }
    default: {
        // Not produced by the reader without explicit dtypes; keep the text.
        throw CopyException("Unsupported JSON value type in column " + (info ? info->name : std::string("?")) + ".");
    }
    }
}

// The first byte that is not whitespace (after a UTF-8 byte order mark); 0 for an empty file.
char firstByte(const std::string& path) {
    std::ifstream in(path, std::ios::binary);
    if (!in) {
        throw CopyException("Cannot open file " + path + ".");
    }
    char c;
    bool start = true;
    int bom = 0;
    while (in.get(c)) {
        if (start && bom < 3 && static_cast<unsigned char>(c) == (bom == 0 ? 0xEF : bom == 1 ? 0xBB : 0xBF)) {
            ++bom;
            continue;
        }
        start = false;
        if (c != ' ' && c != '\t' && c != '\n' && c != '\r') {
            return c;
        }
    }
    return 0;
}

Chunk readInferred(const std::string& path, uint64_t sampleBytes = 0) {
    const char first = firstByte(path);
    Chunk out;
    if (first == 0) {
        out.table = std::make_unique<cudf::table>();
        return out;
    }
    if (first != '[' && first != '{') {
        throw CopyException("Error reading JSON file " + path + ": expected an array of objects or objects, one per line.");
    }
    auto options = cudf::io::json_reader_options::builder(cudf::io::source_info{path})
                       .lines(first == '{')
                       .mixed_types_as_string(true)
                       .build();
    if (first == '{' && sampleBytes > 0 && std::filesystem::file_size(path) > sampleBytes) {
        options.set_byte_range_offset(0); // the lines that start in the range
        options.set_byte_range_size(sampleBytes);
    }
    cudf::io::table_with_metadata read;
    try {
        read = cudf::io::read_json(options, gpu::stream(), gpu::memoryResource());
    } catch (const std::exception& e) {
        throw CopyException("Error reading JSON file " + path + ": " + e.what());
    }
    auto columns = read.tbl->release();
    std::vector<std::unique_ptr<cudf::column>> adopted;
    for (size_t c = 0; c < columns.size(); ++c) {
        const auto* info = c < read.metadata.schema_info.size() ? &read.metadata.schema_info[c] : nullptr;
        auto a = adopt(std::move(columns[c]), info);
        out.names.push_back(info ? info->name : "column" + std::to_string(c));
        out.types.push_back(a.type);
        adopted.push_back(std::move(a.column));
    }
    out.table = std::make_unique<cudf::table>(std::move(adopted));
    return out;
}

} // namespace

bool isJsonPath(const std::string& path) {
    const auto dot = path.rfind('.');
    if (dot == std::string::npos) {
        return false;
    }
    const auto ext = lower(path.substr(dot + 1));
    return ext == "json" || ext == "jsonl" || ext == "ndjson";
}

Chunk readJsonFile(const std::string& path, const JsonSchema* schema) {
    Chunk inferred = readInferred(path);
    if (!schema) {
        return inferred;
    }
    const auto rows = inferred.numRows();
    auto columns = inferred.table ? inferred.table->release() : std::vector<std::unique_ptr<cudf::column>>{};
    Chunk out;
    std::vector<std::unique_ptr<cudf::column>> result;
    for (size_t i = 0; i < schema->names.size(); ++i) {
        const auto& want = schema->types.at(i);
        const auto key = lower(schema->names[i]);
        size_t found = columns.size();
        for (size_t c = 0; c < inferred.names.size(); ++c) {
            if (columns[c] && lower(inferred.names[c]) == key) {
                found = c;
                break;
            }
        }
        std::unique_ptr<cudf::column> col;
        if (found == columns.size()) {
            auto nulls = cudf::make_column_from_scalar(cudf::string_scalar("", false, gpu::stream(), gpu::memoryResource()),
                                                       rows, gpu::stream(), gpu::memoryResource());
            col = castColumn(nulls->view(), LogicalType(TypeID::STRING), want);
        } else if (inferred.types[found] == want) {
            col = std::move(columns[found]);
        } else {
            try {
                col = castColumn(columns[found]->view(), inferred.types[found], want);
            } catch (const std::exception& e) {
                throw CopyException("Error reading JSON file " + path + ": column " + schema->names[i] + " of type " +
                                    inferred.types[found].toString() + " cannot be read as " + want.toString() + ": " +
                                    e.what());
            }
        }
        result.push_back(std::move(col));
        out.names.push_back(schema->names[i]);
        out.types.push_back(want);
    }
    out.table = std::make_unique<cudf::table>(std::move(result));
    return out;
}

JsonSchema sniffJsonFile(const std::string& path) {
    return sniffJsonFile(path, 0);
}

JsonSchema sniffJsonFile(const std::string& path, uint64_t sampleBytes) {
    auto chunk = readInferred(path, sampleBytes);
    if (chunk.names.empty()) {
        throw CopyException("JSON file " + path + " has no columns.");
    }
    return JsonSchema{chunk.names, chunk.types};
}

JsonFileWriter::JsonFileWriter(std::string path, std::vector<std::string> names, std::vector<LogicalType> types)
    : path_(std::move(path)), names_(std::move(names)), types_(std::move(types)) {
    file_ = std::fopen(path_.c_str(), "wb");
    if (!file_) {
        throw CopyException("Cannot open file " + path_ + " for writing.");
    }
    std::fputs("[\n", file_);
}

JsonFileWriter::~JsonFileWriter() {
    try {
        close();
    } catch (...) {
    }
}

void JsonFileWriter::write(const Chunk& chunk) {
    if (closed_) {
        throw InternalException("JsonFileWriter::write after close");
    }
    if (chunk.numRows() == 0) {
        return;
    }
    auto objects = rowObjects(chunk.table->view(), names_, types_);
    auto joined = cudf::strings::join_strings(cudf::strings_column_view(objects->view()),
                                              cudf::string_scalar(",\n", true, gpu::stream(), gpu::memoryResource()),
                                              cudf::string_scalar("null", true, gpu::stream(), gpu::memoryResource()),
                                              gpu::stream(), gpu::memoryResource());
    cudf::strings_column_view text(joined->view());
    const auto bytes = text.chars_size(gpu::stream());
    std::string host(static_cast<size_t>(bytes), '\0');
    if (bytes > 0) {
        GG_CUDA_CHECK(cudaMemcpyAsync(host.data(), text.chars_begin(gpu::stream()), static_cast<size_t>(bytes),
                                        cudaMemcpyDeviceToHost, gpu::stream().get()));
        GG_CUDA_CHECK(cudaStreamSynchronize(gpu::stream().get()));
    }
    if (rows_ > 0) {
        std::fputs(",\n", file_);
    }
    if (std::fwrite(host.data(), 1, host.size(), file_) != host.size()) {
        throw CopyException("Error writing file " + path_ + ".");
    }
    rows_ += static_cast<uint64_t>(chunk.numRows());
}

uint64_t JsonFileWriter::close() {
    if (closed_) {
        return rows_;
    }
    closed_ = true;
    std::fputs(rows_ > 0 ? "\n]\n" : "]\n", file_);
    const bool failed = std::fclose(file_) != 0;
    file_ = nullptr;
    if (failed) {
        throw CopyException("Error writing file " + path_ + ".");
    }
    return rows_;
}

uint64_t writeJsonFile(const std::string& path, const Chunk& chunk) {
    JsonFileWriter writer(path, chunk.names, chunk.types);
    writer.write(chunk);
    return writer.close();
}

} // namespace creekdb::json
