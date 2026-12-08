#include "storage/npy_reader.h"

#include <algorithm>
#include <cctype>

#include <fcntl.h>
#include <sys/stat.h>
#include <unistd.h>

#include <cctype>
#include <cerrno>
#include <cstring>
#include <fstream>

#include <cudf/column/column_factories.hpp>
#include <cudf/unary.hpp>
#include <rmm/device_buffer.hpp>

#include "common/cudf_types.h"
#include "common/gpu.h"
#include "creekdb/exception.h"
#include "storage/column_util.h"
#include "storage/transfer.h"

namespace creekdb::storage {

namespace {

[[noreturn]] void bad(const std::string& path, const std::string& what) {
    throw CopyException("Cannot read npy file " + path + ": " + what);
}

// The value of `key` in the header's Python dict literal.
std::string dictValue(const std::string& text, const std::string& key, const std::string& path) {
    auto at = text.find("'" + key + "'");
    if (at == std::string::npos) {
        bad(path, "its header has no '" + key + "'.");
    }
    auto colon = text.find(':', at);
    if (colon == std::string::npos) {
        bad(path, "its header is malformed.");
    }
    auto start = text.find_first_not_of(" ", colon + 1);
    if (start == std::string::npos) {
        bad(path, "its header is malformed.");
    }
    if (text[start] == '(') {
        auto end = text.find(')', start);
        if (end == std::string::npos) {
            bad(path, "its header is malformed.");
        }
        return text.substr(start, end - start + 1);
    }
    auto end = text.find_first_of(",}", start);
    return text.substr(start, end - start);
}

LogicalType elementTypeOf(std::string descr, const std::string& path) {
    if (descr.size() >= 2 && (descr.front() == '\'' || descr.front() == '"')) {
        descr = descr.substr(1, descr.size() - 2);
    }
    if (descr == "<i1" || descr == "|i1") return TypeID::INT8;
    if (descr == "<i2") return TypeID::INT16;
    if (descr == "<i4") return TypeID::INT32;
    if (descr == "<i8") return TypeID::INT64;
    if (descr == "<u1" || descr == "|u1") return TypeID::UINT8;
    if (descr == "<u2") return TypeID::UINT16;
    if (descr == "<u4") return TypeID::UINT32;
    if (descr == "<u8") return TypeID::UINT64;
    if (descr == "<f4") return TypeID::FLOAT;
    if (descr == "<f8") return TypeID::DOUBLE;
    if (descr == "|b1") return TypeID::BOOL;
    bad(path, "element type " + descr + " is not supported.");
}

size_t elementBytes(const LogicalType& type) {
    return static_cast<size_t>(cudf::size_of(toCudfType(type)));
}

} // namespace

uint64_t NpyHeader::rowElements() const {
    uint64_t n = 1;
    for (size_t i = 1; i < shape.size(); i++) {
        n *= shape[i];
    }
    return n;
}

LogicalType NpyHeader::columnType() const {
    return shape.size() > 1 ? LogicalType::list(elementType) : elementType;
}

NpyHeader readNpyHeader(const std::string& path) {
    std::ifstream in(path, std::ios::binary);
    if (!in) {
        throw CopyException("No file found that matches the pattern: " + path + ".");
    }
    char magic[8];
    if (!in.read(magic, 8) || std::memcmp(magic, "\x93NUMPY", 6) != 0) {
        bad(path, "it is not an npy file.");
    }
    auto major = static_cast<unsigned char>(magic[6]);
    uint32_t headerBytes = 0;
    if (major == 1) {
        uint16_t n = 0;
        in.read(reinterpret_cast<char*>(&n), 2);
        headerBytes = n;
    } else if (major == 2 || major == 3) {
        in.read(reinterpret_cast<char*>(&headerBytes), 4);
    } else {
        bad(path, "format version " + std::to_string(major) + " is not supported.");
    }
    // M-12: the length field is file content. A header is a short Python dict; bound it by the
    // file and by 1 MiB before allocating.
    struct stat headerStat{};
    if (!in || ::stat(path.c_str(), &headerStat) != 0 ||
        static_cast<uint64_t>(headerStat.st_size) < (major == 1 ? 10ull : 12ull) + headerBytes) {
        bad(path, "its header is cut short.");
    }
    if (headerBytes > (1u << 20)) {
        bad(path, "its header is longer than 1 MiB.");
    }
    std::string text(headerBytes, ' ');
    if (!in.read(text.data(), headerBytes)) {
        bad(path, "its header is cut short.");
    }
    NpyHeader header;
    header.dataOffset = static_cast<uint64_t>(in.tellg());
    header.elementType = elementTypeOf(dictValue(text, "descr", path), path);
    if (dictValue(text, "fortran_order", path).find("True") != std::string::npos) {
        bad(path, "Fortran order is not supported.");
    }
    auto shape = dictValue(text, "shape", path);
    size_t i = 0;
    while (i < shape.size()) {
        if (std::isdigit(static_cast<unsigned char>(shape[i]))) {
            // Not std::stoull (M-18: its exception text is "stoull"). One column holds at most
            // 2^31-1 rows or elements, so no dimension may be larger.
            uint64_t v = 0;
            for (; i < shape.size() && std::isdigit(static_cast<unsigned char>(shape[i])); i++) {
                v = v * 10 + static_cast<uint64_t>(shape[i] - '0');
                if (v > static_cast<uint64_t>(INT32_MAX)) {
                    bad(path, "a dimension of its shape " + shape.substr(0, 100) + " is larger than 2^31-1.");
                }
            }
            header.shape.push_back(v);
            if (header.shape.size() > 32) {
                bad(path, "more than 32 dimensions.");
            }
        } else {
            i++;
        }
    }
    if (header.shape.empty()) {
        bad(path, "zero-dimensional arrays are not supported.");
    }
    // M-3: the element count in checked arithmetic; every dimension is below 2^31, so a product
    // that stays at or below 2^31-1 after each step never wrapped.
    uint64_t total = 1;
    for (const auto d : header.shape) {
        total *= d;
        if (total > static_cast<uint64_t>(INT32_MAX)) {
            bad(path, "more than 2^31-1 elements in one file.");
        }
    }
    // M-12: rows without elements (shape (n, 0)) cost offsets but no file bytes; the file size
    // bounds them like every other shape.
    if (total == 0 && header.numRows() > static_cast<uint64_t>(headerStat.st_size)) {
        bad(path, "its shape has more empty rows than the file has bytes.");
    }
    return header;
}

std::unique_ptr<cudf::column> readNpyColumn(const std::string& path, const NpyHeader& header) {
    auto rows = header.numRows();
    auto rowElements = header.rowElements();
    // Headers come from readNpyHeader, which bounds every dimension and the product by 2^31-1;
    // checked again because NpyHeader is a public struct (M-3).
    if (rows > static_cast<uint64_t>(INT32_MAX) || rowElements > static_cast<uint64_t>(INT32_MAX) ||
        rows * rowElements > static_cast<uint64_t>(INT32_MAX)) {
        bad(path, "more than 2^31-1 elements in one file.");
    }
    auto total = rows * rowElements;
    auto bytes = total * elementBytes(header.elementType);
    struct stat st{};
    if (::stat(path.c_str(), &st) != 0 || static_cast<uint64_t>(st.st_size) < header.dataOffset + bytes) {
        bad(path, "it is shorter than its header says.");
    }
    if (total > static_cast<uint64_t>(INT32_MAX)) {
        bad(path, "more than 2^31 elements in one file.");
    }
    rmm::device_buffer data(bytes, gpu::stream(), gpu::memoryResource());
    TransferEngine::instance().uploadFromFile(path, header.dataOffset, bytes, data.data());
    auto elementType = toCudfType(header.elementType);
    const bool isBool = header.elementType.id() == TypeID::BOOL;
    // M-17: numpy stores any non-zero byte as true; BOOL8 kernels compare bytes, so the column is
    // read as UINT8 and cast (non-zero -> 1).
    auto elements = std::make_unique<cudf::column>(isBool ? cudf::data_type{cudf::type_id::UINT8} : elementType,
        static_cast<cudf::size_type>(total), std::move(data), rmm::device_buffer{}, 0);
    if (isBool) {
        elements = cudf::cast(elements->view(), elementType, gpu::stream(), gpu::memoryResource());
    }
    if (header.shape.size() == 1) {
        return elements;
    }
    auto offsets = sequenceColumn(0, static_cast<cudf::size_type>(rows + 1), static_cast<int64_t>(rowElements));
    auto offsets32 = cudf::cast(offsets->view(), cudf::data_type{cudf::type_id::INT32}, gpu::stream(),
        gpu::memoryResource());
    return std::make_unique<cudf::column>(cudf::data_type{cudf::type_id::LIST},
        static_cast<cudf::size_type>(rows), rmm::device_buffer{}, rmm::device_buffer{}, 0,
        [&] {
            std::vector<std::unique_ptr<cudf::column>> children;
            children.push_back(std::move(offsets32));
            children.push_back(std::move(elements));
            return children;
        }());
}

std::unique_ptr<cudf::column> readNpyColumn(const std::string& path, const LogicalType& type) {
    auto header = readNpyHeader(path);
    bool nested = type.id() == TypeID::ARRAY || type.id() == TypeID::LIST;
    auto mismatch = [&]() -> std::string {
        return "The type of npy file " + path + " is " + header.columnType().toString() +
               " with shape not matching the column type " + type.toString() + ".";
    };
    if ((header.shape.size() > 1) != nested) {
        throw CopyException(mismatch());
    }
    auto element = nested ? type.childType() : type;
    if (toCudfType(element) != toCudfType(header.elementType)) {
        throw CopyException(mismatch());
    }
    if (type.id() == TypeID::ARRAY && type.arraySize() != header.rowElements()) {
        throw CopyException(mismatch());
    }
    return readNpyColumn(path, header);
}

bool isNpyPath(const std::string& path) {
    if (path.size() < 4) {
        return false;
    }
    auto end = path.substr(path.size() - 4);
    std::transform(end.begin(), end.end(), end.begin(), [](unsigned char c) { return std::tolower(c); });
    return end == ".npy";
}

Chunk readNpyColumns(const std::vector<std::string>& paths) {
    Chunk chunk;
    std::vector<std::unique_ptr<cudf::column>> columns;
    uint64_t rows = 0;
    for (size_t i = 0; i < paths.size(); i++) {
        auto header = readNpyHeader(paths[i]);
        if (i > 0 && header.numRows() != rows) {
            throw CopyException("Number of rows in npy files is not equal to each other: " + paths[0] + " has " +
                                std::to_string(rows) + ", " + paths[i] + " has " +
                                std::to_string(header.numRows()) + ".");
        }
        rows = header.numRows();
        columns.push_back(readNpyColumn(paths[i], header));
        chunk.names.push_back("column" + std::to_string(i));
        chunk.types.push_back(header.columnType());
    }
    chunk.table = std::make_unique<cudf::table>(std::move(columns));
    return chunk;
}

} // namespace creekdb::storage
