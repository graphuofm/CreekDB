#include "catalog/serializer.h"

#include <array>

namespace creekdb::catalog {

namespace {

bool isTextType(TypeID id) {
    return id == TypeID::STRING || id == TypeID::BLOB || id == TypeID::UUID || id == TypeID::JSON;
}

bool isNestedValueType(TypeID id) {
    switch (id) {
    case TypeID::LIST:
    case TypeID::ARRAY:
    case TypeID::STRUCT:
    case TypeID::MAP:
    case TypeID::INTERVAL:
    case TypeID::PERIOD:
    case TypeID::NODE:
    case TypeID::REL:
    case TypeID::PATH:
    case TypeID::UNION:
        return true;
    default:
        return false;
    }
}

void writeFields(BinaryWriter& w, const std::vector<StructField>& fields, size_t skip) {
    w.write<uint32_t>(static_cast<uint32_t>(fields.size() - skip));
    for (size_t i = skip; i < fields.size(); i++) {
        w.writeString(fields[i].name);
        w.writeType(*fields[i].type);
    }
}

std::vector<StructField> readFields(BinaryReader& r) {
    auto n = r.read<uint32_t>();
    std::vector<StructField> fields;
    fields.reserve(n);
    for (uint32_t i = 0; i < n; i++) {
        auto name = r.readString();
        auto type = r.readType();
        fields.emplace_back(std::move(name), std::move(type));
    }
    return fields;
}

} // namespace

void BinaryWriter::writeType(const LogicalType& type) {
    write<uint8_t>(static_cast<uint8_t>(type.id()));
    switch (type.id()) {
    case TypeID::DECIMAL:
        write<uint8_t>(type.precision());
        write<uint8_t>(type.scale());
        break;
    case TypeID::PERIOD:
        write<uint8_t>(static_cast<uint8_t>(type.pointType()));
        break;
    case TypeID::LIST:
        writeType(type.childType());
        break;
    case TypeID::ARRAY:
        writeType(type.childType());
        write<uint32_t>(type.arraySize());
        break;
    case TypeID::MAP: {
        const auto& entry = type.childType().fields();
        writeType(*entry[0].type);
        writeType(*entry[1].type);
        break;
    }
    case TypeID::STRUCT:
    case TypeID::UNION:
        writeFields(*this, type.fields(), 0);
        break;
    case TypeID::NODE:
        writeFields(*this, type.fields(), 2);
        break;
    case TypeID::REL:
        writeFields(*this, type.fields(), 4);
        break;
    case TypeID::PATH:
        writeType(type.fields()[0].type->childType());
        writeType(type.fields()[1].type->childType());
        break;
    default:
        break;
    }
}

namespace {
// Deeper than any type or value the engine makes; the writer has no limit of its own.
constexpr int MAX_NESTING = 256;
struct DepthGuard {
    explicit DepthGuard(int& depth) : depth(depth) {
        if (++depth > MAX_NESTING) {
            --depth;
            throw StorageException("Corrupted file: a type or value is nested deeper than " +
                                   std::to_string(MAX_NESTING) + " levels.");
        }
    }
    ~DepthGuard() { --depth; }
    int& depth;
};
} // namespace

LogicalType BinaryReader::readType() {
    const DepthGuard guard(depth_);
    auto id = static_cast<TypeID>(read<uint8_t>());
    switch (id) {
    case TypeID::DECIMAL: {
        auto precision = read<uint8_t>();
        auto scale = read<uint8_t>();
        return LogicalType::decimal(precision, scale);
    }
    case TypeID::PERIOD:
        return LogicalType::period(static_cast<TypeID>(read<uint8_t>()));
    case TypeID::LIST:
        return LogicalType::list(readType());
    case TypeID::ARRAY: {
        auto child = readType();
        auto size = read<uint32_t>();
        return LogicalType::array(std::move(child), size);
    }
    case TypeID::MAP: {
        auto key = readType();
        auto value = readType();
        return LogicalType::map(std::move(key), std::move(value));
    }
    case TypeID::STRUCT:
        return LogicalType::structOf(readFields(*this));
    case TypeID::UNION:
        return LogicalType::unionOf(readFields(*this));
    case TypeID::NODE:
        return LogicalType::node(readFields(*this));
    case TypeID::REL:
        return LogicalType::rel(readFields(*this));
    case TypeID::PATH: {
        auto node = readType();
        auto rel = readType();
        return LogicalType::path(std::move(node), std::move(rel));
    }
    default:
        if (static_cast<uint8_t>(id) > static_cast<uint8_t>(TypeID::JSON)) { // the last type id
            throw StorageException("Corrupted file: unknown type id " +
                                   std::to_string(static_cast<int>(id)) + ".");
        }
        return LogicalType{id};
    }
}

void BinaryWriter::writeValue(const Value& value) {
    writeType(value.type());
    write<uint8_t>(value.isNull());
    if (value.isNull()) {
        return;
    }
    auto id = value.type().id();
    if (isTextType(id)) {
        writeString(value.str());
    } else if (isNestedValueType(id)) {
        write<uint64_t>(value.children().size());
        for (auto& child : value.children()) {
            writeValue(child);
        }
    } else {
        write(value.get<std::array<uint8_t, 16>>());
    }
}

Value BinaryReader::readValue() {
    const DepthGuard guard(depth_);
    auto type = readType();
    if (read<uint8_t>()) {
        return Value::null(std::move(type));
    }
    auto id = type.id();
    if (isTextType(id)) {
        return Value::text(std::move(type), readString());
    }
    if (isNestedValueType(id)) {
        auto n = read<uint64_t>();
        std::vector<Value> children;
        children.reserve(n);
        for (uint64_t i = 0; i < n; i++) {
            children.push_back(readValue());
        }
        return Value::nested(std::move(type), std::move(children));
    }
    return Value::fixed(std::move(type), read<std::array<uint8_t, 16>>());
}

uint32_t crc32c(const void* data, size_t size, uint32_t seed) {
    static const auto table = [] {
        std::array<uint32_t, 256> t{};
        for (uint32_t i = 0; i < 256; i++) {
            uint32_t c = i;
            for (int k = 0; k < 8; k++) {
                c = (c & 1) ? (c >> 1) ^ 0x82F63B78u : c >> 1;
            }
            t[i] = c;
        }
        return t;
    }();
    uint32_t crc = ~seed;
    auto p = static_cast<const uint8_t*>(data);
    for (size_t i = 0; i < size; i++) {
        crc = table[(crc ^ p[i]) & 0xFF] ^ (crc >> 8);
    }
    return ~crc;
}

} // namespace creekdb::catalog
