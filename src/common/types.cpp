#include "creekdb/types.h"

#include "creekdb/exception.h"

namespace creekdb {

struct LogicalType::Extra {
    std::vector<StructField> fields; // STRUCT, NODE, REL, PATH; LIST, ARRAY and MAP keep one "element"
    uint32_t arraySize = 0;
    uint8_t precision = 0;
    uint8_t scale = 0;
    TypeID point = TypeID::TIMESTAMP; // PERIOD
};

StructField::StructField(std::string name, LogicalType type)
    : name(std::move(name)), type(std::make_shared<const LogicalType>(std::move(type))) {}

LogicalType::LogicalType(TypeID id) : id_(id) {
    switch (id) {
    case TypeID::DECIMAL:
    case TypeID::LIST:
    case TypeID::ARRAY:
    case TypeID::STRUCT:
    case TypeID::MAP:
    case TypeID::NODE:
    case TypeID::REL:
    case TypeID::PATH:
        throw InternalException("LogicalType(" + std::to_string(static_cast<int>(id)) +
                                ") needs a factory");
    default:
        break;
    }
}

LogicalType::LogicalType(TypeID id, std::shared_ptr<const Extra> extra)
    : id_(id), extra_(std::move(extra)) {}

LogicalType LogicalType::decimal(uint8_t precision, uint8_t scale) {
    if (precision == 0 || precision > 38 || scale > precision) {
        throw BinderException("DECIMAL(" + std::to_string(precision) + ", " +
                              std::to_string(scale) + ") is not a valid decimal type.");
    }
    auto extra = std::make_shared<Extra>();
    extra->precision = precision;
    extra->scale = scale;
    return {TypeID::DECIMAL, std::move(extra)};
}

LogicalType LogicalType::list(LogicalType child) {
    auto extra = std::make_shared<Extra>();
    extra->fields.emplace_back("element", std::move(child));
    return {TypeID::LIST, std::move(extra)};
}

LogicalType LogicalType::array(LogicalType child, uint32_t size) {
    auto extra = std::make_shared<Extra>();
    extra->fields.emplace_back("element", std::move(child));
    extra->arraySize = size;
    return {TypeID::ARRAY, std::move(extra)};
}

LogicalType LogicalType::structOf(std::vector<StructField> fields) {
    auto extra = std::make_shared<Extra>();
    extra->fields = std::move(fields);
    return {TypeID::STRUCT, std::move(extra)};
}

LogicalType LogicalType::map(LogicalType key, LogicalType value) {
    std::vector<StructField> entry;
    entry.emplace_back("key", std::move(key));
    entry.emplace_back("value", std::move(value));
    auto extra = std::make_shared<Extra>();
    extra->fields.emplace_back("element", structOf(std::move(entry)));
    return {TypeID::MAP, std::move(extra)};
}

LogicalType LogicalType::node(std::vector<StructField> properties) {
    auto extra = std::make_shared<Extra>();
    extra->fields.emplace_back("_ID", TypeID::INTERNAL_ID);
    extra->fields.emplace_back("_LABEL", TypeID::STRING);
    for (auto& p : properties) {
        extra->fields.push_back(std::move(p));
    }
    return {TypeID::NODE, std::move(extra)};
}

LogicalType LogicalType::rel(std::vector<StructField> properties) {
    auto extra = std::make_shared<Extra>();
    extra->fields.emplace_back("_SRC", TypeID::INTERNAL_ID);
    extra->fields.emplace_back("_DST", TypeID::INTERNAL_ID);
    extra->fields.emplace_back("_ID", TypeID::INTERNAL_ID);
    extra->fields.emplace_back("_LABEL", TypeID::STRING);
    for (auto& p : properties) {
        extra->fields.push_back(std::move(p));
    }
    return {TypeID::REL, std::move(extra)};
}

LogicalType LogicalType::path(LogicalType node, LogicalType rel) {
    auto extra = std::make_shared<Extra>();
    extra->fields.emplace_back("_NODES", list(std::move(node)));
    extra->fields.emplace_back("_RELS", list(std::move(rel)));
    return {TypeID::PATH, std::move(extra)};
}

LogicalType LogicalType::unionOf(std::vector<StructField> members) {
    if (members.empty() || members.size() > 255) {
        throw BinderException("A UNION must have between 1 and 255 members.");
    }
    auto extra = std::make_shared<Extra>();
    extra->fields = std::move(members);
    return {TypeID::UNION, std::move(extra)};
}

bool LogicalType::isInteger() const {
    switch (id_) {
    case TypeID::INT8:
    case TypeID::INT16:
    case TypeID::INT32:
    case TypeID::INT64:
    case TypeID::INT128:
    case TypeID::UINT8:
    case TypeID::UINT16:
    case TypeID::UINT32:
    case TypeID::UINT64:
    case TypeID::UINT128:
        return true;
    default:
        return false;
    }
}

bool LogicalType::isTimestamp() const {
    switch (id_) {
    case TypeID::TIMESTAMP:
    case TypeID::TIMESTAMP_SEC:
    case TypeID::TIMESTAMP_MS:
    case TypeID::TIMESTAMP_NS:
    case TypeID::TIMESTAMP_TZ:
        return true;
    default:
        return false;
    }
}

bool LogicalType::isNumeric() const {
    return isInteger() || id_ == TypeID::FLOAT || id_ == TypeID::DOUBLE || id_ == TypeID::DECIMAL;
}

bool LogicalType::isNested() const {
    switch (id_) {
    case TypeID::LIST:
    case TypeID::ARRAY:
    case TypeID::STRUCT:
    case TypeID::MAP:
    case TypeID::NODE:
    case TypeID::REL:
    case TypeID::PATH:
    case TypeID::UNION:
        return true;
    default:
        return false;
    }
}

const LogicalType& LogicalType::childType() const {
    if (id_ != TypeID::LIST && id_ != TypeID::ARRAY && id_ != TypeID::MAP) {
        throw InternalException("childType() of " + toString());
    }
    return *extra_->fields[0].type;
}

LogicalType LogicalType::period(TypeID point) {
    if (point == TypeID::TIMESTAMP) {
        return LogicalType(TypeID::PERIOD);
    }
    auto extra = std::make_shared<Extra>();
    extra->point = point;
    return LogicalType(TypeID::PERIOD, std::move(extra));
}

TypeID LogicalType::pointType() const {
    return id_ == TypeID::PERIOD && extra_ ? extra_->point : TypeID::TIMESTAMP;
}

uint32_t LogicalType::arraySize() const {
    if (id_ != TypeID::ARRAY) {
        throw InternalException("arraySize() of " + toString());
    }
    return extra_->arraySize;
}

const std::vector<StructField>& LogicalType::fields() const {
    if (id_ != TypeID::STRUCT && id_ != TypeID::NODE && id_ != TypeID::REL &&
        id_ != TypeID::PATH && id_ != TypeID::UNION) {
        throw InternalException("fields() of " + toString());
    }
    return extra_->fields;
}

uint8_t LogicalType::precision() const {
    return id_ == TypeID::DECIMAL ? extra_->precision : 0;
}

uint8_t LogicalType::scale() const {
    return id_ == TypeID::DECIMAL ? extra_->scale : 0;
}

static const char* primitiveName(TypeID id) {
    switch (id) {
    case TypeID::ANY: return "ANY";
    case TypeID::BOOL: return "BOOL";
    case TypeID::INT8: return "INT8";
    case TypeID::INT16: return "INT16";
    case TypeID::INT32: return "INT32";
    case TypeID::INT64: return "INT64";
    case TypeID::UINT8: return "UINT8";
    case TypeID::UINT16: return "UINT16";
    case TypeID::UINT32: return "UINT32";
    case TypeID::UINT64: return "UINT64";
    case TypeID::FLOAT: return "FLOAT";
    case TypeID::DOUBLE: return "DOUBLE";
    case TypeID::STRING: return "STRING";
    case TypeID::BLOB: return "BLOB";
    case TypeID::UUID: return "UUID";
    case TypeID::JSON: return "JSON";
    case TypeID::DATE: return "DATE";
    case TypeID::TIMESTAMP: return "TIMESTAMP";
    case TypeID::INTERVAL: return "INTERVAL";
    case TypeID::PERIOD: return "PERIOD";
    case TypeID::INTERNAL_ID: return "INTERNAL_ID";
    case TypeID::NODE: return "NODE";
    case TypeID::REL: return "REL";
    case TypeID::PATH: return "PATH";
    case TypeID::INT128: return "INT128";
    case TypeID::UINT128: return "UINT128";
    case TypeID::TIMESTAMP_SEC: return "TIMESTAMP_SEC";
    case TypeID::TIMESTAMP_MS: return "TIMESTAMP_MS";
    case TypeID::TIMESTAMP_NS: return "TIMESTAMP_NS";
    case TypeID::TIMESTAMP_TZ: return "TIMESTAMP_TZ";
    default: return nullptr;
    }
}

std::string LogicalType::toString() const {
    switch (id_) {
    case TypeID::PERIOD:
        return pointType() == TypeID::TIMESTAMP ? "PERIOD" : "PERIOD(" + std::string(primitiveName(pointType())) + ")";
    case TypeID::DECIMAL:
        return "DECIMAL(" + std::to_string(precision()) + ", " + std::to_string(scale()) + ")";
    case TypeID::LIST:
        return childType().toString() + "[]";
    case TypeID::ARRAY:
        return childType().toString() + "[" + std::to_string(arraySize()) + "]";
    case TypeID::MAP: {
        const auto& entry = childType().fields();
        return "MAP(" + entry[0].type->toString() + ", " + entry[1].type->toString() + ")";
    }
    case TypeID::STRUCT:
    case TypeID::UNION: {
        std::string s = id_ == TypeID::STRUCT ? "STRUCT(" : "UNION(";
        for (size_t i = 0; i < extra_->fields.size(); i++) {
            s += (i ? ", " : "") + extra_->fields[i].name + " " + extra_->fields[i].type->toString();
        }
        return s + ")";
    }
    default:
        return primitiveName(id_);
    }
}

bool LogicalType::operator==(const LogicalType& other) const {
    if (id_ != other.id_) {
        return false;
    }
    if (id_ == TypeID::PERIOD) {
        return true; // one layout, whatever the bounds print as
    }
    if (!extra_ || !other.extra_) {
        return extra_ == other.extra_;
    }
    if (extra_->arraySize != other.extra_->arraySize ||
        extra_->precision != other.extra_->precision || extra_->scale != other.extra_->scale ||
        extra_->fields.size() != other.extra_->fields.size()) {
        return false;
    }
    for (size_t i = 0; i < extra_->fields.size(); i++) {
        if (extra_->fields[i].name != other.extra_->fields[i].name ||
            *extra_->fields[i].type != *other.extra_->fields[i].type) {
            return false;
        }
    }
    return true;
}

} // namespace creekdb
