#pragma once

#include <cstdint>
#include <memory>
#include <string>
#include <vector>

namespace creekdb {

// Logical types of the query language (guide/07 DT rows, guide/10 TT-01). How each one is laid out
// as a cuDF column is defined by toCudfType() in src/common/cudf_types.h.
enum class TypeID : uint8_t {
    ANY, // not yet resolved, e.g. a NULL literal or an empty list
    BOOL,
    INT8,
    INT16,
    INT32,
    INT64,
    UINT8,
    UINT16,
    UINT32,
    UINT64,
    FLOAT,
    DOUBLE,
    DECIMAL,
    STRING,
    BLOB,
    UUID,
    DATE,      // days since 1970-01-01
    TIMESTAMP, // microseconds since 1970-01-01 00:00:00 UTC
    INTERVAL,  // months, days, microseconds
    LIST,
    ARRAY, // fixed-size list
    STRUCT,
    MAP,
    PERIOD,      // half-open [start, end) of TIMESTAMP; end = INT64_MAX means unbounded
    INTERNAL_ID, // table id in the high 16 bits, offset within the table in the low 48 bits
    NODE,
    REL,
    PATH,
    // Added later; kept at the end so that ids already stored in catalogs keep their meaning.
    INT128,
    UINT128,
    UNION,         // one of several member types; see LogicalType::unionOf
    TIMESTAMP_SEC, // seconds since 1970-01-01 00:00:00 UTC
    TIMESTAMP_MS,  // milliseconds
    TIMESTAMP_NS,  // nanoseconds
    TIMESTAMP_TZ,  // microseconds, UTC; printed with its offset
    JSON,          // a JSON document kept as its text (DT-20); STRING layout
};

class LogicalType;

struct StructField {
    std::string name;
    std::shared_ptr<const LogicalType> type;

    StructField(std::string name, LogicalType type);
};

class LogicalType {
public:
    LogicalType() = default;
    // Primitive types only; nested types use the factories below.
    LogicalType(TypeID id); // NOLINT(google-explicit-constructor)

    static LogicalType decimal(uint8_t precision, uint8_t scale);
    static LogicalType list(LogicalType child);
    static LogicalType array(LogicalType child, uint32_t size);
    static LogicalType structOf(std::vector<StructField> fields);
    static LogicalType map(LogicalType key, LogicalType value);
    // NODE: fields _ID (INTERNAL_ID), _LABEL (STRING), then the properties.
    static LogicalType node(std::vector<StructField> properties);
    // REL: fields _SRC, _DST, _ID (INTERNAL_ID), _LABEL (STRING), then the properties.
    static LogicalType rel(std::vector<StructField> properties);
    // PATH: fields _NODES (LIST of node), _RELS (LIST of rel).
    static LogicalType path(LogicalType node, LogicalType rel);
    // UNION: fields() are the members; a value holds exactly one of them.
    static LogicalType unionOf(std::vector<StructField> members);
    // PERIOD whose bounds are TIMESTAMP (the default), INT64 or DATE values. One layout (temporal/
    // period.h): the point type only decides what START / END return and how the bounds print, and
    // all PERIODs are the same type for ==.
    static LogicalType period(TypeID point);

    TypeID id() const { return id_; }
    bool isNested() const;
    bool isInteger() const;
    bool isNumeric() const;

    // LIST, ARRAY: the element type. MAP: STRUCT(key, value).
    const LogicalType& childType() const;
    uint32_t arraySize() const;
    // STRUCT, NODE, REL, PATH, UNION.
    const std::vector<StructField>& fields() const;
    // TIMESTAMP and its unit variants.
    bool isTimestamp() const;
    uint8_t precision() const;
    uint8_t scale() const;
    // PERIOD: the type of its bounds.
    TypeID pointType() const;

    std::string toString() const;
    bool operator==(const LogicalType& other) const;
    bool operator!=(const LogicalType& other) const { return !(*this == other); }

private:
    struct Extra;
    LogicalType(TypeID id, std::shared_ptr<const Extra> extra);

    TypeID id_ = TypeID::ANY;
    std::shared_ptr<const Extra> extra_;
};

} // namespace creekdb
