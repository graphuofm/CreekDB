#include "common/cudf_types.h"

#include <limits>
#include <string>

#include "creekdb/exception.h"

namespace creekdb {

cudf::size_type rowsInOneColumn(uint64_t rows, const std::string& what) {
    if (rows > static_cast<uint64_t>(std::numeric_limits<cudf::size_type>::max())) {
        throw RuntimeException(what + " would have " + std::to_string(rows) +
                               " rows, and one column holds at most 2147483647.");
    }
    return static_cast<cudf::size_type>(rows);
}

cudf::data_type toCudfType(const LogicalType& type) {
    using cudf::type_id;
    switch (type.id()) {
    case TypeID::BOOL: return cudf::data_type{type_id::BOOL8};
    case TypeID::INT8: return cudf::data_type{type_id::INT8};
    case TypeID::INT16: return cudf::data_type{type_id::INT16};
    case TypeID::INT32: return cudf::data_type{type_id::INT32};
    case TypeID::INT64:
    case TypeID::INTERNAL_ID: return cudf::data_type{type_id::INT64};
    case TypeID::UINT8: return cudf::data_type{type_id::UINT8};
    case TypeID::UINT16: return cudf::data_type{type_id::UINT16};
    case TypeID::UINT32: return cudf::data_type{type_id::UINT32};
    case TypeID::UINT64: return cudf::data_type{type_id::UINT64};
    case TypeID::FLOAT: return cudf::data_type{type_id::FLOAT32};
    case TypeID::DOUBLE: return cudf::data_type{type_id::FLOAT64};
    case TypeID::DECIMAL: {
        auto scale = -static_cast<int32_t>(type.scale());
        if (type.precision() <= 9) {
            return cudf::data_type{type_id::DECIMAL32, scale};
        }
        if (type.precision() <= 18) {
            return cudf::data_type{type_id::DECIMAL64, scale};
        }
        return cudf::data_type{type_id::DECIMAL128, scale};
    }
    case TypeID::STRING:
    case TypeID::BLOB:
    case TypeID::JSON:
    case TypeID::UUID: return cudf::data_type{type_id::STRING};
    case TypeID::INT128: return cudf::data_type{type_id::DECIMAL128, 0};
    case TypeID::DATE: return cudf::data_type{type_id::TIMESTAMP_DAYS};
    case TypeID::TIMESTAMP:
    case TypeID::TIMESTAMP_TZ: return cudf::data_type{type_id::TIMESTAMP_MICROSECONDS};
    case TypeID::TIMESTAMP_SEC: return cudf::data_type{type_id::TIMESTAMP_SECONDS};
    case TypeID::TIMESTAMP_MS: return cudf::data_type{type_id::TIMESTAMP_MILLISECONDS};
    case TypeID::TIMESTAMP_NS: return cudf::data_type{type_id::TIMESTAMP_NANOSECONDS};
    case TypeID::LIST:
    case TypeID::ARRAY:
    case TypeID::MAP: return cudf::data_type{type_id::LIST};
    case TypeID::INTERVAL:
    case TypeID::PERIOD:
    case TypeID::STRUCT:
    case TypeID::NODE:
    case TypeID::REL:
    case TypeID::PATH:
    case TypeID::UINT128:
    case TypeID::UNION: return cudf::data_type{type_id::STRUCT};
    case TypeID::ANY: return cudf::data_type{type_id::EMPTY};
    }
    throw InternalException("toCudfType: unknown type");
}

} // namespace creekdb
