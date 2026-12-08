#include "c_api/arrow_export.h"

#include <memory>
#include <string>
#include <vector>

#include <cudf/interop.hpp>
#include <cudf/table/table.hpp>

#include "creekdb/exception.h"

namespace creekdb::capi {

namespace {

// Arrow metadata (names of columns and nested children) for a logical type, following the
// cuDF layout of src/common/cudf_types.h.
cudf::column_metadata arrowMetadata(const std::string& name, const LogicalType& type) {
    cudf::column_metadata m(name);
    switch (type.id()) {
    case TypeID::STRUCT:
    case TypeID::NODE:
    case TypeID::REL:
    case TypeID::PATH:
        for (const auto& f : type.fields()) {
            m.children_meta.push_back(arrowMetadata(f.name, *f.type));
        }
        break;
    case TypeID::INTERVAL:
        m.children_meta = {cudf::column_metadata("months"), cudf::column_metadata("days"),
                           cudf::column_metadata("micros")};
        break;
    case TypeID::PERIOD:
        m.children_meta = {cudf::column_metadata("start"), cudf::column_metadata("end")};
        break;
    case TypeID::UINT128:
        m.children_meta = {cudf::column_metadata("hi"), cudf::column_metadata("lo")};
        break;
    case TypeID::UNION:
        m.children_meta.push_back(cudf::column_metadata("tag"));
        for (const auto& f : type.fields()) {
            m.children_meta.push_back(arrowMetadata(f.name, *f.type));
        }
        break;
    case TypeID::LIST:
    case TypeID::ARRAY:
        m.children_meta = {cudf::column_metadata("offsets"), arrowMetadata("element", type.childType())};
        break;
    case TypeID::MAP:
        m.children_meta = {cudf::column_metadata("offsets"), arrowMetadata("entries", type.childType())};
        break;
    case TypeID::DECIMAL: m.precision = type.precision(); break;
    default: break;
    }
    return m;
}

void releasedSchema(ArrowSchema* schema) {
    schema->release = nullptr;
}

void releasedArray(ArrowArray* array) {
    array->release = nullptr;
}

} // namespace

std::vector<cudf::column_metadata> arrowMetadata(const std::vector<std::string>& names,
    const std::vector<LogicalType>& types) {
    std::vector<cudf::column_metadata> metadata;
    for (size_t i = 0; i < names.size(); ++i) {
        metadata.push_back(arrowMetadata(names[i], i < types.size() ? types[i] : LogicalType()));
    }
    return metadata;
}

void exportArrowDevice(QueryResult& result, ArrowSchema* outSchema, ArrowDeviceArray* outArray) {
    if (!result.isSuccess()) {
        throw RuntimeException("the query failed: " + result.getErrorMessage());
    }
    const auto names = result.getColumnNames();
    const auto types = result.getColumnTypes();
    std::unique_ptr<cudf::table> table = result.releaseDeviceTable();
    if (!table) {
        throw RuntimeException("the result has no device table (already released?)");
    }
    const std::vector<cudf::column_metadata> metadata = arrowMetadata(names, types);
    cudf::unique_schema_t schema = cudf::to_arrow_schema(table->view(), metadata);
    cudf::unique_device_array_t array = cudf::to_arrow_device(std::move(*table));
    // Move both structs to the caller: copy, then leave the originals with a release callback that
    // does nothing, so that cuDF's deleters free only the holders.
    *outSchema = *schema;
    schema->release = &releasedSchema;
    *outArray = *array;
    array->array.release = &releasedArray;
}

} // namespace creekdb::capi
