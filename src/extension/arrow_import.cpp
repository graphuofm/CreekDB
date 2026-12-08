// See arrow_import.h.
#include "extension/arrow_import.h"

#include <cudf/binaryop.hpp>
#include <cudf/column/column_factories.hpp>
#include <cudf/interop.hpp>
#include <cudf/null_mask.hpp>
#include <cudf/scalar/scalar.hpp>
#include <cudf/unary.hpp>
#include <cudf/utilities/traits.hpp>

#include <cstring>
#include <vector>

#include "common/gpu.h"
#include "creekdb/creekdb_c.h" // the Arrow C data and device interface structs
#include "creekdb/exception.h"

namespace creekdb::extension {

LogicalType logicalTypeOfArrow(const ArrowSchema& schema) {
    const std::string f = schema.format ? schema.format : "";
    if (f == "b") return TypeID::BOOL;
    if (f == "c") return TypeID::INT8;
    if (f == "C") return TypeID::UINT8;
    if (f == "s") return TypeID::INT16;
    if (f == "S") return TypeID::UINT16;
    if (f == "i") return TypeID::INT32;
    if (f == "I") return TypeID::UINT32;
    if (f == "l") return TypeID::INT64;
    if (f == "L") return TypeID::UINT64;
    if (f == "f") return TypeID::FLOAT;
    if (f == "g") return TypeID::DOUBLE;
    if (f == "u" || f == "U" || f == "vu") return TypeID::STRING;
    if (f == "z" || f == "Z" || f == "vz") return TypeID::BLOB;
    if (f == "tdD" || f == "tdm") return TypeID::DATE;
    if (f.rfind("ts", 0) == 0) return TypeID::TIMESTAMP; // any unit and zone: microseconds UTC
    if (f.rfind("tD", 0) == 0) return TypeID::INTERVAL; // a duration: days and microseconds
    if (f.rfind("d:", 0) == 0) {
        int precision = 0, scale = 0;
        std::sscanf(f.c_str() + 2, "%d,%d", &precision, &scale);
        if (precision > 38) {
            throw NotImplementedException("Arrow decimal with precision " + std::to_string(precision) + " is not supported.");
        }
        return LogicalType::decimal(static_cast<uint8_t>(precision), static_cast<uint8_t>(scale));
    }
    if ((f == "+l" || f == "+L") && schema.n_children == 1) {
        return LogicalType::list(logicalTypeOfArrow(*schema.children[0]));
    }
    if (f == "+s") {
        // What an INTERVAL looks like when it comes back from Arrow (see capi::arrowMetadata).
        const auto named = [&](int64_t i, const char* name) {
            return schema.children[i]->name != nullptr && std::strcmp(schema.children[i]->name, name) == 0;
        };
        if (schema.n_children == 3 && named(0, "months") && named(1, "days") && named(2, "micros") &&
            std::strcmp(schema.children[2]->format, "tDu") == 0) {
            return TypeID::INTERVAL;
        }
        std::vector<StructField> fields;
        for (int64_t i = 0; i < schema.n_children; ++i) {
            const auto* child = schema.children[i];
            fields.emplace_back(child->name ? child->name : "f" + std::to_string(i), logicalTypeOfArrow(*child));
        }
        return LogicalType::structOf(std::move(fields));
    }
    throw NotImplementedException("Arrow type " + f + (schema.name ? " of column " + std::string(schema.name) : "") +
                                  " is not supported.");
}

std::unique_ptr<cudf::column> conformColumn(std::unique_ptr<cudf::column> column, const LogicalType& type) {
    const auto rows = column->size();
    if (type.id() == TypeID::LIST && column->type().id() == cudf::type_id::LIST) {
        const auto nulls = column->null_count();
        auto contents = column->release();
        auto child = conformColumn(std::move(contents.children[1]), type.childType());
        return cudf::make_lists_column(rows, std::move(contents.children[0]), std::move(child), nulls,
                                       std::move(*contents.null_mask));
    }
    if (type.id() == TypeID::STRUCT && column->type().id() == cudf::type_id::STRUCT) {
        const auto nulls = column->null_count();
        auto contents = column->release();
        std::vector<std::unique_ptr<cudf::column>> children;
        for (size_t i = 0; i < contents.children.size(); ++i) {
            children.push_back(conformColumn(std::move(contents.children[i]), *type.fields().at(i).type));
        }
        return cudf::make_structs_column(rows, std::move(children), nulls, std::move(*contents.null_mask),
                                         gpu::stream(), gpu::memoryResource());
    }
    if (type.id() == TypeID::INTERVAL && cudf::is_duration(column->type())) {
        // Whole days and the microseconds left, as a Python timedelta counts them.
        const auto stream = gpu::stream();
        const auto mr = gpu::memoryResource();
        const cudf::data_type int64{cudf::type_id::INT64};
        const cudf::data_type int32{cudf::type_id::INT32};
        const cudf::numeric_scalar<int64_t> microsPerDay(86400000000LL, true, stream);
        auto micros = cudf::cast(column->view(), cudf::data_type{cudf::type_id::DURATION_MICROSECONDS}, stream, mr);
        auto ticks = cudf::cast(micros->view(), int64, stream, mr);
        auto days = cudf::binary_operation(ticks->view(), microsPerDay, cudf::binary_operator::FLOOR_DIV, int64, stream, mr);
        auto rest = cudf::binary_operation(ticks->view(), microsPerDay, cudf::binary_operator::PMOD, int64, stream, mr);
        std::vector<std::unique_ptr<cudf::column>> children;
        children.push_back(cudf::make_column_from_scalar(cudf::numeric_scalar<int32_t>(0, true, stream), rows, stream, mr));
        children.push_back(cudf::cast(days->view(), int32, stream, mr));
        children.push_back(cudf::cast(rest->view(), cudf::data_type{cudf::type_id::DURATION_MICROSECONDS}, stream, mr));
        return cudf::make_structs_column(rows, std::move(children), column->null_count(),
            cudf::copy_bitmask(column->view(), stream, mr), stream, mr);
    }
    const auto want = toCudfType(type);
    if (column->type() == want || want.id() == cudf::type_id::STRING || type.id() == TypeID::INTERVAL) {
        return column;
    }
    return cudf::cast(column->view(), want, gpu::stream(), gpu::memoryResource());
}

namespace {

// The schema as libcudf wants it: it does not read binary, which has the layout of a string (the
// logical type comes from the original schema, so a BLOB stays one).
class CudfSchema {
public:
    explicit CudfSchema(const ArrowSchema& original) : schema_(original), format_(original.format) {
        if (format_ == "z") {
            format_ = "u";
        } else if (format_ == "Z") {
            format_ = "U";
        } else if (format_ == "vz") {
            format_ = "vu"; // a binary view has the layout of a string view
        }
        schema_.format = format_.c_str();
        for (int64_t i = 0; i < original.n_children; ++i) {
            children_.push_back(std::make_unique<CudfSchema>(*original.children[i]));
            pointers_.push_back(&children_.back()->schema_);
        }
        schema_.children = pointers_.data();
        schema_.release = [](ArrowSchema*) {}; // libcudf only tells a released schema by this pointer
    }
    const ArrowSchema* get() const { return &schema_; }

private:
    ArrowSchema schema_;
    std::string format_;
    std::vector<std::unique_ptr<CudfSchema>> children_;
    std::vector<ArrowSchema*> pointers_;
};

// A-12: a producer whose schema and array disagree must not reach libcudf, which trusts the schema.
void requireSameShape(const ArrowSchema& schema, const ArrowArray& array, int depth) {
    if (schema.release == nullptr || array.release == nullptr) {
        throw BinderException("The Arrow schema or array was already released.");
    }
    if (depth > 64) {
        throw BinderException("The Arrow data is nested deeper than 64 levels.");
    }
    if (schema.n_children < 0 || schema.n_children != array.n_children ||
        (schema.n_children > 0 && (schema.children == nullptr || array.children == nullptr))) {
        throw BinderException("The Arrow schema has " + std::to_string(schema.n_children) +
                              " children and the array " + std::to_string(array.n_children) + ".");
    }
    for (int64_t i = 0; i < schema.n_children; ++i) {
        if (schema.children[i] == nullptr || array.children[i] == nullptr) {
            throw BinderException("The Arrow schema or array has a missing child.");
        }
        requireSameShape(*schema.children[i], *array.children[i], depth + 1);
    }
    if ((schema.dictionary == nullptr) != (array.dictionary == nullptr)) {
        throw BinderException("The Arrow schema and array disagree about a dictionary.");
    }
}

void requireTable(const ArrowSchema& schema, const ArrowArray& array) {
    if (schema.format == nullptr || std::string_view(schema.format) != "+s") {
        throw BinderException("An Arrow table must be a struct array (format \"+s\").");
    }
    requireSameShape(schema, array, 0);
}

// libcudf's columns for the fields of `schema`, in the engine's layout.
Chunk conformedChunk(const ArrowSchema& schema, std::vector<std::unique_ptr<cudf::column>> columns) {
    if (columns.size() != static_cast<size_t>(schema.n_children)) {
        throw BinderException("The Arrow array gave " + std::to_string(columns.size()) + " columns for a schema of " +
                              std::to_string(schema.n_children) + ".");
    }
    Chunk out;
    for (int64_t i = 0; i < schema.n_children; ++i) {
        const auto* field = schema.children[i];
        const LogicalType type = logicalTypeOfArrow(*field);
        // pylibcudf tables have no names.
        out.names.emplace_back(field->name != nullptr && *field->name != '\0' ? field->name : "column" + std::to_string(i));
        out.types.push_back(type);
        columns[static_cast<size_t>(i)] = conformColumn(std::move(columns[static_cast<size_t>(i)]), type);
    }
    out.table = std::make_unique<cudf::table>(std::move(columns));
    return out;
}

} // namespace

Chunk chunkFromArrowHost(const ArrowSchema& schema, const ArrowArray& array) {
    requireTable(schema, array);
    ArrowDeviceArray device{};
    std::memcpy(&device.array, &array, sizeof(ArrowArray));
    device.device_id = -1;
    device.device_type = ARROW_DEVICE_CPU;
    const CudfSchema cudfSchema(schema);
    auto table = cudf::from_arrow_host(cudfSchema.get(), &device, gpu::stream(), gpu::memoryResource());
    return conformedChunk(schema, table->release());
}

Chunk chunkFromArrowDevice(const ArrowSchema& schema, const ArrowDeviceArray& array) {
    if (array.device_type == ARROW_DEVICE_CPU) {
        return chunkFromArrowHost(schema, array.array);
    }
    requireTable(schema, array.array);
    // The view refers to memory the caller keeps: the columns are copied within device memory.
    auto view = cudf::from_arrow_device(&schema, &array, gpu::stream(), gpu::memoryResource());
    cudf::table copy(*view, gpu::stream(), gpu::memoryResource());
    return conformedChunk(schema, copy.release());
}

} // namespace creekdb::extension
