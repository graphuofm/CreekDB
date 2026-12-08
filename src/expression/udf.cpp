#include "expression/udf.h"

#include <cstring>
#include <limits>
#include <memory>

#include <cudf/column/column.hpp>
#include <cudf/null_mask.hpp>
#include <cudf/utilities/bit.hpp>
#include <rmm/device_buffer.hpp>

#include "common/cudf_types.h"
#include "common/gpu.h"
#include "common/issue_ledger.h"
#include "expression/cast.h"
#include "expression/detail/eval_internal.h"
#include "expression/evaluator.h"
#include "expression/function_registry.h"
#include "expression/fusion.h"
#include "expression/value_conversion.h"
#include "creekdb/exception.h"

namespace creekdb {

namespace {

// Width of the C array holding a fixed-width type; 0 for the other types (kept as Values).
uint32_t physicalWidth(const LogicalType& t) {
    switch (t.id()) {
    case TypeID::BOOL:
    case TypeID::INT8:
    case TypeID::UINT8: return 1;
    case TypeID::INT16:
    case TypeID::UINT16: return 2;
    case TypeID::INT32:
    case TypeID::UINT32:
    case TypeID::FLOAT:
    case TypeID::DATE: return 4;
    case TypeID::INT64:
    case TypeID::UINT64:
    case TypeID::DOUBLE:
    case TypeID::TIMESTAMP:
    case TypeID::TIMESTAMP_SEC:
    case TypeID::TIMESTAMP_MS:
    case TypeID::TIMESTAMP_NS:
    case TypeID::TIMESTAMP_TZ:
    case TypeID::INTERNAL_ID: return 8;
    default: return 0;
    }
}

template<typename T>
T numberFromValue(const Value& v) {
    switch (v.type().id()) {
    case TypeID::BOOL: return static_cast<T>(v.get<uint8_t>() != 0);
    case TypeID::INT8: return static_cast<T>(v.get<int8_t>());
    case TypeID::INT16: return static_cast<T>(v.get<int16_t>());
    case TypeID::INT32: return static_cast<T>(v.get<int32_t>());
    case TypeID::INT64: return static_cast<T>(v.get<int64_t>());
    case TypeID::UINT8: return static_cast<T>(v.get<uint8_t>());
    case TypeID::UINT16: return static_cast<T>(v.get<uint16_t>());
    case TypeID::UINT32: return static_cast<T>(v.get<uint32_t>());
    case TypeID::UINT64: return static_cast<T>(v.get<uint64_t>());
    case TypeID::FLOAT: return static_cast<T>(v.get<float>());
    case TypeID::DOUBLE: return static_cast<T>(v.get<double>());
    default: throw BinderException("A user function returned " + v.type().toString() + " for a number.");
    }
}

bool isHostNumber(const LogicalType& t) {
    switch (t.id()) {
    case TypeID::BOOL:
    case TypeID::INT8:
    case TypeID::INT16:
    case TypeID::INT32:
    case TypeID::INT64:
    case TypeID::UINT8:
    case TypeID::UINT16:
    case TypeID::UINT32:
    case TypeID::UINT64:
    case TypeID::FLOAT:
    case TypeID::DOUBLE: return true;
    default: return false;
    }
}

// Raises when a whole number does not fit the column's type.
template<typename T>
void writeNumber(uint8_t* out, const Value& v, const LogicalType& type) {
    T x;
    if (std::is_integral_v<T> && !std::is_same_v<T, bool> &&
        (v.type().id() == TypeID::INT64 || v.type().id() == TypeID::UINT64)) {
        const bool isUnsigned = v.type().id() == TypeID::UINT64;
        const auto wide = isUnsigned ? static_cast<__int128>(v.get<uint64_t>()) : static_cast<__int128>(v.get<int64_t>());
        if (wide < static_cast<__int128>(std::numeric_limits<T>::min()) ||
            wide > static_cast<__int128>(std::numeric_limits<T>::max())) {
            throw OverflowException("A user function returned " + v.toString() + ", which is not within " +
                                    type.toString() + " range.");
        }
        x = static_cast<T>(wide);
    } else {
        x = numberFromValue<T>(v);
    }
    std::memcpy(out, &x, sizeof(T));
}

// Device column -> host, with constants filled in.
UdfVector toHost(const Operand& arg, const LogicalType& type, cudf::size_type n) {
    UdfVector out(type, static_cast<uint64_t>(n));
    if (arg.isConstant()) {
        for (cudf::size_type row = 0; row < n; row++) {
            out.setValue(static_cast<uint64_t>(row), arg.value());
        }
        return out;
    }
    const auto view = arg.view();
    if (!out.isFixedWidth()) {
        auto values = toValues(view, type);
        for (cudf::size_type row = 0; row < n; row++) {
            out.setValue(static_cast<uint64_t>(row), values[static_cast<size_t>(row)]);
        }
        return out;
    }
    if (n == 0) {
        return out;
    }
    const char* data = view.head<char>() + static_cast<size_t>(view.offset()) * out.width();
    GG_CUDA_CHECK(cudaMemcpyAsync(out.bytes(), data, static_cast<size_t>(n) * out.width(),
        cudaMemcpyDeviceToHost, gpu::stream().get()));
    std::vector<cudf::bitmask_type> mask;
    const bool nullable = view.nullable() && view.null_count() > 0;
    if (nullable) {
        const auto bytes = cudf::bitmask_allocation_size_bytes(view.offset() + n);
        mask.resize(bytes / sizeof(cudf::bitmask_type) + 1);
        GG_CUDA_CHECK(cudaMemcpyAsync(mask.data(), view.null_mask(), bytes, cudaMemcpyDeviceToHost,
            gpu::stream().get()));
    }
    gpu::stream().sync();
    if (nullable) {
        auto& valid = out.validity();
        for (cudf::size_type row = 0; row < n; row++) {
            valid[static_cast<size_t>(row)] = cudf::bit_is_set(mask.data(), view.offset() + row) ? 1 : 0;
        }
    }
    return out;
}

std::unique_ptr<cudf::column> toDevice(const UdfVector& v) {
    const auto n = static_cast<cudf::size_type>(v.size());
    const auto& valid = v.validity();
    if (!v.isFixedWidth()) {
        std::vector<Value> values;
        values.reserve(valid.size());
        for (size_t row = 0; row < valid.size(); row++) {
            values.push_back(valid[row] ? v.values()[row] : Value::null(v.type()));
        }
        return toColumn(values, v.type());
    }
    rmm::device_buffer data(v.bytes(), static_cast<size_t>(n) * v.width(), gpu::stream(), gpu::memoryResource());
    cudf::size_type nulls = 0;
    for (auto b : valid) {
        nulls += b ? 0 : 1;
    }
    rmm::device_buffer maskBuffer{0, gpu::stream(), gpu::memoryResource()};
    std::vector<cudf::bitmask_type> mask;
    if (nulls > 0) {
        mask.assign(cudf::bitmask_allocation_size_bytes(n) / sizeof(cudf::bitmask_type), 0);
        for (cudf::size_type row = 0; row < n; row++) {
            if (valid[static_cast<size_t>(row)]) {
                cudf::set_bit_unsafe(mask.data(), row);
            }
        }
        maskBuffer = rmm::device_buffer(mask.data(), mask.size() * sizeof(cudf::bitmask_type), gpu::stream(),
            gpu::memoryResource());
    }
    gpu::stream().sync(); // the buffers above copy from host memory asynchronously
    return std::make_unique<cudf::column>(toCudfType(v.type()), n, std::move(data), std::move(maskBuffer), nulls);
}

ScalarFunction functionShell(std::string_view name, std::vector<LogicalType> params, LogicalType result,
    uint32_t flags) {
    ScalarFunction fn;
    fn.name = std::string(name);
    for (const auto& p : params) {
        fn.params.push_back(p.id());
    }
    fn.result = result.id();
    fn.flags = flags;
    fn.bind = [params = std::move(params), result = std::move(result)](const std::vector<ExprPtr>&) {
        return BindResult{params, result, nullptr};
    };
    return fn;
}

} // namespace

// ---------------------------------------------------------------------------------------------

UdfVector::UdfVector(LogicalType type, uint64_t size)
    : type_(std::move(type)), size_(size), width_(physicalWidth(type_)), valid_(size, 1) {
    if (width_ > 0) {
        bytes_.assign(size * width_, 0);
    } else {
        values_.assign(size, Value::null(type_));
    }
}

Value UdfVector::getValue(uint64_t row) const {
    if (isNull(row)) {
        return Value::null(type_);
    }
    const uint8_t* p = bytes_.data() + row * width_;
    switch (width_) {
    case 1: return Value::fixed(type_, *p);
    case 2: {
        uint16_t x;
        std::memcpy(&x, p, 2);
        return Value::fixed(type_, x);
    }
    case 4: {
        uint32_t x;
        std::memcpy(&x, p, 4);
        return Value::fixed(type_, x);
    }
    case 8: {
        uint64_t x;
        std::memcpy(&x, p, 8);
        return Value::fixed(type_, x);
    }
    default: return values_[row];
    }
}

void UdfVector::setValue(uint64_t row, const Value& value) {
    if (value.isNull()) {
        valid_[row] = 0;
        return;
    }
    valid_[row] = 1;
    if (width_ == 0) {
        if (value.type() != type_) {
            throw BinderException("A user function returned " + value.type().toString() + " for " +
                                  type_.toString() + ".");
        }
        values_[row] = value;
        return;
    }
    uint8_t* out = bytes_.data() + row * width_;
    if (value.type() == type_ || !isHostNumber(value.type()) || !isHostNumber(type_)) {
        if (physicalWidth(value.type()) != width_) {
            throw BinderException("A user function returned " + value.type().toString() + " for " +
                                  type_.toString() + ".");
        }
        const auto bits = value.get<std::array<uint8_t, 8>>();
        std::memcpy(out, bits.data(), width_);
        return;
    }
    switch (type_.id()) {
    case TypeID::BOOL: {
        const bool b = numberFromValue<double>(value) != 0;
        *out = b ? 1 : 0;
        break;
    }
    case TypeID::INT8: writeNumber<int8_t>(out, value, type_); break;
    case TypeID::INT16: writeNumber<int16_t>(out, value, type_); break;
    case TypeID::INT32: writeNumber<int32_t>(out, value, type_); break;
    case TypeID::INT64: writeNumber<int64_t>(out, value, type_); break;
    case TypeID::UINT8: writeNumber<uint8_t>(out, value, type_); break;
    case TypeID::UINT16: writeNumber<uint16_t>(out, value, type_); break;
    case TypeID::UINT32: writeNumber<uint32_t>(out, value, type_); break;
    case TypeID::UINT64: writeNumber<uint64_t>(out, value, type_); break;
    case TypeID::FLOAT: writeNumber<float>(out, value, type_); break;
    default: writeNumber<double>(out, value, type_); break;
    }
}

void UdfVector::setString(uint64_t row, std::string text) {
    if (width_ != 0) {
        throw BinderException("setString on a UdfVector of " + type_.toString() + ".");
    }
    valid_[row] = 1;
    values_[row] = Value::text(type_, std::move(text));
}

// ---------------------------------------------------------------------------------------------

namespace udf {

void createHostFunction(const void* scope, std::string_view name, std::vector<LogicalType> params,
    LogicalType result, VectorizedUdf f, UdfOptions options) {
    uint32_t flags = FN_MAY_THROW;
    if (options.callOnNull) {
        flags |= FN_SPECIAL_NULLS;
    }
    if (!options.deterministic) {
        flags |= FN_VOLATILE;
    }
    auto fn = functionShell(name, params, result, flags);
    fn.exec = [name = upperCase(name), params = std::move(params), result = std::move(result), f = std::move(f)](
                  std::vector<Operand>& args, const ExecContext& ec) -> std::unique_ptr<cudf::column> {
        ledger::cpuFallback("user function " + name + " (src/expression/udf.cpp)",
            "C++ and Python user functions run on the host",
            {{"rows", std::to_string(ec.numRows)}});
        std::vector<UdfVector> inputs;
        inputs.reserve(args.size());
        for (size_t i = 0; i < args.size(); i++) {
            inputs.push_back(toHost(args[i], params[i], ec.numRows));
        }
        UdfVector output(result, static_cast<uint64_t>(ec.numRows));
        try {
            f(inputs, output);
        } catch (const Exception&) {
            throw;
        } catch (const std::exception& e) {
            throw RuntimeException("User function " + name + " failed: " + e.what());
        }
        return toDevice(output);
    };
    FunctionRegistry::instance().addUserFunction(scope, std::move(fn));
}

void createValueFunction(const void* scope, std::string_view name, std::vector<LogicalType> params,
    LogicalType result, ValueUdf f, UdfOptions options) {
    VectorizedUdf rowByRow = [f = std::move(f), callOnNull = options.callOnNull](
                                 const std::vector<UdfVector>& args, UdfVector& out) {
        std::vector<Value> row(args.size());
        for (uint64_t r = 0; r < out.size(); r++) {
            bool anyNull = false;
            for (size_t i = 0; i < args.size(); i++) {
                row[i] = args[i].getValue(r);
                anyNull |= row[i].isNull();
            }
            if (anyNull && !callOnNull) {
                out.setNull(r);
                continue;
            }
            out.setValue(r, f(row));
        }
    };
    createHostFunction(scope, name, std::move(params), std::move(result), std::move(rowByRow), options);
}

void createCudaFunction(const void* scope, std::string_view name, std::vector<LogicalType> params,
    LogicalType result, std::string source, std::string entry) {
    for (const auto& t : params) {
        if (!fusion::cudaTypeName(t)) {
            throw BinderException("CUDA functions take fixed-width types, not " + t.toString() + ".");
        }
    }
    if (!fusion::cudaTypeName(result)) {
        throw BinderException("CUDA functions return fixed-width types, not " + result.toString() + ".");
    }
    auto body = std::make_shared<fusion::CudaFunctionBody>();
    body->source = std::move(source);
    body->entry = entry.empty() ? std::string(name) : std::move(entry);
    fusion::checkCudaFunction(*body, params, result);
    auto fn = functionShell(name, params, result, FN_DEFAULT);
    fn.exec = fusion::evaluateCudaCall;
    fn.cuda = std::move(body);
    FunctionRegistry::instance().addUserFunction(scope, std::move(fn));
}

void dropFunction(const void* scope, std::string_view name) {
    if (!FunctionRegistry::instance().dropUserFunction(scope, name)) {
        throw BinderException("User function " + upperCase(name) + " does not exist.");
    }
}

} // namespace udf
} // namespace creekdb
