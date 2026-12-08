#include "creekdb/dlpack_export.h"

#include <cudf/column/column.hpp>
#include <cudf/utilities/traits.hpp>
#include <dlpack/dlpack.h>
#include <rmm/cuda_device.hpp>

#include "creekdb/exception.h"

namespace creekdb {

namespace {

struct Owner {
    std::unique_ptr<cudf::column> column;
    int64_t shape[1] = {0};
};

void release(DLManagedTensor* tensor) {
    delete static_cast<Owner*>(tensor->manager_ctx);
    delete tensor;
}

DLDataType typeOf(cudf::data_type type) {
    DLDataType t{};
    t.lanes = 1;
    t.bits = static_cast<uint8_t>(cudf::size_of(type) * 8);
    if (type.id() == cudf::type_id::BOOL8) {
        t.code = kDLBool;
        return t;
    }
    if (cudf::is_floating_point(type)) {
        t.code = kDLFloat;
    } else if (cudf::is_unsigned(type)) {
        t.code = kDLUInt;
    } else if (cudf::is_integral(type) || cudf::is_timestamp(type) || cudf::is_duration(type)) {
        t.code = kDLInt;
    } else {
        throw BinderException("DLPack export takes numeric, BOOL, TIMESTAMP and INTERNAL_ID columns.");
    }
    return t;
}

} // namespace

DLManagedTensor* columnToDLPack(std::unique_ptr<cudf::column> column) {
    if (!column) {
        throw BinderException("DLPack export: no column.");
    }
    if (column->null_count() > 0) {
        throw BinderException("DLPack export: the column has NULLs (a tensor has no validity).");
    }
    const DLDataType dtype = typeOf(column->type());
    auto owner = std::make_unique<Owner>();
    owner->shape[0] = column->size();
    void* data = const_cast<void*>(static_cast<const void*>(column->view().head<char>()));
    owner->column = std::move(column);
    auto tensor = std::make_unique<DLManagedTensor>();
    tensor->dl_tensor.data = data;
    tensor->dl_tensor.device = DLDevice{kDLCUDA, rmm::get_current_cuda_device().value()};
    tensor->dl_tensor.ndim = 1;
    tensor->dl_tensor.dtype = dtype;
    tensor->dl_tensor.shape = owner->shape;
    tensor->dl_tensor.strides = nullptr;
    tensor->dl_tensor.byte_offset = 0;
    tensor->manager_ctx = owner.release();
    tensor->deleter = release;
    return tensor.release();
}

} // namespace creekdb
