#pragma once

// TL-06: hand a result column to a deep learning framework without leaving the GPU. The column of a
// result (QueryResult::releaseDeviceTable) becomes a DLPack tensor over the same device memory, no
// copy; the tensor owns the column until its deleter runs.
//   auto table = result->releaseDeviceTable();
//   auto columns = table->release();
//   DLManagedTensor* t = creekdb::columnToDLPack(std::move(columns[0]));
//   // PyTorch: torch.utils.dlpack.from_dlpack; RAPIDS: cudf::from_dlpack.

#include <memory>

namespace cudf {
class column;
}
struct DLManagedTensor;

namespace creekdb {

// Numeric, BOOL, TIMESTAMP, INTERNAL_ID columns without NULLs (BinderException otherwise).
DLManagedTensor* columnToDLPack(std::unique_ptr<cudf::column> column);

} // namespace creekdb
