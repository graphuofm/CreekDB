// See host_columns.h.
#include <cudf/column/column_factories.hpp>
#include <cudf/null_mask.hpp>
#include <cudf/strings/strings_column_view.hpp>
#include <rmm/device_buffer.hpp>
#include <rmm/device_uvector.hpp>

#include <algorithm>

#include "common/gpu.h"
#include "extension/host_columns.h"

namespace creekdb::extension {

std::vector<std::optional<std::string>> stringsToHost(cudf::column_view col) {
    std::vector<std::optional<std::string>> out(static_cast<size_t>(col.size()));
    if (col.size() == 0) {
        return out;
    }
    std::unique_ptr<cudf::column> owned;
    if (col.offset() != 0) {
        owned = std::make_unique<cudf::column>(col, gpu::stream(), gpu::memoryResource());
        col = owned->view();
    }
    cudf::strings_column_view s(col);
    std::vector<int64_t> offsets(static_cast<size_t>(col.size()) + 1);
    if (s.offsets().type().id() == cudf::type_id::INT64) {
        GG_CUDA_CHECK(cudaMemcpyAsync(offsets.data(), s.offsets().data<int64_t>(), offsets.size() * 8,
                                      cudaMemcpyDeviceToHost, gpu::stream().get()));
    } else {
        std::vector<int32_t> o32(offsets.size());
        GG_CUDA_CHECK(cudaMemcpyAsync(o32.data(), s.offsets().data<int32_t>(), o32.size() * 4, cudaMemcpyDeviceToHost,
                                      gpu::stream().get()));
        gpu::stream().sync();
        std::copy(o32.begin(), o32.end(), offsets.begin());
    }
    gpu::stream().sync();
    std::string chars(static_cast<size_t>(offsets.back()), '\0');
    if (!chars.empty()) {
        GG_CUDA_CHECK(cudaMemcpyAsync(chars.data(), col.head<char>(), chars.size(), cudaMemcpyDeviceToHost,
                                      gpu::stream().get()));
    }
    std::vector<cudf::bitmask_type> mask;
    if (col.nullable()) {
        mask.resize(cudf::num_bitmask_words(col.size()));
        GG_CUDA_CHECK(cudaMemcpyAsync(mask.data(), col.null_mask(), mask.size() * sizeof(cudf::bitmask_type),
                                      cudaMemcpyDeviceToHost, gpu::stream().get()));
    }
    gpu::stream().sync();
    for (size_t i = 0; i < out.size(); ++i) {
        if (mask.empty() || ((mask[i / 32] >> (i % 32)) & 1)) {
            out[i] = chars.substr(static_cast<size_t>(offsets[i]), static_cast<size_t>(offsets[i + 1] - offsets[i]));
        }
    }
    return out;
}

std::unique_ptr<cudf::column> stringsFromHost(const std::vector<std::optional<std::string>>& rows) {
    const auto n = static_cast<cudf::size_type>(rows.size());
    std::vector<char> chars;
    std::vector<int32_t> offsets{0};
    std::vector<cudf::bitmask_type> mask(cudf::num_bitmask_words(n), 0);
    cudf::size_type nulls = 0;
    for (size_t i = 0; i < rows.size(); ++i) {
        if (rows[i]) {
            chars.insert(chars.end(), rows[i]->begin(), rows[i]->end());
            mask[i / 32] |= cudf::bitmask_type{1} << (i % 32);
        } else {
            ++nulls;
        }
        offsets.push_back(static_cast<int32_t>(chars.size()));
    }
    rmm::device_uvector<int32_t> deviceOffsets(offsets.size(), gpu::stream(), gpu::memoryResource());
    GG_CUDA_CHECK(cudaMemcpyAsync(deviceOffsets.data(), offsets.data(), offsets.size() * 4, cudaMemcpyHostToDevice,
                                  gpu::stream().get()));
    rmm::device_buffer deviceChars(chars.data(), chars.size(), gpu::stream(), gpu::memoryResource());
    rmm::device_buffer deviceMask = nulls == 0 ? rmm::device_buffer{0, gpu::stream(), gpu::memoryResource()}
                                               : rmm::device_buffer(mask.data(), mask.size() * sizeof(cudf::bitmask_type),
                                                                    gpu::stream(), gpu::memoryResource());
    auto offsetsColumn = std::make_unique<cudf::column>(std::move(deviceOffsets), rmm::device_buffer{}, 0);
    auto out = cudf::make_strings_column(n, std::move(offsetsColumn), std::move(deviceChars), nulls,
                                         std::move(deviceMask));
    gpu::stream().sync(); // the host vectors go out of scope
    return out;
}

std::unique_ptr<cudf::column> floatListsFromHost(const std::vector<std::optional<std::vector<float>>>& rows) {
    const auto n = static_cast<cudf::size_type>(rows.size());
    std::vector<float> values;
    std::vector<int32_t> offsets{0};
    std::vector<cudf::bitmask_type> mask(cudf::num_bitmask_words(n), 0);
    cudf::size_type nulls = 0;
    for (size_t i = 0; i < rows.size(); ++i) {
        if (rows[i]) {
            values.insert(values.end(), rows[i]->begin(), rows[i]->end());
            mask[i / 32] |= cudf::bitmask_type{1} << (i % 32);
        } else {
            ++nulls;
        }
        offsets.push_back(static_cast<int32_t>(values.size()));
    }
    rmm::device_uvector<int32_t> deviceOffsets(offsets.size(), gpu::stream(), gpu::memoryResource());
    GG_CUDA_CHECK(cudaMemcpyAsync(deviceOffsets.data(), offsets.data(), offsets.size() * 4, cudaMemcpyHostToDevice,
                                  gpu::stream().get()));
    rmm::device_buffer deviceValues(values.data(), values.size() * sizeof(float), gpu::stream(),
                                    gpu::memoryResource());
    rmm::device_buffer deviceMask = nulls == 0 ? rmm::device_buffer{0, gpu::stream(), gpu::memoryResource()}
                                               : rmm::device_buffer(mask.data(), mask.size() * sizeof(cudf::bitmask_type),
                                                                    gpu::stream(), gpu::memoryResource());
    auto offsetsColumn = std::make_unique<cudf::column>(std::move(deviceOffsets), rmm::device_buffer{}, 0);
    auto child = std::make_unique<cudf::column>(cudf::data_type{cudf::type_id::FLOAT32},
                                                static_cast<cudf::size_type>(values.size()), std::move(deviceValues),
                                                rmm::device_buffer{}, 0);
    auto out = cudf::make_lists_column(n, std::move(offsetsColumn), std::move(child), nulls, std::move(deviceMask));
    gpu::stream().sync(); // the host vectors go out of scope
    return out;
}

} // namespace creekdb::extension
