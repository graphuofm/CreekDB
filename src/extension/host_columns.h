#pragma once

// Moving column values between the GPU and the host, for the parts of extensions that run on the
// host: network calls, external formats parsed by host libraries. Callers record that rows were
// processed on the host (ledger::cpuFallback).

#include <memory>
#include <optional>
#include <string>
#include <vector>

#include <cudf/column/column.hpp>
#include <cudf/column/column_view.hpp>

namespace creekdb::extension {

// A STRING column's values (nullopt for NULL).
std::vector<std::optional<std::string>> stringsToHost(cudf::column_view column);
std::unique_ptr<cudf::column> stringsFromHost(const std::vector<std::optional<std::string>>& rows);
// A LIST(FLOAT) column (cuDF LIST of FLOAT32); nullopt rows are NULL.
std::unique_ptr<cudf::column> floatListsFromHost(const std::vector<std::optional<std::vector<float>>>& rows);

} // namespace creekdb::extension
