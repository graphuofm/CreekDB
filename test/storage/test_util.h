#pragma once

#include <filesystem>
#include <random>
#include <string>
#include <vector>

#include <cudf/concatenate.hpp>
#include <cudf/table/table.hpp>
#include <gtest/gtest.h>

#include "common/gpu.h"
#include "storage/storage_manager.h"
#include "storage/transaction.h"
#include "storage/value_column.h"

namespace creekdb::storage::test {

inline void initGpu() {
    gpu::initialize(0, uint64_t{1} << 30);
}

inline Value i64(int64_t v) {
    return Value(v);
}
inline Value str(const std::string& s) {
    return Value(s);
}

// All live rows of a table: the given columns, as host rows.
inline std::vector<std::vector<Value>> scanAll(const Transaction& txn, table_id_t table,
    const std::vector<property_id_t>& columns) {
    std::vector<std::vector<Value>> rows;
    for (uint32_t s = 0; s < txn.numSegments(table); s++) {
        auto chunk = txn.readSegment(table, s, columns);
        std::vector<std::vector<Value>> cols;
        for (int c = 0; c < chunk.numColumns(); c++) {
            cols.push_back(columnToValues(chunk.table->view().column(c), chunk.types[c]));
        }
        for (cudf::size_type r = 0; r < chunk.numRows(); r++) {
            std::vector<Value> row;
            for (auto& col : cols) {
                row.push_back(col[r]);
            }
            rows.push_back(std::move(row));
        }
    }
    return rows;
}

inline std::vector<Value> columnValues(const cudf::column_view& col, const LogicalType& type) {
    return columnToValues(col, type);
}

inline std::unique_ptr<cudf::column> int64Column(const std::vector<int64_t>& values) {
    std::vector<Value> boxed;
    for (auto v : values) {
        boxed.emplace_back(v);
    }
    return valuesToColumn(boxed, TypeID::INT64);
}

inline std::unique_ptr<cudf::column> stringColumn(const std::vector<std::string>& values) {
    std::vector<Value> boxed;
    for (auto& v : values) {
        boxed.emplace_back(v);
    }
    return valuesToColumn(boxed, TypeID::STRING);
}

// A fresh directory under the build tree, removed at the end of the test.
class TempDir {
public:
    explicit TempDir(const std::string& name) {
        path_ = std::filesystem::temp_directory_path() /
                ("creekdb_storage_" + name + "_" + std::to_string(::getpid()));
        std::filesystem::remove_all(path_);
    }
    ~TempDir() { std::filesystem::remove_all(path_); }
    std::string path() const { return path_.string(); }

private:
    std::filesystem::path path_;
};

} // namespace creekdb::storage::test
