#pragma once

#include <cstdio>
#include <memory>
#include <string>
#include <vector>

#include <cudf/table/table_view.hpp>

#include "common/cudf_types.h"
#include "storage/copy_options.h"
#include "storage/temp_files.h"

namespace cudf::io {
class chunked_parquet_writer;
}

// COPY TO (OP-29, CY-40, TF-07): query results written to CSV or Parquet. Values are formatted
// (CSV) or encoded and compressed (Parquet) on the GPU by libcudf; the host only writes bytes.
// CSV text of every value is what Value::toString prints (via the expression module's cast to
// STRING); fields holding the delimiter, the quote, the escape or a line break are quoted, quotes
// escaped (doubled by default).
namespace creekdb::json {
class JsonFileWriter;
}

namespace creekdb::storage {

class FileWriter {
public:
    FileWriter(std::string path, std::vector<std::string> names, std::vector<LogicalType> types,
        const WriteOptions& options);
    ~FileWriter();
    FileWriter(const FileWriter&) = delete;
    FileWriter& operator=(const FileWriter&) = delete;

    // Appends the rows of a chunk (columns in the order and types given at construction).
    void write(const Chunk& chunk);
    // Finishes the file (also done by the destructor). Returns rows written.
    uint64_t close();

private:
    std::vector<char> customCsvBytes(const cudf::table_view& text);

    std::string path_;
    std::vector<std::string> names_;
    std::vector<LogicalType> types_;
    WriteOptions options_;
    FileFormat format_;
    std::FILE* csv_ = nullptr;
    bool headerWritten_ = false;
    std::unique_ptr<cudf::io::chunked_parquet_writer> parquet_;
    std::unique_ptr<json::JsonFileWriter> json_;
    std::string remoteUrl_; // a URL: the file is written locally, uploaded when complete
    std::string uploadDirectory_; // F-18: the private (0700) directory the local copy is in; removed with it
    std::unique_ptr<PrivateDirectoryLock> uploadLock_; // flock: not stale for a cleanup while we run
    void removeUploadDirectory();
    uint64_t rows_ = 0;
    bool closed_ = false;
};

// One-shot convenience.
uint64_t writeFile(const std::string& path, const Chunk& chunk, const WriteOptions& options);

} // namespace creekdb::storage
