#pragma once

#include <utility>
#include <vector>

#include "processor/physical_operator.h"
#include "storage/copy_options.h"
#include "storage/file_reader.h"

namespace creekdb::processor {

// COPY / LOAD option list -> reader options (HEADER, DELIM, QUOTE, ESCAPE, SKIP, IGNORE_ERRORS,
// NULL_STRINGS, FILE_FORMAT, AUTO_DETECT, SAMPLE_SIZE; PARALLEL is checked and has no effect: parsing
// is parallel on the GPU, also of quoted newlines; FROM, TO are the caller's).
storage::ReadOptions readOptions(const std::vector<std::pair<std::string, Value>>& options);

// COPY TO option list -> writer options (CY-40): HEADER (default false), DELIM / DELIMITER, QUOTE,
// ESCAPE, COMPRESSION (Parquet), FILE_FORMAT.
storage::WriteOptions fileWriteOptions(const std::vector<std::pair<std::string, Value>>& options);

// CY-23 LOAD FROM: streams the rows of files (CSV / Parquet, parsed on the GPU block by block)
// with the given schema; the output columns take the given names.
class FileScan final : public PhysicalOperator {
public:
    FileScan(std::vector<std::string> files, storage::ReadOptions options, storage::FileSchema schema,
        std::vector<std::string> names);
    ~FileScan() override;
    std::string name() const override { return "FileScan"; }
    std::string details() const override;

protected:
    void openImpl(ExecContext& ctx) override;
    std::optional<Chunk> nextImpl(ExecContext& ctx) override;
    void closeImpl() override;

private:
    std::vector<std::string> files_;
    storage::ReadOptions options_;
    storage::FileSchema fileSchema_;
    size_t file_ = 0;
    std::unique_ptr<storage::FileScanner> scanner_;
};

} // namespace creekdb::processor
