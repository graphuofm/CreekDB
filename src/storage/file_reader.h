#pragma once

#include <memory>
#include <optional>
#include <string>
#include <vector>

#include <cudf/column/column.hpp>
#include <cudf/column/column_view.hpp>

#include "common/cudf_types.h"
#include "storage/copy_options.h"

// Reading CSV and Parquet files into GPU columns: the source of COPY FROM (OP-28) and the LOAD
// FROM / READ_CSV / READ_PARQUET table functions (OP-22b, OP-22c, CY-23, TF-06). The file bytes
// are copied to the GPU once; splitting, unquoting and type conversion all run there.
namespace creekdb::storage {

struct FileSchema {
    std::vector<std::string> names;
    std::vector<LogicalType> types;
};

struct FileReadResult {
    Chunk chunk; // one column per schema column, of the schema's types
    std::vector<CopyWarning> warnings;
    uint64_t rowsSkipped = 0; // rows dropped because of errors (IGNORE_ERRORS)
};

// Reads a whole file. With a schema, the file must have that many columns and every value is
// converted to its column's type: a bad row raises CopyException ("Error in file F on line L:
// ...") unless options.csv.ignoreErrors, which drops it and reports a warning. Without a schema the
// column names come from the header (or column0, column1, ...) and the types are sniffed.
FileReadResult readFile(const std::string& path, const ReadOptions& options,
    const FileSchema* schema);

// Reads a file block by block, so files larger than GPU memory stream through (GM-09): CSV in
// blocks of about `blockBytes` (a row cut by the block end moves to the next block), Parquet in
// chunks of about that many bytes (libcudf's chunked reader). Each block is converted like
// readFile does; warnings carry the line numbers within the whole file.
class FileScanner {
public:
    FileScanner(std::string path, ReadOptions options, const FileSchema* schema,
        uint64_t blockBytes = uint64_t{64} << 20);
    ~FileScanner();
    // The next block of rows (possibly empty); nullopt after the last one.
    std::optional<FileReadResult> next();
    // The schema (given, or sniffed from the first block); null before the first block of a
    // schema-less CSV.
    const FileSchema* schema() const;

private:
    struct Impl;
    std::unique_ptr<Impl> impl_;
};

// Names and types of a file's columns without reading all of it (LOAD FROM ... RETURN *).
FileSchema sniffFile(const std::string& path, const ReadOptions& options);

// File names matching a COPY / LOAD pattern (*, ?, [abc], [a-z]), sorted; the pattern itself when
// it has no wildcard. Throws CopyException when nothing matches.
std::vector<std::string> expandFilePattern(const std::string& pattern);

FileFormat formatOf(const std::string& path, FileFormat requested);

// Converts a column to `type` on the GPU: strings are parsed (text_parse.h), other layouts cast.
// Rows that do not convert become NULL and are flagged in `errors` (BOOL8) when given.
std::unique_ptr<cudf::column> convertColumn(const cudf::column_view& column,
    const LogicalType& type, std::unique_ptr<cudf::column>* errors = nullptr);

} // namespace creekdb::storage
