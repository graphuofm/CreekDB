#pragma once

// JSON files (guide/09 XT-42): the reader behind LOAD FROM / COPY FROM a .json file and the
// JSON_SCAN / READ_JSON table functions, and the writer behind COPY TO a .json file. Parsing runs on
// the GPU (libcudf's JSON reader); writing serializes rows with the TO_JSON kernels. The host only
// reads and writes bytes.
//
// A file holds either one JSON array of objects or newline-delimited objects (JSON lines). Each key
// becomes a column, in order of first appearance; a missing key is NULL. Column types follow
// JSON_STRUCTURE: integers get the narrowest type that holds all of the column's values (UINT8 ..
// UINT64, INT8 .. INT64), other numbers DOUBLE, true / false BOOL, strings STRING, arrays LIST,
// objects STRUCT.

#include <cstdint>
#include <cstdio>
#include <string>
#include <vector>

#include "common/cudf_types.h"

namespace creekdb::json {

// .json, .jsonl, .ndjson (case-insensitive).
bool isJsonPath(const std::string& path);

struct JsonSchema {
    std::vector<std::string> names;
    std::vector<LogicalType> types;
};

// Reads the whole file. With a schema, columns are matched to keys by name (case-insensitive),
// missing keys are NULL and values are cast to the schema's types; without one the schema is the
// file's. Throws CopyException for files that are not JSON of that shape.
Chunk readJsonFile(const std::string& path, const JsonSchema* schema = nullptr);
// The names and types readJsonFile would return (it parses the whole file).
JsonSchema sniffJsonFile(const std::string& path);
// SC-03: the same from a sample: of a file of JSON lines, the lines within the first `sampleBytes`
// (parsed on the GPU); an array of objects is read whole.
JsonSchema sniffJsonFile(const std::string& path, uint64_t sampleBytes);

// COPY TO: "[\n" + one object per row, rows separated by ",\n" + "\n]\n", the format of the
// reference implementation. Values are written as TO_JSON writes them.
class JsonFileWriter {
public:
    JsonFileWriter(std::string path, std::vector<std::string> names, std::vector<LogicalType> types);
    ~JsonFileWriter();
    JsonFileWriter(const JsonFileWriter&) = delete;
    JsonFileWriter& operator=(const JsonFileWriter&) = delete;

    void write(const Chunk& chunk);
    // Finishes the file (also done by the destructor). Returns rows written.
    uint64_t close();

private:
    std::string path_;
    std::vector<std::string> names_;
    std::vector<LogicalType> types_;
    std::FILE* file_ = nullptr;
    uint64_t rows_ = 0;
    bool closed_ = false;
};

uint64_t writeJsonFile(const std::string& path, const Chunk& chunk);

} // namespace creekdb::json
