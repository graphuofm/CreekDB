#pragma once

#include <cstdint>
#include <optional>
#include <string>
#include <vector>

#include "creekdb/types.h"

// Options of COPY FROM / LOAD FROM / COPY TO (guide/07 CY-23, CY-35, CY-36, CY-40). The binder
// turns the option list of the statement into these structs; names follow the Cypher options.
namespace creekdb::storage {

enum class FileFormat : uint8_t { AUTO, CSV, PARQUET, NPY, JSON };

struct CsvOptions {
    // HEADER: nullopt = auto-detect (the first row is a header when one of its fields does not
    // parse as its column's type while the second row's do).
    std::optional<bool> header;
    // DELIM / DELIMITER; nullopt = detect among , | ; TAB from the start of the file (the one
    // that splits every sampled line into the same number of fields, the table's column count
    // when known), ',' when none does.
    std::optional<char> delimiter;
    char quote = '"';       // QUOTE
    bool quoteGiven = false; // the options name a QUOTE: it is not sniffed
    char escape = '\\';     // ESCAPE (inside quotes; a doubled quote is always an escaped quote)
    bool escapeGiven = false; // the options name an ESCAPE: escaping anything else is a row error
    uint64_t skip = 0;      // SKIP: data lines skipped after the header
    bool ignoreErrors = false; // IGNORE_ERRORS: rows that fail to parse are skipped and reported
    // NULL_STRINGS: field texts read as NULL (compared after unquoting). An unquoted empty field
    // is always NULL.
    std::vector<std::string> nullStrings{""};
    // AUTO_DETECT = false: no sniffing: the delimiter is ',' unless given, the first row is data
    // unless HEADER says otherwise, columns without a schema are STRING.
    bool autoDetect = true;
    // SAMPLE_SIZE: rows sniffing looks at.
    uint64_t sampleSize = 1024;
    // LIST_UNBRACED: lists are written a;b;c, with or without brackets.
    bool listUnbraced = false;
    // LIST_BEGIN / LIST_END are fixed to [ ] and STRUCT / MAP to { }.
};

struct ReadOptions {
    // AUTO: by extension (.parquet / .pq, .npy, .json / .jsonl / .ndjson, else CSV; CSV may be
    // .gz or .zst compressed).
    FileFormat format = FileFormat::AUTO;
    // COPY ... BY COLUMN: each file holds one column of the table (NPY).
    bool byColumn = false;
    CsvOptions csv;
    // Bytes read and converted per block: bounds GPU memory for files of any size.
    uint64_t blockBytes = uint64_t{64} << 20;
};

// A row the reader skipped under IGNORE_ERRORS (CY-35, EE-33).
struct CopyWarning {
    std::string file;
    uint64_t line = 0; // 1-based line number in the file
    std::string message;
    std::string record; // the skipped row as text, cut short
};

struct WriteOptions {
    FileFormat format = FileFormat::AUTO;
    // CSV
    bool header = true;
    char delimiter = ',';
    char quote = '"';
    char escape = '"';
    // PARQUET: COMPRESSION = 'snappy' | 'zstd' | 'none'
    std::string compression = "snappy";
};

} // namespace creekdb::storage
