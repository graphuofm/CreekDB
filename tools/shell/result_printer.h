#pragma once

#include <cstdint>
#include <functional>
#include <ostream>
#include <string>
#include <string_view>
#include <vector>

#include "creekdb/creekdb.h"

namespace creekdb::shell {

enum class OutputMode : uint8_t {
    BOX,      // table with box-drawing characters, column names and types (default)
    CSV,      // RFC 4180, header line
    TSV,      // tab-separated, header line; \t \n \\ escaped
    JSON,     // one array of row objects
    JSONL,    // one row object per line
    MARKDOWN, // GitHub-flavoured table
};

// "box", "csv", ... (case-insensitive). Returns false for an unknown name.
bool parseOutputMode(std::string_view name, OutputMode& mode);
const char* outputModeName(OutputMode mode);

struct PrintOptions {
    OutputMode mode = OutputMode::BOX;
    uint64_t maxRows = 0;          // rows printed per result; 0 = all
    size_t maxColumnWidth = 48;    // BOX and MARKDOWN: longer cells are cut with "…"
    bool footer = true;            // BOX and MARKDOWN: "(N rows, M columns)"
    // CSV and TSV: control characters as \xNN (the shell sets it when the output is a terminal; a
    // file gets the bytes as they are). BOX and MARKDOWN always escape them.
    bool escapeControls = false;
    // CSV and TSV: a cell that a spreadsheet would read as a formula (it starts with = + - @, tab or
    // carriage return and is not a number) gets a leading apostrophe.
    bool guardFormulas = false;
};

// What the printer needs from a result; QueryResult adapts to it (see tableOf), tests build their
// own.
struct TableView {
    std::vector<std::string> names;
    std::vector<LogicalType> types;
    uint64_t numRows = 0;
    std::function<Value(uint64_t row, uint64_t column)> value;
};

TableView tableOf(const QueryResult& result);

void printTable(std::ostream& out, const TableView& table, const PrintOptions& options);

// Helpers, exposed for tests.
std::string toJson(const Value& value);
std::string csvField(const std::string& text);
// A-7: C0 controls, DEL and C1 controls (U+0080..U+009F) as \xNN / \u{NN}, so that stored text cannot
// drive the terminal. With keepLayout, newline and tab stay.
std::string escapeControls(std::string_view text, bool keepLayout);
// Columns a UTF-8 string occupies on a terminal (East Asian wide characters count 2).
size_t displayWidth(std::string_view text);

} // namespace creekdb::shell
