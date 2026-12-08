#pragma once

#include <cstdint>
#include <string>
#include <string_view>
#include <vector>

#include "creekdb/types.h"
#include "creekdb/value.h"

// Semantic comparison of query results. Values from our engine (typed creekdb::Value) and values
// parsed from text (the Kuzu shell's output, expected rows in test files; untyped) are normalized
// into the same tree, a Cell, and compared by meaning rather than by text:
//   - numbers by value (floats within a tolerance), booleans case-insensitively, dates, timestamps
//     and intervals after parsing;
//   - NULL equals NULL and also the empty text, because Kuzu prints both NULL and '' as nothing;
//   - lists element-wise, structs and maps by field / key; the shell prints strings inside lists
//     unquoted (['a,b'] and ['a', 'b'] look alike) and [NULL] as [], so both are accepted;
//   - a union by its active member, which is what the reference prints;
//   - nodes and relationships by label and properties; internal IDs (_ID, _SRC, _DST) are ignored
//     because they differ between systems.
namespace creekdb::check {

struct Cell {
    enum class Kind : uint8_t { NUL, ATOM, LIST, STRUCT, MAP, NODE, REL };

    Kind kind = Kind::NUL;
    // ATOM from an engine value: its logical type. Parsed from text: ANY.
    TypeID type = TypeID::ANY;
    // ATOM: the printed value. NODE / REL: the label.
    std::string text;
    // The text this cell was parsed from (trimmed); empty for engine values. A STRING atom from the
    // engine is compared against it, so a string that looks like a list still compares as text.
    std::string raw;
    // Parsed from inside a list, struct or map, where the printing trims the spaces around a value.
    bool nested = false;
    // STRUCT / NODE / REL: field names, parallel to children.
    std::vector<std::string> names;
    // LIST: items. STRUCT / NODE / REL: field values. MAP: key, value, key, value, ...
    std::vector<Cell> children;

    static Cell null() { return Cell{}; }
    static Cell atom(std::string text, TypeID type = TypeID::ANY);
};

struct Tolerance {
    double absolute = 1e-6;
    double relative = 1e-6;
    // A string that is the text of a value (CAST(x AS STRING), list_to_string, ...) compares by the
    // value it reads as: "[1, 2]" = "[1,2]", "true" = "True", "4.5" = "4.500000". Output text has no
    // compatibility requirement. Off by default: an ordinary string column compares exactly.
    bool textOfValues = false;
};

// From a value of our engine.
Cell cellFromValue(const Value& value);

// From one value printed by Kuzu (Value::toString style: [1,2], {a: 1}, {k=v}, node {_ID: 0:1,
// _LABEL: L, ...}, rel (0:1)-{_LABEL: R, ...}->(0:2)) or by our Value::toString(). When
// `nullToken` is non-empty, a top-level text equal to it means NULL (our e2e files write NULL).
Cell parseCell(std::string_view text, std::string_view nullToken = {});

bool cellsEqual(const Cell& a, const Cell& b, const Tolerance& tolerance = {});

// A key such that equal cells usually get equal keys (numbers rounded to 5 significant digits,
// NULL and '' merged, booleans lower-cased); used to sort rows before a multiset comparison.
std::string sortKey(const Cell& cell);

// Human-readable form for diffs.
std::string render(const Cell& cell);

// Parsers shared with the comparison (exposed for tests). All return false on malformed text.
bool parseInteger(std::string_view text, __int128& out);
bool parseDouble(std::string_view text, double& out);
bool parseDate(std::string_view text, int64_t& days);
// "2021-01-01 10:00:00[.ffffff][Z|+hh[:mm]|-hh[:mm]]", also with 'T'; the result is UTC micros.
bool parseTimestamp(std::string_view text, int64_t& micros);
// "1 year 2 months 3 days 04:05:06.5", "-4 days -01:00:00", "3 days 2 hours 10 us", "00:00:00".
bool parseInterval(std::string_view text, int64_t& months, int64_t& days, int64_t& micros);

} // namespace creekdb::check
