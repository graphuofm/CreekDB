#pragma once

#include <cstdint>
#include <string>
#include <vector>

#include "parser/ast/node.h"

namespace creekdb::parser {

// A data type as written in DDL, CAST, LOAD WITH HEADERS and CREATE TYPE (guide/07 DT rows,
// guide/10 TT-01). Names are kept as written (case preserved): resolving aliases (INT, REAL,
// BOOLEAN, DURATION, ...) and user-defined types (CREATE TYPE) is the binder's job.
//
//   INT64, STRING, SERIAL, MyType     NAMED  name="INT64"
//   DECIMAL(10, 2)                    NAMED  name="DECIMAL" params={10, 2}
//   PERIOD(DATE)                      NAMED  name="PERIOD" children={DATE}
//   INT64[]                           LIST   children={INT64}
//   INT64[3]                          ARRAY  children={INT64} arraySize=3
//   STRUCT(a INT64, b STRING)         STRUCT fieldNames={a, b} children={INT64, STRING}
//   UNION(a INT64, b STRING)          UNION  fieldNames={a, b} children={INT64, STRING}
//   MAP(STRING, INT64)                MAP    children={STRING, INT64}
struct TypeName {
    enum class Kind : uint8_t { NAMED, LIST, ARRAY, STRUCT, UNION, MAP };

    Kind kind = Kind::NAMED;
    SourcePos pos;
    std::string name;                    // NAMED only
    std::vector<int64_t> params;         // NAMED: integer parameters, e.g. DECIMAL(10, 2)
    std::vector<TypeName> children;      // see the table above
    std::vector<std::string> fieldNames; // STRUCT, UNION: parallel to children
    uint64_t arraySize = 0;              // ARRAY

    // Canonical spelling, e.g. "STRUCT(a INT64, b STRING[])". Type names are upper-cased.
    std::string toString() const;
};

} // namespace creekdb::parser
