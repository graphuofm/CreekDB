#pragma once

// Fixed string tests that used to be libcudf regular expressions, as plain kernels. Each returns a
// BOOL8 column with the input's nulls. Characters are read the way libcudf's regex engine reads
// them (the lead byte gives the length, no validation), so results match the old patterns.

#include <memory>
#include <string>

#include <cudf/column/column.hpp>
#include <cudf/column/column_view.hpp>

namespace creekdb::storage {

// Whether the row holds any of `bytes` (compared byte by byte, so a delimiter right after an
// invalid UTF-8 lead byte is still seen). Was contains_re("<d>|<q>|<e>|\n|\r") in the CSV writer.
std::unique_ptr<cudf::column> containsAnyByte(const cudf::column_view& strings, const std::string& bytes);

// ^\s*[set]: after leading white space (Unicode, as the regex \s), the first character is one of
// the ASCII characters in `set`.
std::unique_ptr<cudf::column> firstAfterSpaceIn(const cudf::column_view& strings, const std::string& set);

// ^\s*-?[0-9]+-[0-9]+-[0-9]+.*([Zz]|[+-][0-9]+(:[0-9]+)?)\s*$: a date, then anything but a line
// break, ending in Z or a +hh[:mm] offset (the text fixed its own instant).
std::unique_ptr<cudf::column> hasExplicitZone(const cudf::column_view& strings);

} // namespace creekdb::storage
