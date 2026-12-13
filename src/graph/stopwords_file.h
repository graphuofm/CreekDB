#pragma once

// The stopwords file of CREATE_FTS_INDEX(..., stopwords := 'file'), read on the host. The parsing
// is what libcudf's read_csv did with header -1 and one STRING column (pinned by fts_test):
//   * rows end at '\n' (a '\r' before it is dropped); empty rows are skipped; a UTF-8 BOM is dropped;
//   * the word is the first ','-separated field; a field that starts with '"' runs to its closing
//     quote (',' and line breaks inside are kept) and, when it also ends with '"', loses the outer
//     quotes and has "" turned into "; a quote inside an unquoted field is an ordinary character;
//   * no trimming, no comments;
//   * an empty field and an unquoted pandas NA word (NA, null, NaN, #N/A, ...) was NULL, which
//     matches no token: such rows are left out.
#include <string>
#include <vector>

namespace creekdb::graph {

std::vector<std::string> parseStopwords(const std::string& text);
// Throws RuntimeException when the file cannot be read.
std::vector<std::string> readStopwordsFile(const std::string& path);

} // namespace creekdb::graph
