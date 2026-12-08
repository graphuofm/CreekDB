#pragma once

#include <string>
#include <string_view>
#include <vector>

namespace creekdb::shell {

// Splits shell input into statements. A statement ends at a ';' that is not inside a string, a
// quoted name or a comment. `statements` holds the complete statements (with their ';');
// `rest` is the unfinished tail, which still needs more input (or is blank).
struct SplitResult {
    std::vector<std::string> statements;
    std::string rest;
};

SplitResult splitStatements(std::string_view text);

// True if the text holds nothing but whitespace, ';' and comments.
bool isBlank(std::string_view text);

} // namespace creekdb::shell
