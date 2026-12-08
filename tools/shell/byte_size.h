#pragma once

#include <cstdint>
#include <string_view>

namespace creekdb::shell {

// "1GiB", "512M", "1000000" -> bytes (K, M, G, T, with or without "iB" / "B", are powers of 1024).
// Returns false if the text is not a size.
bool parseByteSize(std::string_view text, uint64_t& bytes);

} // namespace creekdb::shell
