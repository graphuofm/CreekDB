#pragma once

// A small host-side JSON DOM for the JSON functions that have no GPU kernel yet (JSON_CONTAINS,
// JSON_STRUCTURE, JSON_MERGE_PATCH; their use is recorded in the issue ledger). It parses and
// writes JSON the same way the GPU functions do (see json_device.cuh).

#include <cstdint>
#include <memory>
#include <optional>
#include <string>
#include <string_view>
#include <utility>
#include <vector>

namespace creekdb::json {

struct Node {
    enum class Kind { NULL_VALUE, BOOLEAN, INTEGER, UNSIGNED, DOUBLE, STRING, ARRAY, OBJECT };
    Kind kind = Kind::NULL_VALUE;
    bool boolean = false;
    int64_t integer = 0;
    uint64_t unsignedValue = 0;
    double number = 0;
    std::string text;                                  // STRING
    std::vector<Node> elements;                        // ARRAY
    std::vector<std::pair<std::string, Node>> members; // OBJECT, in input order
};

// nullopt if the text is not one JSON value.
std::optional<Node> parse(std::string_view text);
std::string write(const Node& node);

} // namespace creekdb::json
