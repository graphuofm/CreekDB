#pragma once

#include <cstdint>
#include <string>

// What the files the engine writes by itself share (the issue ledger, the slow-query log, OPS-04): one
// short JSON line per thing worth reading, fields clipped, each thing written once (its id in
// <file>.seen), and a size limit set by an environment variable. Nothing grows without bound.
namespace creekdb::dedup {

// `s` cut to at most `limit` bytes (not inside a UTF-8 character), with how much was cut.
std::string clipped(const std::string& s, size_t limit);

// Text with numbers, string literals and spaces taken out: one query shape over many parameters.
std::string shapeOf(const std::string& s);

uint64_t fnv1a(const std::string& s);

// Appends `s` as a JSON string literal.
void appendJsonString(std::string& out, const std::string& s);

// The size limit in bytes from an environment variable that holds megabytes (fractions allowed), else
// `fallbackMb`.
int64_t limitBytes(const char* variable, int64_t fallbackMb);

// True the first time any process writes this id next to `path`: the ids of what the file holds sit in
// <path>.seen, 8 bytes each. A missing or empty file starts over (rotation, or someone emptied it).
bool firstTime(const std::string& path, uint64_t id);

// Appends one line under an exclusive lock: many processes may append to one file.
void appendLine(const std::string& path, const std::string& line);

} // namespace creekdb::dedup
