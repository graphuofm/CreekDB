#pragma once

#include <cstdint>
#include <cstring>
#include <string>
#include <string_view>
#include <type_traits>
#include <vector>

#include "creekdb/exception.h"
#include "creekdb/types.h"
#include "creekdb/value.h"

namespace creekdb::catalog {

// Little-endian binary encoding used by the catalog file, the manifest and WAL records. Host only.
class BinaryWriter {
public:
    template<typename T>
    void write(const T& v) {
        static_assert(std::is_trivially_copyable_v<T>);
        auto p = reinterpret_cast<const char*>(&v);
        buffer_.insert(buffer_.end(), p, p + sizeof(T));
    }
    void writeBytes(const void* data, size_t size) {
        auto p = static_cast<const char*>(data);
        buffer_.insert(buffer_.end(), p, p + size);
    }
    void writeString(std::string_view s) {
        write<uint64_t>(s.size());
        writeBytes(s.data(), s.size());
    }
    void writeType(const LogicalType& type);
    void writeValue(const Value& value);

    std::vector<char>& buffer() { return buffer_; }
    const std::vector<char>& buffer() const { return buffer_; }

private:
    std::vector<char> buffer_;
};

class BinaryReader {
public:
    BinaryReader(const char* data, size_t size) : data_(data), size_(size) {}
    explicit BinaryReader(const std::vector<char>& buffer) : BinaryReader(buffer.data(), buffer.size()) {}

    template<typename T>
    T read() {
        static_assert(std::is_trivially_copyable_v<T>);
        T v;
        readBytes(&v, sizeof(T));
        return v;
    }
    // D-6: `pos_ + size > size_` wrapped for a length near 2^64 and let the read through.
    void readBytes(void* out, size_t size) {
        if (size > size_ - pos_) {
            throw StorageException("Corrupted file: unexpected end of data.");
        }
        std::memcpy(out, data_ + pos_, size);
        pos_ += size;
    }
    const char* skip(size_t size) {
        if (size > size_ - pos_) {
            throw StorageException("Corrupted file: unexpected end of data.");
        }
        auto p = data_ + pos_;
        pos_ += size;
        return p;
    }
    std::string readString() {
        auto n = read<uint64_t>();
        auto p = skip(n);
        return std::string(p, n);
    }
    LogicalType readType();
    Value readValue();

    bool atEnd() const { return pos_ >= size_; }
    size_t position() const { return pos_; }

private:
    const char* data_;
    size_t size_;
    size_t pos_ = 0;
    // D-13: nesting of the type or value being read; a file cannot make the reader overflow the stack.
    int depth_ = 0;
};

// CRC-32C (Castagnoli) of a byte range; used for WAL records and file trailers.
uint32_t crc32c(const void* data, size_t size, uint32_t seed = 0);

} // namespace creekdb::catalog
