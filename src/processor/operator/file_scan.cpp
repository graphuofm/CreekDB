#include "processor/operator/file_scan.h"

#include <algorithm>
#include <cctype>

#include "creekdb/exception.h"

namespace creekdb::processor {

namespace {
std::string lower(std::string s) {
    std::transform(s.begin(), s.end(), s.begin(), [](unsigned char c) { return std::tolower(c); });
    return s;
}
} // namespace

storage::ReadOptions readOptions(const std::vector<std::pair<std::string, Value>>& options) {
    storage::ReadOptions r;
    auto asChar = [](const Value& v, const char* name) {
        if (v.type().id() != TypeID::STRING || v.str().empty()) {
            throw CopyException(std::string(name) + " must be a one-character string.");
        }
        auto s = v.str();
        if (s == "\\t") {
            return '\t';
        }
        if (s.size() > 2 || (s.size() == 2 && s[0] != '\\')) {
            throw BinderException("Copy csv option value must be a single character with an optional "
                                  "escape character.");
        }
        return s.back();
    };
    auto asBool = [](const Value& v, const char* name) {
        if (v.type().id() == TypeID::BOOL) {
            return v.get<uint8_t>() != 0;
        }
        if (v.type().isInteger()) {
            return v.get<int64_t>() != 0;
        }
        if (v.type().id() == TypeID::STRING) {
            auto s = lower(v.str());
            if (s == "true" || s == "false") {
                return s == "true";
            }
        }
        throw CopyException(std::string(name) + " must be a boolean.");
    };
    for (const auto& [name, v] : options) {
        auto n = lower(name);
        if (n == "header") {
            r.csv.header = asBool(v, "HEADER");
        } else if (n == "delim" || n == "delimiter") {
            r.csv.delimiter = asChar(v, "DELIM");
        } else if (n == "quote") {
            r.csv.quote = asChar(v, "QUOTE");
            r.csv.quoteGiven = true;
        } else if (n == "escape") {
            r.csv.escape = asChar(v, "ESCAPE");
            r.csv.escapeGiven = true;
        } else if (n == "skip") {
            if (!v.type().isInteger()) {
                throw CopyException("SKIP must be an integer.");
            }
            r.csv.skip = static_cast<uint64_t>(v.get<int64_t>());
        } else if (n == "ignore_errors") {
            r.csv.ignoreErrors = asBool(v, "IGNORE_ERRORS");
        } else if (n == "null_strings") {
            r.csv.nullStrings.clear();
            if (v.type().id() == TypeID::LIST) {
                for (const auto& c : v.children()) {
                    r.csv.nullStrings.push_back(c.toString());
                }
            } else {
                r.csv.nullStrings.push_back(v.toString());
            }
        } else if (n == "file_format" || n == "format") {
            auto f = lower(v.toString());
            if (f == "parquet") {
                r.format = storage::FileFormat::PARQUET;
            } else if (f == "csv") {
                r.format = storage::FileFormat::CSV;
            } else if (f == "npy") {
                r.format = storage::FileFormat::NPY;
            } else if (f == "json") {
                r.format = storage::FileFormat::JSON;
            } else {
                throw BinderException("Cannot load from file type " + f + ".");
            }
        } else if (n == "auto_detect") {
            r.csv.autoDetect = asBool(v, "AUTO_DETECT");
        } else if (n == "sample_size") {
            if (!v.type().isInteger() || v.get<int64_t>() <= 0) {
                throw CopyException("SAMPLE_SIZE must be a positive integer.");
            }
            r.csv.sampleSize = static_cast<uint64_t>(v.get<int64_t>());
        } else if (n == "list_unbraced") {
            r.csv.listUnbraced = asBool(v, "LIST_UNBRACED");
        } else if (n == "parallel") {
            asBool(v, "PARALLEL");
        } else if (n == "from" || n == "to") {
            // The caller's.
        } else {
            throw CopyException("Unsupported option " + name + ".");
        }
    }
    return r;
}

storage::WriteOptions fileWriteOptions(const std::vector<std::pair<std::string, Value>>& options) {
    storage::WriteOptions w;
    w.header = false;
    auto asChar = [](const Value& v, const char* name) {
        if (v.type().id() != TypeID::STRING || v.str().empty()) {
            throw CopyException(std::string(name) + " must be a one-character string.");
        }
        return v.str() == "\\t" ? '\t' : v.str()[0];
    };
    for (const auto& [name, v] : options) {
        auto n = lower(name);
        if (n == "header") {
            if (v.type().id() == TypeID::BOOL) {
                w.header = v.get<uint8_t>() != 0;
            } else {
                w.header = lower(v.toString()) == "true";
            }
        } else if (n == "delim" || n == "delimiter") {
            w.delimiter = asChar(v, "DELIM");
        } else if (n == "quote") {
            w.quote = asChar(v, "QUOTE");
        } else if (n == "escape") {
            w.escape = asChar(v, "ESCAPE");
        } else if (n == "compression") {
            if (v.type().id() != TypeID::STRING) {
                throw CopyException("COMPRESSION must be a string.");
            }
            w.compression = v.toString();
        } else if (n == "file_format" || n == "format") {
            auto f = lower(v.toString());
            if (f != "parquet" && f != "csv" && f != "json") {
                throw CopyException("Cannot write the file type " + v.toString() + ".");
            }
            w.format = f == "parquet" ? storage::FileFormat::PARQUET
                       : f == "json"  ? storage::FileFormat::JSON
                                      : storage::FileFormat::CSV;
        } else {
            throw CopyException("Unsupported COPY TO option " + name + ".");
        }
    }
    return w;
}

FileScan::FileScan(std::vector<std::string> files, storage::ReadOptions options,
    storage::FileSchema schema, std::vector<std::string> names)
    : PhysicalOperator(Schema{}, {}), files_(std::move(files)), options_(std::move(options)),
      fileSchema_(std::move(schema)) {
    for (size_t i = 0; i < names.size(); i++) {
        schema_.add(names[i], fileSchema_.types.at(i));
    }
}

FileScan::~FileScan() = default;

std::string FileScan::details() const {
    std::string s;
    for (const auto& f : files_) {
        s += (s.empty() ? "" : ", ") + f;
    }
    return s;
}

void FileScan::openImpl(ExecContext&) {
    file_ = 0;
    scanner_.reset();
}

void FileScan::closeImpl() {
    scanner_.reset();
}

std::optional<Chunk> FileScan::nextImpl(ExecContext& ctx) {
    while (file_ < files_.size()) {
        if (!scanner_) {
            scanner_ = std::make_unique<storage::FileScanner>(files_[file_], options_, &fileSchema_);
        }
        auto block = scanner_->next();
        if (!block) {
            scanner_.reset();
            file_++;
            continue;
        }
        // TF-03: rows skipped under IGNORE_ERRORS, for SHOW_WARNINGS.
        if (ctx.warnings && !block->warnings.empty()) {
            ctx.warnings(block->warnings);
        }
        return output(std::move(block->chunk.table));
    }
    return std::nullopt;
}

} // namespace creekdb::processor
