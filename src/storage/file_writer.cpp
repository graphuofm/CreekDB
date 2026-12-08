#include "storage/file_writer.h"

#include <fcntl.h>
#include <unistd.h>

#include <cerrno>
#include <mutex>
#include <cstring>

#include <cudf/column/column_factories.hpp>
#include <cudf/concatenate.hpp>
#include <cudf/copying.hpp>
#include <cudf/io/csv.hpp>
#include <cudf/io/parquet.hpp>
#include <cudf/scalar/scalar.hpp>
#include <cudf/strings/combine.hpp>
#include <cudf/strings/contains.hpp>
#include <cudf/strings/regex/regex_program.hpp>
#include <cudf/strings/replace.hpp>
#include <cudf/strings/strings_column_view.hpp>

#include "common/gpu.h"
#include "expression/cast.h"
#include "creekdb/exception.h"
#include "storage/file_reader.h"
#include "storage/temp_files.h"
#include "storage/value_column.h"
#include "extension/json/json_file.h"
#include "extension/remote_files.h"

#include <unistd.h>

#include <atomic>
#include <filesystem>

namespace creekdb::storage {

namespace {

cudf::io::compression_type compressionOf(const std::string& name) {
    std::string n;
    for (auto c : name) {
        n += static_cast<char>(std::tolower(static_cast<unsigned char>(c)));
    }
    if (n == "snappy") {
        return cudf::io::compression_type::SNAPPY;
    }
    if (n == "zstd") {
        return cudf::io::compression_type::ZSTD;
    }
    if (n == "none" || n == "uncompressed") {
        return cudf::io::compression_type::NONE;
    }
    if (n == "gzip") {
        return cudf::io::compression_type::GZIP;
    }
    if (n == "lz4") {
        return cudf::io::compression_type::LZ4;
    }
    throw BinderException("Unsupported Parquet compression " + name + ".");
}

} // namespace

FileWriter::FileWriter(std::string path, std::vector<std::string> names,
    std::vector<LogicalType> types, const WriteOptions& options)
    : path_(std::move(path)), names_(std::move(names)), types_(std::move(types)),
      options_(options), format_(formatOf(path_, options.format)) {
    if (format_ == FileFormat::NPY) {
        throw RuntimeException("Exporting query result to the 'npy' file is currently not supported.");
    }
    if (extension::isRemotePath(path_)) {
        remoteUrl_ = path_;
        auto extension = std::filesystem::path(path_).extension().string();
        // F-18, D-20, G-14: the local copy goes in a new 0700 directory (mkdtemp), not under a predictable name in
        // the shared temporary directory; those a crashed process of this user left are removed first.
        auto root = temporaryRoot();
        static std::once_flag stale;
        std::call_once(stale, [&] { removeStaleDirectories(root, "creekdb-upload"); });
        uploadDirectory_ = makePrivateDirectory(root, "creekdb-upload");
        uploadLock_ = std::make_unique<PrivateDirectoryLock>(uploadDirectory_);
        path_ = uploadDirectory_ + "/upload" + extension;
    }
    try {
        if (format_ == FileFormat::JSON) {
            json_ = std::make_unique<json::JsonFileWriter>(path_, names_, types_);
        }
        if (format_ == FileFormat::CSV) {
            if (!uploadDirectory_.empty()) {
                int fd = createPrivateFile(path_);
                csv_ = fd < 0 ? nullptr : ::fdopen(fd, "wb");
                if (fd >= 0 && !csv_) {
                    ::close(fd);
                }
            } else {
                csv_ = std::fopen(path_.c_str(), "wb");
            }
            if (!csv_) {
                throw CopyException("Cannot open file " + path_ + " for writing: " +
                                    std::strerror(errno) + ".");
            }
        }
    } catch (...) {
        removeUploadDirectory();
        throw;
    }
}

FileWriter::~FileWriter() {
    try {
        close();
    } catch (...) {
    }
    if (csv_) {
        std::fclose(csv_);
        csv_ = nullptr;
    }
    json_.reset();
    parquet_.reset();
    removeUploadDirectory();
}

void FileWriter::removeUploadDirectory() {
    if (!uploadDirectory_.empty()) {
        uploadLock_.reset();
        std::error_code ec;
        std::filesystem::remove_all(uploadDirectory_, ec);
        uploadDirectory_.clear();
    }
}

void FileWriter::write(const Chunk& chunk) {
    if (closed_) {
        throw InternalException("FileWriter::write after close");
    }
    if (static_cast<size_t>(chunk.numColumns()) != types_.size()) {
        throw InternalException("FileWriter::write: column count differs");
    }
    auto view = chunk.table->view();
    if (json_) {
        json_->write(chunk);
        rows_ += static_cast<uint64_t>(view.num_rows());
        return;
    }
    if (format_ == FileFormat::PARQUET) {
        if (!parquet_) {
            cudf::io::table_input_metadata meta(view);
            for (size_t i = 0; i < names_.size(); i++) {
                meta.column_metadata[i].set_name(names_[i]);
            }
            auto opts = cudf::io::chunked_parquet_writer_options::builder(
                cudf::io::sink_info{path_})
                            .metadata(meta)
                            .compression(compressionOf(options_.compression))
                            .build();
            parquet_ = std::make_unique<cudf::io::chunked_parquet_writer>(opts, gpu::stream());
        }
        parquet_->write(view);
        rows_ += static_cast<uint64_t>(view.num_rows());
        return;
    }
    // CSV: every column to text on the GPU, then libcudf's writer does the quoting.
    std::vector<std::unique_ptr<cudf::column>> text;
    std::vector<cudf::column_view> views;
    for (size_t i = 0; i < types_.size(); i++) {
        if (types_[i].id() == TypeID::STRING) {
            views.push_back(view.column(static_cast<int>(i)));
        } else {
            text.push_back(castColumn(view.column(static_cast<int>(i)), types_[i], TypeID::STRING));
            views.push_back(text.back()->view());
        }
    }
    std::vector<char> buffer;
    if (options_.quote != '"' || options_.escape != options_.quote) {
        // libcudf's writer only knows the doubled '"': quote and escape here (CY-40).
        buffer = customCsvBytes(cudf::table_view(views));
    } else {
        auto opts = cudf::io::csv_writer_options::builder(cudf::io::sink_info{&buffer},
            cudf::table_view(views))
                        .names(names_)
                        .include_header(options_.header && !headerWritten_)
                        .na_rep("")
                        .inter_column_delimiter(options_.delimiter)
                        .line_terminator("\n")
                        .build();
        if (view.num_rows() > 0 || (options_.header && !headerWritten_)) {
            cudf::io::write_csv(opts, gpu::stream());
        }
    }
    headerWritten_ = true;
    if (!buffer.empty() && std::fwrite(buffer.data(), 1, buffer.size(), csv_) != buffer.size()) {
        throw CopyException("Cannot write file " + path_ + ".");
    }
    rows_ += static_cast<uint64_t>(view.num_rows());
}

// The rows as CSV text with QUOTE and ESCAPE from the options: on the GPU, every field that holds a
// delimiter, quote, escape or newline is quoted with its quotes and escapes escaped.
std::vector<char> FileWriter::customCsvBytes(const cudf::table_view& text) {
    const std::string quote(1, options_.quote), escape(1, options_.escape), delimiter(1, options_.delimiter);
    auto regexEscape = [](char c) {
        std::string out;
        if (std::string("\\^$.|?*+()[]{}").find(c) != std::string::npos) {
            out += '\\';
        }
        out += c;
        return out;
    };
    std::string special = regexEscape(options_.delimiter) + "|" + regexEscape(options_.quote) + "|" +
                          regexEscape(options_.escape) + "|\\n|\\r";
    auto program = cudf::strings::regex_program::create(special);
    std::vector<std::unique_ptr<cudf::column>> fields;
    std::vector<cudf::column_view> views;
    cudf::string_scalar quoteScalar(quote, true, gpu::stream()), emptyScalar("", true, gpu::stream());
    for (cudf::size_type c = 0; c < text.num_columns(); c++) {
        auto column = text.column(c);
        if (column.size() == 0) {
            views.push_back(column);
            continue;
        }
        cudf::strings_column_view strings(column);
        auto needsQuote = cudf::strings::contains_re(strings, *program, gpu::stream());
        // The escape first, then the quote, so the added escapes are not escaped again.
        cudf::string_scalar escapeScalar(escape, true, gpu::stream()), escaped(escape + escape, true, gpu::stream()),
            quoteTarget(quote, true, gpu::stream()), quoteEscaped(escape + quote, true, gpu::stream());
        auto body = options_.escape == options_.quote
                        ? std::make_unique<cudf::column>(column, gpu::stream())
                        : cudf::strings::replace(strings, escapeScalar, escaped, -1, gpu::stream());
        body = cudf::strings::replace(cudf::strings_column_view(body->view()), quoteTarget, quoteEscaped, -1, gpu::stream());
        auto wrapped = cudf::strings::concatenate(
            cudf::table_view({cudf::make_column_from_scalar(quoteScalar, column.size(), gpu::stream())->view(), body->view(),
                cudf::make_column_from_scalar(quoteScalar, column.size(), gpu::stream())->view()}),
            emptyScalar, cudf::string_scalar("", false, gpu::stream()), cudf::strings::separator_on_nulls::YES, gpu::stream());
        auto picked = cudf::copy_if_else(wrapped->view(), column, needsQuote->view(), gpu::stream());
        fields.push_back(std::move(picked));
        views.push_back(fields.back()->view());
    }
    std::string out;
    if (options_.header && !headerWritten_) {
        for (size_t i = 0; i < names_.size(); i++) {
            out += (i ? delimiter : "") + names_[i];
        }
        out += "\n";
    }
    if (text.num_rows() > 0) {
        cudf::string_scalar sep(delimiter, true, gpu::stream()), na("", true, gpu::stream());
        auto rows = cudf::strings::concatenate(cudf::table_view(views), sep, na,
            cudf::strings::separator_on_nulls::YES, gpu::stream());
        cudf::string_scalar newline("\n", true, gpu::stream());
        auto joined = cudf::strings::join_strings(cudf::strings_column_view(rows->view()), newline, na, gpu::stream());
        auto scalar = cudf::get_element(joined->view(), 0, gpu::stream());
        out += static_cast<cudf::string_scalar&>(*scalar).to_string(gpu::stream());
        out += "\n";
    }
    return std::vector<char>(out.begin(), out.end());
}

uint64_t FileWriter::close() {
    if (closed_) {
        return rows_;
    }
    closed_ = true;
    if (json_) {
        json_->close();
    } else if (format_ == FileFormat::PARQUET) {
        if (!parquet_) {
            // No rows: an empty file with the schema.
            std::vector<std::unique_ptr<cudf::column>> empty;
            for (auto& t : types_) {
                empty.push_back(valuesToColumn({}, t));
            }
            Chunk chunk;
            chunk.table = std::make_unique<cudf::table>(std::move(empty));
            chunk.names = names_;
            chunk.types = types_;
            closed_ = false;
            write(chunk);
            closed_ = true;
        }
        parquet_->close();
        parquet_.reset();
    } else if (csv_) {
        if (options_.header && !headerWritten_) {
            std::string line;
            for (size_t i = 0; i < names_.size(); i++) {
                line += (i ? std::string(1, options_.delimiter) : "") + names_[i];
            }
            line += "\n";
            std::fwrite(line.data(), 1, line.size(), csv_);
        }
        std::fclose(csv_);
        csv_ = nullptr;
    }
    if (!remoteUrl_.empty()) {
        try {
            extension::upload(path_, remoteUrl_);
        } catch (...) {
            removeUploadDirectory();
            throw;
        }
        removeUploadDirectory();
    }
    return rows_;
}

uint64_t writeFile(const std::string& path, const Chunk& chunk, const WriteOptions& options) {
    FileWriter writer(path, chunk.names, chunk.types, options);
    writer.write(chunk);
    return writer.close();
}

} // namespace creekdb::storage
