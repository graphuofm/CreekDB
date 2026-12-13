#include "graph/stopwords_file.h"

#include <cerrno>
#include <cstring>
#include <fstream>
#include <iterator>

#include <sys/stat.h>

#include "creekdb/exception.h"

namespace creekdb::graph {

namespace {

// libcudf's default NA values: an unquoted field spelled like this was NULL.
bool isNaWord(const std::string& s) {
    static const char* const words[] = {"#N/A", "#N/A N/A", "#NA", "-1.#IND", "-1.#QNAN", "-NaN", "-nan",
        "1.#IND", "1.#QNAN", "<NA>", "N/A", "NA", "NULL", "NaN", "n/a", "nan", "null"};
    for (const char* w : words) {
        if (s == w) {
            return true;
        }
    }
    return false;
}

} // namespace

std::vector<std::string> parseStopwords(const std::string& text) {
    std::vector<std::string> out;
    size_t i = 0;
    const size_t n = text.size();
    if (text.compare(0, 3, "\xEF\xBB\xBF") == 0) {
        i = 3;
    }
    while (i < n) {
        // One row: the first field, then the rest skipped.
        const size_t rowStart = i;
        std::string first;
        bool haveFirst = false, endedAtNewline = false;
        while (true) {
            size_t start = i;
            bool inQuotes = false;
            if (i < n && text[i] == '"') {
                inQuotes = true;
                i++;
            }
            while (i < n) {
                char c = text[i];
                if (start < n && text[start] == '"' && c == '"') {
                    inQuotes = !inQuotes;
                } else if (!inQuotes && (c == ',' || c == '\n')) {
                    break;
                }
                i++;
            }
            bool atNewline = i < n && text[i] == '\n';
            if (!haveFirst) {
                first = text.substr(start, i - start);
                haveFirst = true;
                if (atNewline && !first.empty() && first.back() == '\r') {
                    first.pop_back();
                }
            }
            if (i >= n || atNewline) {
                endedAtNewline = atNewline;
                break;
            }
            i++; // the ','
        }
        if (endedAtNewline) {
            i++;
        }
        size_t rowEnd = endedAtNewline ? i - 1 : i;
        auto rowLength = rowEnd - rowStart;
        if (rowLength == 0 || (rowLength == 1 && text[rowStart] == '\r')) {
            continue; // blank row
        }
        bool quoted = first.size() >= 2 && first.front() == '"' && first.back() == '"';
        if (quoted) {
            std::string inner;
            for (size_t k = 1; k + 1 < first.size(); k++) {
                inner += first[k];
                if (first[k] == '"' && k + 2 < first.size() && first[k + 1] == '"') {
                    k++;
                }
            }
            first = std::move(inner);
        } else if (isNaWord(first)) {
            continue;
        }
        if (first.empty()) {
            continue;
        }
        out.push_back(std::move(first));
    }
    return out;
}

std::vector<std::string> readStopwordsFile(const std::string& path) {
    // A directory opens as a stream and then fails to read; say so up front.
    struct stat st{};
    if (::stat(path.c_str(), &st) == 0 && S_ISDIR(st.st_mode)) {
        throw RuntimeException("Cannot open stopwords file " + path + ": " + std::strerror(EISDIR));
    }
    std::ifstream in(path, std::ios::binary);
    if (!in) {
        throw RuntimeException("Cannot open stopwords file " + path + ": " + std::strerror(errno));
    }
    std::string text((std::istreambuf_iterator<char>(in)), std::istreambuf_iterator<char>());
    if (in.bad()) {
        throw RuntimeException("Cannot read stopwords file " + path + ".");
    }
    return parseStopwords(text);
}

} // namespace creekdb::graph
