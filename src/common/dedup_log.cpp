#include "common/dedup_log.h"

#include <cctype>
#include <cstdio>
#include <cstdlib>
#include <fcntl.h>
#include <map>
#include <mutex>
#include <sys/file.h>
#include <sys/stat.h>
#include <unistd.h>
#include <unordered_set>

namespace creekdb::dedup {

std::string clipped(const std::string& s, size_t limit) {
    if (s.size() <= limit) {
        return s;
    }
    size_t cut = limit;
    while (cut > 0 && (static_cast<unsigned char>(s[cut]) & 0xC0) == 0x80) { // not inside a UTF-8 character
        cut--;
    }
    return s.substr(0, cut) + "...[" + std::to_string(s.size() - cut) + " bytes cut]";
}

std::string shapeOf(const std::string& s) {
    std::string out;
    for (size_t i = 0; i < s.size() && out.size() < 512; i++) {
        const char c = s[i];
        if (c == '\'' || c == '"') {
            out += c;
            for (i++; i < s.size() && s[i] != c; i++) {
                if (s[i] == '\\') {
                    i++;
                }
            }
            out += c;
        } else if (std::isdigit(static_cast<unsigned char>(c))) {
            out += '0';
            while (i + 1 < s.size() && std::isdigit(static_cast<unsigned char>(s[i + 1]))) {
                i++;
            }
        } else if (!std::isspace(static_cast<unsigned char>(c))) {
            out += c;
        }
    }
    return out;
}

uint64_t fnv1a(const std::string& s) {
    uint64_t h = 14695981039346656037ULL;
    for (unsigned char c : s) {
        h = (h ^ c) * 1099511628211ULL;
    }
    return h;
}

void appendJsonString(std::string& out, const std::string& s) {
    out += '"';
    for (unsigned char c : s) {
        switch (c) {
        case '"': out += "\\\""; break;
        case '\\': out += "\\\\"; break;
        case '\n': out += "\\n"; break;
        case '\r': out += "\\r"; break;
        case '\t': out += "\\t"; break;
        default:
            if (c < 0x20) {
                char buf[8];
                std::snprintf(buf, sizeof(buf), "\\u%04x", c);
                out += buf;
            } else {
                out += static_cast<char>(c);
            }
        }
    }
    out += '"';
}

int64_t limitBytes(const char* variable, int64_t fallbackMb) {
    const char* limit = std::getenv(variable);
    // Fractions are allowed (0.01 is about 10 KB), for tests of what happens at the limit.
    const double mb = limit && *limit ? std::strtod(limit, nullptr) : static_cast<double>(fallbackMb);
    return mb <= 0 ? 0 : static_cast<int64_t>(mb * 1048576.0);
}

bool firstTime(const std::string& path, uint64_t id) {
    struct Seen {
        std::unordered_set<uint64_t> ids;
        off_t loaded = 0;
    };
    static std::mutex mutex;
    static std::map<std::string, Seen> files;
    std::lock_guard lock(mutex);
    auto& seen = files[path];
    int fd = open((path + ".seen").c_str(), O_RDWR | O_CREAT | O_APPEND | O_CLOEXEC, 0644);
    if (fd < 0) {
        return true;
    }
    flock(fd, LOCK_EX);
    struct stat file{};
    if (stat(path.c_str(), &file) != 0 || file.st_size == 0) {
        if (ftruncate(fd, 0) != 0) {
            // Not fatal: at worst something stays out of a file that was emptied.
        }
        seen.ids.clear();
        seen.loaded = 0;
    }
    struct stat st{};
    fstat(fd, &st);
    if (st.st_size < seen.loaded) {
        seen.ids.clear();
        seen.loaded = 0;
    }
    uint64_t ids[512];
    while (seen.loaded < st.st_size) {
        auto n = pread(fd, ids, sizeof(ids), seen.loaded);
        if (n < static_cast<ssize_t>(sizeof(uint64_t))) {
            break;
        }
        seen.ids.insert(ids, ids + n / sizeof(uint64_t));
        seen.loaded += n - n % static_cast<ssize_t>(sizeof(uint64_t));
    }
    const bool first = seen.ids.insert(id).second;
    if (first && write(fd, &id, sizeof(id)) == static_cast<ssize_t>(sizeof(id))) {
        seen.loaded += sizeof(id);
    }
    flock(fd, LOCK_UN);
    close(fd);
    return first;
}

void appendLine(const std::string& path, const std::string& line) {
    int fd = open(path.c_str(), O_WRONLY | O_CREAT | O_APPEND | O_CLOEXEC, 0644);
    if (fd < 0) {
        return;
    }
    flock(fd, LOCK_EX);
    const char* p = line.data();
    size_t left = line.size();
    while (left > 0) {
        auto n = write(fd, p, left);
        if (n <= 0) {
            break;
        }
        p += n;
        left -= static_cast<size_t>(n);
    }
    flock(fd, LOCK_UN);
    close(fd);
}

} // namespace creekdb::dedup
