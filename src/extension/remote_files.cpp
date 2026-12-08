// See remote_files.h.
#include "extension/remote_files.h"

#include <algorithm>
#include <cctype>
#include <map>
#include <mutex>

#include "creekdb/exception.h"

namespace creekdb::extension {
namespace {

std::mutex mutex;
std::map<std::string, std::shared_ptr<RemoteFileSystem>>& fileSystems() {
    static auto* systems = new std::map<std::string, std::shared_ptr<RemoteFileSystem>>();
    return *systems;
}

std::string schemeOf(const std::string& path) {
    const auto colon = path.find("://");
    if (colon == std::string::npos || colon < 2) {
        return "";
    }
    std::string scheme = path.substr(0, colon);
    for (char& c : scheme) {
        if (!std::isalnum(static_cast<unsigned char>(c)) && c != '+' && c != '-' && c != '.') {
            return "";
        }
        c = static_cast<char>(std::tolower(static_cast<unsigned char>(c)));
    }
    return scheme;
}

std::shared_ptr<RemoteFileSystem> fileSystemFor(const std::string& path) {
    const std::string scheme = schemeOf(path);
    std::lock_guard lock(mutex);
    const auto it = fileSystems().find(scheme);
    if (it == fileSystems().end()) {
        const bool httpfs =
            scheme == "http" || scheme == "https" || scheme == "s3" || scheme == "gs" || scheme == "gcs";
        throw RuntimeException("Cannot read " + displayUrl(path) + ": no loaded extension handles " + scheme +
                               ":// paths." +
                               (httpfs ? " Load the httpfs extension first (LOAD httpfs)." : ""));
    }
    return it->second;
}

} // namespace

void registerRemoteFileSystem(std::shared_ptr<RemoteFileSystem> fs) {
    std::lock_guard lock(mutex);
    for (const auto& s : fs->schemes()) {
        fileSystems()[s] = fs;
    }
}

namespace {
UrlFetcher& urlFetcher() {
    static auto* fetcher = new UrlFetcher();
    return *fetcher;
}
} // namespace

void registerUrlFetcher(UrlFetcher fetcher) {
    std::lock_guard lock(mutex);
    urlFetcher() = std::move(fetcher);
}

void fetchUrl(const std::string& url, const std::string& target) {
    UrlFetcher fetcher;
    {
        std::lock_guard lock(mutex);
        fetcher = urlFetcher();
    }
    if (!fetcher) {
        throw RuntimeException("Cannot download " + displayUrl(url) + ": no loaded extension downloads URLs (LOAD httpfs).");
    }
    fetcher(url, target);
}

bool isRemotePath(const std::string& path) {
    return !schemeOf(path).empty() && schemeOf(path) != "file";
}

std::string localPath(const std::string& path) {
    if (schemeOf(path) == "file") {
        return path.substr(7);
    }
    if (!isRemotePath(path)) {
        return path;
    }
    return fileSystemFor(path)->download(path);
}

std::string displayUrl(const std::string& url) {
    std::string s = url.substr(0, url.find_first_of("?#"));
    const auto scheme = s.find("://");
    if (scheme != std::string::npos) {
        const auto start = scheme + 3;
        const auto end = std::min(s.find('/', start), s.size());
        const auto at = s.rfind('@', end);
        if (at != std::string::npos && at >= start) {
            s.erase(start, at + 1 - start);
        }
    }
    return s;
}

std::vector<std::string> expandPattern(const std::string& pattern) {
    if (!isRemotePath(pattern)) {
        return {pattern};
    }
    if (pattern.find_first_of("*?[") == std::string::npos) {
        return {pattern};
    }
    auto matches = fileSystemFor(pattern)->glob(pattern);
    std::sort(matches.begin(), matches.end());
    if (matches.empty()) {
        throw CopyException("No file found that matches the pattern: " + pattern + ".");
    }
    return matches;
}

void upload(const std::string& localFile, const std::string& url) {
    fileSystemFor(url)->upload(localFile, url);
}

} // namespace creekdb::extension
