#pragma once

// Files named by URL (http://, https://, s3://, gs://, gcs://): a remote file system registered by
// an extension (httpfs) turns them into local files the GPU readers can read.
// Readers call localPath() for every file they open, expandPattern() for COPY / LOAD patterns, and
// writers write to a local file and call upload() when it is complete.

#include <functional>
#include <memory>
#include <string>
#include <vector>

namespace creekdb::extension {

class RemoteFileSystem {
public:
    virtual ~RemoteFileSystem() = default;
    // URL schemes handled, e.g. {"http", "https"}.
    virtual std::vector<std::string> schemes() const = 0;
    // A local file with the URL's content (possibly cached); throws IOException-like errors.
    virtual std::string download(const std::string& url) = 0;
    // URLs matching a pattern with *, ? and [...] in the last path segments (sorted).
    virtual std::vector<std::string> glob(const std::string& pattern) = 0;
    // Stores a local file at the URL.
    virtual void upload(const std::string& localFile, const std::string& url) = 0;
};

void registerRemoteFileSystem(std::shared_ptr<RemoteFileSystem> fs);

// Downloads a URL to a local file as it is (INSTALL from an http(s) repository). httpfs registers it;
// fetchUrl throws when none is registered.
using UrlFetcher = std::function<void(const std::string& url, const std::string& target)>;
void registerUrlFetcher(UrlFetcher fetcher);
void fetchUrl(const std::string& url, const std::string& target);

// "scheme://..." with a scheme of two or more letters (so C:\ and plain paths are local).
bool isRemotePath(const std::string& path);
// The path itself when local; otherwise the file system of its scheme downloads it. Throws
// RuntimeException naming the extension to load when no file system handles the scheme.
std::string localPath(const std::string& path);
// Remote patterns through the file system's glob; local patterns are returned unchanged.
std::vector<std::string> expandPattern(const std::string& pattern);
void upload(const std::string& localFile, const std::string& url);
// A URL as error messages and logs may show it: without userinfo (user:password@), query string
// (presigned signatures) and fragment.
std::string displayUrl(const std::string& url);

} // namespace creekdb::extension
