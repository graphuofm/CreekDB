// The httpfs extension (guide/09 XT-60): http(s)://, s3:// and gs:// / gcs:// files for the readers
// and writers (extension/remote_files.h). Files are downloaded once into a local cache
// ($CREEKDB_HTTPFS_CACHE_DIR, default ~/.creekdb/httpfs_cache) and revalidated with HEAD (ETag,
// Last-Modified, size) on later reads; the GPU readers then read the local copy.
//
// S3 (and S3-compatible stores) and GCS (HMAC interoperability keys) requests are signed with AWS
// signature version 4 by libcurl. Settings come from the environment, as in the reference:
//   S3_ACCESS_KEY_ID, S3_SECRET_ACCESS_KEY, S3_SESSION_TOKEN, S3_REGION (us-east-1),
//   S3_ENDPOINT (s3.<region>.amazonaws.com; may carry http:// for local stores),
//   S3_URL_STYLE (vhost | path; vhost by default),
//   GCS_ACCESS_KEY_ID, GCS_SECRET_ACCESS_KEY, GCS_ENDPOINT (storage.googleapis.com).
// Patterns (*, ?, [...]) in s3 / gcs paths are matched against ListObjectsV2 listings.
//
// The cache is bounded: CREEKDB_HTTPFS_CACHE_MAX_MB (4096 by default; 0 = no limit) is enforced after
// every download by removing the least recently used files, except those used in the last ten
// minutes. Presigned URLs are cached by their object, without the X-Amz-* / X-Goog-* parameters.
// Transfers stall out after 60 s without data and end after CREEKDB_HTTPFS_TIMEOUT_S (3600 by default).
#include <curl/curl.h>
#include <fnmatch.h>

#include <algorithm>
#include <cctype>
#include <chrono>
#include <cstdio>
#include <cstring>
#include <cstdlib>
#include <filesystem>
#include <fstream>
#include <functional>
#include <map>
#include <memory>
#include <mutex>
#include <sstream>

#include "extension/curl_init.h"
#include "extension/extension.h"
#include "extension/remote_files.h"
#include "creekdb/exception.h"

namespace creekdb::extension {
namespace {

namespace fs = std::filesystem;

std::string env(const char* name, const std::string& fallback = "") {
    const char* v = std::getenv(name);
    return v && *v ? v : fallback;
}

long envSeconds(const char* name, long fallback) {
    const std::string v = env(name);
    if (v.empty()) {
        return fallback;
    }
    const long n = std::strtol(v.c_str(), nullptr, 10);
    return n > 0 ? n : fallback;
}

// The cache key of a URL: without the parameters of a presigned request (X-Amz-*, X-Goog-*,
// Signature, Expires, AWSAccessKeyId), which differ on every query for the same object.
std::string cacheKeyOf(const std::string& url) {
    const auto q = url.find('?');
    if (q == std::string::npos) {
        return url;
    }
    std::string out = url.substr(0, q);
    std::string kept;
    std::istringstream params(url.substr(q + 1));
    std::string param;
    while (std::getline(params, param, '&')) {
        std::string name = param.substr(0, param.find('='));
        for (char& c : name) {
            c = static_cast<char>(std::tolower(static_cast<unsigned char>(c)));
        }
        if (name.rfind("x-amz-", 0) == 0 || name.rfind("x-goog-", 0) == 0 || name == "signature" ||
            name == "expires" || name == "awsaccesskeyid") {
            continue;
        }
        kept += (kept.empty() ? "?" : "&") + param;
    }
    return out + kept;
}

// Past CREEKDB_HTTPFS_CACHE_MAX_MB, the least recently used files of the cache go (their .meta is
// rewritten on every use), except `keep` and files used in the last ten minutes: a reader may
// still be opening them.
void evictOldEntries(const fs::path& dir, const fs::path& keep) {
    const std::string configured = env("CREEKDB_HTTPFS_CACHE_MAX_MB");
    const long limitMb = configured.empty() ? 4096 : std::strtol(configured.c_str(), nullptr, 10);
    if (limitMb <= 0) {
        return; // 0: no limit
    }
    const auto limit = static_cast<uintmax_t>(limitMb) << 20;
    struct Entry {
        fs::path file;
        fs::file_time_type used;
        uintmax_t size;
    };
    std::vector<Entry> entries;
    uintmax_t total = 0;
    std::error_code ec;
    for (const auto& e : fs::directory_iterator(dir, ec)) {
        const std::string name = e.path().filename().string();
        if (!e.is_regular_file(ec) || name.size() < 5 || name.compare(name.size() - 5, 5, ".meta") == 0 ||
            name.compare(name.size() - 5, 5, ".part") == 0) {
            continue;
        }
        const fs::path meta(e.path().string() + ".meta");
        const auto used = fs::exists(meta, ec) ? fs::last_write_time(meta, ec) : fs::last_write_time(e.path(), ec);
        const auto size = e.file_size(ec);
        entries.push_back({e.path(), used, size});
        total += size;
    }
    if (total <= limit) {
        return;
    }
    std::sort(entries.begin(), entries.end(), [](const Entry& a, const Entry& b) { return a.used < b.used; });
    const auto cutoff = fs::file_time_type::clock::now() - std::chrono::minutes(10);
    for (const auto& e : entries) {
        if (total <= limit) {
            break;
        }
        if (e.file == keep || e.used > cutoff) {
            continue;
        }
        fs::remove(e.file, ec);
        fs::remove(fs::path(e.file.string() + ".meta"), ec);
        total -= e.size;
    }
}

std::string percentEncode(const std::string& s, bool keepSlash) {
    static const char* hex = "0123456789ABCDEF";
    std::string out;
    for (unsigned char c : s) {
        if (std::isalnum(c) || c == '-' || c == '_' || c == '.' || c == '~' || (keepSlash && c == '/')) {
            out += static_cast<char>(c);
        } else {
            out += '%';
            out += hex[c >> 4];
            out += hex[c & 15];
        }
    }
    return out;
}

std::string xmlDecode(std::string s) {
    const std::pair<const char*, const char*> entities[] = {
        {"&lt;", "<"}, {"&gt;", ">"}, {"&quot;", "\""}, {"&apos;", "'"}, {"&amp;", "&"}};
    for (const auto& [from, to] : entities) {
        for (size_t p = s.find(from); p != std::string::npos; p = s.find(from, p + 1)) {
            s.replace(p, std::strlen(from), to);
        }
    }
    return s;
}

// A request target: the HTTP URL plus how to sign it.
struct Target {
    std::string url;
    std::string sigv4; // "aws:amz:<region>:s3" or empty
    std::string userpwd;
    std::vector<std::string> headers;
};

struct ObjectStore {
    std::string scheme; // s3, gs
    std::string accessKey, secretKey, sessionToken, region, endpoint, urlStyle;
};

ObjectStore storeFor(const std::string& scheme) {
    ObjectStore s;
    if (scheme == "s3") {
        s.scheme = "s3";
        s.accessKey = env("S3_ACCESS_KEY_ID");
        s.secretKey = env("S3_SECRET_ACCESS_KEY");
        s.sessionToken = env("S3_SESSION_TOKEN");
        s.region = env("S3_REGION", "us-east-1");
        s.endpoint = env("S3_ENDPOINT", "s3." + s.region + ".amazonaws.com");
        s.urlStyle = env("S3_URL_STYLE", "vhost");
    } else {
        s.scheme = "gs";
        s.accessKey = env("GCS_ACCESS_KEY_ID");
        s.secretKey = env("GCS_SECRET_ACCESS_KEY");
        s.region = "auto";
        s.endpoint = env("GCS_ENDPOINT", "storage.googleapis.com");
        s.urlStyle = "path";
    }
    return s;
}

// s3://bucket/key -> (bucket, key)
std::pair<std::string, std::string> splitBucket(const std::string& url) {
    const auto start = url.find("://") + 3;
    const auto slash = url.find('/', start);
    if (slash == std::string::npos) {
        return {url.substr(start), ""};
    }
    return {url.substr(start, slash - start), url.substr(slash + 1)};
}

Target objectTarget(const ObjectStore& store, const std::string& bucket, const std::string& keyAndQuery) {
    std::string scheme = "https://";
    std::string host = store.endpoint;
    if (host.rfind("http://", 0) == 0 || host.rfind("https://", 0) == 0) {
        const auto p = host.find("://") + 3;
        scheme = host.substr(0, p);
        host = host.substr(p);
    }
    while (!host.empty() && host.back() == '/') {
        host.pop_back();
    }
    Target t;
    const std::string rest = !keyAndQuery.empty() && keyAndQuery[0] == '?' ? keyAndQuery : "/" + keyAndQuery;
    t.url = store.urlStyle == "path" ? scheme + host + "/" + bucket + rest : scheme + bucket + "." + host + rest;
    if (!store.accessKey.empty()) {
        t.sigv4 = "aws:amz:" + store.region + ":s3";
        t.userpwd = store.accessKey + ":" + store.secretKey;
        if (!store.sessionToken.empty()) {
            t.headers.push_back("x-amz-security-token: " + store.sessionToken);
        }
    }
    return t;
}

Target targetFor(const std::string& url) {
    const std::string scheme = url.substr(0, url.find("://"));
    if (scheme == "http" || scheme == "https") {
        return Target{url, "", "", {}};
    }
    const auto [bucket, key] = splitBucket(url);
    return objectTarget(storeFor(scheme == "s3" ? "s3" : "gs"), bucket, percentEncode(key, true));
}

size_t toString(char* data, size_t size, size_t count, void* out) {
    static_cast<std::string*>(out)->append(data, size * count);
    return size * count;
}

size_t toFile(char* data, size_t size, size_t count, void* out) {
    return std::fwrite(data, size, count, static_cast<std::FILE*>(out)) * size;
}

size_t headerLine(char* data, size_t size, size_t count, void* out) {
    std::string line(data, size * count);
    auto* headers = static_cast<std::map<std::string, std::string>*>(out);
    const auto colon = line.find(':');
    if (colon != std::string::npos) {
        std::string name = line.substr(0, colon);
        for (char& c : name) {
            c = static_cast<char>(std::tolower(static_cast<unsigned char>(c)));
        }
        std::string value = line.substr(colon + 1);
        value.erase(0, value.find_first_not_of(' '));
        while (!value.empty() && (value.back() == '\r' || value.back() == '\n')) {
            value.pop_back();
        }
        (*headers)[name] = value;
    }
    return size * count;
}

struct Response {
    long status = 0;
    std::string body;
    std::map<std::string, std::string> headers;
};

// method: GET (to `file` when given, else to the body), HEAD, PUT (from `file`).
Response perform(const std::string& method, const Target& t, std::FILE* file = nullptr, curl_off_t uploadSize = 0) {
    CURL* curl = curl_easy_init();
    if (!curl) {
        throw RuntimeException("httpfs: cannot start an HTTP request.");
    }
    curl_slist* list = nullptr;
    for (const auto& h : t.headers) {
        list = curl_slist_append(list, h.c_str());
    }
    Response r;
    char error[CURL_ERROR_SIZE] = {0};
    curl_easy_setopt(curl, CURLOPT_URL, t.url.c_str());
    curl_easy_setopt(curl, CURLOPT_HTTPHEADER, list);
    curl_easy_setopt(curl, CURLOPT_ERRORBUFFER, error);
    curl_easy_setopt(curl, CURLOPT_FOLLOWLOCATION, 1L);
    curl_easy_setopt(curl, CURLOPT_MAXREDIRS, 10L);
    curl_easy_setopt(curl, CURLOPT_REDIR_PROTOCOLS_STR, "http,https"); // no downgrade to file:// or ftp://
    curl_easy_setopt(curl, CURLOPT_CONNECTTIMEOUT, 30L);
    curl_easy_setopt(curl, CURLOPT_TIMEOUT, envSeconds("CREEKDB_HTTPFS_TIMEOUT_S", 3600));
    curl_easy_setopt(curl, CURLOPT_LOW_SPEED_LIMIT, 1L); // a server that stops sending does not hang the query
    curl_easy_setopt(curl, CURLOPT_LOW_SPEED_TIME, 60L);
    curl_easy_setopt(curl, CURLOPT_NOSIGNAL, 1L);
    curl_easy_setopt(curl, CURLOPT_HEADERFUNCTION, &headerLine);
    curl_easy_setopt(curl, CURLOPT_HEADERDATA, &r.headers);
    if (!t.sigv4.empty()) {
        curl_easy_setopt(curl, CURLOPT_AWS_SIGV4, t.sigv4.c_str());
        curl_easy_setopt(curl, CURLOPT_USERPWD, t.userpwd.c_str());
    }
    if (method == "HEAD") {
        curl_easy_setopt(curl, CURLOPT_NOBODY, 1L);
    } else if (method == "PUT") {
        curl_easy_setopt(curl, CURLOPT_UPLOAD, 1L);
        curl_easy_setopt(curl, CURLOPT_READDATA, file);
        curl_easy_setopt(curl, CURLOPT_INFILESIZE_LARGE, uploadSize);
        curl_easy_setopt(curl, CURLOPT_WRITEFUNCTION, &toString);
        curl_easy_setopt(curl, CURLOPT_WRITEDATA, &r.body);
    } else if (file) {
        curl_easy_setopt(curl, CURLOPT_WRITEFUNCTION, &toFile);
        curl_easy_setopt(curl, CURLOPT_WRITEDATA, file);
    } else {
        curl_easy_setopt(curl, CURLOPT_WRITEFUNCTION, &toString);
        curl_easy_setopt(curl, CURLOPT_WRITEDATA, &r.body);
    }
    const CURLcode code = curl_easy_perform(curl);
    curl_easy_getinfo(curl, CURLINFO_RESPONSE_CODE, &r.status);
    curl_slist_free_all(list);
    curl_easy_cleanup(curl);
    if (code != CURLE_OK) {
        throw RuntimeException("httpfs: " + method + " " + displayUrl(t.url) + " failed: " +
                               (error[0] ? error : curl_easy_strerror(code)));
    }
    return r;
}

std::string validator(const Response& head) {
    std::string v;
    for (const char* h : {"etag", "last-modified", "content-length"}) {
        if (auto it = head.headers.find(h); it != head.headers.end()) {
            v += std::string(h) + ": " + it->second + "\n";
        }
    }
    return v;
}

class HttpFileSystem final : public RemoteFileSystem {
public:
    std::vector<std::string> schemes() const override { return {"http", "https", "s3", "gs", "gcs"}; }

    std::string download(const std::string& url) override {
        const fs::path dir = env("CREEKDB_HTTPFS_CACHE_DIR", env("HOME", ".") + "/.creekdb/httpfs_cache");
        fs::create_directories(dir);
        // The cached file keeps the URL's file name (readers pick the format by extension).
        std::string name = url.substr(url.find_last_of('/') + 1);
        name = name.substr(0, name.find('?'));
        std::ostringstream key;
        key << std::hex << std::hash<std::string>{}(cacheKeyOf(url));
        const fs::path local = dir / (key.str() + "_" + (name.empty() ? std::string("file") : name));
        const fs::path meta = fs::path(local.string() + ".meta");
        // One transfer per cache entry at a time; a slow server holds up nobody else.
        std::shared_ptr<std::mutex> entryMutex;
        {
            std::lock_guard lock(mutex_);
            auto& m = entries_[local.string()];
            if (!m) {
                m = std::make_shared<std::mutex>();
            }
            entryMutex = m;
        }
        std::lock_guard entryLock(*entryMutex);
        const Target target = targetFor(url);
        const Response head = perform("HEAD", target);
        const std::string current = head.status == 200 ? validator(head) : "";
        if (!current.empty() && fs::exists(local) && fs::exists(meta)) {
            std::ifstream in(meta);
            const std::string stored((std::istreambuf_iterator<char>(in)), std::istreambuf_iterator<char>());
            if (stored == current) {
                in.close();
                std::ofstream(meta, std::ios::trunc) << current; // used now: last out of the cache
                return local.string();
            }
        }
        const fs::path partial = fs::path(local.string() + ".part");
        std::FILE* file = std::fopen(partial.c_str(), "wb");
        if (!file) {
            throw RuntimeException("httpfs: cannot write the cache file " + partial.string() + ".");
        }
        Response r;
        try {
            r = perform("GET", target, file);
        } catch (...) {
            std::fclose(file);
            fs::remove(partial);
            throw;
        }
        std::fclose(file);
        if (r.status != 200) {
            fs::remove(partial);
            throw RuntimeException("httpfs: cannot read " + displayUrl(url) + ": HTTP " + std::to_string(r.status) + ".");
        }
        fs::rename(partial, local);
        std::ofstream(meta, std::ios::trunc) << current;
        evictOldEntries(dir, local);
        return local.string();
    }

    std::vector<std::string> glob(const std::string& pattern) override {
        const std::string scheme = pattern.substr(0, pattern.find("://"));
        if (scheme == "http" || scheme == "https") {
            throw RuntimeException("httpfs: patterns are not supported for " + scheme + ":// paths.");
        }
        const auto [bucket, keyPattern] = splitBucket(pattern);
        const std::string prefix = keyPattern.substr(0, keyPattern.find_first_of("*?["));
        const ObjectStore store = storeFor(scheme == "s3" ? "s3" : "gs");
        std::vector<std::string> out;
        std::string token;
        do {
            std::string query = "?list-type=2&prefix=" + percentEncode(prefix, false);
            if (!token.empty()) {
                query += "&continuation-token=" + percentEncode(token, false);
            }
            const Response r = perform("GET", objectTarget(store, bucket, query));
            if (r.status != 200) {
                throw RuntimeException("httpfs: cannot list " + displayUrl(pattern) + ": HTTP " +
                                       std::to_string(r.status) + ".");
            }
            for (size_t p = r.body.find("<Key>"); p != std::string::npos; p = r.body.find("<Key>", p + 5)) {
                const auto end = r.body.find("</Key>", p);
                const std::string key = xmlDecode(r.body.substr(p + 5, end - p - 5));
                if (fnmatch(keyPattern.c_str(), key.c_str(), FNM_PATHNAME) == 0) {
                    out.push_back(scheme + "://" + bucket + "/" + key);
                }
            }
            token.clear();
            if (r.body.find("<IsTruncated>true</IsTruncated>") != std::string::npos) {
                const auto p = r.body.find("<NextContinuationToken>");
                if (p != std::string::npos) {
                    const auto end = r.body.find("</NextContinuationToken>", p);
                    token = xmlDecode(r.body.substr(p + 23, end - p - 23));
                }
            }
        } while (!token.empty());
        return out;
    }

    void upload(const std::string& localFile, const std::string& url) override {
        const std::string scheme = url.substr(0, url.find("://"));
        if (scheme == "http" || scheme == "https") {
            throw RuntimeException("httpfs: cannot write to " + scheme + ":// paths; write to s3:// or gs://.");
        }
        std::FILE* file = std::fopen(localFile.c_str(), "rb");
        if (!file) {
            throw RuntimeException("httpfs: cannot open " + localFile + ".");
        }
        const auto size = static_cast<curl_off_t>(fs::file_size(localFile));
        Response r;
        try {
            r = perform("PUT", targetFor(url), file, size);
        } catch (...) {
            std::fclose(file);
            throw;
        }
        std::fclose(file);
        if (r.status != 200) {
            throw RuntimeException("httpfs: cannot write " + displayUrl(url) + ": HTTP " + std::to_string(r.status) + ": " +
                                   r.body.substr(0, 200));
        }
    }

private:
    std::mutex mutex_; // guards entries_ only
    std::map<std::string, std::shared_ptr<std::mutex>> entries_;
};

size_t writeToFile(char* data, size_t size, size_t count, void* file) {
    return std::fwrite(data, size, count, static_cast<FILE*>(file)) * size;
}

// INSTALL from an http(s) repository (extension_manager.cpp checks the URL first): the file as it is.
void fetchToFile(const std::string& source, const std::string& target) {
    FILE* file = std::fopen(target.c_str(), "wb");
    if (file == nullptr) {
        throw RuntimeException("Cannot write " + target + ".");
    }
    ensureCurlInitialized();
    CURL* curl = curl_easy_init();
    if (curl == nullptr) {
        std::fclose(file);
        throw RuntimeException("Cannot initialise libcurl.");
    }
    char error[CURL_ERROR_SIZE] = {0};
    curl_easy_setopt(curl, CURLOPT_URL, source.c_str());
    curl_easy_setopt(curl, CURLOPT_WRITEFUNCTION, &writeToFile);
    curl_easy_setopt(curl, CURLOPT_WRITEDATA, file);
    curl_easy_setopt(curl, CURLOPT_FOLLOWLOCATION, 1L);
    curl_easy_setopt(curl, CURLOPT_MAXREDIRS, 10L);
    curl_easy_setopt(curl, CURLOPT_REDIR_PROTOCOLS_STR, "https,http");
    curl_easy_setopt(curl, CURLOPT_ERRORBUFFER, error);
    curl_easy_setopt(curl, CURLOPT_CONNECTTIMEOUT, 30L);
    curl_easy_setopt(curl, CURLOPT_TIMEOUT, 3600L);
    curl_easy_setopt(curl, CURLOPT_LOW_SPEED_LIMIT, 1L);
    curl_easy_setopt(curl, CURLOPT_LOW_SPEED_TIME, 60L);
    curl_easy_setopt(curl, CURLOPT_NOSIGNAL, 1L);
    const CURLcode code = curl_easy_perform(curl);
    long status = 0;
    curl_easy_getinfo(curl, CURLINFO_RESPONSE_CODE, &status);
    curl_easy_cleanup(curl);
    std::fclose(file);
    if (code != CURLE_OK) {
        throw RuntimeException("Cannot download " + displayUrl(source) + ": " +
                               (error[0] ? error : curl_easy_strerror(code)));
    }
    if (status != 200) {
        throw RuntimeException("Cannot download " + displayUrl(source) + ": HTTP status " + std::to_string(status) + ".");
    }
}

} // namespace
} // namespace creekdb::extension

// The plug-in libcreekdb_httpfs.so: libcreekdb registers the name and opens this on LOAD (plugin_extensions.cpp).
CREEKDB_EXTENSION_ENTRY {
    (void)context;
    creekdb::extension::ensureCurlInitialized();
    creekdb::extension::registerRemoteFileSystem(std::make_shared<creekdb::extension::HttpFileSystem>());
    creekdb::extension::registerUrlFetcher(&creekdb::extension::fetchToFile);
}
