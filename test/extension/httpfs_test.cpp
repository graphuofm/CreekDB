// The httpfs extension (guide/09 XT-60): http:// and s3:// files read by JSON_SCAN through
// creekdb::Connection, the download cache, S3 signing, listing patterns and uploads, against a local
// mock server (S3_ENDPOINT points at it, path-style URLs).
#include <chrono>
#include <fstream>

#include "connector_test.h"
#include "extension/remote_files.h"
#include "test_http_server.h"

namespace creekdb::extension::test {
namespace {

using creekdb::test::TestHttpServer;

class HttpfsTest : public ConnectorTest {
protected:
    static void SetUpTestSuite() {
        ConnectorTest::SetUpTestSuite();
        root_ = dir_ / "www";
        std::filesystem::create_directories(root_ / "bucket" / "dir");
        write("data.json", R"([{"a": 1, "b": "x"}, {"a": 2, "b": "y"}])");
        write("bucket/dir/a.json", R"([{"k": 1}])");
        write("bucket/dir/b.json", R"([{"k": 2}])");
        server_ = new TestHttpServer(root_.string(), [](const TestHttpServer::Request& r) {
            uploads_.emplace_back(r.path, r.body);
            return TestHttpServer::Response{200, "application/xml", ""};
        });
        // ListObjectsV2 of bucket, in two pages.
        server_->onGet([](const TestHttpServer::Request& r) -> std::optional<TestHttpServer::Response> {
            if (r.path == "/loop") { // a redirect to itself, for ever
                return TestHttpServer::Response{302, "text/plain", "", "Location: /loop\r\n"};
            }
            if (r.path == "/toftp") { // a redirect that changes protocol
                return TestHttpServer::Response{302, "text/plain", "", "Location: ftp://127.0.0.1/x.json\r\n"};
            }
            if (r.path.find("/bucket?list-type=2") != 0) {
                return std::nullopt;
            }
            const bool second = r.path.find("continuation-token=page2") != std::string::npos;
            std::string xml = "<?xml version=\"1.0\"?><ListBucketResult><Name>bucket</Name>";
            if (!second) {
                xml += "<Contents><Key>dir/a.json</Key></Contents><Contents><Key>dir/sub/c.json</Key></Contents>"
                       "<IsTruncated>true</IsTruncated><NextContinuationToken>page2</NextContinuationToken>";
            } else {
                xml += "<Contents><Key>dir/b.json</Key></Contents><Contents><Key>dir/x.csv</Key></Contents>"
                       "<IsTruncated>false</IsTruncated>";
            }
            return TestHttpServer::Response{200, "application/xml", xml + "</ListBucketResult>"};
        });
        setenv("CREEKDB_HTTPFS_CACHE_DIR", (dir_ / "cache").c_str(), 1);
        setenv("S3_ENDPOINT", server_->url().c_str(), 1);
        setenv("S3_URL_STYLE", "path", 1);
        setenv("S3_ACCESS_KEY_ID", "AKIDHTTPFS", 1);
        setenv("S3_SECRET_ACCESS_KEY", "secret", 1);
        setenv("S3_REGION", "eu-central-1", 1);
    }
    static void TearDownTestSuite() {
        delete server_;
        ConnectorTest::TearDownTestSuite();
    }
    static void write(const std::string& name, const std::string& text) {
        std::ofstream(root_ / name, std::ios::binary) << text;
    }
    static size_t count(const std::string& method, const std::string& path) {
        size_t n = 0;
        for (const auto& r : server_->requests()) {
            n += r.method == method && r.path == path;
        }
        return n;
    }

    static inline std::filesystem::path root_;
    static inline TestHttpServer* server_ = nullptr;
    static inline std::vector<std::pair<std::string, std::string>> uploads_;
};

TEST_F(HttpfsTest, HttpAndS3Files) {
    const std::string url = server_->url() + "/data.json";
    EXPECT_NE(error("CALL READ_JSON('" + url + "') RETURN *").find("LOAD httpfs"), std::string::npos);
    EXPECT_EQ(run("LOAD httpfs"), "Extension: httpfs has been loaded.");

    EXPECT_EQ(rows("CALL READ_JSON('" + url + "') RETURN a, b"), (Rows{{"1", "x"}, {"2", "y"}}));
    EXPECT_EQ(count("GET", "/data.json"), 1u);
    // Cached: revalidated with HEAD, not downloaded again.
    EXPECT_EQ(rows("CALL READ_JSON('" + url + "') RETURN sum(a)"), (Rows{{"3"}}));
    EXPECT_EQ(count("GET", "/data.json"), 1u);
    EXPECT_GE(count("HEAD", "/data.json"), 2u);
    // Changed on the server: downloaded again.
    write("data.json", R"([{"a": 10, "b": "z"}, {"a": 20, "b": "w"}, {"a": 30, "b": "v"}])");
    EXPECT_EQ(rows("CALL READ_JSON('" + url + "') RETURN sum(a)"), (Rows{{"60"}}));
    EXPECT_EQ(count("GET", "/data.json"), 2u);
    EXPECT_NE(error("CALL READ_JSON('" + server_->url() + "/missing.json') RETURN *").find("HTTP 404"),
              std::string::npos);
    // Review S5: the message names the URL without its query string (presigned signatures) or userinfo.
    const std::string presigned = "http://alice:pw@" + server_->url().substr(7) + "/missing.json?X-Amz-Signature=abc";
    const std::string shown = error("CALL READ_JSON('" + presigned + "') RETURN *");
    EXPECT_NE(shown.find(server_->url() + "/missing.json: HTTP 404"), std::string::npos) << shown;
    EXPECT_EQ(shown.find("X-Amz"), std::string::npos) << shown;
    EXPECT_EQ(shown.find("pw"), std::string::npos) << shown;

    // s3:// with signature version 4.
    EXPECT_EQ(rows("CALL READ_JSON('s3://bucket/dir/a.json') RETURN k"), (Rows{{"1"}}));
    bool signedRequest = false;
    for (const auto& r : server_->requests()) {
        if (r.method == "GET" && r.path == "/bucket/dir/a.json") {
            const auto auth = r.headers.find("authorization");
            ASSERT_NE(auth, r.headers.end());
            EXPECT_EQ(auth->second.rfind("AWS4-HMAC-SHA256 Credential=AKIDHTTPFS/", 0), 0u) << auth->second;
            EXPECT_NE(auth->second.find("/eu-central-1/s3/aws4_request"), std::string::npos) << auth->second;
            signedRequest = true;
        }
    }
    EXPECT_TRUE(signedRequest);

    // Patterns: one directory level, across listing pages.
    EXPECT_EQ(expandPattern("s3://bucket/dir/*.json"),
              (std::vector<std::string>{"s3://bucket/dir/a.json", "s3://bucket/dir/b.json"}));
    EXPECT_EQ(expandPattern(root_.string() + "/x*"), (std::vector<std::string>{root_.string() + "/x*"})); // local
    EXPECT_THROW(expandPattern("s3://bucket/nothing/*.json"), std::exception);

    // Uploads (COPY TO s3://).
    const auto local = dir_ / "out.json";
    std::ofstream(local) << "[{\"z\": 1}]";
    upload(local.string(), "s3://bucket/out/result one.json");
    ASSERT_EQ(uploads_.size(), 1u);
    EXPECT_EQ(uploads_[0].first, "/bucket/out/result%20one.json");
    EXPECT_EQ(uploads_[0].second, "[{\"z\": 1}]");
    EXPECT_THROW(upload(local.string(), server_->url() + "/x.json"), std::exception);
}

// Review C4, L5: redirects are limited and stay on http(s); presigned URLs of one object share a
// cache entry; the cache is bounded, oldest files first.
TEST_F(HttpfsTest, RedirectsAndCacheBounds) {
    namespace fs = std::filesystem;
    run("LOAD httpfs");
    EXPECT_NE(error("CALL READ_JSON('" + server_->url() + "/loop') RETURN *").find("redirect"), std::string::npos);
    const std::string downgrade = error("CALL READ_JSON('" + server_->url() + "/toftp') RETURN *");
    EXPECT_NE(downgrade.find("/toftp failed"), std::string::npos) << downgrade;
    EXPECT_FALSE(fs::exists(dir_ / "cache" / "x.json"));
    // The same object with two signatures: one cache entry, the second read is a HEAD revalidation.
    const std::string object = server_->url() + "/data.json";
    EXPECT_EQ(rows("CALL READ_JSON('" + object + "?X-Amz-Signature=aaa&X-Amz-Date=1') RETURN count(*) >= 2"),
              (Rows{{"true"}}));
    EXPECT_EQ(rows("CALL READ_JSON('" + object + "?X-Amz-Signature=bbb&X-Amz-Date=2') RETURN count(*) >= 2"),
              (Rows{{"true"}}));
    size_t signedGets = 0, plainGets = 0;
    for (const auto& r : server_->requests()) {
        signedGets += r.method == "GET" && r.path.rfind("/data.json?", 0) == 0;
        plainGets += r.method == "GET" && r.path == "/data.json";
    }
    EXPECT_LE(signedGets + plainGets, 2u) << signedGets << " " << plainGets; // first read, and once after the file changed
    // Two stale entries of 700 KB each and a limit of 1 MiB: the older goes, the newer stays.
    const fs::path cache = dir_ / "cache";
    const std::string blob(700 * 1024, 'x');
    for (const char* name : {"0ld_a.json", "0ld_b.json"}) {
        std::ofstream(cache / name, std::ios::binary) << blob;
        std::ofstream(cache / (std::string(name) + ".meta")) << "etag: old\n";
    }
    const auto past = fs::file_time_type::clock::now() - std::chrono::hours(2);
    fs::last_write_time(cache / "0ld_a.json.meta", past);
    fs::last_write_time(cache / "0ld_b.json.meta", past + std::chrono::minutes(5));
    setenv("CREEKDB_HTTPFS_CACHE_MAX_MB", "1", 1);
    write("evict.json", R"([{"e": 1}])");
    EXPECT_EQ(rows("CALL READ_JSON('" + server_->url() + "/evict.json') RETURN e"), (Rows{{"1"}}));
    unsetenv("CREEKDB_HTTPFS_CACHE_MAX_MB");
    EXPECT_FALSE(fs::exists(cache / "0ld_a.json"));
    EXPECT_FALSE(fs::exists(cache / "0ld_a.json.meta"));
    EXPECT_TRUE(fs::exists(cache / "0ld_b.json"));
    fs::remove(cache / "0ld_b.json");
    fs::remove(cache / "0ld_b.json.meta");
}

// Through Cypher: CSV and JSON files by URL, patterns over S3 and COPY TO s3://.
TEST_F(HttpfsTest, LoadAndCopyThroughCypher) {
    run("LOAD httpfs");
    write("people.csv", "id,name\n1,Ann\n2,Bob\n");
    const std::string url = server_->url() + "/people.csv";
    EXPECT_EQ(rows("LOAD FROM '" + url + "' (header=true) RETURN name ORDER BY name"), (Rows{{"Ann"}, {"Bob"}}));
    ASSERT_TRUE(connection_->query("CREATE NODE TABLE HttpP(id INT64 PRIMARY KEY, name STRING)")->isSuccess());
    auto copied = connection_->query("COPY HttpP FROM '" + url + "' (header=true)");
    ASSERT_TRUE(copied->isSuccess()) << copied->getErrorMessage();
    EXPECT_EQ(rows("MATCH (p:HttpP) RETURN p.id, p.name ORDER BY p.id"), (Rows{{"1", "Ann"}, {"2", "Bob"}}));
    // A pattern matches both pages of the listing; the third key is in a deeper directory.
    EXPECT_EQ(rows("LOAD FROM 's3://bucket/dir/*.json' RETURN k ORDER BY k"), (Rows{{"1"}, {"2"}}));
    // COPY TO a URL goes through a local file, then a signed PUT.
    uploads_.clear();
    auto written = connection_->query("COPY (MATCH (p:HttpP) RETURN p.id, p.name ORDER BY p.id) TO "
                                      "'s3://bucket/out/p.csv' (header=false)");
    ASSERT_TRUE(written->isSuccess()) << written->getErrorMessage();
    ASSERT_EQ(uploads_.size(), 1u);
    EXPECT_EQ(uploads_[0].first, "/bucket/out/p.csv");
    EXPECT_EQ(uploads_[0].second, "1,Ann\n2,Bob\n");
    // The same over GCS (HMAC interoperability keys, path-style).
    setenv("GCS_ENDPOINT", server_->url().c_str(), 1);
    setenv("GCS_ACCESS_KEY_ID", "GOOGHTTPFS", 1);
    setenv("GCS_SECRET_ACCESS_KEY", "secret", 1);
    EXPECT_EQ(rows("LOAD FROM 'gs://bucket/dir/a.json' RETURN k"), (Rows{{"1"}}));
    EXPECT_EQ(rows("LOAD FROM 'gcs://bucket/dir/*.json' RETURN k ORDER BY k"), (Rows{{"1"}, {"2"}}));
    uploads_.clear();
    auto toGcs = connection_->query("COPY (MATCH (p:HttpP) RETURN p.id ORDER BY p.id) TO 'gs://bucket/out/ids.csv' "
                                    "(header=false)");
    ASSERT_TRUE(toGcs->isSuccess()) << toGcs->getErrorMessage();
    ASSERT_EQ(uploads_.size(), 1u);
    EXPECT_EQ(uploads_[0].first, "/bucket/out/ids.csv");
    EXPECT_EQ(uploads_[0].second, "1\n2\n");
}

} // namespace
} // namespace creekdb::extension::test
