// Review 3, RG-02: CREATE_EMBEDDING's HTTP path (src/extension/llm) against the local mock server of
// test/extension. Never an external service: every URL is 127.0.0.1.

#include <atomic>
#include <chrono>
#include <cstdlib>
#include <filesystem>
#include <fstream>
#include <functional>
#include <iostream>
#include <sstream>
#include <thread>

#include <gtest/gtest.h>
#include <unistd.h>

#include "extension/json/json_host.h"
#include "creekdb/creekdb.h"
#include "test_http_server.h"

using namespace creekdb;
using test::TestHttpServer;

namespace {

std::vector<std::string> inputsOf(const TestHttpServer::Request& r) {
    auto body = json::parse(r.body);
    std::vector<std::string> out;
    if (!body) return out;
    for (const auto& [k, v] : body->members) {
        if (k == "input" && v.kind == json::Node::Kind::ARRAY) {
            for (const auto& e : v.elements) out.push_back(e.text);
        } else if (k == "input" || k == "prompt") {
            out.push_back(v.text);
        }
    }
    return out;
}

// Embedding of a text: [length, first byte, 1].
std::string embeddingOf(const std::string& t) {
    return "[" + std::to_string(t.size()) + ", " + std::to_string(t.empty() ? 0 : static_cast<unsigned char>(t[0])) + ", 1]";
}

std::function<TestHttpServer::Response(const TestHttpServer::Request&)> handler;

class LlmProbe : public ::testing::Test {
protected:
    static void SetUpTestSuite() {
        SystemConfig config;
        config.gpuMemoryLimit = uint64_t{1} << 30;
        dir_ = std::filesystem::temp_directory_path() / ("creekdb_review3_llm_" + std::to_string(getpid()));
        std::filesystem::create_directories(dir_);
        setenv("CREEKDB_ISSUE_LEDGER", (dir_ / "ledger.jsonl").c_str(), 1);
        database_ = new Database("", config);
        connection_ = new Connection(database_);
        server_ = new TestHttpServer("", [](const TestHttpServer::Request& r) { return handler(r); });
        setenv("OPENAI_API_KEY", "sk-review3-openai", 1);
        setenv("GOOGLE_VERTEX_ACCESS_KEY", "ya29-review3-vertex", 1);
        setenv("GOOGLE_CLOUD_PROJECT_ID", "proj", 1);
        setenv("AWS_ACCESS_KEY", "AKIDREVIEW3", 1);
        setenv("AWS_SECRET_ACCESS_KEY", "review3-secret", 1);
        EXPECT_TRUE(connection_->query("LOAD llm")->isSuccess());
    }
    static void TearDownTestSuite() {
        delete connection_;
        delete database_;
        delete server_;
        std::filesystem::remove_all(dir_);
    }
    void SetUp() override {
        setenv("CREEKDB_EMBEDDING_ENDPOINT", server_->url().c_str(), 1);
        connection_->setQueryTimeout(0);
        handler = [](const TestHttpServer::Request& r) {
            TestHttpServer::Response out;
            const auto in = inputsOf(r);
            out.body = R"({"data": [)";
            for (size_t i = 0; i < in.size(); ++i) {
                out.body += std::string(i ? ", " : "") + R"({"index": )" + std::to_string(i) + R"(, "embedding": )" + embeddingOf(in[i]) + "}";
            }
            out.body += "]}";
            return out;
        };
    }
    static std::vector<std::string> column(const std::string& query, std::string* error = nullptr) {
        auto r = connection_->query(query);
        std::vector<std::string> out;
        if (!r->isSuccess()) {
            if (error) *error = r->getErrorMessage();
            return out;
        }
        for (uint64_t i = 0; i < r->getNumRows(); ++i) {
            const Value v = r->getValue(i, 0);
            out.push_back(v.isNull() ? "NULL" : v.toString());
        }
        return out;
    }
    static std::string error(const std::string& query) {
        auto r = connection_->query(query);
        return r->isSuccess() ? "<no error>" : r->getErrorMessage();
    }
    static std::string slurp(const std::filesystem::path& p) {
        std::ifstream in(p, std::ios::binary);
        return std::string((std::istreambuf_iterator<char>(in)), std::istreambuf_iterator<char>());
    }

    static Database* database_;
    static Connection* connection_;
    static TestHttpServer* server_;
    static std::filesystem::path dir_;
};

Database* LlmProbe::database_ = nullptr;
Connection* LlmProbe::connection_ = nullptr;
TestHttpServer* LlmProbe::server_ = nullptr;
std::filesystem::path LlmProbe::dir_;

// Sound: 250 rows, NULLs and repeated texts in the middle: at most 96 inputs per request, each distinct
// text once, every row gets its own text's embedding, NULL stays NULL.
TEST_F(LlmProbe, BatchesOf96WithNullsAndDuplicates) {
    ASSERT_TRUE(connection_->query("CREATE NODE TABLE Doc(id INT64, t STRING, PRIMARY KEY(id))")->isSuccess());
    for (int lo = 0; lo < 250; lo += 50) {
        std::string q = "CREATE ";
        for (int i = lo; i < lo + 50; ++i) {
            std::string text = i % 7 == 3 ? "NULL" : "'" + std::string(1 + i % 40, static_cast<char>('a' + i % 26)) + (i % 5 == 0 ? "" : std::to_string(i)) + "'";
            q += std::string(i == lo ? "" : ", ") + "(:Doc {id: " + std::to_string(i) + ", t: " + text + "})";
        }
        ASSERT_TRUE(connection_->query(q)->isSuccess());
    }
    const size_t before = server_->requests().size();
    auto r = connection_->query("MATCH (d:Doc) RETURN d.id, d.t, CREATE_EMBEDDING(d.t, 'openai', 'm') ORDER BY d.id");
    ASSERT_TRUE(r->isSuccess()) << r->getErrorMessage();
    ASSERT_EQ(r->getNumRows(), 250u);
    for (uint64_t i = 0; i < 250; ++i) {
        const Value t = r->getValue(i, 1), e = r->getValue(i, 2);
        if (t.isNull()) {
            EXPECT_TRUE(e.isNull()) << i;
            continue;
        }
        ASSERT_FALSE(e.isNull()) << i;
        ASSERT_EQ(e.children().size(), 3u);
        EXPECT_EQ(e.children()[0].get<float>(), static_cast<float>(t.str().size())) << i;
        EXPECT_EQ(e.children()[1].get<float>(), static_cast<float>(static_cast<unsigned char>(t.str()[0]))) << i;
    }
    const auto requests = server_->requests();
    size_t texts = 0;
    for (size_t k = before; k < requests.size(); ++k) {
        const auto in = inputsOf(requests[k]);
        EXPECT_LE(in.size(), 96u);
        texts += in.size();
        EXPECT_EQ(requests[k].headers.at("authorization"), "Bearer sk-review3-openai");
    }
    std::cout << "250 rows: " << requests.size() - before << " requests, " << texts << " texts sent" << std::endl;
}

// B-W5, fixed: two answers with the same "index" left the other input's row with an EMPTY embedding
// (embedMany filled batch[at] and never checked that every slot was filled); now an error.
TEST_F(LlmProbe, DuplicateIndexIsAnError) {
    handler = [](const TestHttpServer::Request& r) {
        TestHttpServer::Response out;
        const auto in = inputsOf(r);
        out.body = R"({"data": [)";
        for (size_t i = 0; i < in.size(); ++i) {
            out.body += std::string(i ? ", " : "") + R"({"index": 0, "embedding": )" + embeddingOf(in[i]) + "}";
        }
        out.body += "]}";
        return out;
    };
    std::string err;
    auto rows = column("UNWIND ['aa', 'bbbb', 'cccccc'] AS t RETURN CREATE_EMBEDDING(t, 'openai', 'm')", &err);
    std::cout << "duplicate index: error '" << err << "', rows:";
    for (auto& x : rows) std::cout << " " << x;
    std::cout << std::endl;
    EXPECT_TRUE(rows.empty());
    EXPECT_NE(err.find("two embeddings for input 0"), std::string::npos) << err;
}

// B-W6: the answer's vectors are not checked against the requested dimensions (still so: LlmTest's mock answers
// three values for dimensions 256 and 64, see the fix's report). Against each other they are, since the fix.
TEST_F(LlmProbe, B_WrongDimensionsAreAcceptedMixedLengthsAreNot) {
    std::string err;
    auto rows = column("RETURN CREATE_EMBEDDING('abcd', 'openai', 'm', 8)", &err);
    ASSERT_EQ(rows.size(), 1u) << err; // 3 values for dimensions = 8: flips when fixed
    std::cout << "dimensions := 8 answered with 3 values: " << rows[0] << std::endl;
    handler = [](const TestHttpServer::Request& r) {
        TestHttpServer::Response out;
        const auto in = inputsOf(r);
        out.body = R"({"data": [)";
        for (size_t i = 0; i < in.size(); ++i) {
            out.body += std::string(i ? ", " : "") + R"({"index": )" + std::to_string(i) + R"(, "embedding": [)";
            for (size_t j = 0; j <= i; ++j) out.body += std::string(j ? ", " : "") + "1";
            out.body += "]}";
        }
        out.body += "]}";
        return out;
    };
    rows = column("UNWIND ['a', 'b', 'c'] AS t RETURN CREATE_EMBEDDING(t, 'openai', 'm')", &err);
    EXPECT_TRUE(rows.empty());
    EXPECT_NE(err.find("an embedding of 2 values for text 2 of 3"), std::string::npos) << err;
}

// Sound: malformed answers are errors.
TEST_F(LlmProbe, MalformedAnswersAreErrors) {
    const auto with = [](std::string body) {
        handler = [body](const TestHttpServer::Request&) {
            TestHttpServer::Response out;
            out.body = body;
            return out;
        };
    };
    const std::string q = "UNWIND ['a', 'b'] AS t RETURN CREATE_EMBEDDING(t, 'openai', 'm')";
    with(R"({"data": [{"index": 0, "embedding": [1, 2]}]})");
    EXPECT_NE(error(q).find("answered 1 embeddings for 2 texts"), std::string::npos) << error(q);
    with(R"({"data": [{"index": 0, "embedding": [1, 2]}, {"index": 2, "embedding": [1, 2]}]})");
    EXPECT_NE(error(q).find("for input 2 of 2"), std::string::npos) << error(q);
    with(R"({"data": [{"index": 0, "embedding": [1, 2]}, {"index": -1, "embedding": [1, 2]}]})");
    EXPECT_NE(error(q), "<no error>");
    with(R"({"data": [{"index": 0, "embedding": [1, "x"]}, {"index": 1, "embedding": [1, 2]}]})");
    EXPECT_NE(error(q).find("unexpected response"), std::string::npos) << error(q);
    with(R"({"data": [{"index": 0, "embedding": [1, null]}, {"index": 1, "embedding": [1, 2]}]})");
    EXPECT_NE(error(q).find("unexpected response"), std::string::npos) << error(q);
    with(R"({"data": [{"index": 0}, {"index": 1, "embedding": [1, 2]}]})");
    EXPECT_NE(error(q).find("unexpected response"), std::string::npos) << error(q);
    with("not json");
    EXPECT_NE(error(q), "<no error>");
    with(R"({"data": "x"})");
    EXPECT_NE(error(q), "<no error>");
    // Without "index": the order of the inputs.
    with(R"({"data": [{"embedding": [1]}, {"embedding": [2]}]})");
    std::string err;
    EXPECT_EQ(column(q, &err), (std::vector<std::string>{"[1.0]", "[2.0]"})) << err;
}

// B-S2, fixed: region (google-vertex, amazon-bedrock) went into the host name unchecked: a statement chose the
// host that receives the provider's credentials. Now refused before any request.
TEST_F(LlmProbe, RegionDoesNotChooseTheHost) {
    unsetenv("CREEKDB_EMBEDDING_ENDPOINT");
    const std::string vertex = error("RETURN CREATE_EMBEDDING('x', 'google-vertex', 'm', '127.0.0.1:9/?')");
    std::cout << "vertex, region '127.0.0.1:9/?': " << vertex << std::endl;
    EXPECT_EQ(vertex.find("https://"), std::string::npos);
    EXPECT_NE(vertex.find("is not a region of google-vertex"), std::string::npos);
    const std::string bedrock = error("RETURN CREATE_EMBEDDING('x', 'amazon-bedrock', 'm', '@127.0.0.1:9/?')");
    std::cout << "bedrock, region '@127.0.0.1:9/?': " << bedrock << std::endl;
    EXPECT_EQ(bedrock.find("https://"), std::string::npos);
    EXPECT_NE(bedrock.find("is not a region of amazon-bedrock"), std::string::npos);
}

// B-S3, fixed: a password in CREEKDB_EMBEDDING_ENDPOINT (a proxy with credentials) or in ollama's endpoint option
// was printed in the error message; now *** (common/redact.h).
TEST_F(LlmProbe, EndpointPasswordNotInErrorMessage) {
    setenv("CREEKDB_EMBEDDING_ENDPOINT", "http://proxyuser:s3cr3t-proxy@127.0.0.1:9", 1);
    const std::string viaEnv = error("RETURN CREATE_EMBEDDING('x', 'openai', 'm')");
    std::cout << "endpoint with a password: " << viaEnv << std::endl;
    EXPECT_EQ(viaEnv.find("s3cr3t-proxy"), std::string::npos);
    const std::string viaOption = error("RETURN CREATE_EMBEDDING('x', 'ollama', 'm', 'http://u:s3cr3t-ollama@127.0.0.1:9')");
    std::cout << "ollama endpoint with a password: " << viaOption << std::endl;
    EXPECT_EQ(viaOption.find("s3cr3t-ollama"), std::string::npos);
    // Where else it lands: the in-memory issue list and the ledger file.
    const std::string ledger = slurp(dir_ / "ledger.jsonl");
    std::cout << "ledger holds the proxy password: " << (ledger.find("s3cr3t-proxy") != std::string::npos)
              << ", the ollama password: " << (ledger.find("s3cr3t-ollama") != std::string::npos) << std::endl;
}

// B-M11, fixed: there was no retry at all: one HTTP 429 (or 503) failed the statement, whatever was already
// embedded (and paid for) in earlier requests of the same statement. Now asked again (Retry-After).
TEST_F(LlmProbe, RetryOnRateLimit) {
    static std::atomic<int> calls;
    calls = 0;
    handler = [](const TestHttpServer::Request& r) {
        TestHttpServer::Response out;
        const auto in = inputsOf(r);
        if (++calls == 2) { // the second request of the statement is rate limited once
            out.status = 429;
            out.headers = "Retry-After: 0\r\n";
            out.body = R"({"error": {"message": "rate limit"}})";
            return out;
        }
        out.body = R"({"data": [)";
        for (size_t i = 0; i < in.size(); ++i) {
            out.body += std::string(i ? ", " : "") + R"({"index": )" + std::to_string(i) + R"(, "embedding": )" + embeddingOf(in[i]) + "}";
        }
        out.body += "]}";
        return out;
    };
    // 200 distinct texts: 3 requests of at most 96.
    const std::string e = error("UNWIND range(1, 200) AS i RETURN CREATE_EMBEDDING('t' + CAST(i AS STRING), 'openai', 'm')");
    std::cout << "429 on the second of three requests: " << calls.load() << " requests made, error: " << e << std::endl;
    EXPECT_EQ(e, "<no error>");
    EXPECT_EQ(calls.load(), 4);
}

// B-S1, fixed: ollama's endpoint option was any URL libcurl takes, and the first bytes of whatever came back
// were put into the error message: file:// read a local file of the server process (here a file this test wrote).
TEST_F(LlmProbe, OllamaEndpointDoesNotReadALocalFile) {
    const auto secret = dir_ / "secret.txt";
    {
        std::ofstream out(secret);
        out << "review3-file-content-not-for-clients\n";
    }
    const std::string e = error("RETURN CREATE_EMBEDDING('x', 'ollama', 'm', 'file://" + secret.string() + "#')");
    std::cout << "ollama endpoint file://...#: " << e << std::endl;
    EXPECT_EQ(e.find("review3-file-content-not-for-clients"), std::string::npos);
    EXPECT_NE(e.find("must be an http:// or https:// URL"), std::string::npos) << e;
}

// Sound: QUERY_HISTORY and the issue list keep the statement and its error with the password replaced.
TEST_F(LlmProbe, HistoryAndIssuesDoNotKeepTheEndpointPassword) {
    unsetenv("CREEKDB_EMBEDDING_ENDPOINT");
    error("RETURN CREATE_EMBEDDING('x', 'ollama', 'm', 'http://u:s3cr3t-hist@127.0.0.1:9')");
    setenv("CREEKDB_EMBEDDING_ENDPOINT", "http://proxyuser:s3cr3t-envhist@127.0.0.1:9", 1);
    error("RETURN CREATE_EMBEDDING('y', 'openai', 'm')");
    for (const char* q : {"CALL QUERY_HISTORY() RETURN *", "CALL SHOW_ISSUES() RETURN *"}) {
        auto r = connection_->query(q);
        ASSERT_TRUE(r->isSuccess()) << r->getErrorMessage();
        bool statement = false, leaked = false;
        for (uint64_t i = 0; i < r->getNumRows(); ++i) {
            for (uint64_t c = 0; c < r->getNumColumns(); ++c) {
                const std::string v = r->getValue(i, c).toString();
                statement |= v.find("CREATE_EMBEDDING('x', 'ollama'") != std::string::npos;
                leaked |= v.find("s3cr3t-hist") != std::string::npos || v.find("s3cr3t-envhist") != std::string::npos;
            }
        }
        std::cout << q << ": " << r->getNumRows() << " rows, holds the statement: " << statement << ", holds a password: " << leaked << std::endl;
        EXPECT_FALSE(leaked) << q;
    }
}

// B-H2, fixed: a request was not interruptible and the query timeout was not looked at between requests: 3 texts
// to a provider without batching, 0.7 s per answer, timeout 300 ms took 2.1 s. (Measured for the review with 4
// requests of 1.5 s and a timeout of 500 ms: 6.00 s.) Now the request ends with the statement's timeout.
TEST_F(LlmProbe, QueryTimeoutEndsTheEmbeddingRequest) {
    handler = [](const TestHttpServer::Request& r) {
        std::this_thread::sleep_for(std::chrono::milliseconds(700));
        TestHttpServer::Response out;
        const auto in = inputsOf(r);
        out.body = R"({"embedding": )" + embeddingOf(in.empty() ? "" : in[0]) + "}";
        return out;
    };
    connection_->setQueryTimeout(300);
    const auto start = std::chrono::steady_clock::now();
    auto r = connection_->query("UNWIND ['a', 'bb', 'ccc'] AS t RETURN CREATE_EMBEDDING(t, 'ollama', 'm')");
    const double seconds = std::chrono::duration<double>(std::chrono::steady_clock::now() - start).count();
    connection_->setQueryTimeout(0);
    std::cout << "timeout 0.3 s, 3 requests of 0.7 s: the statement took " << seconds << " s and "
              << (r->isSuccess() ? "succeeded" : "failed: " + r->getErrorMessage()) << std::endl;
    EXPECT_LT(seconds, 0.65);
    EXPECT_FALSE(r->isSuccess());
}

} // namespace
