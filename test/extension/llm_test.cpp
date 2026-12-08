// The llm extension (guide/09 XT-50): CREATE_EMBEDDING against a local mock of every provider's
// API (no API keys are needed; CREEKDB_EMBEDDING_ENDPOINT points the providers at the mock).
#include <gtest/gtest.h>

#include <algorithm>
#include <atomic>
#include <chrono>

#include <unistd.h>

#include <cstdlib>
#include <filesystem>
#include <fstream>
#include <functional>
#include <iterator>
#include <string>
#include <thread>
#include <vector>

#include "extension/json/json_host.h"
#include "creekdb/creekdb.h"
#include "test_http_server.h"

namespace creekdb {
namespace {

using test::TestHttpServer;

const json::Node* member(const json::Node* n, const std::string& name) {
    if (!n) {
        return nullptr;
    }
    for (const auto& [k, v] : n->members) {
        if (k == name) {
            return &v;
        }
    }
    return nullptr;
}

const json::Node* first(const json::Node* n) {
    return n && !n->elements.empty() ? &n->elements[0] : nullptr;
}

// The texts a request asks to embed, in each provider's request format (openai and voyageai send an
// array of inputs, RG-02).
std::vector<std::string> requestedTexts(const TestHttpServer::Request& r) {
    auto body = json::parse(r.body);
    const json::Node* input = member(body ? &*body : nullptr, "input");
    if (r.path.find("/v1/embeddings") == 0 && input && input->kind == json::Node::Kind::ARRAY) {
        std::vector<std::string> out;
        for (const auto& e : input->elements) out.push_back(e.text);
        return out;
    }
    return {};
}

// The text a request asks to embed (the first of a batch), in each provider's request format.
std::string requestedText(const TestHttpServer::Request& r) {
    if (auto many = requestedTexts(r); !many.empty()) {
        return many[0];
    }
    auto body = json::parse(r.body);
    const json::Node* root = body ? &*body : nullptr;
    const json::Node* text = nullptr;
    if (r.path.find("/v1/embeddings") == 0) {
        text = member(root, "input");
    } else if (r.path.find(":embedContent") != std::string::npos) {
        text = member(first(member(member(root, "content"), "parts")), "text");
    } else if (r.path.find(":predict") != std::string::npos) {
        text = member(first(member(root, "instances")), "content");
    } else if (r.path.find("/invoke") != std::string::npos) {
        text = member(root, "inputText");
    } else if (r.path == "/api/embeddings") {
        text = member(root, "prompt");
    }
    return text ? text->text : "?";
}

// Embedding of a text: [length, 0.5, -2].
std::string embedding(const std::string& text) {
    return "[" + std::to_string(text.size()) + ", 0.5, -2]";
}

// When set, a test's own answer instead of the standard one below.
std::function<TestHttpServer::Response(const TestHttpServer::Request&)> override_;

TestHttpServer::Response answer(const TestHttpServer::Request& r) {
    if (override_) {
        return override_(r);
    }
    TestHttpServer::Response out;
    const std::string text = requestedText(r);
    const auto batch = requestedTexts(r);
    if (text == "unauthorized" || std::count(batch.begin(), batch.end(), "unauthorized")) {
        out.status = 401;
        out.body = R"({"error": {"message": "Incorrect API key provided"}})";
        return out;
    }
    const std::string e = embedding(text);
    if (!batch.empty()) {
        // One data element per input, last first: the client must place them by "index".
        out.body = R"({"object": "list", "data": [)";
        for (size_t i = batch.size(); i-- > 0;) {
            out.body += R"({"object": "embedding", "index": )" + std::to_string(i) + R"(, "embedding": )" +
                        embedding(batch[i]) + "}" + (i ? ", " : "");
        }
        out.body += "]}";
    } else if (r.path.find("/v1/embeddings") == 0) {
        out.body = R"({"object": "list", "data": [{"object": "embedding", "index": 0, "embedding": )" + e + "}]}";
    } else if (r.path.find(":embedContent") != std::string::npos) {
        out.body = R"({"embedding": {"values": )" + e + "}}";
    } else if (r.path.find(":predict") != std::string::npos) {
        out.body = R"({"predictions": [{"embeddings": {"statistics": {"token_count": 1}, "values": )" + e + "}}]}";
    } else {
        out.body = R"({"embedding": )" + e + "}";
    }
    return out;
}

class LlmTest : public ::testing::Test {
protected:
    static void SetUpTestSuite() {
        SystemConfig config;
        config.gpuMemoryLimit = uint64_t{1} << 30;
        database_ = new Database("", config);
        connection_ = new Connection(database_);
        server_ = new TestHttpServer("", answer);
        dir_ = std::filesystem::temp_directory_path() / ("creekdb_llm_test_" + std::to_string(getpid()));
        std::filesystem::create_directories(dir_);
        // CREATE_EMBEDDING records its host network calls; keep them out of the project ledger.
        setenv("CREEKDB_ISSUE_LEDGER", (dir_ / "ledger.jsonl").c_str(), 1);
        setenv("CREEKDB_EMBEDDING_ENDPOINT", server_->url().c_str(), 1);
        setenv("OPENAI_API_KEY", "sk-test", 1);
        setenv("VOYAGE_API_KEY", "pa-test", 1);
        setenv("GOOGLE_GEMINI_API_KEY", "gm-test", 1);
        setenv("GOOGLE_VERTEX_ACCESS_KEY", "ya29-test", 1);
        setenv("GOOGLE_CLOUD_PROJECT_ID", "proj", 1);
        setenv("AWS_ACCESS_KEY", "AKIDTEST", 1);
        setenv("AWS_SECRET_ACCESS_KEY", "secret", 1);
    }
    static void TearDownTestSuite() {
        delete connection_;
        delete database_;
        delete server_;
        std::filesystem::remove_all(dir_);
    }

    void SetUp() override {
        override_ = nullptr;
        setenv("CREEKDB_EMBEDDING_ENDPOINT", server_->url().c_str(), 1);
        connection_->setQueryTimeout(0);
    }
    // The body `make(i, text)` gives for input i, as one openai-style answer.
    static void answerEach(std::function<std::string(size_t, const std::string&)> make) {
        override_ = [make](const TestHttpServer::Request& r) {
            TestHttpServer::Response out;
            const auto batch = requestedTexts(r);
            out.body = R"({"data": [)";
            for (size_t i = 0; i < batch.size(); ++i) {
                out.body += (i ? ", " : "") + make(i, batch[i]);
            }
            out.body += "]}";
            return out;
        };
    }

    static std::vector<std::string> column(const std::string& query) {
        auto r = connection_->query(query);
        EXPECT_TRUE(r->isSuccess()) << query << ": " << r->getErrorMessage();
        std::vector<std::string> out;
        for (uint64_t i = 0; r->isSuccess() && i < r->getNumRows(); ++i) {
            const Value v = r->getValue(i, 0);
            out.push_back(v.isNull() ? "NULL" : v.toString());
        }
        return out;
    }
    static std::string error(const std::string& query) {
        auto r = connection_->query(query);
        return r->isSuccess() ? "<no error>" : r->getErrorMessage();
    }

    static Database* database_;
    static Connection* connection_;
    static TestHttpServer* server_;
    static std::filesystem::path dir_;
};

Database* LlmTest::database_ = nullptr;
Connection* LlmTest::connection_ = nullptr;
TestHttpServer* LlmTest::server_ = nullptr;
std::filesystem::path LlmTest::dir_;

TEST_F(LlmTest, EveryProviderThroughTheMock) {
    // Not preinstalled: the function appears with LOAD llm.
    EXPECT_NE(error("RETURN CREATE_EMBEDDING('x', 'openai', 'm')").find("CREATE_EMBEDDING"), std::string::npos);
    {
        auto loaded = connection_->query("LOAD llm");
        ASSERT_TRUE(loaded->isSuccess()) << loaded->getErrorMessage();
        EXPECT_EQ(loaded->toString(), "Extension: llm has been loaded.");
    }

    struct Case {
        const char* call;      // the arguments after the text
        const char* path;      // expected request path
        const char* header;    // a header the request must carry ...
        const char* value;     // ... starting with this
        const char* bodyPart;  // the options as they appear in the request body
    };
    const Case cases[] = {
        {"'open-ai', 'text-embedding-3-small', 3", "/v1/embeddings", "authorization", "Bearer sk-test",
         R"("dimensions":3)"},
        {"'openai', 'text-embedding-3-small'", "/v1/embeddings", "authorization", "Bearer sk-test",
         R"("model":"text-embedding-3-small")"},
        {"'voyage-ai', 'voyage-3', 256", "/v1/embeddings", "authorization", "Bearer pa-test",
         R"("output_dimension":256)"},
        {"'google-gemini', 'gemini-embedding-001'", "/v1beta/models/gemini-embedding-001:embedContent",
         "x-goog-api-key", "gm-test", R"("model":"models/gemini-embedding-001")"},
        {"'google-vertex', 'text-embedding-005', 64, 'europe-west4'",
         "/v1/projects/proj/locations/europe-west4/publishers/google/models/text-embedding-005:predict",
         "authorization", "Bearer ya29-test", R"("outputDimensionality":64)"},
        {"'amazon-bedrock', 'amazon.titan-embed-text-v2:0', 'eu-west-1'",
         "/model/amazon.titan-embed-text-v2:0/invoke", "authorization", "AWS4-HMAC-SHA256 Credential=AKIDTEST/",
         R"("inputText":)"},
        {"'ollama', 'nomic-embed-text', '" , "/api/embeddings", "content-type", "application/json",
         R"("model":"nomic-embed-text")"},
    };
    for (const auto& c : cases) {
        std::string args = c.call;
        if (args.find("'ollama'") != std::string::npos) {
            args += server_->url() + "'";
        }
        SCOPED_TRACE(args);
        const size_t before = server_->requests().size();
        // NULL stays NULL; the repeated text is sent once.
        EXPECT_EQ(column("UNWIND ['a', 'héllo', NULL, 'a'] AS t RETURN CREATE_EMBEDDING(t, " + args + ") AS e"),
                  (std::vector<std::string>{"[1.0, 0.5, -2.0]", "[6.0, 0.5, -2.0]", "NULL",
                                            "[1.0, 0.5, -2.0]"}));
        const auto requests = server_->requests();
        // openai and voyageai take both texts in one request (RG-02), the others one request each.
        const bool batched = std::string(c.path) == "/v1/embeddings";
        ASSERT_EQ(requests.size(), before + (batched ? 1 : 2));
        if (batched) {
            EXPECT_EQ(requestedTexts(requests[before]), (std::vector<std::string>{"a", "héllo"}));
        }
        for (size_t i = before; i < requests.size(); ++i) {
            EXPECT_EQ(requests[i].method, "POST");
            EXPECT_EQ(requests[i].path, c.path);
            const auto h = requests[i].headers.find(c.header);
            ASSERT_NE(h, requests[i].headers.end()) << c.header;
            EXPECT_EQ(h->second.rfind(c.value, 0), 0u) << h->second;
            EXPECT_NE(requests[i].body.find(c.bodyPart), std::string::npos) << requests[i].body;
        }
        EXPECT_EQ(requestedText(requests[before + (batched ? 0 : 1)]), batched ? "a" : "héllo");
    }
    const auto types = column("RETURN typeof(CREATE_EMBEDDING('x', 'openai', 'm'))");
    EXPECT_EQ(types, (std::vector<std::string>{"FLOAT[]"}));

    // The host network calls are in the ledger.
    std::ifstream ledger(dir_ / "ledger.jsonl");
    const std::string entries((std::istreambuf_iterator<char>(ledger)), std::istreambuf_iterator<char>());
    EXPECT_NE(entries.find("CREATE_EMBEDDING"), std::string::npos);
}

// The row's "ready for a vector index": embeddings stored in a node table, indexed and searched,
// all through Cypher. The mock's embedding of a text starts with its length (see embedding()).
TEST_F(LlmTest, EmbeddingsIntoAVectorIndex) {
    ASSERT_TRUE(connection_->query("LOAD llm")->isSuccess());
    for (const char* q : {
             "CREATE NODE TABLE Doc(id INT64 PRIMARY KEY, body STRING, emb FLOAT[3])",
             "CREATE (:Doc {id: 1, body: 'a'})",
             "CREATE (:Doc {id: 2, body: 'bb'})",
             "CREATE (:Doc {id: 3, body: 'ggggggg'})",
             "MATCH (d:Doc) SET d.emb = CAST(CREATE_EMBEDDING(d.body, 'openai', 'text-embedding-3-small') AS FLOAT[3])",
             "CALL CREATE_VECTOR_INDEX('Doc', 'docs', 'emb', metric := 'l2')",
         }) {
        auto r = connection_->query(q);
        ASSERT_TRUE(r->isSuccess()) << q << ": " << r->getErrorMessage();
    }
    EXPECT_EQ(column("MATCH (d:Doc) RETURN d.emb ORDER BY d.id"),
              (std::vector<std::string>{"[1.0, 0.5, -2.0]", "[2.0, 0.5, -2.0]", "[7.0, 0.5, -2.0]"}));
    // The query vector comes from the provider as well: 'ccc' has length 3.
    EXPECT_EQ(column("CALL QUERY_VECTOR_INDEX('Doc', 'docs', CAST(CREATE_EMBEDDING('ccc', 'openai', "
                     "'text-embedding-3-small') AS FLOAT[3]), 2) RETURN node.id ORDER BY distance"),
              (std::vector<std::string>{"2", "1"}));
}

TEST_F(LlmTest, Errors) {
    ASSERT_TRUE(connection_->query("LOAD llm")->isSuccess());
    EXPECT_NE(error("RETURN CREATE_EMBEDDING('x', 'nope', 'm')").find("unknown provider nope"), std::string::npos);
    EXPECT_NE(error("RETURN CREATE_EMBEDDING('unauthorized', 'openai', 'm')").find("HTTP 401"), std::string::npos);
    EXPECT_NE(error("RETURN CREATE_EMBEDDING('x', 'openai', 'm', 'us-east-1')").find("takes no region"),
              std::string::npos);
    EXPECT_NE(error("RETURN CREATE_EMBEDDING('x', 'openai', 'm', 0)").find("dimensions must be positive"),
              std::string::npos);
    EXPECT_NE(error("UNWIND ['openai'] AS p RETURN CREATE_EMBEDDING('x', p, 'm')").find("must be a constant"),
              std::string::npos);
    unsetenv("VOYAGE_API_KEY");
    EXPECT_NE(error("RETURN CREATE_EMBEDDING('x', 'voyageai', 'm')").find("VOYAGE_API_KEY"), std::string::npos);
    setenv("VOYAGE_API_KEY", "pa-test", 1);
    // Nothing listens on port 9 of localhost.
    EXPECT_NE(error("RETURN CREATE_EMBEDDING('x', 'ollama', 'm', 'http://127.0.0.1:9')").find("failed"),
              std::string::npos);
}

// Review 3, B-W5: answers that repeat an "index" left the other inputs with an empty embedding ([]), and the
// statement succeeded.
TEST_F(LlmTest, RepeatedIndexInABatchedAnswerIsAnError) {
    ASSERT_TRUE(connection_->query("LOAD llm")->isSuccess());
    answerEach([](size_t, const std::string& text) { return R"({"index": 0, "embedding": )" + embedding(text) + "}"; });
    const std::string e = error("UNWIND ['aa', 'bbbb', 'cccccc'] AS t RETURN CREATE_EMBEDDING(t, 'openai', 'm')");
    EXPECT_NE(e.find("two embeddings for input 0"), std::string::npos) << e;
    // One repeat among many, in the second request of the statement (96 texts per request).
    answerEach([](size_t i, const std::string& text) {
        return R"({"index": )" + std::to_string(text == "t150" ? i - 1 : i) + R"(, "embedding": )" + embedding(text) + "}";
    });
    EXPECT_NE(error("UNWIND range(1, 200) AS i RETURN CREATE_EMBEDDING('t' + CAST(i AS STRING), 'openai', 'm')")
                  .find("two embeddings for input"),
        std::string::npos);
    // Positions in any order, each once, are placed by their index.
    answerEach([](size_t i, const std::string& text) { return R"({"index": )" + std::to_string(i) + R"(, "embedding": )" + embedding(text) + "}"; });
    EXPECT_EQ(column("UNWIND ['aa', 'bbbb'] AS t RETURN CREATE_EMBEDDING(t, 'voyageai', 'm')"),
        (std::vector<std::string>{"[2.0, 0.5, -2.0]", "[4.0, 0.5, -2.0]"}));
}

// Review 3, B-W6: one answer with embeddings of lengths 1, 2, 3 became a column of lists of three lengths.
// (That the length equals `dimensions` is not checked: EveryProviderThroughTheMock asks for 256 and 64 and
// takes this mock's three values.)
TEST_F(LlmTest, EmbeddingsOfOneStatementHaveOneLength) {
    ASSERT_TRUE(connection_->query("LOAD llm")->isSuccess());
    answerEach([](size_t i, const std::string&) {
        std::string values = "1";
        for (size_t j = 0; j < i; ++j) values += ", 1";
        return R"({"index": )" + std::to_string(i) + R"(, "embedding": [)" + values + "]}";
    });
    const std::string e = error("UNWIND ['a', 'b', 'c'] AS t RETURN CREATE_EMBEDDING(t, 'openai', 'm')");
    EXPECT_NE(e.find("an embedding of 2 values for text 2 of 3, and one of 1 for the first"), std::string::npos) << e;
    // An empty embedding is no embedding.
    answerEach([](size_t i, const std::string&) { return R"({"index": )" + std::to_string(i) + R"(, "embedding": []})"; });
    EXPECT_NE(error("RETURN CREATE_EMBEDDING('a', 'openai', 'm')").find("an embedding of 0 values"), std::string::npos);
    // Providers asked text by text are held to the same rule.
    override_ = [](const TestHttpServer::Request& r) {
        TestHttpServer::Response out;
        out.body = requestedText(r) == "a" ? R"({"embedding": [1, 2]})" : R"({"embedding": [1, 2, 3]})";
        return out;
    };
    EXPECT_NE(error("UNWIND ['a', 'b'] AS t RETURN CREATE_EMBEDDING(t, 'ollama', 'm')").find("an embedding of 3 values for text 2 of 2"),
        std::string::npos);
}

// Review 3, B-S1: ollama's endpoint option took any URL libcurl knows, and the first 300 bytes of whatever came
// back went into the error: file:///path# answered with the content of a file of the server process.
TEST_F(LlmTest, EndpointsAreHttpOnlyAndBodiesStayOutOfErrors) {
    ASSERT_TRUE(connection_->query("LOAD llm")->isSuccess());
    const auto secret = dir_ / "secret.txt";
    {
        std::ofstream out(secret);
        out << "file-content-not-for-clients\n";
    }
    const size_t before = server_->requests().size();
    for (const std::string endpoint : {"file://" + secret.string() + "#", std::string("FILE:///etc/hostname#"),
             std::string("ftp://127.0.0.1:9/"), std::string("gopher://127.0.0.1:9/"), std::string("127.0.0.1:9"), std::string("dict://127.0.0.1:9/")}) {
        const std::string e = error("RETURN CREATE_EMBEDDING('x', 'ollama', 'm', '" + endpoint + "')");
        EXPECT_NE(e.find("must be an http:// or https:// URL"), std::string::npos) << endpoint << ": " << e;
        EXPECT_EQ(e.find("file-content-not-for-clients"), std::string::npos) << e;
    }
    // The server's own endpoint variable is held to the same rule, for every provider.
    setenv("CREEKDB_EMBEDDING_ENDPOINT", ("file://" + secret.string() + "#").c_str(), 1);
    for (const char* provider : {"'openai', 'm'", "'voyageai', 'm'", "'google-gemini', 'm'", "'google-vertex', 'm'",
             "'amazon-bedrock', 'm'", "'ollama', 'm'"}) {
        const std::string e = error(std::string("RETURN CREATE_EMBEDDING('x', ") + provider + ")");
        EXPECT_NE(e.find("must be an http:// or https:// URL"), std::string::npos) << provider << ": " << e;
        EXPECT_EQ(e.find("file-content-not-for-clients"), std::string::npos) << e;
    }
    setenv("CREEKDB_EMBEDDING_ENDPOINT", server_->url().c_str(), 1);
    EXPECT_EQ(server_->requests().size(), before); // refused before any request
    // An http endpoint that redirects to a file is not followed.
    override_ = [&](const TestHttpServer::Request&) {
        TestHttpServer::Response out;
        out.status = 302;
        out.headers = "Location: file://" + secret.string() + "\r\n";
        return out;
    };
    std::string e = error("RETURN CREATE_EMBEDDING('x', 'ollama', 'm', '" + server_->url() + "')");
    EXPECT_NE(e.find("HTTP 302"), std::string::npos) << e;
    EXPECT_EQ(e.find("file-content-not-for-clients"), std::string::npos) << e;
    // A failed request's body is not quoted, whatever it is: only the short message of a provider's JSON error.
    const std::string page = "<html>internal-admin-page " + std::string(400, 'x') + "</html>";
    for (int status : {200, 404, 500}) {
        override_ = [&, status](const TestHttpServer::Request&) {
            TestHttpServer::Response out;
            out.status = status;
            out.contentType = "text/html";
            out.body = page;
            return out;
        };
        for (const char* provider : {"'openai', 'm'", "'google-gemini', 'm'", "'ollama', 'm'"}) {
            e = error(std::string("RETURN CREATE_EMBEDDING('x', ") + provider + ")");
            EXPECT_NE(e.find(status == 200 ? "unexpected response" : "HTTP " + std::to_string(status)), std::string::npos) << e;
            EXPECT_EQ(e.find("internal-admin-page"), std::string::npos) << e;
        }
    }
    override_ = [&](const TestHttpServer::Request&) {
        TestHttpServer::Response out;
        out.body = R"({"data": [{"index": 0, "embedding": "internal-json-value"}], "note": "internal-admin-page"})";
        return out;
    };
    e = error("RETURN CREATE_EMBEDDING('x', 'openai', 'm')");
    EXPECT_NE(e.find("unexpected response"), std::string::npos) << e;
    EXPECT_EQ(e.find("internal-"), std::string::npos) << e;
    override_ = [&](const TestHttpServer::Request&) {
        TestHttpServer::Response out;
        out.status = 400;
        out.body = R"({"error": {"message": "Bad request, password=hunter2 )" + std::string(400, 'y') + R"("}})";
        return out;
    };
    e = error("RETURN CREATE_EMBEDDING('x', 'ollama', 'm', '" + server_->url() + "')");
    EXPECT_NE(e.find("HTTP 400: Bad request"), std::string::npos) << e;
    EXPECT_EQ(e.find("hunter2"), std::string::npos) << e;
    EXPECT_LT(e.size(), 260u) << e;
}

// Review 3, B-S2: the region went into the host name as written, so '127.0.0.1:9/?' or '@host/?' as region sent
// the request, with the provider's credentials, to a host the statement chose.
TEST_F(LlmTest, RegionMustBeARegion) {
    ASSERT_TRUE(connection_->query("LOAD llm")->isSuccess());
    const size_t before = server_->requests().size();
    for (bool viaMock : {true, false}) {
        if (!viaMock) {
            unsetenv("CREEKDB_EMBEDDING_ENDPOINT"); // the provider's own host name: nothing may be requested
        }
        for (const char* bad : {"127.0.0.1:9/?", "@127.0.0.1:9/?", "evil.example.com/", "us-east-1.evil.example.com", "us-east-1#",
                 "us east 1", "US-EAST-1", "", "-", "us--east-1", "a", "..", "us-east-1/../x", "x@y", "us-east-1:9"}) {
            for (const char* provider : {"google-vertex", "amazon-bedrock"}) {
                const std::string e = error(std::string("RETURN CREATE_EMBEDDING('x', '") + provider + "', 'm', '" + bad + "')");
                EXPECT_NE(e.find("is not a region of " + std::string(provider)), std::string::npos) << bad << ": " << e;
                EXPECT_EQ(e.find("https://"), std::string::npos) << e;
            }
        }
        // Each provider's own form only.
        EXPECT_NE(error("RETURN CREATE_EMBEDDING('x', 'amazon-bedrock', 'm', 'us-central1')").find("is not a region"), std::string::npos);
        EXPECT_NE(error("RETURN CREATE_EMBEDDING('x', 'google-vertex', 'm', 'us-east-1')").find("is not a region"), std::string::npos);
    }
    setenv("CREEKDB_EMBEDDING_ENDPOINT", server_->url().c_str(), 1);
    EXPECT_EQ(server_->requests().size(), before);
    for (const char* region : {"us-central1", "europe-west4", "northamerica-northeast1", "me-central2"}) {
        EXPECT_EQ(column(std::string("RETURN CREATE_EMBEDDING('ab', 'google-vertex', 'm', '") + region + "')"),
            (std::vector<std::string>{"[2.0, 0.5, -2.0]"})) << region;
        EXPECT_NE(server_->requests().back().path.find(std::string("/locations/") + region + "/"), std::string::npos);
    }
    for (const char* region : {"us-east-1", "eu-west-1", "us-gov-west-1", "ap-southeast-2"}) {
        EXPECT_EQ(column(std::string("RETURN CREATE_EMBEDDING('ab', 'amazon-bedrock', 'm', '") + region + "')"),
            (std::vector<std::string>{"[2.0, 0.5, -2.0]"})) << region;
        EXPECT_NE(server_->requests().back().headers.at("authorization").find("/" + std::string(region) + "/bedrock/"),
            std::string::npos);
    }
}

// Review 3, B-S3: the password of an endpoint URL (the server's CREEKDB_EMBEDDING_ENDPOINT, or ollama's option) was
// printed in the error returned to the client. Nothing listens on port 9 of localhost.
TEST_F(LlmTest, EndpointPasswordIsNotInTheError) {
    ASSERT_TRUE(connection_->query("LOAD llm")->isSuccess());
    setenv("CREEKDB_EMBEDDING_ENDPOINT", "http://proxyuser:s3cr3t-proxy@127.0.0.1:9", 1);
    for (const char* provider : {"'openai', 'm'", "'voyageai', 'm'", "'google-gemini', 'm'", "'google-vertex', 'm'",
             "'amazon-bedrock', 'm'", "'ollama', 'm'"}) {
        const std::string e = error(std::string("UNWIND ['x', 'y'] AS t RETURN CREATE_EMBEDDING(t, ") + provider + ")");
        EXPECT_NE(e.find("request to http://proxyuser:***@127.0.0.1:9/"), std::string::npos) << e;
        EXPECT_NE(e.find("failed"), std::string::npos) << e;
        EXPECT_EQ(e.find("s3cr3t"), std::string::npos) << e;
    }
    setenv("CREEKDB_EMBEDDING_ENDPOINT", server_->url().c_str(), 1);
    const std::string e = error("RETURN CREATE_EMBEDDING('x', 'ollama', 'm', 'http://u:s3cr3t-ollama@127.0.0.1:9')");
    EXPECT_NE(e.find("request to http://u:***@127.0.0.1:9/api/embeddings failed"), std::string::npos) << e;
    EXPECT_EQ(e.find("s3cr3t"), std::string::npos) << e;
    // A password in a URL that is refused for its scheme is not quoted either.
    EXPECT_EQ(error("RETURN CREATE_EMBEDDING('x', 'ollama', 'm', 'ftp://u:s3cr3t-ftp@127.0.0.1:9')").find("s3cr3t"), std::string::npos);
    // Nor do the history, the issue list and the ledger file keep one.
    for (const char* q : {"CALL QUERY_HISTORY() RETURN *", "CALL SHOW_ISSUES() RETURN *"}) {
        auto r = connection_->query(q);
        ASSERT_TRUE(r->isSuccess()) << r->getErrorMessage();
        for (uint64_t i = 0; i < r->getNumRows(); ++i) {
            for (uint64_t c = 0; c < r->getNumColumns(); ++c) {
                EXPECT_EQ(r->getValue(i, c).toString().find("s3cr3t"), std::string::npos) << q;
            }
        }
    }
    std::ifstream ledger(dir_ / "ledger.jsonl");
    const std::string entries((std::istreambuf_iterator<char>(ledger)), std::istreambuf_iterator<char>());
    EXPECT_EQ(entries.find("s3cr3t"), std::string::npos);
}

// Review 3, B-H2: a request ran to its end (up to 300 s) whatever the statement's timeout, and nothing looked
// at the timeout or an interrupt between requests: timeout 0.3 s, 3 texts of 0.7 s each took 2.1 s.
TEST_F(LlmTest, TimeoutAndInterruptReachTheProviderCall) {
    ASSERT_TRUE(connection_->query("LOAD llm")->isSuccess());
    override_ = [](const TestHttpServer::Request& r) {
        std::this_thread::sleep_for(std::chrono::milliseconds(700));
        TestHttpServer::Response out;
        out.body = R"({"embedding": )" + embedding(requestedText(r)) + "}";
        return out;
    };
    const auto seconds = [](auto&& run) {
        const auto start = std::chrono::steady_clock::now();
        run();
        return std::chrono::duration<double>(std::chrono::steady_clock::now() - start).count();
    };
    const size_t before = server_->requests().size();
    std::string e;
    connection_->setQueryTimeout(300);
    double took = seconds([&] { e = error("UNWIND ['a', 'bb', 'ccc'] AS t RETURN CREATE_EMBEDDING(t, 'ollama', 'm')"); });
    connection_->setQueryTimeout(0);
    EXPECT_NE(e.find("timeout"), std::string::npos) << e;
    EXPECT_LT(took, 0.65) << "the first request alone takes 0.7 s";
    // A call whose arguments are all constants is held to the timeout as well.
    connection_->setQueryTimeout(300);
    took = seconds([&] { e = error("RETURN CREATE_EMBEDDING('constant', 'ollama', 'm')"); });
    connection_->setQueryTimeout(0);
    EXPECT_NE(e.find("timeout"), std::string::npos) << e;
    EXPECT_LT(took, 0.65);
    // An interrupt from another thread ends the request within about a second (libcurl asks that often).
    std::thread other([&] {
        std::this_thread::sleep_for(std::chrono::milliseconds(150));
        connection_->interrupt();
    });
    took = seconds([&] { e = error("UNWIND ['d', 'ee', 'fff', 'gggg'] AS t RETURN CREATE_EMBEDDING(t, 'ollama', 'm')"); });
    other.join();
    EXPECT_NE(e.find("interrupted"), std::string::npos) << e;
    EXPECT_LT(took, 1.9) << "four requests take 2.8 s";
    // Neither statement went on to its other texts.
    std::this_thread::sleep_for(std::chrono::milliseconds(800)); // the mock finishes the answers nobody waits for
    EXPECT_LE(server_->requests().size(), before + 5);
    // Without a timeout the same statement completes.
    EXPECT_EQ(column("UNWIND ['a', 'bb'] AS t RETURN CREATE_EMBEDDING(t, 'ollama', 'm')"),
        (std::vector<std::string>{"[1.0, 0.5, -2.0]", "[2.0, 0.5, -2.0]"}));
}

// Review 3, B-M11: no retry at all: one HTTP 429 on the second of three requests failed the statement, and what
// the first request had embedded was thrown away.
TEST_F(LlmTest, RateLimitIsRetried) {
    ASSERT_TRUE(connection_->query("LOAD llm")->isSuccess());
    static std::atomic<int> calls;
    static std::atomic<int> limited; // which calls answer 429 / 503 (bit i: call i + 1)
    const auto serve = [](int mask, const char* headers) {
        calls = 0;
        limited = mask;
        override_ = [headers](const TestHttpServer::Request& r) {
            TestHttpServer::Response out;
            const int call = calls++;
            if (call < 30 && (limited.load() >> call) & 1) {
                out.status = (call % 2) ? 429 : 503;
                out.headers = headers;
                out.body = R"({"error": {"message": "rate limit"}})";
                return out;
            }
            const auto batch = requestedTexts(r);
            out.body = R"({"data": [)";
            for (size_t i = 0; i < batch.size(); ++i) {
                out.body += (i ? ", " : "") + (R"({"index": )" + std::to_string(i) + R"(, "embedding": )" + embedding(batch[i]) + "}");
            }
            out.body += "]}";
            return out;
        };
    };
    const std::string q = "UNWIND range(1, 200) AS i RETURN CREATE_EMBEDDING('t' + CAST(i AS STRING), 'openai', 'm')";
    // The second of three requests is limited once, then three times in a row: the statement completes.
    serve(0b10, "Retry-After: 0\r\n");
    EXPECT_EQ(column(q).size(), 200u);
    EXPECT_EQ(calls.load(), 4);
    serve(0b1110, "Retry-After: 0\r\n");
    EXPECT_EQ(column(q).size(), 200u);
    EXPECT_EQ(calls.load(), 6);
    // Without Retry-After the first wait is half a second.
    serve(0b1, "");
    const auto start = std::chrono::steady_clock::now();
    EXPECT_EQ(column("RETURN CREATE_EMBEDDING('ab', 'openai', 'm')"), (std::vector<std::string>{"[2.0, 0.5, -2.0]"}));
    const double took = std::chrono::duration<double>(std::chrono::steady_clock::now() - start).count();
    EXPECT_GE(took, 0.45);
    EXPECT_LT(took, 2.0);
    // A provider that stays limited fails the statement after four attempts, with its message.
    serve(0x3fffffff, "Retry-After: 0\r\n");
    const std::string e = error("UNWIND ['ab'] AS t RETURN CREATE_EMBEDDING(t, 'openai', 'm')");
    EXPECT_NE(e.find("rate limit"), std::string::npos) << e;
    EXPECT_EQ(calls.load(), 4);
    // A wait that does not fit into the statement's timeout is not started; other errors are not retried.
    serve(0b1, "Retry-After: 20\r\n");
    connection_->setQueryTimeout(1000);
    EXPECT_NE(error("UNWIND ['ab'] AS t RETURN CREATE_EMBEDDING(t, 'openai', 'm')").find("HTTP 503"), std::string::npos);
    connection_->setQueryTimeout(0);
    EXPECT_EQ(calls.load(), 1);
    override_ = nullptr;
    const size_t before = server_->requests().size();
    EXPECT_NE(error("UNWIND ['unauthorized'] AS t RETURN CREATE_EMBEDDING(t, 'openai', 'm')").find("HTTP 401"), std::string::npos);
    EXPECT_EQ(server_->requests().size(), before + 1);
}

} // namespace
} // namespace creekdb
