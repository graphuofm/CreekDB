#pragma once

// CREATE_EMBEDDING providers (guide/09 XT-50). Each provider is an HTTP API called from the host;
// keys come from environment variables:
//   openai (also open-ai)          OPENAI_API_KEY
//   voyageai (also voyage-ai)      VOYAGE_API_KEY
//   google-gemini                  GOOGLE_GEMINI_API_KEY
//   google-vertex                  GOOGLE_VERTEX_ACCESS_KEY, GOOGLE_CLOUD_PROJECT_ID; region option
//   amazon-bedrock                 AWS_ACCESS_KEY, AWS_SECRET_ACCESS_KEY (AWS_SESSION_TOKEN); region
//   ollama                         none; the option is the server's URL (http://localhost:11434)
// CREEKDB_EMBEDDING_ENDPOINT, when set, replaces the scheme and host of every provider's URL (a proxy,
// or a mock server in tests); the path stays the provider's.

#include <chrono>
#include <cstdint>
#include <functional>
#include <optional>
#include <string>
#include <vector>

namespace creekdb::llm {

// The statement a request is made for: its interrupt flag and timeout reach into the request, so a
// provider that does not answer cannot hold a statement past them.
struct RequestControl {
    // True once the statement must stop (interrupted, or past its deadline). Asked while a request
    // waits or transfers (libcurl's progress callback) and while waiting to retry. Empty: never.
    std::function<bool()> stop;
    // Throws the statement's InterruptException / TimeoutException when it must stop. Called between
    // requests and after a request that was given up. Empty: never.
    std::function<void()> check;
    // The statement's deadline: no request, or wait before a retry, lasts longer.
    std::optional<std::chrono::steady_clock::time_point> deadline;
};

struct EmbeddingOptions {
    std::string provider; // lower case, canonical (open-ai -> openai)
    std::string model;
    std::optional<int64_t> dimensions;
    std::optional<std::string> option; // region (google-vertex, amazon-bedrock) or endpoint (ollama)
    RequestControl control;
};

// The canonical provider name; throws RuntimeException for unknown providers.
std::string canonicalProvider(const std::string& name);
// Checks the options (dimensions supported, keys present) before any request.
void validate(const EmbeddingOptions& options);
// The embedding of one text. Throws RuntimeException on HTTP or response errors.
std::vector<float> embed(const EmbeddingOptions& options, const std::string& text);
// RG-02: the embeddings of several texts, in order. openai and voyageai take an array of inputs:
// up to batchSize texts per request; the other providers get one request per text.
std::vector<std::vector<float>> embedMany(const EmbeddingOptions& options, const std::vector<std::string>& texts,
    size_t batchSize = 96);
// Whether a provider takes several texts per request.
bool batches(const EmbeddingOptions& options);

} // namespace creekdb::llm
