// See embedding.h. Requests and responses are small JSON documents built and read with the host
// JSON DOM of the json extension.
#include "extension/curl_init.h"
#include "extension/llm/embedding.h"

#include <curl/curl.h>

#include <algorithm>
#include <cctype>
#include <cstring>
#include <chrono>
#include <cstdlib>
#include <optional>
#include <thread>

#include "common/redact.h"
#include "extension/json/json_host.h"
#include "creekdb/exception.h"

namespace creekdb::llm {

namespace {

using json::Node;

std::string lower(std::string s) {
    std::transform(s.begin(), s.end(), s.begin(), [](unsigned char c) { return std::tolower(c); });
    return s;
}

std::string env(const char* name) {
    const char* v = std::getenv(name);
    return v ? v : "";
}

std::string requireEnv(const EmbeddingOptions& o, const char* name) {
    std::string v = env(name);
    if (v.empty()) {
        throw RuntimeException("CREATE_EMBEDDING: set the environment variable " + std::string(name) +
                               " to use provider " + o.provider + ".");
    }
    return v;
}

Node string(std::string s) {
    Node n;
    n.kind = Node::Kind::STRING;
    n.text = std::move(s);
    return n;
}

Node integer(int64_t v) {
    Node n;
    n.kind = Node::Kind::INTEGER;
    n.integer = v;
    return n;
}

Node object(std::vector<std::pair<std::string, Node>> members) {
    Node n;
    n.kind = Node::Kind::OBJECT;
    n.members = std::move(members);
    return n;
}

Node array(std::vector<Node> elements) {
    Node n;
    n.kind = Node::Kind::ARRAY;
    n.elements = std::move(elements);
    return n;
}

const Node* member(const Node* n, const std::string& name) {
    if (!n || n->kind != Node::Kind::OBJECT) {
        return nullptr;
    }
    for (const auto& [k, v] : n->members) {
        if (k == name) {
            return &v;
        }
    }
    return nullptr;
}

const Node* element(const Node* n, size_t i) {
    return n && n->kind == Node::Kind::ARRAY && i < n->elements.size() ? &n->elements[i] : nullptr;
}

size_t appendBody(char* data, size_t size, size_t count, void* out) {
    static_cast<std::string*>(out)->append(data, size * count);
    return size * count;
}

struct HttpResponse {
    long status = 0;
    std::string body;
    double retryAfter = -1; // seconds, from a Retry-After header that gives a number; -1: none
};

// Response headers: only Retry-After is of interest.
size_t readHeader(char* data, size_t size, size_t count, void* out) {
    std::string line = lower(std::string(data, size * count));
    static const std::string name = "retry-after:";
    if (line.rfind(name, 0) == 0) {
        char* end = nullptr;
        const double seconds = std::strtod(line.c_str() + name.size(), &end);
        if (end != line.c_str() + name.size() && seconds >= 0) {
            static_cast<HttpResponse*>(out)->retryAfter = seconds;
        }
    }
    return size * count;
}

// libcurl's progress callback: called while a request connects, waits and transfers (at least about
// once a second). A non-zero return gives the request up.
int stopRequested(void* control, curl_off_t, curl_off_t, curl_off_t, curl_off_t) {
    const auto& c = *static_cast<const RequestControl*>(control);
    return c.stop && c.stop() ? 1 : 0;
}

HttpResponse postOnce(const RequestControl& control, const std::string& url, const std::vector<std::string>& headers,
    const std::string& body, const std::string& sigv4, const std::string& userpwd) {
    if (control.check) {
        control.check(); // between requests
    }
    creekdb::extension::ensureCurlInitialized();
    CURL* curl = curl_easy_init();
    if (!curl) {
        throw RuntimeException("CREATE_EMBEDDING: cannot start an HTTP request.");
    }
    curl_slist* list = nullptr;
    for (const auto& h : headers) {
        list = curl_slist_append(list, h.c_str());
    }
    HttpResponse response;
    char error[CURL_ERROR_SIZE] = {0};
    curl_easy_setopt(curl, CURLOPT_URL, url.c_str());
    curl_easy_setopt(curl, CURLOPT_HTTPHEADER, list);
    curl_easy_setopt(curl, CURLOPT_POSTFIELDS, body.c_str());
    curl_easy_setopt(curl, CURLOPT_POSTFIELDSIZE_LARGE, static_cast<curl_off_t>(body.size()));
    curl_easy_setopt(curl, CURLOPT_WRITEFUNCTION, &appendBody);
    curl_easy_setopt(curl, CURLOPT_WRITEDATA, &response.body);
    curl_easy_setopt(curl, CURLOPT_HEADERFUNCTION, &readHeader);
    curl_easy_setopt(curl, CURLOPT_HEADERDATA, &response);
    curl_easy_setopt(curl, CURLOPT_ERRORBUFFER, error);
    curl_easy_setopt(curl, CURLOPT_CONNECTTIMEOUT, 30L);
    // 300 s for one request, less when the statement's timeout ends sooner.
    long limitMs = 300000;
    if (control.deadline) {
        const auto left = std::chrono::duration_cast<std::chrono::milliseconds>(
            *control.deadline - std::chrono::steady_clock::now()).count();
        // A little past the deadline, so that a request cut here is seen as the statement's timeout below.
        limitMs = static_cast<long>(std::clamp<int64_t>(left + 20, 1, limitMs));
    }
    curl_easy_setopt(curl, CURLOPT_TIMEOUT_MS, limitMs);
    curl_easy_setopt(curl, CURLOPT_NOSIGNAL, 1L);
    curl_easy_setopt(curl, CURLOPT_NOPROGRESS, 0L);
    curl_easy_setopt(curl, CURLOPT_XFERINFOFUNCTION, &stopRequested);
    curl_easy_setopt(curl, CURLOPT_XFERINFODATA, &control);
    // A provider is an HTTP API: no file://, ftp://, gopher:// ... whatever the URL says, and no
    // redirect to one (redirects are not followed at all).
    curl_easy_setopt(curl, CURLOPT_PROTOCOLS_STR, "http,https");
    curl_easy_setopt(curl, CURLOPT_REDIR_PROTOCOLS_STR, "http,https");
    curl_easy_setopt(curl, CURLOPT_FOLLOWLOCATION, 0L);
    if (!sigv4.empty()) {
        curl_easy_setopt(curl, CURLOPT_AWS_SIGV4, sigv4.c_str());
        curl_easy_setopt(curl, CURLOPT_USERPWD, userpwd.c_str());
    }
    const CURLcode code = curl_easy_perform(curl);
    curl_easy_getinfo(curl, CURLINFO_RESPONSE_CODE, &response.status);
    curl_slist_free_all(list);
    curl_easy_cleanup(curl);
    if (code != CURLE_OK && control.check) {
        control.check(); // given up for the statement's interrupt or timeout: that is the error
    }
    if (code != CURLE_OK) {
        // The message goes to whoever ran the statement; the endpoint may be the server's own setting
        // (CREEKDB_EMBEDDING_ENDPOINT, a proxy with credentials): no password of a URL in it.
        throw RuntimeException(redactSecrets("CREATE_EMBEDDING: request to " + url + " failed: " +
                                             (error[0] ? error : curl_easy_strerror(code))));
    }
    return response;
}

// A provider that limits the rate (429) or is overloaded (503) is asked again, up to three more times:
// after the seconds its Retry-After names (at most 30), else after 0.5, 1 and 2 s. Never past the
// statement's deadline, and an interrupt ends the wait. Without this one 429 among the requests of a
// statement failed it, and what the earlier requests had embedded was thrown away.
HttpResponse post(const RequestControl& control, const std::string& url, const std::vector<std::string>& headers,
    const std::string& body, const std::string& sigv4 = "", const std::string& userpwd = "") {
    using Clock = std::chrono::steady_clock;
    for (int attempt = 0;; ++attempt) {
        auto response = postOnce(control, url, headers, body, sigv4, userpwd);
        if ((response.status != 429 && response.status != 503) || attempt == 3) {
            return response;
        }
        const double seconds = response.retryAfter >= 0 ? std::min(response.retryAfter, 30.0) : 0.5 * (1 << attempt);
        const auto until = Clock::now() + std::chrono::duration_cast<Clock::duration>(std::chrono::duration<double>(seconds));
        if (control.deadline && until > *control.deadline) {
            return response; // the wait does not fit into the statement's timeout: the provider's answer stands
        }
        while (Clock::now() < until) {
            if (control.stop && control.stop()) {
                break;
            }
            std::this_thread::sleep_for(std::min<Clock::duration>(std::chrono::milliseconds(20), until - Clock::now()));
        }
        if (control.check) {
            control.check();
        }
    }
}

// What a failed request may say in an error that goes to the client: the provider's own message, when
// the body is the JSON error document providers send ({"error": {"message": ...}}, {"error": "..."},
// {"message": ...}, {"detail": ...}), cut to 160 characters and redacted. Nothing else of the body:
// the endpoint can be any host the server reaches, and its answer is not the client's to read.
std::string providerMessage(const std::string& body) {
    const auto parsed = json::parse(body);
    const Node* root = parsed ? &*parsed : nullptr;
    const Node* text = nullptr;
    if (const Node* error = member(root, "error")) {
        text = error->kind == Node::Kind::STRING ? error : member(error, "message");
    }
    for (const char* name : {"message", "detail"}) {
        if (!text) {
            text = member(root, name);
        }
    }
    if (!text || text->kind != Node::Kind::STRING) {
        return "";
    }
    std::string out = text->text.substr(0, 160);
    for (char& c : out) {
        if (static_cast<unsigned char>(c) < 0x20 || c == 0x7f) {
            c = ' ';
        }
    }
    return redactSecrets(out);
}

std::string httpFailure(const EmbeddingOptions& o, const HttpResponse& response) {
    const std::string message = providerMessage(response.body);
    return "CREATE_EMBEDDING: " + o.provider + " answered HTTP " + std::to_string(response.status) +
           (message.empty() ? "." : ": " + message);
}

// An endpoint is where requests, and for most providers the credentials, go: http or https only.
void requireHttp(const std::string& endpoint, const char* what) {
    const std::string start = lower(endpoint.substr(0, 8));
    if (start.rfind("http://", 0) != 0 && start.rfind("https://", 0) != 0) {
        throw RuntimeException(std::string("CREATE_EMBEDDING: ") + what + " must be an http:// or https:// URL.");
        // (The value itself is not quoted: it may hold credentials.)
    }
}

// The URL of a provider: CREEKDB_EMBEDDING_ENDPOINT replaces `base` (scheme and host).
// A model name as one segment of a URL path: what RFC 3986 allows in a segment stays (Bedrock ids
// carry ':'), the rest ('/', '?', '#', '%', spaces, non-ASCII) is percent-encoded.
std::string pathSegment(const std::string& s) {
    static const char* hex = "0123456789ABCDEF";
    std::string out;
    for (unsigned char c : s) {
        if (std::isalnum(c) || std::strchr("-._~:@!$&'()*+,;=", c) != nullptr) {
            out += static_cast<char>(c);
        } else {
            out += '%';
            out += hex[c >> 4];
            out += hex[c & 15];
        }
    }
    return out;
}

std::string url(const std::string& base, const std::string& path) {
    std::string root = env("CREEKDB_EMBEDDING_ENDPOINT");
    if (root.empty()) {
        root = base;
    } else {
        requireHttp(root, "CREEKDB_EMBEDDING_ENDPOINT");
    }
    while (!root.empty() && root.back() == '/') {
        root.pop_back();
    }
    return root + path;
}

// The region becomes part of the host name the credentials are sent to, so it must be a region name of
// the provider and nothing else: lower-case words and digits joined by '-', as us-central1, europe-west4
// (Google Cloud) and us-east-1, us-gov-west-1 (AWS). No '.', '/', '@', ':', '?' or '#'.
std::string region(const EmbeddingOptions& o, const char* fallback) {
    const std::string r = o.option.value_or(fallback);
    const bool aws = o.provider == "amazon-bedrock";
    size_t i = 0;
    const auto run = [&](auto&& accept) {
        const size_t start = i;
        while (i < r.size() && accept(static_cast<unsigned char>(r[i]))) {
            ++i;
        }
        return i - start;
    };
    const auto letter = [](unsigned char c) { return c >= 'a' && c <= 'z'; };
    const auto digit = [](unsigned char c) { return c >= '0' && c <= '9'; };
    bool ok = r.size() <= 40 && run(letter) >= 2;
    size_t words = 1;
    while (ok && i < r.size() && r[i] == '-') {
        ++i;
        if (aws && i < r.size() && digit(static_cast<unsigned char>(r[i]))) {
            ok = words >= 2 && run(digit) >= 1 && i == r.size(); // the number ends an AWS region: us-east-1
            break;
        }
        ok = run(letter) >= 1;
        ++words;
        if (!aws && ok && i < r.size() && digit(static_cast<unsigned char>(r[i]))) {
            ok = run(digit) >= 1 && i == r.size(); // the number ends a Google Cloud region: us-central1
            break;
        }
    }
    // Both forms end in their number, after at least two words.
    ok = ok && i == r.size() && words >= 2 && digit(static_cast<unsigned char>(r.back()));
    if (!ok) {
        throw RuntimeException("CREATE_EMBEDDING: '" + redactSecrets(r.substr(0, 60)) + "' is not a region of " + o.provider +
                               (aws ? " (such as us-east-1)." : " (such as us-central1)."));
    }
    return r;
}

// ollama's server: the option, else CREEKDB_EMBEDDING_ENDPOINT, else the local default.
std::string ollamaRoot(const EmbeddingOptions& o) {
    std::string root = o.option.value_or("");
    if (root.empty()) {
        root = env("CREEKDB_EMBEDDING_ENDPOINT");
    }
    if (root.empty()) {
        root = "http://localhost:11434";
    }
    requireHttp(root, "the endpoint of provider ollama");
    while (!root.empty() && root.back() == '/') {
        root.pop_back();
    }
    return root;
}

// The answer as JSON; what is not JSON is an unexpected response (its text is not quoted).
std::optional<Node> parseAnswer(const EmbeddingOptions& o, const std::string& body) {
    auto parsed = json::parse(body);
    if (!parsed) {
        throw RuntimeException("CREATE_EMBEDDING: unexpected response from " + o.provider + ": not JSON.");
    }
    return parsed;
}

std::vector<float> floats(const Node* values, const EmbeddingOptions& o, const std::string& body) {
    (void)body; // not quoted: see providerMessage
    if (!values || values->kind != Node::Kind::ARRAY) {
        throw RuntimeException("CREATE_EMBEDDING: unexpected response from " + o.provider +
                               ": no embedding where the provider's format has one.");
    }
    std::vector<float> out;
    out.reserve(values->elements.size());
    for (const auto& v : values->elements) {
        switch (v.kind) {
        case Node::Kind::DOUBLE: out.push_back(static_cast<float>(v.number)); break;
        case Node::Kind::INTEGER: out.push_back(static_cast<float>(v.integer)); break;
        case Node::Kind::UNSIGNED: out.push_back(static_cast<float>(v.unsignedValue)); break;
        default:
            throw RuntimeException("CREATE_EMBEDDING: unexpected response from " + o.provider +
                                   ": an embedding holds something that is not a number.");
        }
    }
    return out;
}

} // namespace

std::string canonicalProvider(const std::string& name) {
    const std::string p = lower(name);
    if (p == "openai" || p == "open-ai") {
        return "openai";
    }
    if (p == "voyageai" || p == "voyage-ai") {
        return "voyageai";
    }
    if (p == "google-gemini" || p == "google-vertex" || p == "amazon-bedrock" || p == "ollama" || p == "local") {
        return p;
    }
    throw RuntimeException("CREATE_EMBEDDING: unknown provider " + name +
                           ". Providers: openai, voyageai, google-gemini, google-vertex, amazon-bedrock, ollama, local.");
}

void validate(const EmbeddingOptions& o) {
    const std::string& p = o.provider;
    if (o.dimensions && *o.dimensions <= 0) {
        throw RuntimeException("CREATE_EMBEDDING: dimensions must be positive.");
    }
    if (o.dimensions && p == "ollama") {
        throw RuntimeException("CREATE_EMBEDDING: provider ollama does not take dimensions.");
    }
    if (p == "local") {
        if (lower(o.model) != "hash") {
            throw RuntimeException("CREATE_EMBEDDING: the local provider has the model 'hash' (feature hashing on the "
                                   "GPU); no model is downloaded.");
        }
        if (o.option) {
            throw RuntimeException("CREATE_EMBEDDING: provider local takes no region or endpoint.");
        }
        return;
    }
    if (o.option && (p == "openai" || p == "voyageai" || p == "google-gemini")) {
        throw RuntimeException("CREATE_EMBEDDING: provider " + p + " takes no region or endpoint.");
    }
    if (p == "ollama") {
        ollamaRoot(o);
    } else if (const std::string root = env("CREEKDB_EMBEDDING_ENDPOINT"); !root.empty()) {
        requireHttp(root, "CREEKDB_EMBEDDING_ENDPOINT");
    }
    if (p == "openai") {
        requireEnv(o, "OPENAI_API_KEY");
    } else if (p == "voyageai") {
        requireEnv(o, "VOYAGE_API_KEY");
    } else if (p == "google-gemini") {
        requireEnv(o, "GOOGLE_GEMINI_API_KEY");
    } else if (p == "google-vertex") {
        region(o, "us-central1");
        requireEnv(o, "GOOGLE_VERTEX_ACCESS_KEY");
        requireEnv(o, "GOOGLE_CLOUD_PROJECT_ID");
    } else if (p == "amazon-bedrock") {
        region(o, "us-east-1");
        requireEnv(o, "AWS_ACCESS_KEY");
        requireEnv(o, "AWS_SECRET_ACCESS_KEY");
    }
}

std::vector<float> embed(const EmbeddingOptions& o, const std::string& text) {
    const std::string& p = o.provider;
    std::string target;
    std::vector<std::string> headers{"Content-Type: application/json"};
    Node body;
    std::string sigv4, userpwd;
    if (p == "openai" || p == "voyageai") {
        const bool openai = p == "openai";
        target = openai ? url("https://api.openai.com", "/v1/embeddings")
                        : url("https://api.voyageai.com", "/v1/embeddings");
        headers.push_back("Authorization: Bearer " + requireEnv(o, openai ? "OPENAI_API_KEY" : "VOYAGE_API_KEY"));
        body = object({{"model", string(o.model)}, {"input", string(text)}});
        if (o.dimensions) {
            body.members.emplace_back(openai ? "dimensions" : "output_dimension", integer(*o.dimensions));
        }
    } else if (p == "google-gemini") {
        target = url("https://generativelanguage.googleapis.com", "/v1beta/models/" + pathSegment(o.model) + ":embedContent");
        headers.push_back("x-goog-api-key: " + requireEnv(o, "GOOGLE_GEMINI_API_KEY"));
        body = object({{"model", string("models/" + o.model)},
                       {"content", object({{"parts", array({object({{"text", string(text)}})})}})}});
        if (o.dimensions) {
            body.members.emplace_back("outputDimensionality", integer(*o.dimensions));
        }
    } else if (p == "google-vertex") {
        const std::string where = region(o, "us-central1");
        target = url("https://" + where + "-aiplatform.googleapis.com",
                     "/v1/projects/" + pathSegment(requireEnv(o, "GOOGLE_CLOUD_PROJECT_ID")) + "/locations/" + where +
                         "/publishers/google/models/" + pathSegment(o.model) + ":predict");
        headers.push_back("Authorization: Bearer " + requireEnv(o, "GOOGLE_VERTEX_ACCESS_KEY"));
        body = object({{"instances", array({object({{"content", string(text)}})})}});
        if (o.dimensions) {
            body.members.emplace_back("parameters", object({{"outputDimensionality", integer(*o.dimensions)}}));
        }
    } else if (p == "amazon-bedrock") {
        const std::string where = region(o, "us-east-1");
        target = url("https://bedrock-runtime." + where + ".amazonaws.com", "/model/" + pathSegment(o.model) + "/invoke");
        headers.push_back("Accept: application/json");
        if (const std::string token = env("AWS_SESSION_TOKEN"); !token.empty()) {
            headers.push_back("x-amz-security-token: " + token);
        }
        sigv4 = "aws:amz:" + where + ":bedrock";
        userpwd = requireEnv(o, "AWS_ACCESS_KEY") + ":" + requireEnv(o, "AWS_SECRET_ACCESS_KEY");
        body = object({{"inputText", string(text)}});
        if (o.dimensions) {
            body.members.emplace_back("dimensions", integer(*o.dimensions));
        }
    } else { // ollama
        target = ollamaRoot(o) + "/api/embeddings";
        body = object({{"model", string(o.model)}, {"prompt", string(text)}});
    }
    const auto response = post(o.control, target, headers, json::write(body), sigv4, userpwd);
    if (response.status != 200) {
        throw RuntimeException(httpFailure(o, response));
    }
    const auto parsed = parseAnswer(o, response.body);
    const Node* root = parsed ? &*parsed : nullptr;
    if (p == "openai" || p == "voyageai") {
        return floats(member(element(member(root, "data"), 0), "embedding"), o, response.body);
    }
    if (p == "google-gemini") {
        return floats(member(member(root, "embedding"), "values"), o, response.body);
    }
    if (p == "google-vertex") {
        return floats(member(member(element(member(root, "predictions"), 0), "embeddings"), "values"), o,
                      response.body);
    }
    return floats(member(root, "embedding"), o, response.body); // amazon-bedrock, ollama
}

bool batches(const EmbeddingOptions& o) {
    return o.provider == "openai" || o.provider == "voyageai";
}

std::vector<std::vector<float>> embedMany(const EmbeddingOptions& o, const std::vector<std::string>& texts,
    size_t batchSize) {
    std::vector<std::vector<float>> out;
    out.reserve(texts.size());
    if (!batches(o) || batchSize <= 1) {
        for (const auto& t : texts) {
            out.push_back(embed(o, t));
        }
        return out;
    }
    const bool openai = o.provider == "openai";
    const std::string target = openai ? url("https://api.openai.com", "/v1/embeddings")
                                      : url("https://api.voyageai.com", "/v1/embeddings");
    const std::vector<std::string> headers{"Content-Type: application/json",
        "Authorization: Bearer " + requireEnv(o, openai ? "OPENAI_API_KEY" : "VOYAGE_API_KEY")};
    for (size_t lo = 0; lo < texts.size(); lo += batchSize) {
        const size_t hi = std::min(texts.size(), lo + batchSize);
        std::vector<Node> inputs;
        for (size_t i = lo; i < hi; ++i) {
            inputs.push_back(string(texts[i]));
        }
        Node body = object({{"model", string(o.model)}, {"input", array(std::move(inputs))}});
        if (o.dimensions) {
            body.members.emplace_back(openai ? "dimensions" : "output_dimension", integer(*o.dimensions));
        }
        const auto response = post(o.control, target, headers, json::write(body));
        if (response.status != 200) {
            throw RuntimeException(httpFailure(o, response));
        }
        const auto parsed = parseAnswer(o, response.body);
        const Node* data = member(parsed ? &*parsed : nullptr, "data");
        if (!data || data->kind != Node::Kind::ARRAY || data->elements.size() != hi - lo) {
            throw RuntimeException("CREATE_EMBEDDING: " + o.provider + " answered " +
                                   std::to_string(data && data->kind == Node::Kind::ARRAY ? data->elements.size() : 0) +
                                   " embeddings for " + std::to_string(hi - lo) + " texts.");
        }
        std::vector<std::vector<float>> batch(hi - lo);
        // One answer per input: as many answers as inputs (checked above) and no position twice, so
        // none is left without one.
        std::vector<bool> filled(hi - lo, false);
        for (size_t k = 0; k < data->elements.size(); ++k) {
            const Node& item = data->elements[k];
            // The answer names each input's position; without it, the order of the inputs.
            size_t at = k;
            if (const Node* index = member(&item, "index"); index && index->kind == Node::Kind::INTEGER) {
                at = static_cast<size_t>(index->integer);
            } else if (index && index->kind == Node::Kind::UNSIGNED) {
                at = static_cast<size_t>(index->unsignedValue);
            }
            if (at >= batch.size()) {
                throw RuntimeException("CREATE_EMBEDDING: " + o.provider + " answered an embedding for input " +
                                       std::to_string(at) + " of " + std::to_string(batch.size()) + ".");
            }
            if (filled[at]) {
                throw RuntimeException("CREATE_EMBEDDING: " + o.provider + " answered two embeddings for input " +
                                       std::to_string(at) + " and none for another of the " +
                                       std::to_string(batch.size()) + " texts.");
            }
            filled[at] = true;
            batch[at] = floats(member(&item, "embedding"), o, response.body);
        }
        for (auto& e : batch) {
            out.push_back(std::move(e));
        }
    }
    return out;
}

} // namespace creekdb::llm
