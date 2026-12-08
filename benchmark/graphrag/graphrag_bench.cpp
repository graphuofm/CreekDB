// RG-04: GraphRAG retrieval benchmark. A synthetic corpus (chunks of topic words that mention
// entities) is loaded through COPY, embedded with CREATE_EMBEDDING (local provider, on the GPU) and
// indexed (vector + full text). Two retrieval workloads then run on the GPU through creekdb::Connection
// and on a single-threaded CPU baseline that implements the same semantics on host arrays:
//
//   vector   top-k chunks by cosine distance (CPU: exact brute force)
//   graphrag vector top-k and keyword top-k fused by reciprocal rank (60 + rank), expanded through
//            shared entities, reranked by support + 0.01 x cosine similarity, top-k (the RG-01 query;
//            CPU: brute force, BM25 over whitespace tokens, adjacency lists)
//
// Reported: import and index times, per-query latency (mean, p50, p95), throughput, recall@k of the
// GPU vector search against the exact CPU answer, and overlap@k of the two graphrag answers (the
// keyword scorers differ in tokenisation and stemming, so overlap is below 1 by design).
//
// The two columns of times are not the same work, and the report says so: a GPU time is a whole statement
// through creekdb::Connection (bind, plan, execute, rows to the host), a CPU time the bare search function on
// host arrays. Above 50,000 chunks (graph/vector_index.h exactThreshold) the GPU vector index is CAGRA,
// approximate, against an exact CPU scan: recall@k then measures the approximation.
//
//   graphrag_bench [--chunks N] [--topics T] [--dim D] [--queries Q] [--k K] [--seed S] [--json FILE]
//                  [--deterministic] [--profile]
//   agent workloads (aiwork), each section only when its option is given:
//     --batches 1,16,256,4096     N query vectors per statement (QUERY_VECTOR_INDEX_BATCH, QUERY_HYBRID_INDEX_BATCH)
//     --connections 1,8,64        C connections, one query per statement, without and with cross-connection
//                                 batching (--window-ms W, default 2)
//     --mixed-seconds S           a writer inserts chunks while --readers R (default 4) connections query:
//                                 reader latency, time to visible, index rebuilds
//   "graphrag GPU hybrid fn" is the graphrag query with QUERY_HYBRID_INDEX in place of the written-out fusion.
//   graphrag_bench --smoke      small data; checks recall@k = 1 (exact index) and that two runs of the
//                               GPU workload give identical answers; exit status 1 otherwise
//
// The corpus is written as CSV files under the system temp directory and removed at exit. Final
// measurements belong to the test phase (guide/11 RG-04): run on an idle GPU.

#include <algorithm>
#include <chrono>
#include <cmath>
#include <cstdio>
#include <cstdlib>
#include <filesystem>
#include <fstream>
#include <map>
#include <numeric>
#include <random>
#include <set>
#include <atomic>
#include <mutex>
#include <sstream>
#include <thread>
#include <string>
#include <dlfcn.h>
#include <unistd.h>
#include <unordered_map>
#include <vector>

#include "creekdb/creekdb.h"

using namespace creekdb;
using Clock = std::chrono::steady_clock;

namespace {

// VectorIndexOptions::exactThreshold (graph/vector_index.h): up to this many vectors the GPU index is exact.
constexpr int EXACT_INDEX_CHUNKS = 50000;

struct Options {
    int chunks = 20000;
    int topics = 50;
    int dim = 128;
    int queries = 200;
    int k = 10;
    int words = 24;
    uint64_t seed = 1;
    bool smoke = false;
    bool profile = false; // print PROFILE of both statements for the first query (warm), then go on
    bool deterministic = false; // CALL gpu_deterministic = true
    // Agent workloads (aiwork): empty lists skip the section.
    std::vector<int> batches;     // query vectors per statement
    std::vector<int> connections; // concurrent connections, one query per statement
    int windowMs = 2;             // gpu_batch_window_ms of the batched half of the connections section
    double mixedSeconds = 0;      // a writer inserts chunks while readers query
    int readers = 4;
    std::string json;
};

double ms(Clock::time_point a, Clock::time_point b) {
    return std::chrono::duration<double, std::milli>(b - a).count();
}

// tools/cupti_count (when preloaded): CUDA launches and waits since the last mark.
void cuptiMark(const std::string& label, int verbosity = 0) {
    using MarkFn = void (*)(const char*, int);
    static auto fn = reinterpret_cast<MarkFn>(dlsym(RTLD_DEFAULT, "cupti_mark"));
    if (fn) fn(label.c_str(), verbosity);
}

struct Stats {
    double mean = 0, p50 = 0, p95 = 0, p99 = 0, qps = 0;
};

std::vector<int> intList(const std::string& text) {
    std::vector<int> out;
    std::stringstream in(text);
    for (std::string part; std::getline(in, part, ',');) out.push_back(std::stoi(part));
    return out;
}

Stats stats(std::vector<double> v) {
    Stats s;
    if (v.empty()) return s;
    std::sort(v.begin(), v.end());
    s.mean = std::accumulate(v.begin(), v.end(), 0.0) / v.size();
    s.p50 = v[v.size() / 2];
    s.p95 = v[std::min(v.size() - 1, static_cast<size_t>(v.size() * 0.95))];
    s.p99 = v[std::min(v.size() - 1, static_cast<size_t>(v.size() * 0.99))];
    s.qps = 1000.0 / s.mean;
    return s;
}

// ---- corpus

struct Corpus {
    std::vector<std::string> text;
    std::vector<int> topic;
    std::vector<std::vector<int>> mentions; // entity ids per chunk
    int numEntities = 0;
    std::vector<std::string> queryText;
};

// n in letters (base 26). Words are letters only and end in 'q', so the full-text tokenizer keeps them
// whole and no stemming rule changes them: both keyword scorers see the same tokens.
std::string letters(uint64_t n) {
    std::string s;
    do {
        s += static_cast<char>('a' + n % 26);
        n /= 26;
    } while (n > 0);
    return s;
}

std::string topicWord(int t, uint64_t i) {
    return "t" + letters(static_cast<uint64_t>(t)) + "w" + letters(i) + "q";
}

std::string commonWord(uint64_t i) {
    return "cm" + letters(i) + "q";
}

Corpus makeCorpus(const Options& o) {
    std::mt19937_64 rng(o.seed);
    Corpus c;
    const int topicWords = 40, commonWords = 200, entitiesPerTopic = 20;
    c.numEntities = o.topics * entitiesPerTopic;
    auto word = [&](int t) {
        if (rng() % 10 < 7) return topicWord(t, rng() % topicWords);
        return commonWord(rng() % commonWords);
    };
    for (int i = 0; i < o.chunks; ++i) {
        const int t = static_cast<int>(rng() % o.topics);
        std::string s;
        for (int w = 0; w < o.words; ++w) s += (w ? " " : "") + word(t);
        c.text.push_back(s);
        c.topic.push_back(t);
        std::vector<int> m{t * entitiesPerTopic + static_cast<int>(rng() % entitiesPerTopic),
            t * entitiesPerTopic + static_cast<int>(rng() % entitiesPerTopic)};
        if (rng() % 10 == 0) m.push_back(static_cast<int>(rng() % c.numEntities));
        std::sort(m.begin(), m.end());
        m.erase(std::unique(m.begin(), m.end()), m.end());
        c.mentions.push_back(m);
    }
    for (int q = 0; q < o.queries; ++q) {
        const int t = static_cast<int>(rng() % o.topics);
        std::string s;
        for (int w = 0; w < 4; ++w) s += (w ? " " : "") + topicWord(t, rng() % topicWords);
        c.queryText.push_back(s + " " + commonWord(rng() % commonWords));
    }
    return c;
}

// ---- engine helpers

std::unique_ptr<QueryResult> must(std::unique_ptr<QueryResult> r, const std::string& what) {
    for (QueryResult* x = r.get(); x; x = x->getNextResult()) {
        if (!x->isSuccess()) {
            std::fprintf(stderr, "%s failed: %s\n", what.c_str(), x->getErrorMessage().c_str());
            std::exit(2);
        }
    }
    return r;
}

std::vector<float> floats(const Value& v) {
    std::vector<float> out;
    for (const auto& c : v.children()) out.push_back(c.type().id() == TypeID::DOUBLE ? static_cast<float>(c.get<double>()) : c.get<float>());
    return out;
}

Value vectorValue(const std::vector<float>& v) {
    std::vector<Value> e;
    for (float x : v) e.push_back(Value(static_cast<double>(x)));
    return Value::nested(LogicalType::list(LogicalType(TypeID::DOUBLE)), e);
}

int64_t asInt(const Value& v) {
    return v.type().id() == TypeID::INT32 ? v.get<int32_t>() : v.get<int64_t>();
}

std::string graphRagQuery(int dim) {
    const std::string vec = "CAST($v AS FLOAT[" + std::to_string(dim) + "])";
    return "CALL { "
    "  CALL QUERY_VECTOR_INDEX('Chunk', 'chunk_emb', $v, $k) YIELD node, distance "
    "  RETURN node AS hit, 1.0 / (60 + rank() OVER (ORDER BY distance)) AS s "
    "  UNION ALL "
    "  CALL QUERY_FTS_INDEX('Chunk', 'chunk_text', $text, TOP := $k) YIELD node, score "
    "  RETURN node AS hit, 1.0 / (60 + rank() OVER (ORDER BY score DESC)) AS s "
    "} "
    "WITH hit, sum(s) AS rrf "
    "MATCH (hit)-[:Mentions]->(e:Entity)<-[:Mentions]-(c:Chunk) "
    "WITH c, sum(rrf) AS support "
    "RETURN c.id, support + 0.01 * array_cosine_similarity(c.emb, " + vec + ") AS final "
    "ORDER BY final DESC, c.id LIMIT $k";
}

// The same retrieval with the fusion as one GPU operation (QUERY_HYBRID_INDEX, aiwork).
std::string graphRagHybridQuery(int dim) {
    const std::string vec = "CAST($v AS FLOAT[" + std::to_string(dim) + "])";
    return "CALL QUERY_HYBRID_INDEX('Chunk', 'chunk_emb', 'chunk_text', $v, $text, $k, top := 2 * $k) YIELD node AS hit, score AS rrf "
    "MATCH (hit)-[:Mentions]->(e:Entity)<-[:Mentions]-(c:Chunk) "
    "WITH c, sum(rrf) AS support "
    "RETURN c.id, support + 0.01 * array_cosine_similarity(c.emb, " + vec + ") AS final "
    "ORDER BY final DESC, c.id LIMIT $k";
}

// ---- CPU baseline

struct CpuIndex {
    int dim = 0;
    std::vector<float> emb; // row-major, normalised rows
    std::vector<float> norm;
    // BM25 over whitespace tokens
    std::unordered_map<std::string, std::vector<std::pair<int, int>>> postings; // token -> (chunk, tf)
    std::vector<int> length;
    double avgLength = 0;
    std::vector<std::vector<int>> mentions, mentionedBy;
};

std::vector<std::pair<double, int>> cpuVectorTopK(const CpuIndex& ix, const std::vector<float>& q, int k) {
    const int n = static_cast<int>(ix.length.size());
    double qn = 0;
    for (float x : q) qn += static_cast<double>(x) * x;
    qn = std::sqrt(qn);
    std::vector<std::pair<double, int>> all;
    all.reserve(n);
    for (int i = 0; i < n; ++i) {
        const float* row = ix.emb.data() + static_cast<size_t>(i) * ix.dim;
        double dot = 0;
        for (int j = 0; j < ix.dim; ++j) dot += static_cast<double>(row[j]) * q[j];
        const double cosDist = ix.norm[i] > 0 && qn > 0 ? 1 - dot / (ix.norm[i] * qn) : 1;
        all.push_back({cosDist, i});
    }
    const int kk = std::min(k, n);
    std::partial_sort(all.begin(), all.begin() + kk, all.end());
    all.resize(kk);
    return all;
}

std::vector<std::pair<double, int>> cpuKeywordTopK(const CpuIndex& ix, const std::string& text, int k) {
    std::unordered_map<int, double> score;
    std::istringstream in(text);
    const double n = static_cast<double>(ix.length.size()), k1 = 1.2, b = 0.75;
    for (std::string t; in >> t;) {
        auto it = ix.postings.find(t);
        if (it == ix.postings.end()) continue;
        const double df = static_cast<double>(it->second.size());
        const double idf = std::log((n - df + 0.5) / (df + 0.5) + 1);
        for (auto [doc, tf] : it->second) {
            score[doc] += idf * tf * (k1 + 1) / (tf + k1 * (1 - b + b * ix.length[doc] / ix.avgLength));
        }
    }
    std::vector<std::pair<double, int>> all;
    for (auto& [d, s] : score) all.push_back({-s, d});
    const int kk = std::min<int>(k, static_cast<int>(all.size()));
    std::partial_sort(all.begin(), all.begin() + kk, all.end());
    all.resize(kk);
    return all;
}

std::vector<int> cpuGraphRag(const CpuIndex& ix, const std::vector<float>& q, const std::string& text, int k) {
    std::unordered_map<int, double> rrf;
    auto vec = cpuVectorTopK(ix, q, k);
    auto kw = cpuKeywordTopK(ix, text, k);
    // rank() with ties sharing the lower rank, as the window function.
    for (size_t r = 0; r < vec.size(); ++r) {
        size_t rank = r;
        while (rank > 0 && vec[rank - 1].first == vec[r].first) --rank;
        rrf[vec[r].second] += 1.0 / (60 + rank + 1);
    }
    for (size_t r = 0; r < kw.size(); ++r) {
        size_t rank = r;
        while (rank > 0 && kw[rank - 1].first == kw[r].first) --rank;
        rrf[kw[r].second] += 1.0 / (60 + rank + 1);
    }
    std::unordered_map<int, double> support;
    for (auto& [hit, s] : rrf) {
        for (int e : ix.mentions[hit]) {
            for (int c : ix.mentionedBy[e]) support[c] += s;
        }
    }
    double qn = 0;
    for (float x : q) qn += static_cast<double>(x) * x;
    qn = std::sqrt(qn);
    std::vector<std::pair<double, int>> ranked;
    for (auto& [c, s] : support) {
        const float* row = ix.emb.data() + static_cast<size_t>(c) * ix.dim;
        double dot = 0;
        for (int j = 0; j < ix.dim; ++j) dot += static_cast<double>(row[j]) * q[j];
        ranked.push_back({-(s + 0.01 * (ix.norm[c] > 0 ? dot / (ix.norm[c] * qn) : 0)), c});
    }
    const int kk = std::min<int>(k, static_cast<int>(ranked.size()));
    std::partial_sort(ranked.begin(), ranked.begin() + kk, ranked.end());
    std::vector<int> out;
    for (int i = 0; i < kk; ++i) out.push_back(ranked[i].second);
    return out;
}

// The share of the reference answer `b` that `a` holds as well; each id counts once. Two empty answers
// agree; an answer where the reference has none does not.
double overlap(const std::vector<int>& a, const std::vector<int>& b) {
    const std::set<int> sa(a.begin(), a.end()), sb(b.begin(), b.end());
    if (sb.empty()) return sa.empty() ? 1 : 0;
    int hit = 0;
    for (int x : sb) hit += sa.count(x);
    return static_cast<double>(hit) / static_cast<double>(sb.size());
}

struct Run {
    std::vector<std::vector<int>> vector, graphrag, hybrid;
    std::vector<double> vectorMs, graphragMs, hybridMs;
};

Run gpuWorkload(Connection& conn, const std::vector<std::vector<float>>& qv, const Corpus& c, int k, int dim) {
    Run run;
    auto vecStmt = conn.prepare("CALL QUERY_VECTOR_INDEX('Chunk', 'chunk_emb', $v, $k) RETURN node.id ORDER BY distance, node.id");
    auto ragStmt = conn.prepare(graphRagQuery(dim));
    auto hybStmt = conn.prepare(graphRagHybridQuery(dim));
    if (!vecStmt->isSuccess() || !ragStmt->isSuccess() || !hybStmt->isSuccess()) {
        std::fprintf(stderr, "prepare failed: %s %s\n", vecStmt->getErrorMessage().c_str(), ragStmt->getErrorMessage().c_str());
        std::exit(2);
    }
    for (size_t q = 0; q < qv.size(); ++q) {
        Parameters p{{"v", vectorValue(qv[q])}, {"k", Value(static_cast<int64_t>(k))}};
        auto t0 = Clock::now();
        auto r = must(conn.execute(vecStmt.get(), p), "vector query");
        std::vector<int> ids;
        for (uint64_t i = 0; i < r->getNumRows(); ++i) ids.push_back(static_cast<int>(asInt(r->getValue(i, 0))));
        run.vectorMs.push_back(ms(t0, Clock::now()));
        run.vector.push_back(ids);
        p["text"] = Value(c.queryText[q]);
        t0 = Clock::now();
        auto g = must(conn.execute(ragStmt.get(), p), "graphrag query");
        std::vector<int> gids;
        for (uint64_t i = 0; i < g->getNumRows(); ++i) gids.push_back(static_cast<int>(asInt(g->getValue(i, 0))));
        run.graphragMs.push_back(ms(t0, Clock::now()));
        run.graphrag.push_back(gids);
        t0 = Clock::now();
        auto h = must(conn.execute(hybStmt.get(), p), "graphrag query (hybrid function)");
        std::vector<int> hids;
        for (uint64_t i = 0; i < h->getNumRows(); ++i) hids.push_back(static_cast<int>(asInt(h->getValue(i, 0))));
        run.hybridMs.push_back(ms(t0, Clock::now()));
        run.hybrid.push_back(hids);
    }
    return run;
}

} // namespace

int main(int argc, char** argv) {
    Options o;
    for (int i = 1; i < argc; ++i) {
        std::string a = argv[i];
        auto next = [&]() -> std::string {
            if (i + 1 >= argc) {
                std::fprintf(stderr, "%s needs a value\n", a.c_str());
                std::exit(2);
            }
            return argv[++i];
        };
        if (a == "--chunks") o.chunks = std::stoi(next());
        else if (a == "--topics") o.topics = std::stoi(next());
        else if (a == "--dim") o.dim = std::stoi(next());
        else if (a == "--queries") o.queries = std::stoi(next());
        else if (a == "--k") o.k = std::stoi(next());
        else if (a == "--seed") o.seed = std::stoull(next());
        else if (a == "--json") o.json = next();
        else if (a == "--smoke") o.smoke = true;
        else if (a == "--profile") o.profile = true;
        else if (a == "--deterministic") o.deterministic = true;
        else if (a == "--batches") o.batches = intList(next());
        else if (a == "--connections") o.connections = intList(next());
        else if (a == "--window-ms") o.windowMs = std::stoi(next());
        else if (a == "--mixed-seconds") o.mixedSeconds = std::stod(next());
        else if (a == "--readers") o.readers = std::stoi(next());
        else {
            std::fprintf(stderr, "unknown option %s (see the comment at the top of graphrag_bench.cpp)\n", a.c_str());
            return 2;
        }
    }
    if (o.smoke) {
        o.chunks = 2000;
        o.topics = 10;
        o.dim = 64;
        o.queries = 20;
        o.deterministic = true;
        o.batches = {1, 16};
        o.connections = {1, 4};
        o.mixedSeconds = 1;
        o.readers = 2;
    }
    const Corpus corpus = makeCorpus(o);
    const auto dir = std::filesystem::temp_directory_path() / ("creekdb_graphrag_" + std::to_string(getpid()));
    std::filesystem::create_directories(dir);
    struct Cleanup {
        std::filesystem::path dir;
        ~Cleanup() { std::filesystem::remove_all(dir); }
    } cleanup{dir};
    {
        std::ofstream chunks(dir / "chunk.csv"), entities(dir / "entity.csv"), mentions(dir / "mentions.csv");
        for (int i = 0; i < o.chunks; ++i) chunks << i << ',' << corpus.topic[i] << ',' << corpus.text[i] << '\n';
        for (int e = 0; e < corpus.numEntities; ++e) entities << e << '\n';
        for (int i = 0; i < o.chunks; ++i) for (int e : corpus.mentions[i]) mentions << i << ',' << e << '\n';
    }

    SystemConfig config;
    config.gpuMemoryLimit = uint64_t{1} << 30;
    Database db(":memory:", config);
    Connection conn(&db);
    const std::string d = std::to_string(o.dim);
    must(conn.query("LOAD llm"), "LOAD llm");
    if (o.deterministic) must(conn.query("CALL gpu_deterministic = true"), "gpu_deterministic");
    must(conn.query("CREATE NODE TABLE Chunk(id INT64, topic INT64, text STRING, emb FLOAT[" + d + "], PRIMARY KEY(id));"
                    "CREATE NODE TABLE Entity(id INT64, PRIMARY KEY(id));"
                    "CREATE REL TABLE Mentions(FROM Chunk TO Entity);"),
        "schema");
    auto t0 = Clock::now();
    must(conn.query("COPY Chunk(id, topic, text) FROM '" + (dir / "chunk.csv").string() + "'"), "COPY Chunk");
    must(conn.query("COPY Entity FROM '" + (dir / "entity.csv").string() + "'"), "COPY Entity");
    must(conn.query("COPY Mentions FROM '" + (dir / "mentions.csv").string() + "'"), "COPY Mentions");
    const double copyMs = ms(t0, Clock::now());
    t0 = Clock::now();
    must(conn.query("MATCH (c:Chunk) SET c.emb = CAST(CREATE_EMBEDDING(c.text, 'local', 'hash', " + d + ") AS FLOAT[" + d + "])"),
        "embeddings");
    const double embedMs = ms(t0, Clock::now());
    t0 = Clock::now();
    must(conn.query("CALL CREATE_VECTOR_INDEX('Chunk', 'chunk_emb', 'emb')"), "vector index");
    const double vectorIndexMs = ms(t0, Clock::now());
    t0 = Clock::now();
    must(conn.query("CALL CREATE_FTS_INDEX('Chunk', 'chunk_text', ['text'])"), "FTS index");
    const double ftsIndexMs = ms(t0, Clock::now());

    // Query vectors from the same embedder; the host copy of the corpus for the CPU baseline.
    std::vector<std::vector<float>> qv;
    for (const auto& q : corpus.queryText) {
        auto stmt = conn.prepare("RETURN CREATE_EMBEDDING($t, 'local', 'hash', " + d + ")");
        auto r = must(conn.execute(stmt.get(), {{"t", Value(q)}}), "query embedding");
        qv.push_back(floats(r->getValue(0, 0)));
    }
    CpuIndex ix;
    ix.dim = o.dim;
    ix.emb.assign(static_cast<size_t>(o.chunks) * o.dim, 0);
    ix.norm.assign(o.chunks, 0);
    {
        auto r = must(conn.query("MATCH (c:Chunk) RETURN c.id, c.emb"), "embeddings to host");
        for (uint64_t i = 0; i < r->getNumRows(); ++i) {
            const auto id = asInt(r->getValue(i, 0));
            auto e = floats(r->getValue(i, 1));
            double n = 0;
            for (int j = 0; j < o.dim && j < static_cast<int>(e.size()); ++j) {
                ix.emb[static_cast<size_t>(id) * o.dim + j] = e[j];
                n += static_cast<double>(e[j]) * e[j];
            }
            ix.norm[id] = static_cast<float>(std::sqrt(n));
        }
    }
    ix.length.assign(o.chunks, 0);
    for (int i = 0; i < o.chunks; ++i) {
        std::map<std::string, int> tf;
        std::istringstream in(corpus.text[i]);
        for (std::string t; in >> t;) {
            tf[t]++;
            ix.length[i]++;
        }
        for (auto& [t, n] : tf) ix.postings[t].push_back({i, n});
        ix.avgLength += ix.length[i];
    }
    ix.avgLength /= std::max(1, o.chunks);
    ix.mentions = corpus.mentions;
    ix.mentionedBy.assign(corpus.numEntities, {});
    for (int i = 0; i < o.chunks; ++i) for (int e : corpus.mentions[i]) ix.mentionedBy[e].push_back(i);

    // Warm up (index caches, JIT), then the GPU workload twice and the CPU workload once.
    gpuWorkload(conn, {qv[0]}, corpus, o.k, o.dim);
    if (o.profile) {
        Parameters p{{"v", vectorValue(qv[0])}, {"k", Value(static_cast<int64_t>(o.k))}};
        auto vs = conn.prepare("PROFILE CALL QUERY_VECTOR_INDEX('Chunk', 'chunk_emb', $v, $k) RETURN node.id ORDER BY distance, node.id");
        auto r = must(conn.execute(vs.get(), p), "profile vector");
        std::printf("---- PROFILE vector\n%s\n", r->toString().c_str());
        p["text"] = Value(corpus.queryText[0]);
        auto gs = conn.prepare("PROFILE " + graphRagQuery(o.dim));
        r = must(conn.execute(gs.get(), p), "profile graphrag");
        std::printf("---- PROFILE graphrag\n%s\n", r->toString().c_str());
        const int verbosity = std::getenv("CUPTI_LOG") ? 1 : 0;
        auto v1 = conn.prepare("CALL QUERY_VECTOR_INDEX('Chunk', 'chunk_emb', $v, $k) RETURN node.id ORDER BY distance, node.id");
        auto g1 = conn.prepare(graphRagQuery(o.dim));
        cuptiMark("before");
        must(conn.execute(v1.get(), p), "vector")->getNumRows();
        cuptiMark("one vector statement", verbosity);
        must(conn.execute(g1.get(), p), "graphrag")->getNumRows();
        cuptiMark("one graphrag statement", verbosity);
        auto h1 = conn.prepare(graphRagHybridQuery(o.dim));
        must(conn.execute(h1.get(), p), "graphrag hybrid fn")->getNumRows(); // binds once more for the plan's first run
        cuptiMark("(first run of the hybrid-function form)");
        must(conn.execute(h1.get(), p), "graphrag hybrid fn")->getNumRows();
        cuptiMark("one graphrag statement, hybrid-function form", verbosity);
        {
            std::vector<Value> vs, ts;
            for (size_t i = 0; i < 16; ++i) {
                vs.push_back(vectorValue(qv[i % qv.size()]));
                ts.push_back(Value(corpus.queryText[i % qv.size()]));
            }
            Parameters bp{{"qs", Value::nested(LogicalType::list(LogicalType::list(LogicalType(TypeID::DOUBLE))), vs)},
                {"ts", Value::nested(LogicalType::list(LogicalType(TypeID::STRING)), ts)}, {"k", Value(static_cast<int64_t>(o.k))}};
            auto vb = conn.prepare("CALL QUERY_VECTOR_INDEX_BATCH('Chunk', 'chunk_emb', $qs, $k) RETURN query, node.id ORDER BY query, distance, node.id");
            auto hb = conn.prepare("CALL QUERY_HYBRID_INDEX_BATCH('Chunk', 'chunk_emb', 'chunk_text', $qs, $ts, $k) RETURN query, node.id ORDER BY query, score DESC, node.id");
            must(conn.execute(vb.get(), bp), "vector batch")->getNumRows();
            must(conn.execute(hb.get(), bp), "hybrid batch")->getNumRows();
            cuptiMark("(first runs of the batch statements)");
            must(conn.execute(vb.get(), bp), "vector batch")->getNumRows();
            cuptiMark("one statement, 16 query vectors", verbosity);
            must(conn.execute(hb.get(), bp), "hybrid batch")->getNumRows();
            cuptiMark("one statement, 16 hybrid queries", verbosity);
        }
    }
    const Run gpu = gpuWorkload(conn, qv, corpus, o.k, o.dim);
    const Run again = gpuWorkload(conn, qv, corpus, o.k, o.dim);
    std::vector<double> cpuVecMs, cpuRagMs;
    double recall = 0, agree = 0, agreeHybrid = 0, sameAsWritten = 0;
    std::vector<std::vector<int>> exactAnswers;
    for (size_t q = 0; q < qv.size(); ++q) {
        auto t = Clock::now();
        auto exact = cpuVectorTopK(ix, qv[q], o.k);
        cpuVecMs.push_back(ms(t, Clock::now()));
        t = Clock::now();
        auto rag = cpuGraphRag(ix, qv[q], corpus.queryText[q], o.k);
        cpuRagMs.push_back(ms(t, Clock::now()));
        std::vector<int> exactIds;
        for (auto& [dist, id] : exact) exactIds.push_back(id);
        // Ties at the k-th distance may be cut differently: count a GPU hit as correct when its distance
        // is within the exact top-k's largest distance.
        const double kth = exact.empty() ? 0 : exact.back().first;
        // Each GPU hit counts once (an answer that repeats a hit is not better for it), and no more hits
        // count than the exact answer has: recall is in [0, 1].
        int good = 0;
        for (int id : std::set<int>(gpu.vector[q].begin(), gpu.vector[q].end())) {
            const float* row = ix.emb.data() + static_cast<size_t>(id) * o.dim;
            double dot = 0, qn = 0;
            for (int j = 0; j < o.dim; ++j) {
                dot += static_cast<double>(row[j]) * qv[q][j];
                qn += static_cast<double>(qv[q][j]) * qv[q][j];
            }
            const double dist = ix.norm[id] > 0 ? 1 - dot / (ix.norm[id] * std::sqrt(qn)) : 1;
            good += dist <= kth + 1e-6;
        }
        recall += exact.empty() ? (gpu.vector[q].empty() ? 1.0 : 0.0)
                                : static_cast<double>(std::min<size_t>(good, exact.size())) / static_cast<double>(exact.size());
        agree += overlap(gpu.graphrag[q], rag);
        agreeHybrid += overlap(gpu.hybrid[q], rag);
        sameAsWritten += gpu.hybrid[q] == gpu.graphrag[q];
        exactAnswers.push_back(exactIds);
    }
    recall /= qv.size();
    agree /= qv.size();
    agreeHybrid /= qv.size();
    const bool repeatable = gpu.vector == again.vector && gpu.graphrag == again.graphrag && gpu.hybrid == again.hybrid;
    if (o.profile) {
        // Where the graphrag answers part: the keyword top-k on its own, and which workload repeats.
        auto ks = conn.prepare("CALL QUERY_FTS_INDEX('Chunk', 'chunk_text', $text, TOP := $k) RETURN node.id, score ORDER BY score DESC, node.id");
        double kwAgree = 0, kwTies = 0;
        for (size_t q = 0; q < qv.size(); ++q) {
            auto r = must(conn.execute(ks.get(), {{"text", Value(corpus.queryText[q])}, {"k", Value(static_cast<int64_t>(o.k))}}), "keyword");
            std::vector<int> ids;
            for (uint64_t i = 0; i < r->getNumRows(); ++i) ids.push_back(static_cast<int>(asInt(r->getValue(i, 0))));
            auto kw = cpuKeywordTopK(ix, corpus.queryText[q], o.k + 1);
            if (kw.size() > static_cast<size_t>(o.k)) {
                kwTies += kw[o.k].first == kw[o.k - 1].first;
                kw.pop_back();
            }
            std::vector<int> ref;
            for (auto& [s, id] : kw) ref.push_back(id);
            kwAgree += overlap(ids, ref);
            if (q < 2) {
                std::printf("  q%zu keyword GPU:", q);
                for (uint64_t i = 0; i < r->getNumRows(); ++i) std::printf(" %d:%.6f", ids[i], r->getValue(i, 1).get<double>());
                std::printf("\n  q%zu keyword CPU:", q);
                for (auto& [s, id] : kw) std::printf(" %d:%.6f", id, -s);
                std::printf("\n  q%zu graphrag GPU:", q);
                for (int id : gpu.graphrag[q]) std::printf(" %d", id);
                std::printf("\n  q%zu graphrag CPU:", q);
                for (int id : cpuGraphRag(ix, qv[q], corpus.queryText[q], o.k)) std::printf(" %d", id);
                std::printf("\n");
            }
        }
        if (std::getenv("GRAPHRAG_DEBUG_RRF")) {
            const size_t q = static_cast<size_t>(std::atoi(std::getenv("GRAPHRAG_DEBUG_RRF")));
            auto rs = conn.prepare("CALL { "
                "  CALL QUERY_VECTOR_INDEX('Chunk', 'chunk_emb', $v, $k) YIELD node, distance "
                "  RETURN node AS hit, 1.0 / (60 + rank() OVER (ORDER BY distance)) AS s, distance AS x "
                "  UNION ALL "
                "  CALL QUERY_FTS_INDEX('Chunk', 'chunk_text', $text, TOP := $k) YIELD node, score "
                "  RETURN node AS hit, 1.0 / (60 + rank() OVER (ORDER BY score DESC)) AS s, score AS x "
                "} RETURN hit.id, s, x ORDER BY hit.id, s");
            auto r = must(conn.execute(rs.get(), {{"v", vectorValue(qv[q])}, {"text", Value(corpus.queryText[q])}, {"k", Value(static_cast<int64_t>(o.k))}}), "rrf");
            std::printf("  GPU parts of q%zu:\n%s\n", q, r->toString().c_str());
            auto hs = conn.prepare("CALL QUERY_HYBRID_INDEX('Chunk', 'chunk_emb', 'chunk_text', $v, $text, $k) RETURN node.id, score ORDER BY node.id");
            r = must(conn.execute(hs.get(), {{"v", vectorValue(qv[q])}, {"text", Value(corpus.queryText[q])}, {"k", Value(static_cast<int64_t>(o.k))}}), "hybrid");
            std::printf("  QUERY_HYBRID_INDEX of q%zu:\n%s\n  CPU vector:", q, r->toString().c_str());
            for (auto& [d, id] : cpuVectorTopK(ix, qv[q], o.k)) std::printf(" %d:%.17g", id, d);
            std::printf("\n  CPU keyword:");
            for (auto& [d, id] : cpuKeywordTopK(ix, corpus.queryText[q], o.k)) std::printf(" %d:%.17g", id, -d);
            std::printf("\n");
        }
        size_t vd = 0, gd = 0;
        for (size_t q = 0; q < qv.size(); ++q) {
            vd += gpu.vector[q] != again.vector[q];
            gd += gpu.graphrag[q] != again.graphrag[q];
        }
        std::printf("  keyword overlap@%d GPU vs CPU: %.4f; queries whose CPU keyword top-k is cut inside a tie: %.0f of %zu\n",
            o.k, kwAgree / qv.size(), kwTies, qv.size());
        std::printf("  queries that differ between two GPU runs: vector %zu, graphrag %zu of %zu\n", vd, gd, qv.size());
    }

    const auto gv = stats(gpu.vectorMs), gr = stats(gpu.graphragMs), gh = stats(gpu.hybridMs), cv = stats(cpuVecMs),
               cr = stats(cpuRagMs);
    std::printf("GraphRAG benchmark: %d chunks, %d topics, dim %d, %d queries, k = %d\n", o.chunks, o.topics, o.dim,
        o.queries, o.k);
    std::printf("  import: COPY %.1f ms, embeddings %.1f ms (%.0f chunks/s), vector index %.1f ms, FTS index %.1f ms\n",
        copyMs, embedMs, o.chunks / (embedMs / 1000), vectorIndexMs, ftsIndexMs);
    std::printf("  %-22s %10s %10s %10s %10s %12s\n", "workload", "mean ms", "p50 ms", "p95 ms", "p99 ms", "queries/s");
    auto line = [](const char* name, const Stats& s) {
        std::printf("  %-22s %10.3f %10.3f %10.3f %10.3f %12.1f\n", name, s.mean, s.p50, s.p95, s.p99, s.qps);
    };
    line("vector GPU", gv);
    line("vector CPU", cv);
    line("graphrag GPU", gr);
    line("graphrag GPU hybrid fn", gh);
    line("graphrag CPU", cr);
    std::printf("  recall@%d of GPU vector search vs exact CPU: %.4f\n", o.k, recall);
    std::printf("  overlap@%d of GPU and CPU graphrag answers: %.4f\n", o.k, agree);
    std::printf("  overlap@%d of the hybrid-function form and CPU: %.4f; queries where it equals the written-out form: %.0f of %zu\n",
        o.k, agreeHybrid, sameAsWritten, qv.size());
    std::printf("  repeatable (two GPU runs identical, gpu_deterministic %s): %s\n", o.deterministic ? "on" : "off",
        repeatable ? "yes" : "no");

    // ---- agent workloads (aiwork): throughput and tail latency under batches and concurrency.
    bool agentOk = true;
    std::string agentJson;
    auto listValue = [&](size_t first, int count, bool texts) {
        std::vector<Value> items;
        for (int i = 0; i < count; ++i) {
            const size_t q = (first + static_cast<size_t>(i)) % qv.size();
            items.push_back(texts ? Value(corpus.queryText[q]) : vectorValue(qv[q]));
        }
        return Value::nested(LogicalType::list(texts ? LogicalType(TypeID::STRING) : LogicalType::list(LogicalType(TypeID::DOUBLE))),
            items);
    };
    if (!o.batches.empty()) {
        std::printf("  batched retrieval: N queries per statement (whole statements; CPU: the bare search, one thread, %.1f queries/s vector, %.1f graphrag)\n",
            cv.qps, cr.qps);
        std::printf("  %-10s %6s %11s %10s %10s %10s %12s %9s\n", "kind", "batch", "statements", "p50 ms", "p95 ms", "p99 ms", "queries/s", "recall");
        auto vb = conn.prepare("CALL QUERY_VECTOR_INDEX_BATCH('Chunk', 'chunk_emb', $qs, $k) RETURN query, node.id ORDER BY query, distance, node.id");
        auto hb = conn.prepare("CALL QUERY_HYBRID_INDEX_BATCH('Chunk', 'chunk_emb', 'chunk_text', $qs, $ts, $k) RETURN query, node.id ORDER BY query, score DESC, node.id");
        for (int kind = 0; kind < 2; ++kind) {
            for (int b : o.batches) {
                const int statements = std::max(3, std::min(o.queries, (4 * o.queries) / b));
                std::vector<double> times;
                double batchRecall = 0;
                uint64_t rows = 0;
                for (int sIx = -1; sIx < statements; ++sIx) { // -1: warm-up
                    const size_t first = static_cast<size_t>(std::max(sIx, 0)) * static_cast<size_t>(b);
                    Parameters p{{"qs", listValue(first, b, false)}, {"k", Value(static_cast<int64_t>(o.k))}};
                    if (kind == 1) p["ts"] = listValue(first, b, true);
                    const auto t = Clock::now();
                    auto r = must(conn.execute(kind == 0 ? vb.get() : hb.get(), p), "batched retrieval");
                    std::vector<std::set<int>> got(static_cast<size_t>(b));
                    for (uint64_t i = 0; i < r->getNumRows(); ++i) {
                        got[static_cast<size_t>(asInt(r->getValue(i, 0)))].insert(static_cast<int>(asInt(r->getValue(i, 1))));
                    }
                    if (sIx < 0) continue;
                    times.push_back(ms(t, Clock::now()));
                    rows += r->getNumRows();
                    if (kind == 0 && sIx == 0) {
                        // Against the single statements of the main workload (same index): each query's set.
                        for (int i = 0; i < b; ++i) {
                            const size_t q = static_cast<size_t>(i) % qv.size();
                            batchRecall += overlap(std::vector<int>(got[i].begin(), got[i].end()), gpu.vector[q]);
                        }
                        batchRecall /= b;
                    }
                }
                const auto st = stats(times);
                const double qps = 1000.0 * b / st.mean;
                std::printf("  %-10s %6d %11d %10.3f %10.3f %10.3f %12.1f %9s\n", kind == 0 ? "vector" : "hybrid", b, statements,
                    st.p50, st.p95, st.p99, qps, kind == 0 ? std::to_string(batchRecall).substr(0, 6).c_str() : "-");
                agentJson += std::string(", \"") + (kind == 0 ? "vector" : "hybrid") + "_batch_" + std::to_string(b) + "_qps\": " + std::to_string(qps);
                if (o.smoke && kind == 0 && batchRecall < 1.0 - 1e-9) {
                    std::fprintf(stderr, "smoke: a batch of %d differs from single statements (overlap %.4f)\n", b, batchRecall);
                    agentOk = false;
                }
                if (o.smoke && rows == 0) {
                    std::fprintf(stderr, "smoke: a batch of %d returned no rows\n", b);
                    agentOk = false;
                }
            }
        }
        std::printf("  (recall of a batch: overlap of each query's answer with its single statement's)\n");
    }
    auto indexStat = [&](const char* column) {
        auto r = must(conn.query(std::string("CALL VECTOR_INDEX_STATS('Chunk', 'chunk_emb') RETURN ") + column), "index stats");
        return asInt(r->getValue(0, 0));
    };
    if (!o.connections.empty()) {
        std::printf("  concurrent connections, one query per statement (window = gpu_batch_window_ms; 0: no cross-connection batching)\n");
        std::printf("  %-6s %7s %9s %10s %10s %10s %12s %10s %9s\n", "conns", "window", "queries", "p50 ms", "p95 ms", "p99 ms", "queries/s", "searches", "wrong");
        const std::string single = "CALL QUERY_VECTOR_INDEX('Chunk', 'chunk_emb', $v, $k) RETURN node.id ORDER BY distance, node.id";
        for (int c : o.connections) {
            for (int window : {0, o.windowMs}) {
                const int each = std::max(4, (2 * o.queries) / c);
                std::vector<std::vector<double>> times(static_cast<size_t>(c));
                std::atomic<int> wrong{0}, failed{0};
                const auto searches = indexStat("searches");
                std::vector<std::thread> threads;
                const auto t = Clock::now();
                for (int ci = 0; ci < c; ++ci) {
                    threads.emplace_back([&, ci] {
                        Connection mine(&db);
                        if (o.deterministic) mine.query("CALL gpu_deterministic = true");
                        if (window > 0) mine.query("CALL gpu_batch_window_ms = " + std::to_string(window));
                        auto stmt = mine.prepare(single);
                        for (int i = 0; i < each; ++i) {
                            const size_t q = (static_cast<size_t>(ci) * 31 + static_cast<size_t>(i)) % qv.size();
                            const auto t0 = Clock::now();
                            auto r = mine.execute(stmt.get(), {{"v", vectorValue(qv[q])}, {"k", Value(static_cast<int64_t>(o.k))}});
                            if (!r->isSuccess()) {
                                failed++;
                                continue;
                            }
                            std::vector<int> ids;
                            for (uint64_t j = 0; j < r->getNumRows(); ++j) ids.push_back(static_cast<int>(asInt(r->getValue(j, 0))));
                            times[static_cast<size_t>(ci)].push_back(ms(t0, Clock::now()));
                            wrong += ids != gpu.vector[q];
                        }
                    });
                }
                for (auto& th : threads) th.join();
                const double wall = ms(t, Clock::now());
                std::vector<double> all;
                for (auto& v : times) all.insert(all.end(), v.begin(), v.end());
                const auto st = stats(all);
                const double qps = 1000.0 * static_cast<double>(all.size()) / wall;
                std::printf("  %-6d %7d %9zu %10.3f %10.3f %10.3f %12.1f %10lld %9d\n", c, window, all.size(), st.p50, st.p95, st.p99,
                    qps, static_cast<long long>(indexStat("searches") - searches), wrong.load());
                agentJson += ", \"conns_" + std::to_string(c) + "_window_" + std::to_string(window) + "_qps\": " + std::to_string(qps) +
                             ", \"conns_" + std::to_string(c) + "_window_" + std::to_string(window) + "_p99_ms\": " + std::to_string(st.p99);
                if (o.smoke && (failed > 0 || (o.deterministic && wrong > 0))) {
                    std::fprintf(stderr, "smoke: %d connections, window %d: %d failed, %d answers differ from the single run\n", c, window,
                        failed.load(), wrong.load());
                    agentOk = false;
                }
            }
        }
        std::printf("  (wrong: answers that differ from the same query run alone; searches: batched GPU searches run)\n");
    }
    if (o.mixedSeconds > 0) {
        // One writer inserts a chunk every 20 ms while readers query; a chunk is visible when a search for its
        // own vector returns it first.
        const auto builds = indexStat("builds"), deltas = indexStat("delta_views");
        std::atomic<bool> stop{false};
        std::vector<std::vector<double>> times(static_cast<size_t>(o.readers));
        std::atomic<int> failed{0};
        std::vector<std::thread> threads;
        for (int ri = 0; ri < o.readers; ++ri) {
            threads.emplace_back([&, ri] {
                Connection mine(&db);
                auto stmt = mine.prepare("CALL QUERY_VECTOR_INDEX('Chunk', 'chunk_emb', $v, $k) RETURN node.id ORDER BY distance, node.id");
                for (size_t i = 0; !stop; ++i) {
                    const size_t q = (static_cast<size_t>(ri) * 17 + i) % qv.size();
                    const auto t0 = Clock::now();
                    auto r = mine.execute(stmt.get(), {{"v", vectorValue(qv[q])}, {"k", Value(static_cast<int64_t>(o.k))}});
                    if (!r->isSuccess()) {
                        failed++;
                        continue;
                    }
                    r->getNumRows();
                    times[static_cast<size_t>(ri)].push_back(ms(t0, Clock::now()));
                }
            });
        }
        std::vector<double> visibleMs, insertMs;
        int notVisible = 0;
        {
            Connection writer(&db);
            auto insert = writer.prepare("CREATE (:Chunk {id: $id, topic: 0, text: $text, emb: CAST($v AS FLOAT[" + d + "])})");
            auto probe = writer.prepare("CALL QUERY_VECTOR_INDEX('Chunk', 'chunk_emb', $v, 1) RETURN node.id");
            std::mt19937_64 rng(o.seed + 99);
            std::normal_distribution<float> normal;
            const auto start = Clock::now();
            for (int n = 0; ms(start, Clock::now()) < o.mixedSeconds * 1000; ++n) {
                std::vector<float> v(static_cast<size_t>(o.dim));
                for (auto& x : v) x = normal(rng);
                const int64_t id = static_cast<int64_t>(o.chunks) + n;
                const auto t0 = Clock::now();
                must(writer.execute(insert.get(), {{"id", Value(id)}, {"text", Value(std::string("memory note ") + letters(static_cast<uint64_t>(n)) + "q")},
                                                       {"v", vectorValue(v)}}), "insert a chunk");
                insertMs.push_back(ms(t0, Clock::now()));
                bool seen = false;
                for (int attempt = 0; attempt < 50 && !seen; ++attempt) {
                    auto r = must(writer.execute(probe.get(), {{"v", vectorValue(v)}}), "probe");
                    seen = r->getNumRows() == 1 && asInt(r->getValue(0, 0)) == id;
                }
                if (seen) visibleMs.push_back(ms(t0, Clock::now())); else notVisible++;
                std::this_thread::sleep_for(std::chrono::milliseconds(20));
            }
        }
        stop = true;
        for (auto& th : threads) th.join();
        std::vector<double> all;
        for (auto& v : times) all.insert(all.end(), v.begin(), v.end());
        const auto rs = stats(all), vs = stats(visibleMs), is = stats(insertMs);
        std::printf("  mixed workload, %.1f s: 1 writer (one chunk per statement, 20 ms apart), %d readers\n", o.mixedSeconds, o.readers);
        std::printf("    readers: %zu queries, %.1f queries/s, p50 %.3f ms, p95 %.3f ms, p99 %.3f ms, %d failed\n", all.size(),
            static_cast<double>(all.size()) / o.mixedSeconds, rs.p50, rs.p95, rs.p99, failed.load());
        std::printf("    writer: %zu chunks, insert p50 %.3f ms; time to visible (insert + first search that returns it) p50 %.3f ms, p95 %.3f ms; %d not seen\n",
            insertMs.size(), is.p50, vs.p50, vs.p95, notVisible);
        std::printf("    vector index during the run: %lld full builds, %lld delta views\n",
            static_cast<long long>(indexStat("builds") - builds), static_cast<long long>(indexStat("delta_views") - deltas));
        agentJson += ", \"mixed_reader_qps\": " + std::to_string(static_cast<double>(all.size()) / o.mixedSeconds) + ", \"mixed_reader_p99_ms\": " +
                     std::to_string(rs.p99) + ", \"time_to_visible_p50_ms\": " + std::to_string(vs.p50) + ", \"time_to_visible_p95_ms\": " +
                     std::to_string(vs.p95);
        if (o.smoke && (notVisible > 0 || failed > 0 || insertMs.empty() || indexStat("builds") != builds)) {
            std::fprintf(stderr, "smoke: mixed workload: %d chunks not visible, %d failed reads, %lld index rebuilds\n", notVisible, failed.load(),
                static_cast<long long>(indexStat("builds") - builds));
            agentOk = false;
        }
    }
    // What the two columns of times are (review 3, B-M12): not the same work.
    const bool approximate = o.chunks > EXACT_INDEX_CHUNKS;
    std::printf("  note: GPU times are whole statements (bind, plan, execute, rows to the host); CPU times are the bare\n"
                "        search on host arrays. The GPU vector index is %s at this size; the CPU scan is exact.\n",
        approximate ? "approximate (CAGRA, above 50000 chunks): recall says by how much" : "exact");
    if (!o.json.empty()) {
        std::ofstream j(o.json);
        j << "{\"chunks\": " << o.chunks << ", \"topics\": " << o.topics << ", \"dim\": " << o.dim
          << ", \"queries\": " << o.queries << ", \"k\": " << o.k << ", \"copy_ms\": " << copyMs
          << ", \"embed_ms\": " << embedMs << ", \"vector_index_ms\": " << vectorIndexMs << ", \"fts_index_ms\": " << ftsIndexMs
          << ", \"vector_gpu_ms\": " << gv.mean << ", \"vector_cpu_ms\": " << cv.mean << ", \"graphrag_gpu_ms\": " << gr.mean
          << ", \"graphrag_cpu_ms\": " << cr.mean << ", \"vector_gpu_p95_ms\": " << gv.p95 << ", \"graphrag_gpu_p95_ms\": "
          << gr.p95 << ", \"recall\": " << recall << ", \"graphrag_overlap\": " << agree
          << ", \"gpu_vector_index\": \"" << (approximate ? "cagra" : "exact") << "\""
          << ", \"gpu_time\": \"statement\", \"cpu_time\": \"search function\""
          << ", \"graphrag_hybrid_fn_gpu_ms\": " << gh.mean << ", \"graphrag_hybrid_fn_p95_ms\": " << gh.p95 << agentJson
          << ", \"repeatable\": " << (repeatable ? "true" : "false") << "}\n";
    }
    if (o.smoke) {
        bool ok = agentOk;
        if (recall < 1.0 - 1e-9) {
            std::fprintf(stderr, "smoke: recall %.4f < 1 with an exact index\n", recall);
            ok = false;
        }
        if (!repeatable) {
            std::fprintf(stderr, "smoke: two GPU runs gave different answers\n");
            ok = false;
        }
        if (agree < 0.5) {
            std::fprintf(stderr, "smoke: graphrag overlap %.4f is implausibly low\n", agree);
            ok = false;
        }
        return ok ? 0 : 1;
    }
    return 0;
}
