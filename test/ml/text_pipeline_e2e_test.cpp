// RG-02 end to end: CHUNK_TEXT, CREATE_EMBEDDING with the local provider (feature hashing on the
// GPU), and the import pipeline documents -> chunks -> embeddings (one batched call) -> vector
// index -> retrieval, compared with host references. No external service is called.

#include <algorithm>
#include <cctype>
#include <cmath>
#include <cstring>
#include <map>
#include <sstream>
#include <string>
#include <vector>

#include "ml_util.h"

using namespace creekdb;
using creekdb::mltest::asDoubles;
using creekdb::mltest::asInt;

namespace {

std::vector<std::string> words(const std::string& text) {
    std::vector<std::string> out;
    std::istringstream in(text);
    for (std::string w; in >> w;) out.push_back(w);
    return out;
}

std::vector<std::string> chunkReference(const std::string& text, size_t size, size_t overlap) {
    auto w = words(text);
    std::vector<std::string> out;
    if (w.empty()) return out;
    for (size_t start = 0;; start += size - overlap) {
        const size_t end = std::min(w.size(), start + size);
        std::string c;
        for (size_t i = start; i < end; ++i) c += (i > start ? " " : "") + w[i];
        out.push_back(c);
        if (end == w.size()) break;
    }
    return out;
}

uint32_t murmur3(const std::string& key, uint32_t seed = 0) {
    const auto* data = reinterpret_cast<const uint8_t*>(key.data());
    const size_t len = key.size();
    uint32_t h = seed;
    const uint32_t c1 = 0xcc9e2d51, c2 = 0x1b873593;
    auto rotl = [](uint32_t x, int r) { return (x << r) | (x >> (32 - r)); };
    const size_t blocks = len / 4;
    for (size_t i = 0; i < blocks; ++i) {
        uint32_t k;
        std::memcpy(&k, data + i * 4, 4);
        k *= c1;
        k = rotl(k, 15);
        k *= c2;
        h ^= k;
        h = rotl(h, 13);
        h = h * 5 + 0xe6546b64;
    }
    uint32_t k = 0;
    const uint8_t* tail = data + blocks * 4;
    switch (len & 3) {
    case 3: k ^= static_cast<uint32_t>(tail[2]) << 16; [[fallthrough]];
    case 2: k ^= static_cast<uint32_t>(tail[1]) << 8; [[fallthrough]];
    case 1:
        k ^= tail[0];
        k *= c1;
        k = rotl(k, 15);
        k *= c2;
        h ^= k;
    }
    h ^= static_cast<uint32_t>(len);
    h ^= h >> 16;
    h *= 0x85ebca6b;
    h ^= h >> 13;
    h *= 0xc2b2ae35;
    h ^= h >> 16;
    return h;
}

// The local provider's embedding (ml/text.h), for ASCII text.
std::vector<double> hashReference(const std::string& text, int d) {
    std::string clean;
    for (char c : text) clean += std::isalnum(static_cast<unsigned char>(c)) || std::isspace(static_cast<unsigned char>(c))
                                     ? static_cast<char>(std::tolower(static_cast<unsigned char>(c)))
                                     : ' ';
    std::vector<double> v(d, 0);
    for (const auto& w : words(clean)) {
        const uint32_t h = murmur3(w);
        v[h % static_cast<uint32_t>(d)] += (h >> 31) ? -1.0 : 1.0;
    }
    double n = 0;
    for (double x : v) n += x * x;
    if (n > 0) for (double& x : v) x /= std::sqrt(n);
    return v;
}

double cosine(const std::vector<double>& a, const std::vector<double>& b) {
    double ab = 0, aa = 0, bb = 0;
    for (size_t i = 0; i < a.size(); ++i) {
        ab += a[i] * b[i];
        aa += a[i] * a[i];
        bb += b[i] * b[i];
    }
    return ab / std::sqrt(aa * bb);
}

std::string quote(const std::string& s) {
    std::string out = "'";
    for (char c : s) out += c == '\'' ? std::string("\\'") : std::string(1, c);
    return out + "'";
}

const std::vector<std::string> kDocs = {
    "GPU graph databases keep the topology in device memory. Queries expand frontiers with CUDA kernels, "
    "and graph algorithms such as PageRank run on the same arrays without copying them.",
    "A good tomato sauce needs ripe tomatoes, garlic and olive oil. Simmer it slowly and season the pasta water.",
    "Vector search finds the nearest embeddings with brute force for small tables and with a graph index for "
    "large ones; cosine distance compares directions.",
    "Full text search tokenizes documents, removes stopwords, stems the words and ranks matches with BM25.",
    "",
    "short note",
};

class TextPipelineE2E : public mltest::MlE2E {};

TEST_F(TextPipelineE2E, ChunkTextMatchesReference) {
    for (auto [size, overlap] : std::vector<std::pair<int, int>>{{8, 3}, {5, 0}, {50, 10}, {1, 0}, {4, 3}}) {
        for (const auto& doc : kDocs) {
            auto rows = values("RETURN CHUNK_TEXT(" + quote(doc) + ", " + std::to_string(size) + ", " +
                               std::to_string(overlap) + ")");
            ASSERT_EQ(rows.size(), 1u);
            std::vector<std::string> got;
            for (const auto& c : rows[0][0].children()) got.push_back(c.toString());
            EXPECT_EQ(got, chunkReference(doc, size, overlap)) << size << "/" << overlap << ": " << doc;
        }
    }
    EXPECT_EQ(rows("RETURN CHUNK_TEXT(NULL, 3)")[0][0], "");
    EXPECT_NE(error("RETURN CHUNK_TEXT('a b', 3, 3)"), "");
    EXPECT_NE(error("RETURN CHUNK_TEXT('a b', 0)"), "");
}

TEST_F(TextPipelineE2E, LocalEmbeddingIsDeterministicFeatureHashing) {
    run("LOAD llm;");
    for (const auto& doc : kDocs) {
        auto rows = values("RETURN CREATE_EMBEDDING(" + quote(doc) + ", 'local', 'hash', 32)");
        ASSERT_EQ(rows.size(), 1u);
        if (words(doc).empty()) {
            EXPECT_TRUE(rows[0][0].isNull()) << "no words: NULL";
            continue;
        }
        auto got = asDoubles(rows[0][0]);
        auto want = hashReference(doc, 32);
        ASSERT_EQ(got.size(), want.size());
        for (size_t j = 0; j < got.size(); ++j) EXPECT_NEAR(got[j], want[j], 1e-6) << doc;
    }
    EXPECT_NE(error("RETURN CREATE_EMBEDDING('x', 'local', 'bert', 8)"), "") << "no model downloads";
}

TEST_F(TextPipelineE2E, ImportChunksEmbedIndexAndRetrieve) {
    run("LOAD llm;");
    run("CREATE NODE TABLE Doc(id INT64, body STRING, PRIMARY KEY(id));"
        "CREATE NODE TABLE Chunk(id INT64, doc INT64, pos INT64, text STRING, emb FLOAT[64], PRIMARY KEY(id));"
        "CREATE REL TABLE HasChunk(FROM Doc TO Chunk);");
    for (size_t i = 0; i < kDocs.size(); ++i) {
        run("CREATE (:Doc {id: " + std::to_string(i) + ", body: " + quote(kDocs[i]) + "});");
    }
    // The pipeline: chunk every document, create the chunks, embed all of them in one call, index.
    run("MATCH (d:Doc) WITH d, CHUNK_TEXT(d.body, 12, 4) AS chunks UNWIND range(1, size(chunks)) AS i "
        "CREATE (d)-[:HasChunk]->(:Chunk {id: d.id * 1000 + i, doc: d.id, pos: i, text: chunks[i]});");
    run("MATCH (c:Chunk) SET c.emb = CAST(CREATE_EMBEDDING(c.text, 'local', 'hash', 64) AS FLOAT[64]);");
    run("CALL CREATE_VECTOR_INDEX('Chunk', 'chunk_emb', 'emb');");
    // Every chunk of the reference is there, with its embedding.
    std::map<std::string, std::vector<double>> expected;
    size_t total = 0;
    for (const auto& doc : kDocs) {
        for (const auto& c : chunkReference(doc, 12, 4)) {
            expected[c] = hashReference(c, 64);
            ++total;
        }
    }
    auto chunks = values("MATCH (d:Doc)-[:HasChunk]->(c:Chunk) RETURN c.text, c.emb, d.id, c.doc");
    ASSERT_EQ(chunks.size(), total);
    for (auto& r : chunks) {
        ASSERT_TRUE(expected.count(r[0].toString())) << r[0].toString();
        auto got = asDoubles(r[1]);
        const auto& want = expected[r[0].toString()];
        for (size_t j = 0; j < got.size(); ++j) ASSERT_NEAR(got[j], want[j], 1e-6);
        EXPECT_EQ(asInt(r[2]), asInt(r[3]));
    }
    // Retrieval: the index's top 3 for a query are the 3 chunks most similar to its embedding.
    for (const std::string query : {"cuda kernels on graph topology", "pasta with tomato sauce", "bm25 ranking of words"}) {
        auto qv = hashReference(query, 64);
        std::vector<std::pair<double, std::string>> ranked;
        for (auto& [text, e] : expected) ranked.push_back({-cosine(qv, e), text});
        std::sort(ranked.begin(), ranked.end());
        auto hits = values("CALL QUERY_VECTOR_INDEX('Chunk', 'chunk_emb', CAST(CREATE_EMBEDDING(" + quote(query) +
                           ", 'local', 'hash', 64) AS FLOAT[64]), 3) RETURN node.text, distance ORDER BY distance");
        ASSERT_EQ(hits.size(), 3u) << query;
        for (size_t r = 0; r < 3; ++r) {
            // Chunks at the same distance may come in either order (the index breaks ties by node, this
            // reference by text; "bm25 ranking of words" has two at its third place): a hit must be a chunk at
            // that rank's distance.
            ASSERT_TRUE(expected.count(hits[r][0].toString())) << hits[r][0].toString();
            if (std::abs(cosine(qv, expected[hits[r][0].toString()]) + ranked[r].first) > 1e-12) {
                EXPECT_EQ(hits[r][0].toString(), ranked[r].second) << query << " rank " << r;
            }
            EXPECT_NEAR(creekdb::mltest::asDouble(hits[r][1]), 1 + ranked[r].first, 1e-5);
        }
    }
}

// Review 3, B-M6: only ASCII white space separated words, so text typed with no-break or ideographic spaces
// was one word and one chunk whatever the size. B-M7: a text whose signed hashes cancel got NULL, which M8
// keeps for texts without words.
TEST_F(TextPipelineE2E, UnicodeSpacesSeparateWordsAndCancellingWordsStillEmbed) {
    auto r = rows("RETURN CHUNK_TEXT('a\u00a0b\u3000c\u2003d e', 1), CHUNK_TEXT('今天\u3000天气\u3000很好', 2, 1), "
                  "CHUNK_TEXT('x\u2028y\u205fz\u0085w', 4)");
    ASSERT_EQ(r.size(), 1u);
    EXPECT_EQ(r[0][0], "[a, b, c, d, e]");
    EXPECT_EQ(r[0][1], "[今天 天气, 天气 很好]");
    EXPECT_EQ(r[0][2], "[x y z w]");
    // Multi-byte words are still whole, and letters that only look like the bytes of a space are kept.
    EXPECT_EQ(rows("RETURN CHUNK_TEXT('héllo wörld 中文 文本 x', 2, 1)")[0][0], "[héllo wörld, wörld 中文, 中文 文本, 文本 x]");
    EXPECT_EQ(rows("RETURN CHUNK_TEXT('\u00e0\u00a0\u3001\u3000\u2010', 1)")[0][0], "[\u00e0, \u3001, \u2010]");
    run("LOAD llm;");
    // The embedder sees the same words.
    EXPECT_EQ(rows("RETURN CREATE_EMBEDDING('hello\u3000world', 'local', 'hash', 16) = CREATE_EMBEDDING('hello world', 'local', 'hash', 16)")[0][0], "true");
    auto e = values("RETURN CREATE_EMBEDDING('almonds board', 'local', 'hash'), CREATE_EMBEDDING('abaci arrears', 'local', 'hash'), "
                    "CREATE_EMBEDDING('almonds', 'local', 'hash'), CREATE_EMBEDDING('  ,; ', 'local', 'hash'), CREATE_EMBEDDING('board almonds', 'local', 'hash')");
    ASSERT_EQ(e.size(), 1u);
    for (int c : {0, 1}) {
        ASSERT_FALSE(e[0][c].isNull()) << c;
        const auto v = asDoubles(e[0][c]);
        ASSERT_EQ(v.size(), 256u);
        double norm = 0;
        for (double x : v) norm += x * x;
        EXPECT_NEAR(norm, 1.0, 1e-5);
    }
    EXPECT_FALSE(e[0][2].isNull());
    EXPECT_TRUE(e[0][3].isNull()); // no words: no embedding
    EXPECT_EQ(asDoubles(e[0][0]), asDoubles(e[0][4])); // still a function of the bag of words
    // 'almonds board' is 2 x the dimension both fall on; it is the direction of 'almonds' up to the sign.
    const auto both = asDoubles(e[0][0]), one = asDoubles(e[0][2]);
    double dot = 0;
    for (size_t j = 0; j < both.size(); ++j) dot += both[j] * one[j];
    EXPECT_NEAR(std::abs(dot), 1.0, 1e-5);
}

} // namespace

