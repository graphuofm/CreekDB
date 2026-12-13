#include <filesystem>
#include <fstream>
#include <map>
#include <sstream>

#include <cudf/column/column_factories.hpp>
#include <cudf/null_mask.hpp>
#include <cudf/lists/lists_column_view.hpp>
#include <cudf/strings/strings_column_view.hpp>

#include "creekdb/exception.h"
#include "graph/fts.h"
#include "graph/stopwords_file.h"

#include <cudf/io/csv.hpp>
#include <unistd.h>
#include "test_util.h"

using namespace creekdb;
using namespace creekdb::graph;
using namespace creekdb::graph::test;

namespace {

std::unique_ptr<cudf::column> strings(const std::vector<std::optional<std::string>>& values) {
    std::string chars;
    std::vector<int32_t> offsets{0};
    std::vector<uint32_t> bits((values.size() + 31) / 32 + 1, 0);
    int nulls = 0;
    for (size_t i = 0; i < values.size(); i++) {
        if (values[i]) {
            chars += *values[i];
            bits[i / 32] |= 1u << (i % 32);
        } else {
            nulls++;
        }
        offsets.push_back(int32_t(chars.size()));
    }
    auto c = toDevice(std::vector<char>(chars.begin(), chars.end()));
    // cuDF reads null masks in padded allocation units.
    bits.resize(cudf::bitmask_allocation_size_bytes(int(values.size())) / 4 + 1, 0);
    auto mask = toDevice(bits);
    rmm::device_buffer maskBuffer(mask.data(), bits.size() * 4, gpu::stream());
    return cudf::make_strings_column(int(values.size()), toColumn(offsets), c.release(), nulls,
        nulls ? std::move(maskBuffer) : rmm::device_buffer{});
}

std::vector<std::string> stringsToHost(cudf::column_view col) {
    cudf::strings_column_view sv(col);
    auto offsets = columnToHost<int32_t>(sv.offsets());
    auto chars = toHost(sv.chars_begin(gpu::stream()), sv.chars_size(gpu::stream()));
    std::vector<std::string> out;
    for (int i = 0; i < col.size(); i++) {
        out.emplace_back(chars.begin() + offsets[i], chars.begin() + offsets[i + 1]);
    }
    return out;
}

struct Hit {
    int32_t query;
    int64_t node;
    double score;
};

std::vector<Hit> hits(const cudf::table& t) {
    auto q = columnToHost<int32_t>(t.view().column(0));
    auto n = columnToHost<int64_t>(t.view().column(1));
    auto s = columnToHost<double>(t.view().column(2));
    std::vector<Hit> out;
    for (size_t i = 0; i < q.size(); i++) out.push_back({q[i], n[i], s[i]});
    return out;
}

void expectHits(const std::vector<Hit>& got, const std::vector<std::pair<int64_t, double>>& want) {
    ASSERT_EQ(got.size(), want.size());
    for (size_t i = 0; i < got.size(); i++) {
        EXPECT_EQ(got[i].node, want[i].first) << i;
        EXPECT_NEAR(got[i].score, want[i].second, 1e-6) << i;
    }
}

} // namespace

class FtsTest : public GraphTest {};

// Kuzu's STEM() on every 16th word of /usr/share/dict (test/graph/data/kuzu_stems.csv); the full
// dictionary (63,874 words) was checked when the stemmers were written.
TEST_F(FtsTest, StemmersMatchKuzu) {
    std::ifstream in(std::string(GG_GRAPH_TEST_DATA) + "/kuzu_stems.csv");
    ASSERT_TRUE(in.good());
    std::string line;
    std::getline(in, line);
    std::vector<std::optional<std::string>> words;
    std::vector<std::string> english, porter;
    while (std::getline(in, line)) {
        std::stringstream ss(line);
        std::string w, e, p;
        std::getline(ss, w, ',');
        std::getline(ss, e, ',');
        std::getline(ss, p, ',');
        words.push_back(w);
        english.push_back(e);
        porter.push_back(p);
    }
    ASSERT_GT(words.size(), 3000u);
    auto col = strings(words);
    EXPECT_EQ(stringsToHost(stem(col->view(), Stemmer::ENGLISH)->view()), english);
    EXPECT_EQ(stringsToHost(stem(col->view(), Stemmer::PORTER)->view()), porter);
    auto special = strings({"skies", "generously", "communism", "dying", "s", "as", "running",
        std::nullopt});
    auto e = stem(special->view(), Stemmer::ENGLISH);
    auto ev = stringsToHost(e->view());
    EXPECT_EQ(ev[0], "sky");
    EXPECT_EQ(ev[1], "generous");
    EXPECT_EQ(ev[2], "communism");
    EXPECT_EQ(ev[3], "die");
    EXPECT_EQ(ev[6], "run");
    EXPECT_EQ(e->null_count(), 1);
    auto p = stringsToHost(stem(special->view(), Stemmer::PORTER)->view());
    EXPECT_EQ(p[1], "gener");
    EXPECT_EQ(p[4], "");
    EXPECT_EQ(p[5], "a");
    EXPECT_EQ(parseStemmer("English"), Stemmer::ENGLISH);
    EXPECT_EQ(parseStemmer("German"), Stemmer::GERMAN);
    EXPECT_THROW(parseStemmer("klingon"), BinderException);
}

// The other Snowball languages vs Kuzu's STEM on synthetic words (random stems plus stacked
// suffixes of each algorithm: every 16th of 20,000 per language; all 20,000 matched).
TEST_F(FtsTest, SnowballLanguagesMatchKuzu) {
    std::ifstream in(std::string(GG_GRAPH_TEST_DATA) + "/kuzu_stems_snowball.tsv");
    ASSERT_TRUE(in.good());
    std::string line;
    std::getline(in, line);
    std::map<std::string, std::pair<std::vector<std::optional<std::string>>, std::vector<std::string>>> byLanguage;
    while (std::getline(in, line)) {
        std::stringstream ss(line);
        std::string lang, w, e;
        std::getline(ss, lang, '\t');
        std::getline(ss, w, '\t');
        std::getline(ss, e, '\t');
        byLanguage[lang].first.push_back(w);
        byLanguage[lang].second.push_back(e);
    }
    EXPECT_EQ(byLanguage.size(), 9u);
    for (auto& [lang, data] : byLanguage) {
        SCOPED_TRACE(lang);
        auto col = strings(data.first);
        auto got = stringsToHost(stem(col->view(), parseStemmer(lang))->view());
        ASSERT_EQ(got.size(), data.second.size());
        int bad = 0;
        for (size_t i = 0; i < got.size(); i++) {
            if (got[i] != data.second[i] && bad++ < 5) {
                ADD_FAILURE() << *data.first[i] << ": kuzu " << data.second[i] << " ours " << got[i];
            }
        }
        EXPECT_EQ(bad, 0);
    }
    EXPECT_THROW(parseStemmer("russian"), NotImplementedException);
}

TEST_F(FtsTest, TokenizerAgreesWithKuzu) {
    auto text = strings({"Hello, World! GPU-based 3.14 tests_ok", "café ÜBER Ωmega foo\\bar",
        "tab\there  a@b.c", std::nullopt, "123 ..."});
    auto lists = tokenize(text->view());
    cudf::lists_column_view lv(lists->view());
    auto offsets = columnToHost<int32_t>(lv.offsets());
    auto tokens = stringsToHost(lv.child());
    EXPECT_EQ(offsets, (std::vector<int32_t>{0, 6, 10, 14, 14, 14}));
    EXPECT_EQ(tokens, (std::vector<std::string>{"hello", "world", "gpu", "based", "tests", "ok",
                          "café", "über", "ωmega", "foo\\bar", "tab\there", "a", "b", "c"}));
    EXPECT_EQ(lists->null_count(), 1);
    EXPECT_EQ(defaultStopwords()->size(), 522);
}

// Scores Kuzu 0.11.3 returns for the same documents and queries.
TEST_F(FtsTest, Bm25MatchesKuzu) {
    auto title = strings({"graph databases", "GPU computing", "cooking", "the the"});
    auto body = strings({"Graph databases store nodes and edges. Edges connect nodes.",
        "GPUs run many threads; graph algorithms run fast on GPUs.",
        "The art of cooking pasta and the running of kitchens.", "a an the of"});
    auto index = FtsIndex::build({title->view(), body->view()});
    EXPECT_EQ(index.numDocuments(), 3);
    auto q = [&](const std::string& query, FtsQueryOptions o = {}) {
        auto col = strings({query});
        return hits(*index.query(col->view(), o));
    };
    expectHits(q("graph"), {{0, 0.269024}, {1, 0.192034}});
    expectHits(q("graph GPUs running"), {{1, 1.022473}, {0, 0.269024}, {2, 0.233513}});
    FtsQueryOptions conj;
    conj.conjunctive = true;
    expectHits(q("graph GPUs", conj), {{1, 0.753449}});
    FtsQueryOptions kb;
    kb.k = 2.0;
    kb.b = 0.5;
    expectHits(q("graph nodes", kb), {{0, 0.910128}, {1, 0.194163}});
    FtsQueryOptions top;
    top.top = 2;
    expectHits(q("graph nodes edges run", top), {{0, 1.391855}, {1, 0.461058}});
    EXPECT_TRUE(q("the").empty());
    // Many queries at once (batched), with a null query and INTERNAL_IDs.
    auto batch = strings({"graph", std::nullopt, "graph GPUs running", "kitchen"});
    FtsQueryOptions ids;
    ids.table = 4;
    auto h = hits(*index.query(batch->view(), ids));
    ASSERT_EQ(h.size(), 6u);
    EXPECT_EQ(h[0].query, 0);
    EXPECT_EQ(h[0].node, makeInternalId(4, 0));
    EXPECT_EQ(h[2].query, 2);
    EXPECT_NEAR(h[2].score, 1.022473, 1e-6);
    EXPECT_EQ(h[5].query, 3);
    EXPECT_EQ(h[5].node, makeInternalId(4, 2));
}

// Controlled documents: the formula Kuzu uses (log10 idf, empty documents not counted, repeated
// query terms counted once).
TEST_F(FtsTest, Bm25FormulaCases) {
    auto score = [&](std::vector<std::optional<std::string>> docs, std::string query) {
        auto col = strings(docs);
        auto index = FtsIndex::build({col->view()});
        auto qc = strings({query});
        return hits(*index.query(qc->view()));
    };
    expectHits(score({"xx", "yy"}, "xx"), {{0, 0.301030}});
    expectHits(score({"xx", "yy", "zz"}, "xx"), {{0, 0.425969}});
    expectHits(score({"xx", "xx", "zz"}, "xx"), {{0, 0.204120}, {1, 0.204120}});
    expectHits(score({"xx xx", "yy yy"}, "xx"), {{0, 0.413916}});
    expectHits(score({"xx", "yy yy yy"}, "xx"), {{0, 0.378438}});
    expectHits(score({"xx yy", "yy", "zz"}, "xx yy"), {{0, 0.523093}, {1, 0.227374}});
    expectHits(score({"xx xx", "yy", "zz"}, "xx xx"), {{0, 0.513497}});
    expectHits(score({"xx", "yy", "the"}, "xx"), {{0, 0.301030}});
    // Custom stopwords and no stemming.
    auto docs = strings({"running dogs", "run dog"});
    auto stop = strings({"dogs", "dog"});
    FtsBuildOptions o;
    o.stemmer = Stemmer::NONE;
    o.stopwords = stop->view();
    auto index = FtsIndex::build({docs->view()}, o);
    auto qc = strings({"running dog"});
    auto h = hits(*index.query(qc->view()));
    ASSERT_EQ(h.size(), 1u);
    EXPECT_EQ(h[0].node, 0);
}

// KERN-E7: a batch answers each query exactly as the query alone does (same documents, same order, ties by
// node, bit-equal scores), for 1, 17 and 1025 queries, disjunctive and conjunctive, with and without TOP, and
// whatever the batch is cut into (hitBudget).
TEST_F(FtsTest, BatchEqualsSingleQueries) {
    static const char* vocab[] = {"graph", "kernel", "memory", "vector", "agent", "index", "tensor", "query",
        "batch", "cache", "stream", "sort", "merge"};
    std::vector<std::optional<std::string>> docs;
    for (int i = 0; i < 3000; i++) {
        const unsigned h = static_cast<unsigned>(i) * 2654435761u;
        std::string d = std::string(vocab[h % 13]) + " " + vocab[(h >> 7) % 13] + " " + vocab[(h >> 13) % 13];
        if (i % 3 == 0) d += std::string(" ") + vocab[i % 13]; // repeated terms, other lengths
        if (i % 100 == 7) { // every term: a query of all 13 sums 13 partial scores per document
            d.clear();
            for (int t = 0; t < 13; t++) d += std::string(t ? " " : "") + vocab[(t * 5 + i) % 13];
        }
        if (i % 50 == 0) docs.push_back(std::nullopt); else docs.push_back(d);
    }
    auto col = strings(docs);
    auto index = FtsIndex::build({col->view()});
    auto queryText = [&](int i) -> std::optional<std::string> {
        if (i % 97 == 5) return std::nullopt;
        if (i % 61 == 3) return std::string("unknownword ") + vocab[i % 13];
        if (i % 37 == 1) { // 13 distinct terms that all match the same documents
            std::string q;
            for (int t = 0; t < 13; t++) q += std::string(t ? " " : "") + vocab[(t * 7 + i) % 13];
            return q;
        }
        const unsigned h = static_cast<unsigned>(i + 11) * 40503u;
        return std::string(vocab[h % 13]) + " " + vocab[(h >> 5) % 13] + (i % 4 == 0 ? " graph graph" : "");
    };
    auto same = [](const std::vector<Hit>& a, const std::vector<Hit>& b, const std::string& what) {
        ASSERT_EQ(a.size(), b.size()) << what;
        for (size_t i = 0; i < a.size(); i++) {
            ASSERT_EQ(a[i].query, b[i].query) << what << " row " << i;
            ASSERT_EQ(a[i].node, b[i].node) << what << " row " << i;
            ASSERT_EQ(a[i].score, b[i].score) << what << " row " << i; // bit-equal
        }
    };
    for (int n : {1, 17, 1025}) {
        std::vector<std::optional<std::string>> texts;
        for (int i = 0; i < n; i++) texts.push_back(queryText(i));
        auto batch = strings(texts);
        for (bool conjunctive : {false, true}) {
            for (int64_t top : {int64_t{-1}, int64_t{5}}) {
                FtsQueryOptions o;
                o.conjunctive = conjunctive;
                o.top = top;
                const std::string what = "n=" + std::to_string(n) + " conj=" + std::to_string(conjunctive) +
                                         " top=" + std::to_string(top);
                auto all = hits(*index.query(batch->view(), o));
                FtsQueryOptions cut = o;
                cut.hitBudget = n <= 17 ? 1 : 5000; // 1: every query alone; 5000: groups of a few queries
                same(all, hits(*index.query(batch->view(), cut)), what + " hitBudget=" + std::to_string(cut.hitBudget));
                // The query alone: all of a small batch, a sample of the large one.
                std::vector<int> singles;
                for (int i = 0; i < n; i++) {
                    if (n <= 17 || i % 128 == 0 || i == 5 || i == 3 || i == 38 || i == 75 || i >= n - 2) singles.push_back(i);
                }
                for (int i : singles) {
                    auto one = strings({texts[i]});
                    auto expected = hits(*index.query(one->view(), o));
                    for (auto& h : expected) h.query = i;
                    std::vector<Hit> got;
                    for (const auto& h : all) {
                        if (h.query == i) got.push_back(h);
                    }
                    same(got, expected, what + " query " + std::to_string(i));
                    if (!conjunctive && texts[i] && texts[i]->rfind("unknown", 0) != 0) {
                        EXPECT_FALSE(got.empty()) << what << " query " << i;
                    }
                }
            }
        }
    }
}

// CREATE_FTS_INDEX(..., stopwords := 'file') read the file with libcudf's read_csv (header -1, one
// STRING column); readStopwordsFile keeps that parsing. Expectations come from the old reader, and
// while libcudf is linked each file is also read the old way (nulls, which matched no token, left out).
TEST_F(FtsTest, StopwordsFileParsesLikeReadCsv) {
    using W = std::vector<std::string>;
    const std::vector<std::pair<std::string, W>> cases{
        {"the\nand\n\n  spaced  \nnull\nNA\nnan\nNULL\nN/A\n#N/A\n\"quoted\"\n\"a,b\"\nx,y\n\"say \"\"hi\"\"\"\n\t\n"
         "tab\there\nwin\r\nTrue\n1.5\n# comment\n\xc3\xa9t\xc3\xa9\nlast",
            W{"the", "and", "  spaced  ", "quoted", "a,b", "x", "say \"hi\"", "\t", "tab\there", "win", "True", "1.5",
                "# comment", "\xc3\xa9t\xc3\xa9", "last"}},
        {"w\n#N/A N/A\n#NA\n-1.#IND\n-1.#QNAN\n-NaN\n-nan\n1.#IND\n1.#QNAN\n<NA>\nn/a\nNaN\nNan\nNone\n\"NA\"\n\"\"\n"
         "   \n \"q\" \n\"multi\nline\"\nab\"c\n\"open\n",
            W{"w", "Nan", "None", "NA", "   ", " \"q\" ", "multi\nline", "ab\"c", "\"open\n"}},
        {"a,b\nc\nd,e,f\n", W{"a", "c", "d"}},
        {"a\rb\rc", W{"a\rb\rc"}},
        {"a\r\n\r\nb\r\n", W{"a", "b"}},
        {"\xef\xbb\xbf" "bom\nx\n", W{"bom", "x"}},
        {"\"a\"b\n\"x\" ,y\n", W{"\"a\"b", "\"x\" "}},
        {"ab\"c,d\"\ne\n", W{"ab\"c", "e"}},
        {"\"a\"b\"c,d\"\ne\n", W{"a\"b\"c,d", "e"}},
        {"x\"y\nz\"\nw\n", W{"x\"y", "z\"", "w"}},
        {"\"a\"\"\nk\n", W{"\"a\"\"\nk\n"}},
        {"\"a\"\r\n\"b\"\r\n", W{"a", "b"}},
        {"\"\"\"\"\n", W{"\""}},
        {"a\r,b\n", W{"a\r"}},
        {"a,\"b\nc\"\nd\n", W{"a", "d"}},
        {"w\n\"x\ny,z\"\nq\n", W{"w", "x\ny,z", "q"}},
        {" NA\nNA \n\"NA\"x\n", W{" NA", "NA ", "\"NA\"x"}},
        {"w\nNA,x\n", W{"w"}},
        {"a\n\r\nb\n", W{"a", "b"}},
        {"a\n \n", W{"a", " "}},
        {"w\n\"\",x\n", W{"w"}},
        {"a\n#c\n", W{"a", "#c"}},
        // A '\r' is dropped only before '\n'.
        {"a\r", W{"a\r"}},
        {"a\nb\r", W{"a", "b\r"}},
        {"\"a\"\r", W{"\"a\"\r"}},
        {"a\r\r\n", W{"a\r"}},
        {"x\n\r", W{"x"}},
    };
    TempDir temp("stopwords");
    const auto& dir = temp.path();
    int n = 0;
    for (const auto& [text, want] : cases) {
        auto path = (dir / ("s" + std::to_string(n++) + ".txt")).string();
        std::ofstream(path, std::ios::binary) << text;
        EXPECT_EQ(parseStopwords(text), want) << path;
        EXPECT_EQ(readStopwordsFile(path), want) << path;
        auto ro = cudf::io::csv_reader_options::builder(cudf::io::source_info{path})
                      .header(-1)
                      .dtypes(std::vector<cudf::data_type>{cudf::data_type{cudf::type_id::STRING}})
                      .build();
        auto read = cudf::io::read_csv(ro, gpu::stream(), gpu::memoryResource());
        auto col = read.tbl->get_column(0).view();
        auto all = stringsToHost(col);
        auto valid = col.nullable() ? toHost(col.null_mask(), cudf::bitmask_allocation_size_bytes(col.size()) / 4)
                                    : std::vector<uint32_t>((col.size() + 31) / 32, ~0u);
        W old;
        for (int i = 0; i < col.size(); i++) {
            if ((valid[i / 32] >> (i % 32)) & 1) {
                old.push_back(all[i]);
            }
        }
        EXPECT_EQ(old, want) << path;
    }
    // Changed on purpose: an empty file (or only blank lines) gave read_csv no column, and the old
    // code indexed it anyway; now it is an empty list.
    EXPECT_EQ(parseStopwords(""), W{});
    EXPECT_EQ(parseStopwords("\n\r\n\n"), W{});
    EXPECT_EQ(parseStopwords("\r"), W{});
    try {
        readStopwordsFile((dir / "missing.txt").string());
        ADD_FAILURE() << "no error for a missing file";
    } catch (const RuntimeException& e) {
        EXPECT_NE(std::string(e.what()).find("missing.txt"), std::string::npos) << e.what();
    }
    // A directory: the same error, not a stream exception or an empty list.
    try {
        readStopwordsFile(dir.string());
        ADD_FAILURE() << "no error for a directory";
    } catch (const RuntimeException& e) {
        EXPECT_NE(std::string(e.what()).find("Cannot open stopwords file " + dir.string()), std::string::npos)
            << e.what();
    }
}
