#pragma once

// Full-text search on the GPU (XT-20..25): tokenizer, stopwords, Snowball stemmers, an inverted
// index built by sorting, and batched BM25 queries. The semantics were derived from Kuzu
// 0.11.3 as a black box and agree with it:
//   * tokens: the text is lowercased (Unicode), every ASCII digit and ASCII punctuation
//     character except '\' becomes a space, and the text is split on ' ' (tabs, newlines and
//     non-ASCII characters are kept inside tokens);
//   * stopwords are removed (compared with the lowercase token, before stemming); the default
//     list is the 522-word English list Kuzu uses (probed against Kuzu 0.11.3 on 105,149 words). A
//     conjunctive query loses its stopwords too; a disjunctive one keeps them, as in Kuzu;
//   * stemmer "english" (Snowball Porter2), "porter" (Snowball Porter) or "none"; both match
//     Kuzu's STEM() on all 63,874 lowercase words of the system dictionary;
//   * a document is a node: the tokens of all indexed columns of the row; documents without
//     tokens do not count;
//   * score(q, d) = sum over the distinct query terms t in d of
//       log10((N - df + 0.5) / (df + 0.5) + 1) * tf * (k + 1) / (tf + k * (1 - b + b * |d| / avgdl))
//     with N documents, df documents containing t, |d| tokens in d, avgdl the mean |d|;
//     conjunctive queries keep the documents containing every distinct query term.
//
// The query engine maps CREATE_FTS_INDEX(table, name, [columns], stemmer, stopwords) to
// FtsIndex::build over the columns' values (row = node offset; stopwords from a node table or
// file become a STRING column), QUERY_FTS_INDEX(table, name, query, conjunctive, K, B, TOP) to
// query() (any number of query strings at once), STEM(word, stemmer) to stem().

#include <cstdint>
#include <memory>
#include <optional>
#include <string_view>
#include <vector>

#include <cudf/column/column.hpp>
#include <cudf/column/column_view.hpp>
#include <cudf/table/table.hpp>

namespace creekdb::graph {

enum class Stemmer : uint8_t {
    ENGLISH = 0,
    PORTER = 1,
    NONE = 2,
    DANISH,
    DUTCH,
    FRENCH,
    GERMAN,
    ITALIAN,
    NORWEGIAN,
    PORTUGUESE,
    SPANISH,
    SWEDISH,
};

// "english", "porter", "none" and the Snowball languages above (case-insensitive), each equal to
// Kuzu's STEM on test words; the other languages Kuzu lists (arabic, basque, catalan, finnish,
// greek, hindi, hungarian, indonesian, irish, lithuanian, nepali, romanian, russian, serbian,
// tamil, turkish) are not available yet: NotImplementedException. Unknown names:
// BinderException.
Stemmer parseStemmer(std::string_view name);

struct FtsBuildOptions {
    Stemmer stemmer = Stemmer::ENGLISH;
    // STRING column of stopwords (compared after lowercasing the tokens); none: the built-in
    // English list.
    std::optional<cudf::column_view> stopwords;
};

struct FtsQueryOptions {
    bool conjunctive = false;
    double k = 1.2;
    double b = 0.75;
    int64_t top = -1; // per query; -1: all matches
    // Nodes as INTERNAL_IDs of this table (>= 0) or offsets.
    int32_t table = -1;
    // Hits (query term, document pairs) scored at once: a batch is cut into groups of whole queries of at
    // most this many hits (KERN-E7: bounds device memory; results do not depend on it).
    int64_t hitBudget = int64_t{1} << 22;
};

class FtsIndex {
public:
    // columns: STRING columns of one node table, row = node offset (nulls have no tokens).
    static FtsIndex build(const std::vector<cudf::column_view>& columns,
        const FtsBuildOptions& options = {});

    FtsIndex(FtsIndex&&) noexcept;
    FtsIndex& operator=(FtsIndex&&) noexcept;
    ~FtsIndex();

    int64_t numDocuments() const; // documents with at least one token
    int64_t numTerms() const;
    double averageLength() const;

    // queries: STRING column, one query per row (null rows match nothing). Columns: query INT32
    // (row), node INT64, score FLOAT64; per query by descending score (ties by node).
    std::unique_ptr<cudf::table> query(cudf::column_view queries,
        const FtsQueryOptions& options = {}) const;

private:
    FtsIndex();
    struct State;
    std::unique_ptr<State> state_;
};

// STEM(word, stemmer) over a STRING column (the words are used as they are, not lowercased).
std::unique_ptr<cudf::column> stem(cudf::column_view words, Stemmer stemmer);
// The tokens of each row (lowercased and split as for indexing, stopwords kept): LIST<STRING>.
std::unique_ptr<cudf::column> tokenize(cudf::column_view text);
// The built-in English stopword list as a STRING column.
std::unique_ptr<cudf::column> defaultStopwords();

} // namespace creekdb::graph
