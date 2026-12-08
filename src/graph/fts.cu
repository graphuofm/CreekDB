#include "graph/fts.h"

#include <algorithm>
#include <cctype>
#include <cmath>
#include <string>

#include <nvtext/tokenize.hpp>
#include <thrust/binary_search.h>
#include <thrust/copy.h>
#include <thrust/count.h>
#include <thrust/iterator/constant_iterator.h>
#include <thrust/sequence.h>
#include <thrust/fill.h>
#include <thrust/for_each.h>
#include <thrust/iterator/counting_iterator.h>
#include <thrust/iterator/zip_iterator.h>
#include <thrust/reduce.h>
#include <thrust/sort.h>
#include <thrust/transform.h>

#include <cudf/column/column_factories.hpp>
#include <cudf/concatenate.hpp>
#include <cudf/copying.hpp>
#include <cudf/groupby.hpp>
#include <cudf/lists/lists_column_view.hpp>
#include <cudf/scalar/scalar.hpp>
#include <cudf/search.hpp>
#include <cudf/sorting.hpp>
#include <cudf/stream_compaction.hpp>
#include <cudf/strings/case.hpp>
#include <cudf/strings/strings_column_view.hpp>
#include <cudf/table/table_view.hpp>
#include <cudf/unary.hpp>

#include "creekdb/exception.h"
#include "graph/csr.h"
#include "graph/detail/device_utils.cuh"
#include "graph/detail/load_balance.cuh"
#include "graph/detail/stemmer.h"
#include "graph/detail/stemmer_snowball.h"

namespace creekdb::graph {

using namespace detail;

namespace {

// Kuzu's default English stopwords (derived black-box from Kuzu 0.11.3, see fts.h).
const char* const kStopwords[] = {
    "a", "able", "about", "above", "according", "accordingly", "across", "actually", "after",
    "afterwards", "again", "against", "all", "allow", "allows", "almost", "alone", "along",
    "already", "also", "although", "always", "am", "among", "amongst", "an", "and", "another",
    "any", "anybody", "anyhow", "anyone", "anything", "anyway", "anyways", "anywhere", "apart", "appear",
    "appreciate", "appropriate", "are", "around", "as", "aside", "ask", "asking", "associated",
    "at", "available", "away", "awfully", "b", "be", "became", "because", "become", "becomes",
    "becoming", "been", "before", "beforehand", "behind", "being", "believe", "below", "beside",
    "besides", "best", "better", "between", "beyond", "both", "brief", "but", "by", "c", "came",
    "can", "cannot", "cant", "cause", "causes", "certain", "certainly", "changes", "clearly", "co",
    "com", "come", "comes", "concerning", "consequently", "consider", "considering", "contain",
    "containing", "contains", "corresponding", "could", "course", "currently", "d", "definitely",
    "described", "despite", "did", "different", "do", "does", "doing", "done", "down", "downwards",
    "during", "e", "each", "edu", "eg", "eight", "either", "else", "elsewhere", "enough",
    "entirely", "especially", "et", "etc", "even", "ever", "every", "everybody", "everyone",
    "everything", "everywhere", "ex", "exactly", "example", "except", "f", "far", "few", "fifth",
    "first", "five", "followed", "following", "follows", "for", "former", "formerly", "forth",
    "four", "from", "further", "furthermore", "g", "get", "gets", "getting", "given", "gives",
    "go", "goes", "going", "gone", "got", "gotten", "greetings", "h", "had", "happens", "hardly",
    "has", "have", "having", "he", "hello", "help", "hence", "her", "here", "hereafter", "hereby",
    "herein", "hereupon", "hers", "herself", "hi", "him", "himself", "his", "hither", "hopefully",
    "how", "howbeit", "however", "i", "ie", "if", "ignored", "immediate", "in", "inasmuch", "inc",
    "indeed", "indicate", "indicated", "indicates", "inner", "insofar", "instead", "into",
    "inward", "is", "it", "its", "itself", "j", "just", "k", "keep", "keeps", "kept", "know",
    "known", "knows", "l", "last", "lately", "later", "latter", "latterly", "least", "less",
    "lest", "let", "like", "liked", "likely", "little", "look", "looking", "looks", "ltd", "m",
    "mainly", "many", "may", "maybe", "me", "mean", "meanwhile", "merely", "might", "more",
    "moreover", "most", "mostly", "much", "must", "my", "myself", "n", "name", "namely", "nd",
    "near", "nearly", "necessary", "need", "needs", "neither", "never", "nevertheless", "new",
    "next", "nine", "no", "nobody", "non", "none", "noone", "nor", "normally", "not", "nothing", "novel",
    "now", "nowhere", "o", "obviously", "of", "off", "often", "oh", "ok", "okay", "old", "on",
    "once", "one", "ones", "only", "onto", "or", "other", "others", "otherwise", "ought", "our",
    "ours", "ourselves", "out", "outside", "over", "overall", "own", "p", "particular",
    "particularly", "per", "perhaps", "placed", "please", "plus", "possible", "presumably",
    "probably", "provides", "q", "que", "quite", "qv", "r", "rather", "rd", "re", "really",
    "reasonably", "regarding", "regardless", "regards", "relatively", "respectively", "right", "s",
    "said", "same", "saw", "say", "saying", "says", "second", "secondly", "see", "seeing", "seem",
    "seemed", "seeming", "seems", "seen", "self", "selves", "sensible", "sent", "serious",
    "seriously", "seven", "several", "shall", "she", "should", "since", "six", "so", "some",
    "somebody", "somehow", "someone", "something", "sometime", "sometimes", "somewhat",
    "somewhere", "soon", "sorry", "specified", "specify", "specifying", "still", "sub", "such",
    "sup", "sure", "t", "take", "taken", "tell", "tends", "th", "than", "thank", "thanks", "that", "thats",
    "the", "their", "theirs", "them", "themselves", "then", "thence", "there", "thereafter",
    "thereby", "therefore", "therein", "theres", "thereupon", "these", "they", "think", "third", "this",
    "thorough", "thoroughly", "those", "though", "three", "through", "throughout", "thru", "thus",
    "to", "together", "too", "took", "toward", "towards", "tried", "tries", "truly", "try",
    "trying", "twice", "two", "u", "un", "under", "unfortunately", "unless", "unlikely", "until",
    "unto", "up", "upon", "us", "use", "used", "useful", "uses", "using", "usually", "uucp", "v",
    "value", "various", "very", "via", "viz", "vs", "w", "want", "wants", "was", "way", "we",
    "welcome", "well", "went", "were", "what", "whatever", "when", "whence", "whenever", "where",
    "whereafter", "whereas", "whereby", "wherein", "whereupon", "wherever", "whether", "which",
    "while", "whither", "who", "whoever", "whole", "whom", "whose", "why", "will", "willing",
    "wish", "with", "within", "without", "wonder", "would", "x", "y", "yes", "yet", "you", "your",
    "yours", "yourself", "yourselves", "z", "zero",
};

template <typename T>
std::unique_ptr<cudf::column> makeColumn(rmm::device_uvector<T>&& v, cudf::type_id id) {
    auto size = static_cast<cudf::size_type>(v.size());
    return std::make_unique<cudf::column>(cudf::data_type{id}, size, v.release(),
        rmm::device_buffer{}, 0);
}

// Byte offsets of a strings column (INT32 or INT64 offsets) as int64 device array, already
// adjusted for the column's slice offset.
rmm::device_uvector<int64_t> stringOffsets(const cudf::strings_column_view& s) {
    int64_t n = s.size();
    auto out = deviceVector<int64_t>(n + 1);
    if (n == 0) {
        thrust::fill(policy(), out.begin(), out.end(), int64_t{0});
        return out;
    }
    auto offsets = s.offsets();
    auto first = s.offset();
    if (offsets.type().id() == cudf::type_id::INT32) {
        const int32_t* o = offsets.data<int32_t>() + first;
        thrust::transform(policy(), o, o + n + 1, out.begin(),
            [] __device__(int32_t x) -> int64_t { return x; });
    } else {
        const int64_t* o = offsets.data<int64_t>() + first;
        thrust::copy(policy(), o, o + n + 1, out.begin());
    }
    return out;
}

// Strings column from per-row lengths and a writer(row, char* out).
template <typename Writer>
std::unique_ptr<cudf::column> buildStrings(int64_t n, const int64_t* lengths, Writer writer,
    rmm::device_buffer&& nullMask, cudf::size_type nullCount) {
    auto offsets = deviceVector<int32_t>(n + 1);
    auto o64 = deviceVector<int64_t>(n + 1);
    int64_t total = exclusiveScanWithTotal(lengths, o64.data(), n);
    if (total > std::numeric_limits<int32_t>::max()) {
        throw RuntimeException("full-text search: strings exceed 2^31 - 1 bytes");
    }
    thrust::transform(policy(), o64.begin(), o64.end(), offsets.begin(),
        [] __device__(int64_t x) -> int32_t { return static_cast<int32_t>(x); });
    rmm::device_buffer chars(total, stream(), gpu::memoryResource());
    char* cp = static_cast<char*>(chars.data());
    const int32_t* op = offsets.data();
    thrust::for_each(policy(), thrust::make_counting_iterator<int64_t>(0),
        thrust::make_counting_iterator<int64_t>(n),
        [=] __device__(int64_t r) { writer(r, cp + op[r]); });
    return cudf::make_strings_column(static_cast<cudf::size_type>(n),
        makeColumn(std::move(offsets), cudf::type_id::INT32), std::move(chars), nullCount,
        std::move(nullMask));
}

// Stems a word of chars [b, e) into out (or just measures if out is null); returns the length.
__device__ int64_t stemInto(const char* chars, int64_t b, int64_t e, Stemmer stemmer, char* out) {
    int64_t len = e - b;
    if (stemmer == Stemmer::NONE || len > kMaxStemWord) {
        if (out) {
            for (int64_t i = 0; i < len; i++) out[i] = chars[b + i];
        }
        return len;
    }
    StemWord w;
    for (int64_t i = 0; i < len; i++) w.c[i] = chars[b + i];
    w.len = static_cast<int>(len);
    switch (stemmer) {
    case Stemmer::ENGLISH: stemEnglish(w); break;
    case Stemmer::PORTER: stemPorter(w); break;
    case Stemmer::DANISH: stemDanish(w); break;
    case Stemmer::DUTCH: stemDutch(w); break;
    case Stemmer::FRENCH: stemFrench(w); break;
    case Stemmer::GERMAN: stemGerman(w); break;
    case Stemmer::ITALIAN: stemItalian(w); break;
    case Stemmer::NORWEGIAN: stemNorwegian(w); break;
    case Stemmer::PORTUGUESE: stemPortuguese(w); break;
    case Stemmer::SPANISH: stemSpanish(w); break;
    case Stemmer::SWEDISH: stemSwedish(w); break;
    default: break;
    }
    if (out) {
        for (int i = 0; i < w.len; i++) out[i] = w.c[i];
    }
    return w.len;
}

std::unique_ptr<cudf::column> stemColumn(cudf::column_view words, Stemmer stemmer) {
    if (words.type().id() != cudf::type_id::STRING) {
        throw RuntimeException("stem: needs a STRING column");
    }
    cudf::strings_column_view s(words);
    int64_t n = s.size();
    auto offsets = stringOffsets(s);
    const char* chars = n > 0 ? s.chars_begin(stream()) : nullptr;
    const int64_t* op = offsets.data();
    auto lengths = deviceVector<int64_t>(n);
    thrust::transform(policy(), thrust::make_counting_iterator<int64_t>(0),
        thrust::make_counting_iterator<int64_t>(n), lengths.begin(),
        [=] __device__(int64_t r) -> int64_t {
            return stemInto(chars, op[r], op[r + 1], stemmer, nullptr);
        });
    rmm::device_buffer mask{};
    if (words.nullable()) {
        mask = cudf::copy_bitmask(words, stream(), gpu::memoryResource());
    }
    auto writer = [=] __device__(int64_t r, char* out) {
        stemInto(chars, op[r], op[r + 1], stemmer, out);
    };
    return buildStrings(n, lengths.data(), writer, std::move(mask), words.null_count());
}

__device__ __forceinline__ bool isSeparator(unsigned char c) {
    // ASCII digits and punctuation except backslash, and the space itself.
    return c == ' ' || (c >= '0' && c <= '9') || (c >= '!' && c <= '/') ||
           (c >= ':' && c <= '@') || c == '[' || (c >= ']' && c <= '`') || (c >= '{' && c <= '~');
}

// Lowercase, separators -> ' '.
std::unique_ptr<cudf::column> normalize(cudf::column_view text) {
    // A strings column without rows has no offsets child (so has one whose rows are all NULL, in
    // some cuDF paths): there is nothing to rewrite, and children[0] below would not exist.
    if (text.size() == 0 || text.num_children() == 0) {
        return std::make_unique<cudf::column>(text, stream(), gpu::memoryResource());
    }
    auto lowered = cudf::strings::to_lower(cudf::strings_column_view(text), stream(),
        gpu::memoryResource());
    auto n = lowered->size();
    auto nullCount = lowered->null_count();
    auto contents = lowered->release();
    if (contents.children.empty()) {
        return std::make_unique<cudf::column>(text, stream(), gpu::memoryResource());
    }
    auto* chars = static_cast<unsigned char*>(contents.data->data());
    int64_t bytes = contents.data->size();
    thrust::transform(policy(), chars, chars + bytes, chars,
        [] __device__(unsigned char c) -> unsigned char { return isSeparator(c) ? ' ' : c; });
    return cudf::make_strings_column(n, std::move(contents.children[0]),
        std::move(*contents.data), nullCount, std::move(*contents.null_mask));
}

struct Terms {
    std::unique_ptr<cudf::column> terms; // STRING
    rmm::device_uvector<int64_t> row = deviceVector<int64_t>(0);
};

// Tokens of every row with their row numbers (stopwords removed if given, then stemmed).
Terms analyze(cudf::column_view text, Stemmer stemmer, const cudf::column_view* stopwords) {
    if (text.type().id() != cudf::type_id::STRING) {
        throw RuntimeException("full-text search: indexed columns and queries must be STRING");
    }
    auto normalized = normalize(text);
    cudf::strings_column_view sv(normalized->view());
    cudf::string_scalar space(" ", true, stream(), gpu::memoryResource());
    auto counts = nvtext::count_tokens(sv, space, stream(), gpu::memoryResource());
    auto tokens = nvtext::tokenize(sv, space, stream(), gpu::memoryResource());
    int64_t rows = text.size();
    int64_t numTokens = tokens->size();
    // Row of each token.
    auto prefix = deviceVector<int64_t>(rows + 1);
    auto counts64 = deviceVector<int64_t>(rows);
    {
        const int32_t* c = counts->view().data<int32_t>();
        const uint32_t* nulls = normalized->view().nullable() ? normalized->view().null_mask()
                                                              : nullptr;
        thrust::transform(policy(), thrust::make_counting_iterator<int64_t>(0),
            thrust::make_counting_iterator<int64_t>(rows), counts64.begin(),
            [=] __device__(int64_t r) -> int64_t {
                bool valid = nulls == nullptr || ((nulls[r >> 5] >> (r & 31)) & 1u);
                return valid ? c[r] : 0;
            });
    }
    int64_t total = exclusiveScanWithTotal(counts64.data(), prefix.data(), rows);
    if (total != numTokens) {
        throw InternalException("full-text search: token count mismatch");
    }
    auto rowOf = deviceVector<int64_t>(numTokens);
    {
        int64_t* ro = rowOf.data();
        auto writer = [=] __device__(int64_t item, int64_t row, int64_t) { ro[item] = row; };
        forEachSegmentItem(prefix.data(), rows, 0, numTokens, writer);
    }
    Terms t;
    if (stopwords != nullptr && numTokens > 0) {
        auto isStop = cudf::contains(*stopwords, tokens->view(), stream(), gpu::memoryResource());
        auto keep = cudf::unary_operation(isStop->view(), cudf::unary_operator::NOT, stream(),
            gpu::memoryResource());
        auto rowColumn = makeColumn(std::move(rowOf), cudf::type_id::INT64);
        auto kept = cudf::apply_boolean_mask(cudf::table_view({tokens->view(), rowColumn->view()}),
            keep->view(), stream(), gpu::memoryResource());
        auto cols = kept->release();
        tokens = std::move(cols[0]);
        auto rc = cols[1]->release();
        int64_t m = tokens->size();
        t.row = deviceVector<int64_t>(m);
        if (m > 0) {
            GG_CUDA_CHECK(cudaMemcpyAsync(t.row.data(), rc.data->data(), m * sizeof(int64_t),
                cudaMemcpyDeviceToDevice, stream().get()));
        }
    } else {
        t.row = std::move(rowOf);
    }
    t.terms = stemmer == Stemmer::NONE ? std::move(tokens) : stemColumn(tokens->view(), stemmer);
    return t;
}

} // namespace

Stemmer parseStemmer(std::string_view name) {
    std::string lower(name);
    std::transform(lower.begin(), lower.end(), lower.begin(),
        [](unsigned char c) { return static_cast<char>(std::tolower(c)); });
    if (lower == "english") return Stemmer::ENGLISH;
    if (lower == "porter") return Stemmer::PORTER;
    if (lower == "none") return Stemmer::NONE;
    if (lower == "danish") return Stemmer::DANISH;
    if (lower == "dutch") return Stemmer::DUTCH;
    if (lower == "french") return Stemmer::FRENCH;
    if (lower == "german") return Stemmer::GERMAN;
    if (lower == "italian") return Stemmer::ITALIAN;
    if (lower == "norwegian") return Stemmer::NORWEGIAN;
    if (lower == "portuguese") return Stemmer::PORTUGUESE;
    if (lower == "spanish") return Stemmer::SPANISH;
    if (lower == "swedish") return Stemmer::SWEDISH;
    static const char* const later[] = {"arabic", "basque", "catalan", "finnish", "greek",
        "hindi", "hungarian", "indonesian", "irish", "lithuanian", "nepali", "romanian",
        "russian", "serbian", "tamil", "turkish"};
    for (const char* l : later) {
        if (lower == l) {
            throw NotImplementedException("stemmer '" + lower + "' is not available on the GPU yet");
        }
    }
    throw BinderException("unknown stemmer '" + std::string(name) + "'");
}

std::unique_ptr<cudf::column> defaultStopwords() {
    std::string chars;
    std::vector<int32_t> offsets{0};
    for (const char* w : kStopwords) {
        chars += w;
        offsets.push_back(static_cast<int32_t>(chars.size()));
    }
    auto o = deviceVector<int32_t>(offsets.size());
    rmm::device_buffer c(chars.size(), stream(), gpu::memoryResource());
    GG_CUDA_CHECK(cudaMemcpyAsync(o.data(), offsets.data(), offsets.size() * sizeof(int32_t),
        cudaMemcpyHostToDevice, stream().get()));
    GG_CUDA_CHECK(cudaMemcpyAsync(c.data(), chars.data(), chars.size(), cudaMemcpyHostToDevice,
        stream().get()));
    stream().sync();
    return cudf::make_strings_column(static_cast<cudf::size_type>(offsets.size() - 1),
        makeColumn(std::move(o), cudf::type_id::INT32), std::move(c), 0, {});
}

std::unique_ptr<cudf::column> stem(cudf::column_view words, Stemmer stemmer) {
    return stemColumn(words, stemmer);
}

std::unique_ptr<cudf::column> tokenize(cudf::column_view text) {
    auto t = analyze(text, Stemmer::NONE, nullptr);
    int64_t rows = text.size();
    auto counts = deviceVector<int64_t>(rows);
    thrust::fill(policy(), counts.begin(), counts.end(), int64_t{0});
    int64_t* cp = counts.data();
    const int64_t* rp = t.row.data();
    thrust::for_each(policy(), rp, rp + t.row.size(), [=] __device__(int64_t r) {
        atomicAdd(reinterpret_cast<unsigned long long*>(&cp[r]), 1ull);
    });
    auto o64 = deviceVector<int64_t>(rows + 1);
    exclusiveScanWithTotal(counts.data(), o64.data(), rows);
    auto offsets = deviceVector<int32_t>(rows + 1);
    thrust::transform(policy(), o64.begin(), o64.end(), offsets.begin(),
        [] __device__(int64_t x) -> int32_t { return static_cast<int32_t>(x); });
    rmm::device_buffer mask{};
    if (text.nullable()) {
        mask = cudf::copy_bitmask(text, stream(), gpu::memoryResource());
    }
    return cudf::make_lists_column(static_cast<cudf::size_type>(rows),
        makeColumn(std::move(offsets), cudf::type_id::INT32), std::move(t.terms),
        text.null_count(), std::move(mask));
}

struct FtsIndex::State {
    Stemmer stemmer = Stemmer::ENGLISH;
    std::unique_ptr<cudf::column> stopwords;     // as given or the default list
    std::unique_ptr<cudf::column> dictionary;    // sorted unique terms
    rmm::device_uvector<int64_t> postingStart = deviceVector<int64_t>(0); // terms + 1
    rmm::device_uvector<int64_t> postingDoc = deviceVector<int64_t>(0);
    rmm::device_uvector<int64_t> postingTf = deviceVector<int64_t>(0);
    rmm::device_uvector<int64_t> docLength = deviceVector<int64_t>(0);
    int64_t numRows = 0;
    int64_t numDocuments = 0;
    double averageLength = 0;
};

FtsIndex::FtsIndex() : state_(std::make_unique<State>()) {}
FtsIndex::FtsIndex(FtsIndex&&) noexcept = default;
FtsIndex& FtsIndex::operator=(FtsIndex&&) noexcept = default;
FtsIndex::~FtsIndex() = default;

int64_t FtsIndex::numDocuments() const {
    return state_->numDocuments;
}
int64_t FtsIndex::numTerms() const {
    return state_->dictionary ? state_->dictionary->size() : 0;
}
double FtsIndex::averageLength() const {
    return state_->averageLength;
}

FtsIndex FtsIndex::build(const std::vector<cudf::column_view>& columns,
    const FtsBuildOptions& options) {
    FtsIndex index;
    auto& s = *index.state_;
    s.stemmer = options.stemmer;
    s.stopwords = options.stopwords ? std::make_unique<cudf::column>(*options.stopwords)
                                    : defaultStopwords();
    if (s.stopwords->type().id() != cudf::type_id::STRING) {
        throw RuntimeException("full-text search: stopwords must be STRING");
    }
    s.numRows = columns.empty() ? 0 : columns[0].size();
    // Terms of all columns.
    std::vector<std::unique_ptr<cudf::column>> termColumns;
    std::vector<std::unique_ptr<cudf::column>> rowColumns;
    for (auto& c : columns) {
        if (c.size() != s.numRows) {
            throw RuntimeException("full-text search: indexed columns differ in length");
        }
        auto stopView = s.stopwords->view();
        auto t = analyze(c, s.stemmer, &stopView);
        termColumns.push_back(std::move(t.terms));
        rowColumns.push_back(makeColumn(std::move(t.row), cudf::type_id::INT64));
    }
    std::unique_ptr<cudf::column> terms, rows;
    if (termColumns.empty()) {
        terms = cudf::make_empty_column(cudf::type_id::STRING);
        rows = cudf::make_empty_column(cudf::type_id::INT64);
    } else if (termColumns.size() == 1) {
        terms = std::move(termColumns[0]);
        rows = std::move(rowColumns[0]);
    } else {
        std::vector<cudf::column_view> tv, rv;
        for (auto& c : termColumns) tv.push_back(c->view());
        for (auto& c : rowColumns) rv.push_back(c->view());
        terms = cudf::concatenate(tv, stream(), gpu::memoryResource());
        rows = cudf::concatenate(rv, stream(), gpu::memoryResource());
    }
    // Document lengths.
    s.docLength = deviceVector<int64_t>(s.numRows);
    thrust::fill(policy(), s.docLength.begin(), s.docLength.end(), int64_t{0});
    {
        int64_t* dl = s.docLength.data();
        const int64_t* rp = rows->view().data<int64_t>();
        thrust::for_each(policy(), rp, rp + rows->size(), [=] __device__(int64_t r) {
            atomicAdd(reinterpret_cast<unsigned long long*>(&dl[r]), 1ull);
        });
        s.numDocuments = thrust::count_if(policy(), s.docLength.begin(), s.docLength.end(),
            [] __device__(int64_t x) -> bool { return x > 0; });
        int64_t totalLength = rows->size();
        s.averageLength = s.numDocuments > 0 ? double(totalLength) / s.numDocuments : 0.0;
    }
    // Postings: (term, doc) -> tf, sorted by term then doc.
    cudf::table_view keys({terms->view(), rows->view()});
    cudf::groupby::groupby gb(keys);
    std::vector<cudf::groupby::aggregation_request> requests(1);
    requests[0].values = rows->view();
    requests[0].aggregations.push_back(
        cudf::make_count_aggregation<cudf::groupby_aggregation>(cudf::null_policy::INCLUDE));
    auto [groupKeys, results] = gb.aggregate(requests, stream(), gpu::memoryResource());
    auto tf = cudf::cast(results[0].results[0]->view(), cudf::data_type{cudf::type_id::INT64},
        stream(), gpu::memoryResource());
    auto sorted = cudf::sort_by_key(
        cudf::table_view({groupKeys->view().column(0), groupKeys->view().column(1), tf->view()}),
        groupKeys->view(), {cudf::order::ASCENDING, cudf::order::ASCENDING}, {}, stream(),
        gpu::memoryResource());
    auto postingTerms = sorted->view().column(0);
    int64_t numPostings = postingTerms.size();
    auto unique = cudf::unique(cudf::table_view({postingTerms}), {0},
        cudf::duplicate_keep_option::KEEP_FIRST, cudf::null_equality::EQUAL, stream(),
        gpu::memoryResource());
    s.dictionary = std::move(unique->release()[0]);
    int64_t numTerms = s.dictionary->size();
    auto termIds = cudf::lower_bound(cudf::table_view({s.dictionary->view()}),
        cudf::table_view({postingTerms}), {cudf::order::ASCENDING}, {}, stream(),
        gpu::memoryResource());
    s.postingStart = deviceVector<int64_t>(numTerms + 1);
    {
        const int32_t* ids = termIds->view().data<int32_t>();
        auto t = thrust::make_counting_iterator<int32_t>(0);
        thrust::lower_bound(policy(), ids, ids + numPostings, t, t + numTerms + 1,
            s.postingStart.begin());
    }
    s.postingDoc = deviceVector<int64_t>(numPostings);
    s.postingTf = deviceVector<int64_t>(numPostings);
    if (numPostings > 0) {
        GG_CUDA_CHECK(cudaMemcpyAsync(s.postingDoc.data(), sorted->view().column(1).data<int64_t>(),
            numPostings * sizeof(int64_t), cudaMemcpyDeviceToDevice, stream().get()));
        GG_CUDA_CHECK(cudaMemcpyAsync(s.postingTf.data(), sorted->view().column(2).data<int64_t>(),
            numPostings * sizeof(int64_t), cudaMemcpyDeviceToDevice, stream().get()));
    }
    stream().sync();
    return index;
}

// KERN-E7: one pass for the whole batch. The (query, term) pairs are ordered by (query, term id), the
// postings of every pair are scored in one kernel, and the hits are summed per (query, doc) after one radix
// sort on a packed 64-bit key. The sort is stable and the hits enter it in term order, so a document's terms
// are summed in the same order whatever else is in the batch: a query's scores do not depend on its batch.
// The queries are cut into groups of at most options.hitBudget hits so that a batch of common words stays within
// a bounded amount of device memory (one query with more hits is a group by itself).
std::unique_ptr<cudf::table> FtsIndex::query(cudf::column_view queries,
    const FtsQueryOptions& o) const {
    const int64_t hitBudget = std::max<int64_t>(1, o.hitBudget);
    auto& s = *state_;
    // Kuzu keeps stopwords in a disjunctive query (they match rows whose tokens stem to them, e.g.
    // 'what' finds 'whats') and drops them from a conjunctive one.
    auto stopView = s.stopwords->view();
    auto t = analyze(queries, s.stemmer, o.conjunctive ? &stopView : nullptr);
    const int64_t numQueries = queries.size();
    // Distinct (query, term) pairs.
    auto rowColumn = makeColumn(std::move(t.row), cudf::type_id::INT64);
    auto pairs = cudf::distinct(cudf::table_view({rowColumn->view(), t.terms->view()}), {0, 1},
        cudf::duplicate_keep_option::KEEP_ANY, cudf::null_equality::EQUAL,
        cudf::nan_equality::ALL_EQUAL, stream(), gpu::memoryResource());
    auto pairRowsView = pairs->view().column(0);
    auto pairTerms = pairs->view().column(1);
    const int64_t numPairs = pairs->num_rows();
    // Distinct terms per query (terms not in the dictionary count: a conjunctive query with one matches
    // nothing).
    auto termsPerQuery = deviceVector<int64_t>(numQueries);
    thrust::fill(policy(), termsPerQuery.begin(), termsPerQuery.end(), int64_t{0});
    {
        int64_t* tp = termsPerQuery.data();
        const int64_t* pr = pairRowsView.data<int64_t>();
        thrust::for_each(policy(), pr, pr + numPairs, [=] __device__(int64_t q) {
            atomicAdd(reinterpret_cast<unsigned long long*>(&tp[q]), 1ull);
        });
    }
    // Dictionary lookup.
    const int64_t numTerms = s.dictionary->size();
    auto found = cudf::contains(s.dictionary->view(), pairTerms, stream(), gpu::memoryResource());
    auto position = cudf::lower_bound(cudf::table_view({s.dictionary->view()}),
        cudf::table_view({pairTerms}), {cudf::order::ASCENDING}, {}, stream(),
        gpu::memoryResource());
    // Pairs by (query, term id); a term not in the dictionary has no postings and sorts last.
    auto pairQuery = deviceVector<int64_t>(numPairs);
    auto pairTerm = deviceVector<int64_t>(numPairs);
    {
        auto pairKey = deviceVector<uint64_t>(numPairs);
        auto order = deviceVector<int64_t>(numPairs);
        const uint8_t* f = found->view().data<uint8_t>();
        const int32_t* pos = position->view().data<int32_t>();
        const int64_t* pr = pairRowsView.data<int64_t>();
        uint64_t* pk = pairKey.data();
        int64_t* od = order.data();
        thrust::for_each(policy(), thrust::make_counting_iterator<int64_t>(0),
            thrust::make_counting_iterator<int64_t>(numPairs), [=] __device__(int64_t i) {
                const bool ok = f[i] && pos[i] < numTerms;
                const uint64_t term = ok ? static_cast<uint64_t>(pos[i]) : 0xffffffffull;
                pk[i] = (static_cast<uint64_t>(pr[i]) << 32) | term;
                od[i] = i;
            });
        thrust::sort_by_key(policy(), pairKey.begin(), pairKey.end(), order.begin());
        int64_t* pq = pairQuery.data();
        int64_t* ptm = pairTerm.data();
        thrust::for_each(policy(), thrust::make_counting_iterator<int64_t>(0),
            thrust::make_counting_iterator<int64_t>(numPairs), [=] __device__(int64_t i) {
                const int64_t j = od[i];
                pq[i] = pr[j];
                ptm[i] = f[j] && pos[j] < numTerms ? pos[j] : -1;
            });
    }
    // Postings per pair, and the first pair and first hit of every query.
    auto sizes = deviceVector<int64_t>(numPairs);
    {
        const int64_t* ptm = pairTerm.data();
        const int64_t* ps = s.postingStart.data();
        thrust::transform(policy(), ptm, ptm + numPairs, sizes.begin(),
            [=] __device__(int64_t term) -> int64_t { return term >= 0 ? ps[term + 1] - ps[term] : 0; });
    }
    auto prefix = deviceVector<int64_t>(numPairs + 1);
    exclusiveScanWithTotal(sizes.data(), prefix.data(), numPairs);
    auto queryPair = deviceVector<int64_t>(numQueries + 1);
    {
        auto qi = thrust::make_counting_iterator<int64_t>(0);
        thrust::lower_bound(policy(), pairQuery.begin(), pairQuery.end(), qi, qi + numQueries + 1,
            queryPair.begin());
    }
    auto queryHit = deviceVector<int64_t>(numQueries + 1);
    {
        const int64_t* qp = queryPair.data();
        const int64_t* pf = prefix.data();
        thrust::transform(policy(), qp, qp + numQueries + 1, queryHit.begin(),
            [=] __device__(int64_t p) -> int64_t { return pf[p]; });
    }
    std::vector<int64_t> hostHit(numQueries + 1);
    GG_CUDA_CHECK(cudaMemcpyAsync(hostHit.data(), queryHit.data(), hostHit.size() * sizeof(int64_t),
        cudaMemcpyDeviceToHost, stream().get()));
    std::vector<int64_t> hostPair(numQueries + 1);
    GG_CUDA_CHECK(cudaMemcpyAsync(hostPair.data(), queryPair.data(), hostPair.size() * sizeof(int64_t),
        cudaMemcpyDeviceToHost, stream().get()));
    stream().sync();
    // Bits of a document offset in the packed (query, doc) key.
    int docBits = 1;
    while (docBits < 62 && (int64_t{1} << docBits) <= s.numRows) docBits++;
    const int64_t maxGroupQueries = int64_t{1} << (63 - docBits);

    std::vector<std::unique_ptr<cudf::table>> parts;
    int64_t qa = 0;
    while (qa < numQueries) {
        int64_t qb = qa + 1;
        while (qb < numQueries && qb - qa < maxGroupQueries &&
               hostHit[qb + 1] - hostHit[qa] <= hitBudget) {
            qb++;
        }
        const int64_t hitBegin = hostHit[qa], hitEnd = hostHit[qb];
        const int64_t numHits = hitEnd - hitBegin;
        const int64_t queryBase = qa;
        qa = qb;
        if (numHits == 0) continue;
        // Hits: packed (query within the group, doc) and the term's score.
        auto hitKey = deviceVector<uint64_t>(numHits);
        auto hitScore = deviceVector<double>(numHits);
        {
            const int64_t* pq = pairQuery.data();
            const int64_t* ptm = pairTerm.data();
            const int64_t* ps = s.postingStart.data();
            const int64_t* pd = s.postingDoc.data();
            const int64_t* ptf = s.postingTf.data();
            const int64_t* dl = s.docLength.data();
            const double n = double(s.numDocuments);
            const double avg = s.averageLength;
            const double k = o.k, b = o.b;
            uint64_t* hk = hitKey.data();
            double* hs = hitScore.data();
            const int shift = docBits;
            auto writer = [=] __device__(int64_t item, int64_t pair, int64_t rank) {
                const int64_t term = ptm[pair];
                const int64_t p = ps[term] + rank;
                const double df = double(ps[term + 1] - ps[term]);
                const double idf = log10((n - df + 0.5) / (df + 0.5) + 1.0);
                const double tf = double(ptf[p]);
                const int64_t doc = pd[p];
                const double norm = avg > 0 ? double(dl[doc]) / avg : 0.0;
                hk[item - hitBegin] = (static_cast<uint64_t>(pq[pair] - queryBase) << shift) | static_cast<uint64_t>(doc);
                hs[item - hitBegin] = idf * tf * (k + 1.0) / (tf + k * (1.0 - b + b * norm));
            };
            forEachSegmentItem(prefix.data(), numPairs, hitBegin, hitEnd, writer);
        }
        // Sum per (query, doc).
        thrust::stable_sort_by_key(policy(), hitKey.begin(), hitKey.end(), hitScore.begin());
        // Runs of equal keys, each summed by one thread from left to right: the sum of a (query, doc) does
        // not depend on the rest of the group (a tree reduction's shape would).
        auto runStart = deviceVector<int64_t>(numHits + 1);
        int64_t m = 0;
        {
            const uint64_t* hk = hitKey.data();
            auto end = thrust::copy_if(policy(), thrust::make_counting_iterator<int64_t>(0),
                thrust::make_counting_iterator<int64_t>(numHits), runStart.begin(),
                [=] __device__(int64_t i) -> bool { return i == 0 || hk[i] != hk[i - 1]; });
            m = end - runStart.begin();
            thrust::fill_n(policy(), runStart.begin() + m, 1, numHits);
        }
        auto outKey = deviceVector<uint64_t>(m);
        auto outS = deviceVector<double>(m);
        auto outC = deviceVector<int64_t>(m);
        {
            const uint64_t* hk = hitKey.data();
            const double* hs = hitScore.data();
            const int64_t* rs = runStart.data();
            uint64_t* ok = outKey.data();
            double* os = outS.data();
            int64_t* oc = outC.data();
            thrust::for_each(policy(), thrust::make_counting_iterator<int64_t>(0),
                thrust::make_counting_iterator<int64_t>(m), [=] __device__(int64_t r) {
                    double sum = 0.0;
                    for (int64_t i = rs[r]; i < rs[r + 1]; i++) sum += hs[i];
                    ok[r] = hk[rs[r]];
                    os[r] = sum;
                    oc[r] = rs[r + 1] - rs[r];
                });
        }
        runStart = deviceVector<int64_t>(0);
        hitKey = deviceVector<uint64_t>(0);
        hitScore = deviceVector<double>(0);
        // Conjunctive: every distinct query term matched. Kept rows in (query, doc) order.
        auto selected = deviceVector<int64_t>(m);
        {
            const uint64_t* ok = outKey.data();
            const int64_t* oc = outC.data();
            const int64_t* tp = termsPerQuery.data();
            const bool conj = o.conjunctive;
            const int shift = docBits;
            auto end = thrust::copy_if(policy(), thrust::make_counting_iterator<int64_t>(0),
                thrust::make_counting_iterator<int64_t>(m), selected.begin(),
                [=] __device__(int64_t i) -> bool {
                    return !conj || oc[i] == tp[queryBase + static_cast<int64_t>(ok[i] >> shift)];
                });
            selected.resize(end - selected.begin(), stream());
        }
        const int64_t r = selected.size();
        // Order: query, score descending, node. Two stable radix sorts of a permutation: by score
        // descending, then by query; equal scores keep the (query, doc) order, so ties go by node.
        auto scoreKey = deviceVector<uint64_t>(r);
        {
            const int64_t* sel = selected.data();
            const double* os = outS.data();
            uint64_t* sk = scoreKey.data();
            thrust::for_each(policy(), thrust::make_counting_iterator<int64_t>(0),
                thrust::make_counting_iterator<int64_t>(r), [=] __device__(int64_t i) {
                    uint64_t u = static_cast<uint64_t>(__double_as_longlong(os[sel[i]]));
                    u = (u >> 63) ? ~u : (u | (uint64_t{1} << 63)); // ascending order of the doubles
                    sk[i] = ~u;                                       // descending
                });
        }
        thrust::stable_sort_by_key(policy(), scoreKey.begin(), scoreKey.end(), selected.begin());
        scoreKey = deviceVector<uint64_t>(0);
        auto queryKey = deviceVector<uint32_t>(r);
        {
            const int64_t* sel = selected.data();
            const uint64_t* ok = outKey.data();
            const int shift = docBits;
            thrust::transform(policy(), sel, sel + r, queryKey.begin(),
                [=] __device__(int64_t j) -> uint32_t { return static_cast<uint32_t>(ok[j] >> shift); });
        }
        thrust::stable_sort_by_key(policy(), queryKey.begin(), queryKey.end(), selected.begin());
        // TOP per query: rank within the query from the query's first row (binary search).
        rmm::device_uvector<int64_t> keep = deviceVector<int64_t>(0);
        if (o.top >= 0) {
            const uint32_t* q = queryKey.data();
            const int64_t top = o.top;
            keep = deviceVector<int64_t>(r);
            auto end = thrust::copy_if(policy(), thrust::make_counting_iterator<int64_t>(0),
                thrust::make_counting_iterator<int64_t>(r), keep.begin(),
                [=] __device__(int64_t i) -> bool {
                    int64_t lo = 0, hi = i;
                    while (lo < hi) {
                        const int64_t mid = (lo + hi) / 2;
                        if (q[mid] < q[i]) lo = mid + 1; else hi = mid;
                    }
                    return i - lo < top;
                });
            keep.resize(end - keep.begin(), stream());
        } else {
            keep = deviceVector<int64_t>(r);
            thrust::sequence(policy(), keep.begin(), keep.end(), int64_t{0});
        }
        const int64_t outRows = keep.size();
        auto colQ = deviceVector<int32_t>(outRows);
        auto colN = deviceVector<int64_t>(outRows);
        auto colS = deviceVector<double>(outRows);
        {
            const int64_t* kp = keep.data();
            const int64_t* sel = selected.data();
            const uint64_t* ok = outKey.data();
            const double* os = outS.data();
            int32_t* cq = colQ.data();
            int64_t* cn = colN.data();
            double* cs = colS.data();
            const int32_t table = o.table;
            const int shift = docBits;
            const uint64_t docMask = (uint64_t{1} << shift) - 1;
            thrust::for_each(policy(), thrust::make_counting_iterator<int64_t>(0),
                thrust::make_counting_iterator<int64_t>(outRows), [=] __device__(int64_t i) {
                    const int64_t j = sel[kp[i]];
                    const int64_t d = static_cast<int64_t>(ok[j] & docMask);
                    cq[i] = static_cast<int32_t>(queryBase + static_cast<int64_t>(ok[j] >> shift));
                    cn[i] = table >= 0 ? makeInternalId(static_cast<uint32_t>(table), d) : d;
                    cs[i] = os[j];
                });
        }
        std::vector<std::unique_ptr<cudf::column>> cols;
        cols.push_back(makeColumn(std::move(colQ), cudf::type_id::INT32));
        cols.push_back(makeColumn(std::move(colN), cudf::type_id::INT64));
        cols.push_back(makeColumn(std::move(colS), cudf::type_id::FLOAT64));
        parts.push_back(std::make_unique<cudf::table>(std::move(cols)));
    }
    if (parts.size() == 1) return std::move(parts[0]);
    if (parts.empty()) {
        std::vector<std::unique_ptr<cudf::column>> cols;
        cols.push_back(cudf::make_empty_column(cudf::type_id::INT32));
        cols.push_back(cudf::make_empty_column(cudf::type_id::INT64));
        cols.push_back(cudf::make_empty_column(cudf::type_id::FLOAT64));
        return std::make_unique<cudf::table>(std::move(cols));
    }
    std::vector<cudf::table_view> views;
    for (auto& p : parts) views.push_back(p->view());
    return cudf::concatenate(views, stream(), gpu::memoryResource());
}

} // namespace creekdb::graph
