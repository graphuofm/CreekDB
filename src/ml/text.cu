// RG-02: CHUNK_TEXT and the local hashing embedder, see text.h. All on the GPU with libcudf's
// string functions plus a few thrust passes.

#include "ml/text.h"

#include <cudf/column/column_factories.hpp>
#include <cudf/copying.hpp>
#include <cudf/hashing.hpp>
#include <cudf/lists/lists_column_view.hpp>
#include <cudf/null_mask.hpp>
#include <cudf/utilities/bit.hpp>
#include <cudf/scalar/scalar.hpp>
#include <cudf/strings/case.hpp>
#include <cudf/strings/char_types/char_types.hpp>
#include <cudf/strings/combine.hpp>
#include <cudf/strings/split/split.hpp>
#include <cudf/strings/strings_column_view.hpp>
#include <cudf/strings/translate.hpp>
#include <cudf/table/table_view.hpp>
#include <cudf/transform.hpp>
#include <thrust/binary_search.h>
#include <thrust/for_each.h>
#include <thrust/iterator/counting_iterator.h>
#include <thrust/scan.h>
#include <thrust/transform.h>

#include "expression/function_registry.h"
#include "creekdb/exception.h"
#include "graph/detail/device_utils.cuh"

namespace creekdb::ml {

using graph::detail::deviceVector;
using graph::detail::policy;
using graph::detail::readValue;
using graph::detail::stream;

namespace {

auto counting(int64_t i = 0) {
    return thrust::make_counting_iterator<int64_t>(i);
}

std::unique_ptr<cudf::column> int32Column(rmm::device_uvector<int32_t>&& v) {
    return std::make_unique<cudf::column>(std::move(v), rmm::device_buffer{}, 0);
}

// A code point as cuDF's char_utf8: its UTF-8 bytes, the first in the highest position.
cudf::char_utf8 utf8Of(uint32_t cp) {
    if (cp < 0x80) return cp;
    if (cp < 0x800) return ((0xC0u | (cp >> 6)) << 8) | (0x80u | (cp & 0x3F));
    return ((0xE0u | (cp >> 12)) << 16) | ((0x80u | ((cp >> 6) & 0x3F)) << 8) | (0x80u | (cp & 0x3F));
}

// The words of each text (whitespace-separated): LIST(STRING). White space is Unicode's (White_Space):
// libcudf's split knows the ASCII ones only, so the others become a space first; without that, text typed
// with no-break or ideographic spaces (U+00A0, U+3000: CJK input methods) is one word, so one chunk.
std::unique_ptr<cudf::column> wordsOf(const cudf::column_view& texts) {
    std::vector<std::pair<cudf::char_utf8, cudf::char_utf8>> spaces;
    for (uint32_t cp : {0x85u, 0xA0u, 0x1680u, 0x2028u, 0x2029u, 0x202Fu, 0x205Fu, 0x3000u}) spaces.emplace_back(utf8Of(cp), ' ');
    for (uint32_t cp = 0x2000; cp <= 0x200A; ++cp) spaces.emplace_back(utf8Of(cp), ' ');
    auto ascii = cudf::strings::translate(cudf::strings_column_view(texts), spaces, stream(), gpu::memoryResource());
    return cudf::strings::split_record(cudf::strings_column_view(ascii->view()), cudf::string_scalar("", true, stream()), -1,
        stream(), gpu::memoryResource());
}

} // namespace

std::unique_ptr<cudf::column> chunkText(const cudf::column_view& texts, int64_t size, int64_t overlap) {
    if (size <= 0) throw RuntimeException("CHUNK_TEXT: the chunk size must be positive.");
    if (overlap < 0 || overlap >= size) throw RuntimeException("CHUNK_TEXT: the overlap must be in 0..size-1.");
    const auto rows = texts.size();
    auto words = wordsOf(texts);
    cudf::lists_column_view lists(words->view());
    const int32_t* wordOffsets = lists.offsets_begin();
    const int64_t step = size - overlap;
    // Chunks per text, and their offsets.
    auto chunkOffsets = deviceVector<int32_t>(rows + 1);
    int32_t* co = chunkOffsets.data();
    GG_CUDA_CHECK(cudaMemsetAsync(co, 0, sizeof(int32_t), stream().get()));
    thrust::transform(policy(), counting(), counting(rows), co + 1, [=] __device__(int64_t r) {
        const int64_t w = wordOffsets[r + 1] - wordOffsets[r];
        return static_cast<int32_t>(w == 0 ? 0 : w <= size ? 1 : (w - size + step - 1) / step + 1);
    });
    thrust::inclusive_scan(policy(), co + 1, co + rows + 1, co + 1);
    const int64_t chunks = rows == 0 ? 0 : readValue(co + rows);
    // Each chunk's text of origin, by binary search in the chunk offsets.
    auto chunkRow = deviceVector<int32_t>(chunks);
    thrust::upper_bound(policy(), co + 1, co + rows + 1, counting(0), counting(chunks), chunkRow.begin());
    // Words per chunk -> offsets of a lists column whose child gathers the chunk's words.
    auto wordCount = deviceVector<int32_t>(chunks + 1);
    int32_t* wc = wordCount.data();
    const int32_t* cr = chunkRow.data();
    GG_CUDA_CHECK(cudaMemsetAsync(wc, 0, sizeof(int32_t), stream().get()));
    thrust::transform(policy(), counting(), counting(chunks), wc + 1, [=] __device__(int64_t c) {
        const int32_t r = cr[c];
        const int64_t k = c - co[r];
        const int64_t w = wordOffsets[r + 1] - wordOffsets[r];
        const int64_t start = k * step;
        return static_cast<int32_t>((start + size < w ? start + size : w) - start);
    });
    thrust::inclusive_scan(policy(), wc + 1, wc + chunks + 1, wc + 1);
    const int64_t total = chunks == 0 ? 0 : readValue(wc + chunks);
    auto map = deviceVector<int32_t>(total);
    int32_t* mp = map.data();
    thrust::for_each_n(policy(), counting(), chunks, [=] __device__(int64_t c) {
        const int32_t r = cr[c];
        const int64_t first = wordOffsets[r] + (c - co[r]) * step;
        for (int32_t i = wc[c]; i < wc[c + 1]; ++i) mp[i] = static_cast<int32_t>(first + (i - wc[c]));
    });
    auto mapColumn = int32Column(std::move(map));
    auto gathered = cudf::gather(cudf::table_view({lists.child()}), mapColumn->view(),
        cudf::out_of_bounds_policy::DONT_CHECK, stream(), gpu::memoryResource());
    auto chunkWords = cudf::make_lists_column(static_cast<cudf::size_type>(chunks), int32Column(std::move(wordCount)),
        std::move(gathered->release()[0]), 0, rmm::device_buffer{0, stream(), gpu::memoryResource()});
    auto joined = cudf::strings::join_list_elements(cudf::lists_column_view(chunkWords->view()),
        cudf::string_scalar(" ", true, stream()), cudf::string_scalar("", true, stream()),
        cudf::strings::separator_on_nulls::NO, cudf::strings::output_if_empty_list::EMPTY_STRING, stream(),
        gpu::memoryResource());
    auto mask = cudf::copy_bitmask(texts, stream(), gpu::memoryResource());
    return cudf::make_lists_column(rows, int32Column(std::move(chunkOffsets)), std::move(joined), texts.null_count(),
        std::move(mask));
}

std::unique_ptr<cudf::column> hashEmbedding(const cudf::column_view& texts, int64_t dimensions) {
    if (dimensions <= 0 || dimensions > 65536) {
        throw RuntimeException("CREATE_EMBEDDING: the local provider takes 1..65536 dimensions.");
    }
    const auto rows = texts.size();
    const auto d = static_cast<int32_t>(dimensions);
    if (static_cast<int64_t>(rows) * d >= (int64_t{1} << 31)) {
        throw RuntimeException("CREATE_EMBEDDING: " + std::to_string(rows) + " x " + std::to_string(d) +
                               " values do not fit one column (2^31 values).");
    }
    using cudf::strings::string_character_types;
    auto lower = cudf::strings::to_lower(cudf::strings_column_view(texts), stream(), gpu::memoryResource());
    auto clean = cudf::strings::filter_characters_of_type(cudf::strings_column_view(lower->view()),
        string_character_types::ALL_TYPES, cudf::string_scalar(" ", true, stream()),
        string_character_types::ALPHANUM | string_character_types::SPACE, stream(), gpu::memoryResource());
    auto words = wordsOf(clean->view());
    cudf::lists_column_view lists(words->view());
    const int32_t* wordOffsets = lists.offsets_begin();
    const auto numWords = lists.child().size();
    auto hashes = cudf::hashing::murmurhash3_x86_32(cudf::table_view({lists.child()}), 0, stream(), gpu::memoryResource());
    const uint32_t* hp = hashes->view().data<uint32_t>();
    auto values = deviceVector<float>(static_cast<size_t>(rows) * d);
    float* vp = values.data();
    GG_CUDA_CHECK(cudaMemsetAsync(vp, 0, values.size() * sizeof(float), stream().get()));
    auto wordRow = deviceVector<int32_t>(numWords);
    thrust::upper_bound(policy(), wordOffsets + 1, wordOffsets + rows + 1, counting(0), counting(numWords), wordRow.begin());
    const int32_t* wr = wordRow.data();
    thrust::for_each_n(policy(), counting(), numWords, [=] __device__(int64_t w) {
        const uint32_t h = hp[w];
        atomicAdd(vp + static_cast<int64_t>(wr[w]) * d + (h % static_cast<uint32_t>(d)), (h >> 31) ? -1.0f : 1.0f);
    });
    // A text whose signed hashes cancel in every dimension ('almonds board' at 256 dimensions: both words
    // fall on one dimension with opposite signs) has words and still a zero vector. It gets the counts
    // without the sign instead, which cannot cancel: only a text without words has no embedding.
    auto cancelled = deviceVector<uint8_t>(rows);
    uint8_t* cc = cancelled.data();
    thrust::for_each_n(policy(), counting(), rows, [=] __device__(int64_t r) {
        const float* row = vp + r * d;
        bool zero = true;
        for (int32_t j = 0; j < d && zero; ++j) zero = row[j] == 0.0f;
        cc[r] = zero && wordOffsets[r + 1] > wordOffsets[r];
    });
    thrust::for_each_n(policy(), counting(), numWords, [=] __device__(int64_t w) {
        if (cc[wr[w]]) atomicAdd(vp + static_cast<int64_t>(wr[w]) * d + (hp[w] % static_cast<uint32_t>(d)), 1.0f);
    });
    // Normalise; rows without words (or NULL) become NULL.
    auto valid = deviceVector<uint8_t>(rows);
    uint8_t* vv = valid.data();
    const auto nullMask = texts.null_mask();
    const auto offset = texts.offset();
    thrust::for_each_n(policy(), counting(), rows, [=] __device__(int64_t r) {
        float* row = vp + r * d;
        float sum = 0;
        for (int32_t j = 0; j < d; ++j) sum += row[j] * row[j];
        const bool isNull = nullMask && !cudf::bit_is_set(nullMask, r + offset);
        vv[r] = !isNull && wordOffsets[r + 1] > wordOffsets[r] && sum > 0;
        if (sum > 0) {
            const float inv = rsqrtf(sum);
            for (int32_t j = 0; j < d; ++j) row[j] *= inv;
        }
    });
    auto validColumn = std::make_unique<cudf::column>(cudf::data_type{cudf::type_id::BOOL8}, rows, valid.release(),
        rmm::device_buffer{}, 0);
    auto [mask, nulls] = cudf::bools_to_mask(validColumn->view(), stream(), gpu::memoryResource());
    auto offsets = deviceVector<int32_t>(rows + 1);
    thrust::transform(policy(), counting(), counting(rows + 1), offsets.begin(),
        [d] __device__(int64_t i) { return static_cast<int32_t>(i * d); });
    auto child = std::make_unique<cudf::column>(std::move(values), rmm::device_buffer{}, 0);
    return cudf::make_lists_column(rows, int32Column(std::move(offsets)), std::move(child), nulls, std::move(*mask));
}

} // namespace creekdb::ml

// CHUNK_TEXT(text, size [, overlap]): size and overlap are constants.
CREEKDB_REGISTER_FUNCTIONS(mlTextFunctions) {
    using namespace creekdb;
    for (bool withOverlap : {false, true}) {
        ScalarFunction f;
        f.name = "CHUNK_TEXT";
        f.params = withOverlap ? std::vector<TypeID>{TypeID::STRING, TypeID::INT64, TypeID::INT64}
                               : std::vector<TypeID>{TypeID::STRING, TypeID::INT64};
        f.flags = FN_MAY_THROW;
        f.bind = [withOverlap](const std::vector<ExprPtr>&) {
            std::vector<LogicalType> types{LogicalType(TypeID::STRING), LogicalType(TypeID::INT64)};
            if (withOverlap) types.emplace_back(TypeID::INT64);
            return BindResult{types, LogicalType::list(LogicalType(TypeID::STRING)), nullptr};
        };
        f.exec = [withOverlap](std::vector<Operand>& args, const ExecContext& ec) {
            for (size_t i = 1; i < args.size(); ++i) {
                if (!args[i].isConstant() || args[i].value().isNull()) {
                    throw RuntimeException("CHUNK_TEXT: the chunk size and overlap must be constants.");
                }
            }
            const int64_t size = args[1].value().get<int64_t>();
            const int64_t overlap = withOverlap ? args[2].value().get<int64_t>() : 0;
            return ml::chunkText(args[0].materialize(ec.numRows), size, overlap);
        };
        registry.addScalar(std::move(f));
    }
}
