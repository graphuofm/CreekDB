#pragma once

// RG-02: text on the GPU for the embedding import pipeline (SPEC_DECISIONS M7, M8).
//
//   CHUNK_TEXT(text, size [, overlap]) -> LIST(STRING): the text's words (split at whitespace) in
//       chunks of `size` words, consecutive chunks sharing `overlap` words (0 <= overlap < size);
//       the last chunk ends with the last word. Words are joined by one space. NULL -> NULL, no
//       words -> [].
//   hashEmbedding: the `local` provider of CREATE_EMBEDDING (model 'hash'): a deterministic text
//       embedding without a model download. The text is lower-cased, characters other than letters,
//       digits and spaces become spaces, each word w adds sign(h) to dimension h mod d with h =
//       MurmurHash3_x86_32(w), and the vector is L2-normalised: cosine similarity then measures
//       shared words (feature hashing, Weinberger et al. 2009). NULL or no words -> NULL.

#include <cstdint>
#include <memory>

#include <cudf/column/column.hpp>
#include <cudf/column/column_view.hpp>

namespace creekdb::ml {

std::unique_ptr<cudf::column> chunkText(const cudf::column_view& texts, int64_t size, int64_t overlap);

// LIST(FLOAT) of `dimensions` values per row.
std::unique_ptr<cudf::column> hashEmbedding(const cudf::column_view& texts, int64_t dimensions);

} // namespace creekdb::ml
