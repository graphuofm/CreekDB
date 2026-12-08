#pragma once

#include <memory>

#include <cudf/column/column.hpp>
#include <cudf/column/column_view.hpp>

// KERN-B1: small writes without copying whole column chunks. Device side of ColumnChunk::handOver
// (buffer_manager.h): a chunk's buffers carry spare capacity, rows are appended into it, and updated
// positions are overwritten in place, keeping the old values to undo the change for older versions.
// Fixed-width types in place (append and update); strings append in place; everything else is copied.
namespace creekdb::storage {

// Appends `rows` (same type) to `column` in the spare capacity of its buffers, in place. Returns false, with
// the same data in `column` (maybe a new object), when the type is not handled here or the buffers are too small.
bool appendInPlace(std::unique_ptr<cudf::column>& column, const cudf::column_view& rows);
// A copy of `column` followed by `rows`, with buffers for `capacity` rows (at least both together); copied
// by cudf::concatenate, without spare capacity, when the type is not handled here.
std::unique_ptr<cudf::column> appendWithCapacity(const cudf::column_view& column, const cudf::column_view& rows,
    cudf::size_type capacity);
// values[i] (same type as `column`) goes to position offsets[i] - start; offsets INT64, ascending, unique, in
// range. In place; on success `undoPositions` (INT32) and `undoValues` hold the positions and their old values.
// Returns false, with the same data in `column`, when the type is not handled here.
bool scatterInPlace(std::unique_ptr<cudf::column>& column, const cudf::column_view& offsets, int64_t start,
    const cudf::column_view& values, std::unique_ptr<cudf::column>& undoPositions,
    std::unique_ptr<cudf::column>& undoValues);
// Puts undo values back (positions at or past the column's size are skipped); recomputes the null count unless
// `recount` is false (the caller then does, after the last undo).
void applyUndo(cudf::column& column, const cudf::column_view& positions, const cudf::column_view& values,
    bool recount = true);
// Undoes a successful appendInPlace / scatterInPlace: the first `rows` rows (`nulls` of them null, as before the
// write), with the undo (if any) applied, in `column`. Allocates no device memory; if it throws before its last
// step `column` still holds the buffers, and calling it again is safe.
void revertInPlace(std::unique_ptr<cudf::column>& column, cudf::size_type rows, cudf::size_type nulls,
    const cudf::column* positions, const cudf::column* values);

// For tests: what writes did to chunks since the process started.
struct ChunkWriteStats {
    uint64_t inPlace = 0;     // chunks made by writing into the previous version's buffers
    uint64_t copied = 0;      // chunks made by copying the previous version
    uint64_t copiedBytes = 0; // bytes of the copies (the previous version's rows)
    uint64_t rebuilds = 0;    // older versions rebuilt from a newer one for a reader
};
ChunkWriteStats chunkWriteStats();
void noteChunkWrite(bool inPlace, uint64_t copiedBytes);
void noteChunkRebuild();

} // namespace creekdb::storage
