#include "processor/result_collector.h"

#include <limits>

#include "creekdb/exception.h"

namespace creekdb::processor {

Chunk collectResult(PhysicalOperator& root, ExecContext& ctx) {
    struct Closer {
        PhysicalOperator& op;
        ~Closer() { op.close(); }
    } closer{root};
    root.open(ctx);
    std::vector<Chunk> chunks;
    int64_t rows = 0;
    while (auto c = root.next(ctx)) {
        rows += c->numRows();
        // A result is one table, and a column holds at most 2^31 - 1 rows.
        if (rows > std::numeric_limits<cudf::size_type>::max()) {
            throw RuntimeException("The result of this query exceeds the limit of 2147483647 (2^31 - 1) rows that a result can hold. "
                                   "Aggregate it or use LIMIT.");
        }
        chunks.push_back(std::move(*c));
    }
    return concatChunks(chunks, root.schema());
}

} // namespace creekdb::processor
