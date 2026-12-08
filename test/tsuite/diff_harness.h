#pragma once

#include <map>

// Our engine vs the reference shell over one dataset: the dataset itself, the generator's schema, and
// the comparison with shrinking and archiving (TS-D02, TS-D03, TS-D20, TS-V01).

#include <map>

#include "cypher_gen.h"
#include "kuzu_shell.h"
#include "ref_corpus.h"
#include "result.h"
#include "tsuite_util.h"

namespace creekdb::tsuite {

// Random social data as CSV with NULLs, lists and strings that need care.
struct DiffDataset {
    GenSchema schema;
    std::vector<std::string> statements; // DDL + COPY, valid on both systems
};

DiffDataset makeDiffDataset(const Scratch& dir, uint64_t seed, int persons);

// The reference shell (test/support/ref_corpus.h). Tests that use it start with CREEKDB_REQUIRE_REFERENCE.
inline std::string referenceShellPath() {
    return refcorpus::kuzuShell();
}
#define CREEKDB_REQUIRE_REFERENCE() CREEKDB_REQUIRE_REF_CORPUS(::creekdb::tsuite::referenceShellPath())

inline check::KuzuShell referenceShell(const Scratch& dir) {
    return check::KuzuShell(referenceShellPath(), dir.path());
}

enum class DiffKind { SAME, REFERENCE_FAILED, BOTH_FAILED, OURS_FAILED, DIFFERENT };

struct DiffCounts {
    int64_t same = 0, referenceFailed = 0, bothFailed = 0, oursFailed = 0, different = 0, resourceSkipped = 0;
    // Differences set aside: not repeatable on a second look, the reference bugs of knownReferenceBug, and our
    // known defect (a clean overflow error from a CASE branch no row takes).
    int64_t unrepeatable = 0, knownReference = 0, knownDefect = 0;
    std::map<std::string, int64_t> perKnownBug;
    int64_t compared() const { return same + oursFailed + different; }
    std::string text() const;
};

// True when the last SELECT-level clause orders the result, so row order matters.
bool hasFinalOrderBy(const std::string& query);

// Errors of ours that say the machine ran short, not that the query is wrong.
bool isResourceError(const std::string& message);

// Compares one query's outcomes.
DiffKind compareOutcome(const check::ResultTable& reference, const check::ResultTable& ours, const std::string& query,
    std::string* diff);

// One reference shell process per call on a read-only copy of the database.
class ReferenceDb {
public:
    ReferenceDb(const Scratch& dir, const std::vector<std::string>& setup);
    // Results of the statements, in order; a missing entry means the shell died or timed out there.
    std::vector<std::optional<check::ResultTable>> run(const std::vector<std::string>& queries, double timeoutSeconds = 120) const;
    // Applies more statements to the database.
    void write(const std::vector<std::string>& statements) const;

private:
    check::KuzuShell shell_;
    std::string path_;
};

// Runs generated queries on both and shrinks what differs. Generated queries come from `gen`.
// The reference's answer to each statement. A UNION is answered from its arms, run one by one, concatenated and for
// UNION without ALL deduplicated here: the reference's own UNION loses and invents rows (reference bug R19) while
// each arm alone is right. The whole statement still goes first, so that what it rejects stays rejected.
std::vector<std::optional<check::ResultTable>> referenceAnswers(const ReferenceDb& reference, const std::vector<std::string>& queries, double timeoutSeconds);

// The reference bug that explains a difference in `query`, or nullptr. Only for differences: a query that
// matches and answers the same still counts as compared.
const char* knownReferenceBug(const std::string& query);

class DiffRun {
public:
    DiffRun(ReferenceDb& reference, Engine& ours, std::string archiveSuite, std::string context, int maxArchived = 40);
    void addQueries(CypherGenerator& gen, int64_t count);
    const DiffCounts& counts() const { return counts_; }
    const std::vector<std::string>& failures() const { return failures_; }

private:
    bool mismatch(const std::string& query);
    void handle(const QPtr& tree, const std::string& text, const check::ResultTable& reference, const check::ResultTable& ours);

    ReferenceDb& reference_;
    Engine& ours_;
    std::string suite_;
    std::string context_;
    int maxArchived_;
    DiffCounts counts_;
    std::vector<std::string> failures_;
};

check::ResultTable runOurs(Engine& e, const std::string& query);

} // namespace creekdb::tsuite
