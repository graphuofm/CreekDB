#pragma once

// A random valid-time database as plain rows: what TS-V01, TS-V02 and TS-V07 load into our engine with
// its time clauses, and what they cut into snapshots for the reference shell.

#include <optional>
#include <set>

#include "cypher_gen.h"
#include "tsuite_util.h"

namespace creekdb::tsuite {

enum class TimeKind { INT64, TIMESTAMP, DATE };

struct Validity {
    int64_t from = 0;
    std::optional<int64_t> to; // empty: +infinity
    bool holds(int64_t t) const { return from <= t && (!to || t < *to); }
};

inline bool overlaps(const Validity& a, const Validity& b) {
    return (!b.to || a.from < *b.to) && (!a.to || b.from < *a.to);
}

// Rows are CSV text without the time columns, which are written according to the time kind.
struct ModelNode {
    int64_t key = 0;
    std::string fields; // all columns before the time columns, the key first
    Validity valid;
};

struct ModelRel {
    int64_t src = 0;
    int64_t dst = 0;
    std::string fields; // the rel's columns before the time columns
    Validity valid;
};

struct ModelEvent {
    int64_t src = 0;
    int64_t dst = 0;
    std::string amount;
    int64_t ts = 0;
};

class TemporalModel {
public:
    TemporalModel(uint64_t seed, int persons, TimeKind kind = TimeKind::INT64, int64_t shift = 0);

    TimeKind kind() const { return kind_; }
    int64_t shift() const { return shift_; }
    // Statements creating the tables with their time clauses and loading everything, for our engine.
    std::vector<std::string> ourStatements(const Scratch& dir) const;
    // Statements creating a plain database holding the snapshot at t, for the reference.
    std::vector<std::string> snapshotStatements(const Scratch& dir, int64_t t) const;
    // The generator's view of the tables (the same in both).
    const GenSchema& schema() const { return schema_; }
    // All the instants where the snapshot can change, sorted (shifted).
    std::vector<int64_t> changePoints() const;
    // A time as a Cypher literal.
    std::string timeLiteral(int64_t t) const;
    // A time as CSV text.
    std::string timeText(int64_t t) const;
    // The end of a period as CSV text (empty: +infinity).
    std::string endText(const std::optional<int64_t>& t) const { return t ? timeText(*t) : ""; }
    std::string timeTypeName() const;

    std::string describe() const;

    const std::vector<ModelNode>& persons() const { return persons_; }
    const std::vector<ModelNode>& accounts() const { return accounts_; }
    const std::vector<ModelRel>& knows() const { return knows_; }
    const std::vector<ModelEvent>& transfers() const { return transfers_; }

private:
    void writeRows(const std::string& path, const std::vector<ModelNode>& rows, const Validity* clip) const;
    void writeRels(const std::string& path, const std::vector<ModelRel>& rows) const;

    TimeKind kind_;
    int64_t shift_;
    std::vector<ModelNode> persons_, accounts_;
    std::vector<std::string> cities_;
    std::vector<ModelRel> knows_, livesIn_, owns_;
    std::vector<std::string> visits_, near_;
    std::vector<ModelEvent> transfers_;
    GenSchema schema_;
};

} // namespace creekdb::tsuite
