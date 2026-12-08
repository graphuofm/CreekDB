#pragma once

#include <cstdint>
#include <string>

#include "parser/ast/expression.h"
#include "parser/ast/node.h"

// Temporal syntax (guide/10, guide/07 CY-T3..CY-T6, guide/01).
namespace creekdb::parser {

enum class TemporalQualifierKind : uint8_t {
    AT_VALID_TIME,         // AT VALID TIME t                                     (TQ-01)
    DURING_VALID_TIME,     // DURING VALID TIME p   (p is a period expression)    (TQ-04)
    THROUGHOUT_VALID_TIME, // THROUGHOUT VALID TIME p                             (TQ-04)
    ALL_VERSIONS,          // FOR ALL VERSIONS                                    (TQ-09)
    AS_OF_SYSTEM_TIME,     // AS OF SYSTEM TIME t | FOR TT AS OF t | FOR SYSTEM TIME AS OF t (TQ-02)
    SYSTEM_TIME_FROM_TO,   // FOR SYSTEM TIME FROM a TO b | FOR TT FROM a TO b  (b excluded) (TQ-05)
    SYSTEM_TIME_BETWEEN,   // FOR SYSTEM TIME BETWEEN a AND b | FOR TT BETWEEN a AND b (b included)
};

// One time qualifier of a MATCH (written after its patterns, before or after WHERE) or of a whole
// single query (written before its first clause: `AT VALID TIME t MATCH ...`). Several may be
// combined, e.g. `AT VALID TIME t1 AS OF SYSTEM TIME t2` (TQ-03).
// `SYSTEM TIME` may also be written `SYSTEM_TIME`.
struct TemporalQualifier {
    SourcePos pos;
    TemporalQualifierKind kind = TemporalQualifierKind::AT_VALID_TIME;
    ExprPtr first;            // t, p or a; null for ALL_VERSIONS
    ExprPtr second;           // b of FROM a TO b / BETWEEN a AND b
    bool aeongSyntax = false; // written with FOR TT (AeonG compatibility, guide/00 D16)
};

// SEQUENCED [UNCOALESCED] [DURING period] in front of a single query (TQ-07, TQ-08). Every result
// row gets a `_valid` period; rows with equal values and adjacent periods are merged unless
// UNCOALESCED is given.
struct SequencedSpec {
    SourcePos pos;
    bool uncoalesced = false;
    ExprPtr during; // may be null
};

// FOR PORTION OF VALID TIME FROM a TO b, after SET items or DELETE targets (TU-02, TU-03).
struct PortionSpec {
    SourcePos pos;
    ExprPtr from;
    ExprPtr to;
};

enum class TemporalPathMode : uint8_t {
    REACH,     // `* TEMPORAL FROM t0`: time-respecting paths (TP-01; guide/01 expand / layered)
    EARLIEST,  // `* TEMPORAL EARLIEST FROM t0`                                (TP-02)
    LATEST,    // `* TEMPORAL LATEST BY d`: latest departure arriving by d     (TP-03)
    FASTEST,   // `* TEMPORAL FASTEST FROM t0`                                 (TP-04)
    SHORTEST,  // `* TEMPORAL SHORTEST FROM t0`: fewest hops                   (TP-05)
    WSHORTEST, // `* TEMPORAL WSHORTEST(prop) FROM t0`: least cost             (TP-06)
    INTERVAL,  // `* TEMPORAL INTERVAL [DURATION d] FROM t0`: interval availability (TP-07)
};

// The TEMPORAL part of a variable-length relationship pattern (guide/07 CY-T3, guide/10 TP):
//   -[e:Transfer* TEMPORAL EARLIEST FROM $t0 DEADLINE $d 1..4]->
// The parts after the mode may come in any order, together with the hop range and
// WALK / TRAIL / ACYCLIC of the enclosing RecursiveSpec.
struct TemporalPathSpec {
    SourcePos pos;
    TemporalPathMode mode = TemporalPathMode::REACH;
    std::string weightProperty; // WSHORTEST(prop)
    ExprPtr duration;  // INTERVAL DURATION d: a constant, or a bare name = relationship property
    ExprPtr from;      // FROM t0: departure time
    ExprPtr by;        // BY d: arrival deadline of LATEST
    ExprPtr deadline;  // DEADLINE d
    ExprPtr wait;      // WAIT delta
    ExprPtr within;    // WITHIN w (towards the past)
    bool nonStrict = false; // NONSTRICT: t >= tau instead of t > tau (guide/01 section 3)
};

// Temporal columns of CREATE NODE / REL TABLE (CY-T4, guide/10 TD).
struct TemporalTableSpec {
    std::string eventTimeColumn;  // EVENT TIME (ts)                       TD-01, TD-02
    std::string validFromColumn;  // VALID TIME (vf, vt)                   TD-03
    std::string validToColumn;
    bool withoutOverlaps = false; // PRIMARY KEY (k) WITHOUT OVERLAPS      TD-04
    bool systemVersioning = false; // ... ) WITH SYSTEM VERSIONING         TD-06
    ExprPtr historyRetention;     // ... ) WITH SYSTEM VERSIONING HISTORY RETENTION e    TD-09

    bool empty() const {
        return eventTimeColumn.empty() && validFromColumn.empty() && !withoutOverlaps &&
               !systemVersioning && !historyRetention;
    }
};

} // namespace creekdb::parser
