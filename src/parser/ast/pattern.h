#pragma once

#include <cstdint>
#include <memory>
#include <optional>
#include <string>
#include <vector>

#include "parser/ast/expression.h"
#include "parser/ast/node.h"
#include "parser/ast/temporal.h"

// Graph patterns (guide/07 CY-01..CY-12, CY-T3).
namespace creekdb::parser {

// A label expression that is more than a list of alternatives (CY-93): `A&B`, `!A`, `%`, `(A|B)&!C`.
// Tightest first: ! < & < |. The list forms (`:A`, `:A:B`, `:A|B`) stay in NodePattern::labels.
struct LabelExpr {
    enum class Kind : uint8_t {
        NAME,     // A
        WILDCARD, // %: any label
        NOT,      // !x (one child)
        AND,      // x&y&z
        OR,       // x|y|z
    };
    SourcePos pos;
    Kind kind = Kind::NAME;
    std::string name;                                // NAME
    std::vector<std::unique_ptr<LabelExpr>> children; // NOT, AND, OR
};

// (variable:Label1:Label2 {k: v})
// `labels` lists alternatives: the node matches any of them. `(a:A:B)` and `(a:A|B)` are the
// same (a node has exactly one label in this data model). Empty = any label, unless labelExpr is set:
// then the expression says which labels match and `labels` is empty.
struct NodePattern {
    SourcePos pos;
    std::string variable; // "" = anonymous
    std::vector<std::string> labels;
    std::unique_ptr<LabelExpr> labelExpr; // may be null
    std::vector<MapEntry> properties;
};

enum class RelDirection : uint8_t {
    RIGHT, // (a)-[]->(b)
    LEFT,  // (a)<-[]-(b)
    BOTH,  // (a)-[]-(b): either direction
};

enum class RecursiveKind : uint8_t {
    VARIABLE_LENGTH,       // *  *2  *1..3  *..3  *2..                          CY-05
    SHORTEST,              // * SHORTEST [range]                                CY-09
    ALL_SHORTEST,          // * ALL SHORTEST [range]                            CY-10
    WEIGHTED_SHORTEST,     // * WSHORTEST(prop) [range]                         CY-11
    ALL_WEIGHTED_SHORTEST, // * ALL WSHORTEST(prop) [range]                     CY-11
};

enum class PathSemantic : uint8_t {
    DEFAULT, // not written: the session setting recursive_pattern_semantic applies
    WALK,
    TRAIL,   // no repeated relationship
    ACYCLIC, // no repeated node
};

// Everything after `*` in a relationship pattern. Parts may come in any order:
//   -[e:knows* ACYCLIC 1..3 (r, n | WHERE r.since < 2022 | {r.since}, {n.name})]->
// Hop range: `*` = no bounds, `*2` = 2..2, `*1..3`, `*..3` (lower bound absent), `*2..`.
// Recursive comprehension (CY-07, CY-08): `(r, n | WHERE p)` filters the intermediate
// relationships r and nodes n; `(r, n | WHERE p | {r.a, ...}, {n.b, ...})` or `(r, n | {..}, {..})`
// also chooses which of their properties are kept (hasProjection; the lists may be empty).
struct RecursiveSpec {
    SourcePos pos; // the '*'
    RecursiveKind kind = RecursiveKind::VARIABLE_LENGTH;
    PathSemantic semantic = PathSemantic::DEFAULT;
    std::optional<uint64_t> lowerBound;
    std::optional<uint64_t> upperBound;
    std::string weightProperty; // WSHORTEST(prop)

    std::string relVariable;  // r of (r, n | ...); "" when there is no comprehension
    std::string nodeVariable; // n
    ExprPtr where;            // may be null
    bool hasProjection = false;
    std::vector<ExprPtr> relProjection;
    std::vector<ExprPtr> nodeProjection;

    std::unique_ptr<TemporalPathSpec> temporal; // `* TEMPORAL ...`, null otherwise
};

struct PatternElement;

// ((a)-[r:R]->(b) WHERE c){1,3} (CY-90): one relationship, repeated. It stands in a path where a
// relationship does (RelPattern::quantified), with RelPattern::recursive holding the bounds.
struct QuantifiedPattern {
    SourcePos pos;
    std::shared_ptr<PatternElement> pattern; // two nodes and one relationship
    ExprPtr where;                           // may be null
};

// -[variable:T1|T2 *... {k: v}]->  or a short form: -->  <--  --
// `types` lists alternatives (`:T1|T2` and `:T1|:T2` are the same); empty = any type, unless typeExpr
// (`:!T1`, `:%`, see LabelExpr) is set.
struct RelPattern {
    SourcePos pos;
    std::string variable; // "" = anonymous
    std::vector<std::string> types;
    std::unique_ptr<LabelExpr> typeExpr; // may be null
    RelDirection direction = RelDirection::BOTH;
    std::vector<MapEntry> properties;
    std::unique_ptr<RecursiveSpec> recursive; // null for a single-hop relationship
    std::unique_ptr<QuantifiedPattern> quantified; // may be null
};

// One path: nodes[0] rels[0] nodes[1] ... rels[n-1] nodes[n] (so nodes.size() == rels.size() + 1),
// optionally named: `p = (a)-[e]->(b)` (CY-12). A quantified pattern without a node written next to it
// has an anonymous node there.
struct PatternElement {
    SourcePos pos;
    std::string pathVariable; // "" = unnamed
    std::vector<NodePattern> nodes;
    std::vector<RelPattern> rels;
};

// HINT join order (CY-24): `HINT (a JOIN e) JOIN b`, `HINT ((a JOIN e) JOIN b) MULTI_JOIN e2
// MULTI_JOIN e3`. A leaf names a node or relationship variable; an inner node joins its children:
// JOIN is binary and left-associative, consecutive MULTI_JOINs make one n-ary node.
struct JoinHint {
    SourcePos pos;
    std::string variable; // leaf only
    bool multiJoin = false;
    std::vector<std::unique_ptr<JoinHint>> children; // empty for a leaf

    bool isLeaf() const { return children.empty(); }
};

} // namespace creekdb::parser
