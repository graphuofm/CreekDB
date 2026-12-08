#pragma once

// TS-D02: a random Cypher generator. Queries are built by grammar and type rules over a schema and
// kept as a tree, so that a failing query can be shrunk (TS-D03): optional parts removed, expressions
// replaced by a literal of their type or by a child of the same type. Query results never depend on
// an unspecified order (LIMIT and SKIP only follow an ORDER BY over all returned columns; collect() is
// sorted or counted), and nothing volatile (random, now) is generated.

#include <cstdint>
#include <map>
#include <memory>
#include <optional>
#include <random>
#include <string>
#include <vector>

namespace creekdb::tsuite {

enum class GType : uint8_t { INT, DOUBLE, STRING, BOOL, DATE, TIMESTAMP, INTERVAL, LIST_INT, LIST_STRING, NODE, REL, PATH, ANY };

struct GenColumn {
    std::string name;
    GType type;
};

struct GenTable {
    std::string name;
    bool isRel = false;
    // Rels: possible (from, to) node tables.
    std::vector<std::pair<std::string, std::string>> ends;
    std::vector<GenColumn> columns;
};

struct GenSchema {
    std::vector<GenTable> tables;
    const GenTable* find(const std::string& name) const;
    std::vector<const GenTable*> nodes() const;
    std::vector<const GenTable*> rels() const;
    std::vector<const GenTable*> relsFrom(const std::string& node) const;
};

// A node of the query tree. `format` has one '\x01' per child; a leaf is just the text.
struct QNode;
using QPtr = std::shared_ptr<QNode>;
struct QNode {
    std::string format;
    std::vector<QPtr> kids;
    GType type = GType::ANY;
    bool isExpr = false;   // can be replaced by a literal or a child of the same type
    bool optional = false; // can be dropped entirely
    bool dropped = false;
    std::string render() const;
};

struct GenStats {
    // Generated uses of clause kinds and function names, for the coverage report.
    std::map<std::string, int64_t> features;
};

class CypherGenerator {
public:
    CypherGenerator(const GenSchema& schema, uint64_t seed) : schema_(schema), rng_(seed) {}
    // A random read-only query as a tree.
    QPtr query();
    // Written after every MATCH pattern (and at the start of every single query, `queryToken`), to be
    // replaced by a time qualifier (TS-V01).
    void setTemporalTokens(std::string matchToken, std::string queryToken) {
        matchToken_ = std::move(matchToken);
        queryToken_ = std::move(queryToken);
    }
    // Leaves out what SEQUENCED does not support: WITH, OPTIONAL MATCH, variable-length rels (Q6).
    void setSequencedShape(bool on) { sequencedShape_ = on; }
    const GenStats& stats() const { return stats_; }

private:
    struct Var {
        std::string name;
        GType type;
        std::string table; // NODE, REL: the table (empty: unknown after a multi-label rel)
        bool noCarry = false; // A rel the reference groups wrongly in WITH (R11, R14).
    };
    using Scope = std::vector<Var>;

    uint64_t next() { return rng_(); }
    int uniform(int n) { return static_cast<int>(rng_() % static_cast<uint64_t>(n)); }
    bool chance(int percent) { return uniform(100) < percent; }
    template<typename T>
    const T& pick(const std::vector<T>& xs) { return xs[rng_() % xs.size()]; }
    void note(const std::string& feature) { stats_.features[feature]++; }
    std::string freshVar(const char* prefix);

    QPtr leaf(std::string text, GType type = GType::ANY, bool isExpr = false);
    QPtr node(std::string format, std::vector<QPtr> kids, GType type = GType::ANY, bool isExpr = false);
    QPtr optionalPart(std::string format, std::vector<QPtr> kids);
    QPtr fn(const std::string& name, std::vector<QPtr> args, GType type);
    QPtr op(const std::string& name, QPtr a, QPtr b, GType type);

    QPtr singleQuery(bool mustHaveMatch, const std::vector<std::pair<std::string, GType>>* unionShape);
    QPtr matchClause(Scope& scope, bool optional);
    QPtr pattern(Scope& scope, bool anchored);
    QPtr nodePattern(Scope& scope, const std::string& table, std::string* varOut, bool allowExistingOnly = false);
    QPtr relPattern(Scope& scope, const std::string& fromTable, std::string* toTable);
    QPtr unwindClause(Scope& scope);
    QPtr withClause(Scope& scope);

    QPtr expr(GType type, const Scope& scope, int depth);
    QPtr whenCondition(const Scope& scope, int depth);
    QPtr tableFunction(GType type, const Scope& s, int d);
    QPtr literal(GType type);
    std::optional<QPtr> columnOf(GType type, const Scope& scope);
    QPtr intExpr(const Scope& s, int d);
    QPtr doubleExpr(const Scope& s, int d);
    QPtr stringExpr(const Scope& s, int d);
    QPtr boolExpr(const Scope& s, int d);
    QPtr dateExpr(const Scope& s, int d);
    QPtr timestampExpr(const Scope& s, int d);
    QPtr intervalExpr(const Scope& s, int d);
    QPtr listIntExpr(const Scope& s, int d);
    QPtr listStringExpr(const Scope& s, int d);
    QPtr subquery(const Scope& s, bool count);
    QPtr aggregate(GType want, const Scope& s);
    GType scalarType();

    const GenSchema& schema_;
    std::mt19937_64 rng_;
    GenStats stats_;
    int counter_ = 0;
    int crossProducts_ = 0;
    Var lastAnchor_; // The node the last subquery reads from the row.
    std::string matchToken_, queryToken_;
    bool sequencedShape_ = false;
};

// A literal of the type: what the shrinker replaces an expression by.
std::string defaultLiteral(GType type);

// Tries to make the query smaller while `stillFails(text)` holds. Returns the smallest text found.
template<typename F>
std::string shrinkQuery(QNode& root, F&& stillFails, int budget = 400) {
    std::string best = root.render();
    std::vector<QNode*> all;
    auto collect = [&](auto&& self, QNode& n) -> void {
        all.push_back(&n);
        for (auto& k : n.kids) {
            self(self, *k);
        }
    };
    bool changed = true;
    while (changed && budget > 0) {
        changed = false;
        all.clear();
        collect(collect, root);
        for (size_t i = 0; i < all.size() && budget > 0; i++) {
            QNode& n = *all[i];
            if (n.dropped) {
                continue;
            }
            auto attempt = [&](auto&& mutate, auto&& undo) {
                mutate();
                const auto text = root.render();
                budget--;
                if (text != best && text.size() < best.size() && stillFails(text)) {
                    best = text;
                    changed = true;
                    return true;
                }
                undo();
                return false;
            };
            if (n.optional) {
                if (attempt([&] { n.dropped = true; }, [&] { n.dropped = false; })) {
                    break; // The tree changed: collect again.
                }
            }
            if (n.isExpr && !n.kids.empty()) {
                const auto saved = n;
                bool done = false;
                for (const auto& kid : saved.kids) {
                    if (kid->isExpr && kid->type == saved.type) {
                        QNode copy = *kid;
                        done = attempt([&] { n = copy; }, [&] { n = saved; });
                        if (done) {
                            break;
                        }
                    }
                }
                if (done) {
                    break;
                }
                done = attempt(
                    [&] {
                        n.format = defaultLiteral(saved.type);
                        n.kids.clear();
                    },
                    [&] { n = saved; });
                if (done) {
                    break;
                }
            }
        }
    }
    return best;
}

} // namespace creekdb::tsuite
