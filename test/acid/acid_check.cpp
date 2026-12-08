// An independent check of atomicity, consistency, isolation and durability through the public API only.
//
// Random units of work (one auto-commit statement, or BEGIN .. COMMIT / ROLLBACK around several) run against a
// database and against a model kept in host memory; after every unit the database must hold exactly what the
// model holds. The model decides which statements must fail, and a failed statement must leave nothing behind
// (inside a transaction: the whole transaction is gone, TR-02). The database is closed and reopened now and
// then, and with --ack-file the program can be killed at any moment and started again: it then finds the state
// of the last acknowledged unit, or of the one that was in flight, and goes on from there.
//
//   acid_check --dir D --seed S --units N [--ack-file F] [--cpu-threshold T] [--segment-log2 L]
//              [--checkpoint-bytes B] [--reopen-every K] [--ids K] [--scale K] [--indexes] [--verbose]
//
// Exit status 0: every check held. 1: a difference, printed with the statements that led to it. 2: usage.
#include <creekdb/creekdb.h>

#include "temp_dir.h"

#include <algorithm>
#include <cstdint>
#include <cstdio>
#include <cstdlib>
#include <deque>
#include <fstream>
#include <functional>
#include <iostream>
#include <map>
#include <memory>
#include <optional>
#include <random>
#include <set>
#include <sstream>
#include <string>
#include <tuple>
#include <vector>

#include <fcntl.h>
#include <unistd.h>

namespace {

struct Node {
    std::optional<int64_t> v;
    std::optional<std::string> s;
    std::optional<int64_t> u; // UNIQUE with --indexes
    bool operator==(const Node&) const = default;
};
using Edge = std::tuple<int64_t, int64_t, int64_t>; // from, to, w
struct Model {
    std::map<int64_t, Node> nodes;
    std::multiset<Edge> edges;
    bool operator==(const Model&) const = default;
};

// A statement and what it does to the model; apply returns false when the statement must fail.
struct Stmt {
    std::string text;
    std::function<bool(Model&)> apply;
};
struct Unit {
    std::vector<Stmt> stmts;
    bool explicitTxn = false;
    bool commit = true;
    bool checkpointAfter = false;
};

struct Options {
    std::string dir;
    std::string ackFile;
    uint64_t seed = 1;
    int64_t units = 200;
    int64_t cpuThreshold = -1; // -1: leave the default
    uint32_t segmentLog2 = 0;
    uint64_t checkpointBytes = 0;
    int64_t reopenEvery = 50;
    int64_t ids = 300;
    int64_t scale = 1;    // multiplies the length of the many-row inserts
    bool indexes = false; // u is UNIQUE, v and w are indexed, and statements write u
    bool verbose = false;
};

using Rng = std::mt19937_64;
int64_t pick(Rng& rng, int64_t lo, int64_t hi) { // inclusive
    return std::uniform_int_distribution<int64_t>(lo, hi)(rng);
}
bool chance(Rng& rng, int percent) {
    return pick(rng, 0, 99) < percent;
}

bool hasEdges(const Model& m, int64_t id) {
    for (const auto& [f, t, w] : m.edges) {
        if (f == id || t == id) {
            return true;
        }
    }
    return false;
}
void dropEdgesOf(Model& m, const std::set<int64_t>& ids) {
    for (auto it = m.edges.begin(); it != m.edges.end();) {
        if (ids.count(std::get<0>(*it)) || ids.count(std::get<1>(*it))) {
            it = m.edges.erase(it);
        } else {
            ++it;
        }
    }
}
// An id that exists (mostly) or any id of the domain.
int64_t someId(Rng& rng, const Model& m, int64_t ids, int existingPercent = 70) {
    if (!m.nodes.empty() && chance(rng, existingPercent)) {
        auto it = m.nodes.begin();
        std::advance(it, pick(rng, 0, static_cast<int64_t>(m.nodes.size()) - 1));
        return it->first;
    }
    return pick(rng, 0, ids - 1);
}
bool vMatches(const Node& n, int64_t mod, int64_t rem) {
    return n.v && *n.v % mod == rem;
}
// The UNIQUE constraint on u, as it is checked at the end of a statement: NULLs do not count.
bool uniqueHolds(const Model& m) {
    std::set<int64_t> seen;
    for (const auto& [id, n] : m.nodes) {
        if (n.u && !seen.insert(*n.u).second) {
            return false;
        }
    }
    return true;
}

// Statements that write the UNIQUE property.
Stmt makeUniqueStmt(Rng& rng, const Model& m, const Options& opt) {
    std::ostringstream q;
    int kind = static_cast<int>(pick(rng, 0, 99));
    if (kind < 30) {
        int64_t id = someId(rng, m, opt.ids), u = pick(rng, 0, opt.ids - 1);
        q << "MATCH (n:N) WHERE n.id = " << id << " SET n.u = " << u;
        return {q.str(), [id, u](Model& mm) {
                    if (auto it = mm.nodes.find(id); it != mm.nodes.end()) {
                        it->second.u = u;
                    }
                    return uniqueHolds(mm);
                }};
    }
    if (kind < 50) { // many rows; collides with what other rows hold
        int64_t mod = pick(rng, 2, 9), rem = pick(rng, 0, mod - 1), c = pick(rng, 0, 3);
        q << "MATCH (n:N) WHERE n.v % " << mod << " = " << rem << " SET n.u = n.id + " << c;
        return {q.str(), [mod, rem, c](Model& mm) {
                    for (auto& [id, n] : mm.nodes) {
                        if (vMatches(n, mod, rem)) {
                            n.u = id + c;
                        }
                    }
                    return uniqueHolds(mm);
                }};
    }
    if (kind < 62) { // every value moves onto its neighbour's: fine at the end of the statement
        int64_t d = pick(rng, 1, 2);
        q << "MATCH (n:N) SET n.u = n.u + " << d;
        return {q.str(), [d](Model& mm) {
                    for (auto& [id, n] : mm.nodes) {
                        if (n.u) {
                            n.u = *n.u + d;
                        }
                    }
                    return uniqueHolds(mm);
                }};
    }
    if (kind < 85) {
        int64_t id = someId(rng, m, opt.ids, 15), v = pick(rng, 0, 999), u = pick(rng, 0, opt.ids - 1);
        q << "CREATE (:N {id: " << id << ", v: " << v << ", s: 'k', u: " << u << "})";
        return {q.str(), [id, v, u](Model& mm) {
                    if (mm.nodes.count(id)) {
                        return false;
                    }
                    mm.nodes[id] = Node{v, "k", u};
                    return uniqueHolds(mm);
                }};
    }
    int64_t id = someId(rng, m, opt.ids);
    q << "MATCH (n:N) WHERE n.id = " << id << " SET n.u = NULL";
    return {q.str(), [id](Model& mm) {
                if (auto it = mm.nodes.find(id); it != mm.nodes.end()) {
                    it->second.u.reset();
                }
                return true;
            }};
}

Stmt makeStmt(Rng& rng, const Model& m, const Options& opt) {
    if (opt.indexes && chance(rng, 22)) {
        return makeUniqueStmt(rng, m, opt);
    }
    std::ostringstream q;
    int kind = static_cast<int>(pick(rng, 0, 99));
    if (kind < 14) { // one node
        int64_t id = someId(rng, m, opt.ids, 25);
        int64_t v = pick(rng, 0, 999);
        q << "CREATE (:N {id: " << id << ", v: " << v << ", s: 'c" << v << "'})";
        return {q.str(), [id, v](Model& mm) {
                    if (mm.nodes.count(id)) {
                        return false;
                    }
                    mm.nodes[id] = Node{v, "c" + std::to_string(v), std::nullopt};
                    return true;
                }};
    }
    if (kind < 20) { // a few nodes in one statement; one duplicate fails all of them
        std::vector<int64_t> list;
        int64_t n = pick(rng, 2, 6);
        for (int64_t i = 0; i < n; i++) {
            list.push_back(someId(rng, m, opt.ids, 10));
        }
        q << "UNWIND [";
        for (size_t i = 0; i < list.size(); i++) {
            q << (i ? ", " : "") << list[i];
        }
        q << "] AS x CREATE (:N {id: x, v: x * 2, s: 'u'})";
        return {q.str(), [list](Model& mm) {
                    for (int64_t id : list) {
                        if (mm.nodes.count(id)) {
                            return false;
                        }
                        mm.nodes[id] = Node{id * 2, "u", std::nullopt};
                    }
                    return true;
                }};
    }
    if (kind < 25) { // many nodes: past the CPU write threshold
        int64_t len = pick(rng, 20, 180) * opt.scale;
        int64_t lo = pick(rng, 0, opt.ids - 1);
        int64_t hi = std::min(opt.ids - 1, lo + len);
        q << "UNWIND range(" << lo << ", " << hi << ") AS x CREATE (:N {id: x, v: x % 7, s: 'r'})";
        return {q.str(), [lo, hi](Model& mm) {
                    for (int64_t id = lo; id <= hi; id++) {
                        if (mm.nodes.count(id)) {
                            return false;
                        }
                        mm.nodes[id] = Node{id % 7, "r", std::nullopt};
                    }
                    return true;
                }};
    }
    if (kind < 35) { // update by key
        int64_t id = someId(rng, m, opt.ids);
        int64_t v = pick(rng, 0, 999);
        q << "MATCH (n:N) WHERE n.id = " << id << " SET n.v = " << v;
        return {q.str(), [id, v](Model& mm) {
                    if (auto it = mm.nodes.find(id); it != mm.nodes.end()) {
                        it->second.v = v;
                    }
                    return true;
                }};
    }
    if (kind < 41) { // update of a string, or to NULL
        int64_t id = someId(rng, m, opt.ids);
        int64_t t = pick(rng, 0, 9);
        if (t < 3) {
            q << "MATCH (n:N) WHERE n.id = " << id << " SET n.s = NULL, n.v = NULL";
            return {q.str(), [id](Model& mm) {
                        if (auto it = mm.nodes.find(id); it != mm.nodes.end()) {
                            it->second.v.reset();
                            it->second.s.reset();
                        }
                        return true;
                    }};
        }
        std::string s = "t" + std::string(static_cast<size_t>(t), 'x') + std::to_string(pick(rng, 0, 99));
        q << "MATCH (n:N) WHERE n.id = " << id << " SET n.s = '" << s << "'";
        return {q.str(), [id, s](Model& mm) {
                    if (auto it = mm.nodes.find(id); it != mm.nodes.end()) {
                        it->second.s = s;
                    }
                    return true;
                }};
    }
    if (kind < 48) { // update of many rows
        int64_t mod = pick(rng, 2, 9), rem = pick(rng, 0, mod - 1), d = pick(rng, 1, 50);
        q << "MATCH (n:N) WHERE n.v % " << mod << " = " << rem << " SET n.v = n.v + " << d;
        return {q.str(), [mod, rem, d](Model& mm) {
                    for (auto& [id, n] : mm.nodes) {
                        if (vMatches(n, mod, rem)) {
                            n.v = *n.v + d;
                        }
                    }
                    return true;
                }};
    }
    if (kind < 52) { // an update that fails part of the way when node x exists
        int64_t x = someId(rng, m, opt.ids, 50);
        q << "MATCH (n:N) SET n.v = 1000 / (n.id - " << x << ")";
        return {q.str(), [x](Model& mm) {
                    if (mm.nodes.count(x)) {
                        return false;
                    }
                    for (auto& [id, n] : mm.nodes) {
                        n.v = 1000 / (id - x);
                    }
                    return true;
                }};
    }
    if (kind < 58) { // delete one node; refused while it has edges
        int64_t id = someId(rng, m, opt.ids);
        q << "MATCH (n:N) WHERE n.id = " << id << " DELETE n";
        return {q.str(), [id](Model& mm) {
                    if (!mm.nodes.count(id)) {
                        return true;
                    }
                    if (hasEdges(mm, id)) {
                        return false;
                    }
                    mm.nodes.erase(id);
                    return true;
                }};
    }
    if (kind < 62) { // delete one node and its edges
        int64_t id = someId(rng, m, opt.ids);
        q << "MATCH (n:N) WHERE n.id = " << id << " DETACH DELETE n";
        return {q.str(), [id](Model& mm) {
                    if (mm.nodes.erase(id)) {
                        dropEdgesOf(mm, {id});
                    }
                    return true;
                }};
    }
    if (kind < 66) { // delete many nodes, with or without their edges
        int64_t mod = pick(rng, 5, 11), rem = pick(rng, 0, mod - 1);
        bool detach = chance(rng, 60);
        q << "MATCH (n:N) WHERE n.v % " << mod << " = " << rem << (detach ? " DETACH DELETE n" : " DELETE n");
        return {q.str(), [mod, rem, detach](Model& mm) {
                    std::set<int64_t> gone;
                    for (auto& [id, n] : mm.nodes) {
                        if (vMatches(n, mod, rem)) {
                            gone.insert(id);
                        }
                    }
                    if (!detach) {
                        for (int64_t id : gone) {
                            if (hasEdges(mm, id)) {
                                return false;
                            }
                        }
                    }
                    for (int64_t id : gone) {
                        mm.nodes.erase(id);
                    }
                    dropEdgesOf(mm, gone);
                    return true;
                }};
    }
    if (kind < 76) { // one edge
        int64_t a = someId(rng, m, opt.ids, 90), b = someId(rng, m, opt.ids, 90), w = pick(rng, 0, 99);
        q << "MATCH (a:N), (b:N) WHERE a.id = " << a << " AND b.id = " << b << " CREATE (a)-[:E {w: " << w << "}]->(b)";
        return {q.str(), [a, b, w](Model& mm) {
                    if (mm.nodes.count(a) && mm.nodes.count(b)) {
                        mm.edges.insert({a, b, w});
                    }
                    return true;
                }};
    }
    if (kind < 80) { // many edges into one node
        int64_t mod = pick(rng, 3, 9), rem = pick(rng, 0, mod - 1), b = someId(rng, m, opt.ids, 90), w = pick(rng, 0, 99);
        q << "MATCH (a:N), (b:N) WHERE a.v % " << mod << " = " << rem << " AND b.id = " << b << " CREATE (a)-[:E {w: " << w
          << "}]->(b)";
        return {q.str(), [mod, rem, b, w](Model& mm) {
                    if (!mm.nodes.count(b)) {
                        return true;
                    }
                    for (auto& [id, n] : mm.nodes) {
                        if (vMatches(n, mod, rem)) {
                            mm.edges.insert({id, b, w});
                        }
                    }
                    return true;
                }};
    }
    if (kind < 85) { // delete the edges between two nodes
        int64_t a = someId(rng, m, opt.ids, 90), b = someId(rng, m, opt.ids, 90);
        if (!m.edges.empty() && chance(rng, 70)) {
            auto it = m.edges.begin();
            std::advance(it, pick(rng, 0, static_cast<int64_t>(m.edges.size()) - 1));
            a = std::get<0>(*it);
            b = std::get<1>(*it);
        }
        q << "MATCH (a:N)-[e:E]->(b:N) WHERE a.id = " << a << " AND b.id = " << b << " DELETE e";
        return {q.str(), [a, b](Model& mm) {
                    for (auto it = mm.edges.begin(); it != mm.edges.end();) {
                        it = std::get<0>(*it) == a && std::get<1>(*it) == b ? mm.edges.erase(it) : std::next(it);
                    }
                    return true;
                }};
    }
    if (kind < 88) { // delete many edges
        int64_t mod = pick(rng, 3, 9), rem = pick(rng, 0, mod - 1);
        q << "MATCH (a:N)-[e:E]->(b:N) WHERE e.w % " << mod << " = " << rem << " DELETE e";
        return {q.str(), [mod, rem](Model& mm) {
                    for (auto it = mm.edges.begin(); it != mm.edges.end();) {
                        it = std::get<2>(*it) % mod == rem ? mm.edges.erase(it) : std::next(it);
                    }
                    return true;
                }};
    }
    if (kind < 93) { // update many edges
        int64_t mod = pick(rng, 2, 7), rem = pick(rng, 0, mod - 1), d = pick(rng, 1, 30);
        q << "MATCH (a:N)-[e:E]->(b:N) WHERE e.w % " << mod << " = " << rem << " SET e.w = e.w + " << d;
        return {q.str(), [mod, rem, d](Model& mm) {
                    std::multiset<Edge> next;
                    for (const auto& [f, t, w] : mm.edges) {
                        next.insert({f, t, w % mod == rem ? w + d : w});
                    }
                    mm.edges = std::move(next);
                    return true;
                }};
    }
    if (kind >= 96 && kind < 98) { // MERGE over rows with keys that repeat (S18, S34)
        std::vector<int64_t> list;
        int64_t n = pick(rng, 2, 5);
        for (int64_t i = 0; i < n; i++) {
            list.push_back(i > 0 && chance(rng, 40) ? list[static_cast<size_t>(pick(rng, 0, i - 1))] : someId(rng, m, opt.ids, 40));
        }
        int64_t v = pick(rng, 0, 999);
        q << "UNWIND [";
        for (size_t i = 0; i < list.size(); i++) {
            q << (i ? ", " : "") << list[i];
        }
        q << "] AS x MERGE (n:N {id: x}) ON CREATE SET n.v = " << v << " ON MATCH SET n.v = n.v + 1";
        return {q.str(), [list, v](Model& mm) {
                    // The first row of a new key creates, the others match what it made; matches of one node do
                    // not accumulate.
                    std::map<int64_t, int> times;
                    for (int64_t id : list) {
                        times[id]++;
                    }
                    for (const auto& [id, count] : times) {
                        auto it = mm.nodes.find(id);
                        if (it == mm.nodes.end()) {
                            mm.nodes[id] = Node{count > 1 ? v + 1 : v, std::nullopt, std::nullopt};
                        } else if (it->second.v) {
                            it->second.v = *it->second.v + 1;
                        }
                    }
                    return true;
                }};
    }
    if (kind >= 98) { // one SET with items that read each other (S33)
        int64_t id = someId(rng, m, opt.ids), a = pick(rng, 1, 9), b = pick(rng, 2, 4);
        q << "MATCH (n:N) WHERE n.id = " << id << " SET n.v = n.v % 1000 + " << a << ", n.u = NULL, n.v = n.v * " << b;
        return {q.str(), [id, a, b](Model& mm) {
                    if (auto it = mm.nodes.find(id); it != mm.nodes.end()) {
                        if (it->second.v) {
                            it->second.v = (*it->second.v % 1000 + a) * b; // % keeps it far from overflow
                        }
                        it->second.u.reset();
                    }
                    return true;
                }};
    }
    // MERGE
    int64_t id = someId(rng, m, opt.ids, 50);
    int64_t v = pick(rng, 0, 999);
    q << "MERGE (n:N {id: " << id << "}) ON CREATE SET n.v = " << v << " ON MATCH SET n.v = n.v + 1";
    return {q.str(), [id, v](Model& mm) {
                if (auto it = mm.nodes.find(id); it != mm.nodes.end()) {
                    if (it->second.v) {
                        it->second.v = *it->second.v + 1;
                    }
                } else {
                    mm.nodes[id] = Node{v, std::nullopt, std::nullopt};
                }
                return true;
            }};
}

// The unit's content depends on the seed, its number and the model before it, nothing else.
Unit makeUnit(const Options& opt, int64_t index, const Model& before) {
    Rng rng(opt.seed * 0x9E3779B97F4A7C15ull + static_cast<uint64_t>(index) * 0xBF58476D1CE4E5B9ull + 17);
    Unit u;
    u.explicitTxn = chance(rng, 40);
    u.commit = !u.explicitTxn || chance(rng, 70);
    u.checkpointAfter = chance(rng, 4);
    int64_t n = u.explicitTxn ? pick(rng, 1, 6) : 1;
    Model m = before; // later statements of a transaction are generated against what the earlier ones made
    for (int64_t i = 0; i < n; i++) {
        Stmt s = makeStmt(rng, m, opt);
        Model next = m;
        bool ok = s.apply(next);
        u.stmts.push_back(std::move(s));
        if (!ok) {
            break; // the transaction ends here
        }
        m = std::move(next);
    }
    return u;
}

// What the unit leaves in the model.
void applyUnit(const Unit& u, Model& m) {
    Model work = m;
    for (const Stmt& s : u.stmts) {
        Model next = work;
        if (!s.apply(next)) {
            return; // a failed statement undoes itself, and the transaction around it
        }
        work = std::move(next);
    }
    if (u.commit) {
        m = std::move(work);
    }
}

using Rows = std::vector<std::string>;
std::string cell(const std::optional<int64_t>& v) {
    return v ? std::to_string(*v) : "NULL";
}

class Checker {
public:
    explicit Checker(const Options& opt) : opt_(opt), checkRng_(opt.seed ^ 0xC0FFEE) {}

    void open() {
        creekdb::SystemConfig config;
        config.gpuMemoryLimit = 1ull << 30;
        config.segmentSizeLog2 = opt_.segmentLog2;
        config.checkpointThreshold = opt_.checkpointBytes;
        db_ = std::make_unique<creekdb::Database>(opt_.dir, config);
        writer_ = std::make_unique<creekdb::Connection>(db_.get());
        reader_ = std::make_unique<creekdb::Connection>(db_.get());
        if (opt_.cpuThreshold >= 0) {
            must(*writer_, "CALL cpu_write_threshold = " + std::to_string(opt_.cpuThreshold));
        }
    }
    void close() {
        reader_.reset();
        writer_.reset();
        db_.reset();
    }
    void createSchema() {
        must(*writer_, std::string("CREATE NODE TABLE N(id INT64 PRIMARY KEY, v INT64, s STRING, u INT64") +
                           (opt_.indexes ? " UNIQUE)" : ")"));
        must(*writer_, "CREATE REL TABLE E(FROM N TO N, w INT64)");
        if (opt_.indexes) {
            must(*writer_, "CREATE INDEX nv FOR (n:N) ON (n.v)");
            must(*writer_, "CREATE INDEX ew FOR ()-[r:E]-() ON (r.w)");
        }
    }
    bool hasSchema() {
        auto r = writer_->query("MATCH (n:N) RETURN count(*)");
        return r->isSuccess();
    }

    // Runs one unit; the model is the state before it and becomes the state after it. `ack` is called as soon
    // as the unit's outcome is decided (its commit, rollback or failure has returned).
    void runUnit(int64_t index, const Unit& u, Model& model, const std::function<void()>& ack) {
        Model work = model;
        bool failed = false;
        if (u.explicitTxn) {
            must(*writer_, "BEGIN TRANSACTION");
        }
        for (size_t i = 0; i < u.stmts.size(); i++) {
            const Stmt& s = u.stmts[i];
            Model next = work;
            bool expectOk = s.apply(next);
            auto r = writer_->query(s.text);
            note(index, s.text + (r->isSuccess() ? "" : "   -> " + r->getErrorMessage()));
            if (r->isSuccess() != expectOk) {
                fail(index, expectOk ? "the statement failed but should succeed: " + r->getErrorMessage()
                                     : "the statement succeeded but should fail");
            }
            if (!expectOk) {
                failed = true;
                break;
            }
            work = std::move(next);
            if (u.explicitTxn && i + 1 < u.stmts.size()) {
                // Inside the transaction: the writer reads its own writes, another connection the last commit.
                compare(index, *writer_, work, "inside the transaction, its own connection", false);
                compare(index, *reader_, model, "inside the transaction, another connection", false);
            }
        }
        if (u.explicitTxn) {
            if (failed) {
                auto r = writer_->query("COMMIT");
                note(index, "COMMIT (after the failure)" + std::string(r->isSuccess() ? "   -> succeeded" : ""));
                if (r->isSuccess()) {
                    fail(index, "COMMIT succeeded after a statement of the transaction failed");
                }
            } else if (u.commit) {
                must(*writer_, "COMMIT");
                note(index, "COMMIT");
                model = std::move(work);
            } else {
                must(*writer_, "ROLLBACK");
                note(index, "ROLLBACK");
            }
        } else if (!failed) {
            model = std::move(work);
        }
        ack();
        compare(index, *writer_, model, "after the unit, its own connection", true);
        compare(index, *reader_, model, "after the unit, another connection", chance(checkRng_, 30));
        if (u.checkpointAfter) {
            must(*writer_, "CHECKPOINT");
            note(index, "CHECKPOINT");
            compare(index, *reader_, model, "after CHECKPOINT", true);
        }
    }

    // True when the database holds exactly the model. With `report`, a difference ends the program.
    bool holds(const Model& model, const std::string& where, bool report) {
        report_ = report;
        differs_ = false;
        compare(-1, *writer_, model, where, true);
        report_ = true;
        return !differs_;
    }

private:
    static Rows rowsOf(creekdb::QueryResult& r) {
        Rows rows;
        for (uint64_t i = 0; i < r.getNumRows(); i++) {
            std::string s;
            for (uint64_t c = 0; c < r.getNumColumns(); c++) {
                creekdb::Value v = r.getValue(i, c);
                s += (c ? "|" : "") + (v.isNull() ? std::string("NULL") : v.toString());
            }
            rows.push_back(std::move(s));
        }
        return rows;
    }
    void must(creekdb::Connection& c, const std::string& text) {
        auto r = c.query(text);
        if (!r->isSuccess()) {
            fail(-1, text + " failed: " + r->getErrorMessage());
        }
    }
    void expectRows(int64_t index, creekdb::Connection& c, const std::string& text, const Rows& expected,
        const std::string& where) {
        auto r = c.query(text);
        if (!r->isSuccess()) {
            differs_ = true;
            if (report_) {
                fail(index, where + ": " + text + " failed: " + r->getErrorMessage());
            }
            return;
        }
        Rows got = rowsOf(*r);
        if (got == expected) {
            return;
        }
        differs_ = true;
        if (!report_) {
            return;
        }
        std::ostringstream d;
        d << where << ": " << text << "\n  expected " << expected.size() << " rows, got " << got.size();
        size_t shown = 0;
        for (size_t i = 0; i < std::max(got.size(), expected.size()) && shown < 12; i++) {
            std::string e = i < expected.size() ? expected[i] : "<none>";
            std::string g = i < got.size() ? got[i] : "<none>";
            if (e != g) {
                d << "\n  row " << i << ": expected " << e << "   got " << g;
                shown++;
            }
        }
        fail(index, d.str());
    }
    void compare(int64_t index, creekdb::Connection& c, const Model& m, const std::string& where, bool full) {
        // Count and sum first: a different plan from the listing below.
        int64_t count = 0;
        std::optional<int64_t> sum;
        for (const auto& [id, n] : m.nodes) {
            count++;
            if (n.v) {
                sum = sum.value_or(0) + *n.v;
            }
        }
        expectRows(index, c, "MATCH (n:N) RETURN count(*), sum(n.v)", {std::to_string(count) + "|" + cell(sum)}, where);
        expectRows(index, c, "MATCH (a:N)-[e:E]->(b:N) RETURN count(*)", {std::to_string(m.edges.size())}, where);
        if (!full) {
            return;
        }
        Rows nodes;
        for (const auto& [id, n] : m.nodes) {
            nodes.push_back(std::to_string(id) + "|" + cell(n.v) + "|" + (n.s ? *n.s : "NULL") + "|" + cell(n.u));
        }
        expectRows(index, c, "MATCH (n:N) RETURN n.id, n.v, n.s, n.u ORDER BY n.id", nodes, where);
        Rows edges;
        for (const auto& [f, t, w] : m.edges) {
            edges.push_back(std::to_string(f) + "|" + std::to_string(t) + "|" + std::to_string(w));
        }
        expectRows(index, c, "MATCH (a:N)-[e:E]->(b:N) RETURN a.id, b.id, e.w ORDER BY a.id, b.id, e.w", edges, where);
        expectRows(index, c, "MATCH (b:N)<-[e:E]-(a:N) RETURN a.id, b.id, e.w ORDER BY a.id, b.id, e.w", edges,
            where + " (backward)");
        // Conditions an index can answer: equality and a range on v, equality on u and on w.
        for (int i = 0; i < 2; i++) {
            int64_t probe = someId(checkRng_, m, opt_.ids, 80);
            auto it = m.nodes.find(probe);
            int64_t v = it != m.nodes.end() && it->second.v ? *it->second.v : pick(checkRng_, 0, 999);
            int64_t u = it != m.nodes.end() && it->second.u ? *it->second.u : pick(checkRng_, 0, opt_.ids);
            int64_t w = m.edges.empty() ? 0 : std::get<2>(*m.edges.begin()) + pick(checkRng_, 0, 40);
            Rows eq, range, byU, byW;
            for (const auto& [id, n] : m.nodes) {
                if (n.v && *n.v == v) {
                    eq.push_back(std::to_string(id));
                }
                if (n.v && *n.v >= v && *n.v < v + 5) {
                    range.push_back(std::to_string(id));
                }
                if (n.u && *n.u == u) {
                    byU.push_back(std::to_string(id));
                }
            }
            for (const auto& [f, t, ww] : m.edges) {
                if (ww == w) {
                    byW.push_back(std::to_string(f) + "|" + std::to_string(t));
                }
            }
            std::string sv = std::to_string(v);
            expectRows(index, c, "MATCH (n:N) WHERE n.v = " + sv + " RETURN n.id ORDER BY n.id", eq, where);
            expectRows(index, c,
                "MATCH (n:N) WHERE n.v >= " + sv + " AND n.v < " + std::to_string(v + 5) + " RETURN n.id ORDER BY n.id", range,
                where);
            expectRows(index, c, "MATCH (n:N) WHERE n.u = " + std::to_string(u) + " RETURN n.id ORDER BY n.id", byU, where);
            expectRows(index, c,
                "MATCH (a:N)-[e:E]->(b:N) WHERE e.w = " + std::to_string(w) + " RETURN a.id, b.id ORDER BY a.id, b.id", byW,
                where);
        }
        // Lookups by key, and the edges of one node from both ends.
        for (int i = 0; i < 3; i++) {
            int64_t id = someId(checkRng_, m, opt_.ids, 60);
            Rows one;
            if (auto it = m.nodes.find(id); it != m.nodes.end()) {
                one.push_back(cell(it->second.v) + "|" + (it->second.s ? *it->second.s : "NULL"));
            }
            expectRows(index, c, "MATCH (n:N) WHERE n.id = " + std::to_string(id) + " RETURN n.v, n.s", one, where);
            int64_t out = 0, in = 0;
            for (const auto& [f, t, w] : m.edges) {
                out += f == id;
                in += t == id;
            }
            expectRows(index, c, "MATCH (a:N)-[:E]->(b:N) WHERE a.id = " + std::to_string(id) + " RETURN count(*)",
                {std::to_string(out)}, where);
            expectRows(index, c, "MATCH (a:N)-[:E]->(b:N) WHERE b.id = " + std::to_string(id) + " RETURN count(*)",
                {std::to_string(in)}, where);
        }
    }
    void note(int64_t index, const std::string& line) {
        history_.push_back("[" + std::to_string(index) + "] " + line);
        if (opt_.verbose) {
            std::cout << history_.back() << std::endl;
        }
        if (history_.size() > 40) {
            history_.pop_front();
        }
    }
    [[noreturn]] void fail(int64_t index, const std::string& what) {
        std::cout << "ACID CHECK FAILED  seed " << opt_.seed << "  unit " << index << "\n" << what << "\n"
                  << "last statements:\n";
        for (const auto& h : history_) {
            std::cout << "  " << h << "\n";
        }
        std::cout << std::flush;
        std::_Exit(1);
    }

    Options opt_;
    Rng checkRng_;
    std::unique_ptr<creekdb::Database> db_;
    std::unique_ptr<creekdb::Connection> writer_, reader_;
    std::deque<std::string> history_;
    bool report_ = true;
    bool differs_ = false;
};

int64_t lastAcked(const std::string& path) {
    std::ifstream in(path);
    int64_t last = -1, x;
    while (in >> x) {
        last = x;
    }
    return last;
}

} // namespace

int main(int argc, char** argv) {
    Options opt;
    for (int i = 1; i < argc; i++) {
        std::string a = argv[i];
        auto value = [&]() -> std::string {
            if (i + 1 >= argc) {
                std::cerr << "missing value of " << a << "\n";
                std::exit(2);
            }
            return argv[++i];
        };
        if (a == "--dir") {
            opt.dir = value();
        } else if (a == "--ack-file") {
            opt.ackFile = value();
        } else if (a == "--seed") {
            opt.seed = std::stoull(value());
        } else if (a == "--units") {
            opt.units = std::stoll(value());
        } else if (a == "--cpu-threshold") {
            opt.cpuThreshold = std::stoll(value());
        } else if (a == "--segment-log2") {
            opt.segmentLog2 = static_cast<uint32_t>(std::stoul(value()));
        } else if (a == "--checkpoint-bytes") {
            opt.checkpointBytes = std::stoull(value());
        } else if (a == "--reopen-every") {
            opt.reopenEvery = std::stoll(value());
        } else if (a == "--ids") {
            opt.ids = std::stoll(value());
        } else if (a == "--scale") {
            opt.scale = std::stoll(value());
        } else if (a == "--indexes") {
            opt.indexes = true;
        } else if (a == "--verbose") {
            opt.verbose = true;
        } else {
            std::cerr << "unknown option " << a << "\n";
            return 2;
        }
    }
    if (opt.dir.empty()) {
        std::cerr << "usage: acid_check --dir D [--seed S] [--units N] [--ack-file F] ...\n";
        return 2;
    }

    acid::TempDir temp(opt.dir);
    Checker checker(opt);
    checker.open();
    Model model;
    int64_t start = 0;
    if (!checker.hasSchema()) {
        checker.createSchema();
    } else {
        // An earlier run of this seed was stopped or killed. Units up to the last acknowledged one must be there;
        // the one after it was in flight and is there wholly or not at all.
        int64_t acked = opt.ackFile.empty() ? -1 : lastAcked(opt.ackFile);
        for (int64_t i = 0; i <= acked; i++) {
            applyUnit(makeUnit(opt, i, model), model);
        }
        start = acked + 1;
        if (!checker.holds(model, "after recovery", false)) {
            Model ahead = model;
            applyUnit(makeUnit(opt, start, ahead), ahead);
            if (!checker.holds(ahead, "after recovery", false)) {
                std::cout << "recovered state is neither that of unit " << acked << " (the last acknowledged) nor of unit "
                          << start << " (in flight):\n";
                checker.holds(model, "after recovery, against the last acknowledged unit", true);
            }
            model = std::move(ahead);
            start++;
        }
        std::cout << "recovered at unit " << start << " (last acknowledged " << acked << ")" << std::endl;
    }

    int ackFd = -1;
    if (!opt.ackFile.empty()) {
        ackFd = ::open(opt.ackFile.c_str(), O_WRONLY | O_CREAT | O_APPEND, 0644);
    }
    for (int64_t i = start; i < opt.units; i++) {
        Unit u = makeUnit(opt, i, model);
        checker.runUnit(i, u, model, [&] {
            if (ackFd >= 0) {
                std::string line = std::to_string(i) + "\n";
                if (::write(ackFd, line.data(), line.size()) < 0) {
                    std::perror("ack");
                }
            }
        });
        if (opt.reopenEvery > 0 && (i + 1) % opt.reopenEvery == 0) {
            checker.close();
            checker.open();
            checker.holds(model, "after closing and reopening the database", true);
        }
    }
    checker.close();
    std::cout << "ok: seed " << opt.seed << ", units " << start << ".." << opt.units - 1 << ", " << model.nodes.size()
              << " nodes, " << model.edges.size() << " edges at the end" << std::endl;
    return temp.finish(0);
}
