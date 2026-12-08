#pragma once

// Random write statements that mean the same on our engine and on the reference (TS-D04, TS-V03,
// TS-V09, TS-V10, TS-C04). One step is an autocommit statement or an explicit transaction.

#include <map>
#include <set>

#include "cypher_gen.h"
#include "tsuite_util.h"

namespace creekdb::tsuite {

struct WriteStep {
    std::vector<std::string> statements;
    bool rollsBack = false;
};

// N(id INT64, x INT64, s STRING), P(id INT64, y DOUBLE), E(FROM N TO N, w INT64), F(FROM N TO P, d STRING).
class WriteWorkload {
public:
    WriteWorkload(uint64_t seed, const Scratch& dir, bool withCopy = true) : rng_(seed), dir_(dir), withCopy_(withCopy) {}

    // Plain DDL, valid on both systems.
    static std::vector<std::string> plainSchema() {
        return {"CREATE NODE TABLE N(id INT64, x INT64, s STRING, PRIMARY KEY(id))", "CREATE NODE TABLE P(id INT64, y DOUBLE, PRIMARY KEY(id))",
            "CREATE REL TABLE E(FROM N TO N, w INT64)", "CREATE REL TABLE F(FROM N TO P, d STRING)"};
    }
    // The same with system versioning on N, E (ours only).
    static std::vector<std::string> versionedSchema() {
        return {"CREATE NODE TABLE N(id INT64, x INT64, s STRING, PRIMARY KEY(id)) WITH SYSTEM VERSIONING",
            "CREATE NODE TABLE P(id INT64, y DOUBLE, PRIMARY KEY(id))", "CREATE REL TABLE E(FROM N TO N, w INT64) WITH SYSTEM VERSIONING",
            "CREATE REL TABLE F(FROM N TO P, d STRING)"};
    }
    // The generator's view of those tables.
    static GenSchema genSchema() {
        using G = GType;
        GenSchema s;
        s.tables = {{"N", false, {}, {{"id", G::INT}, {"x", G::INT}, {"s", G::STRING}}}, {"P", false, {}, {{"id", G::INT}, {"y", G::DOUBLE}}},
            {"E", true, {{"N", "N"}}, {{"w", G::INT}}}, {"F", true, {{"N", "P"}}, {{"d", G::STRING}}}};
        return s;
    }
    // Everything in the database, one query per table, for comparing whole states.
    static std::vector<std::string> dumpQueries() {
        return {"MATCH (n:N) RETURN n.id, n.x, n.s", "MATCH (p:P) RETURN p.id, p.y", "MATCH (a:N)-[e:E]->(b:N) RETURN a.id, b.id, e.w",
            "MATCH (a:N)-[f:F]->(b:P) RETURN a.id, b.id, f.d"};
    }

    WriteStep next();

private:
    int uniform(int n) { return static_cast<int>(rng_() % static_cast<uint64_t>(n)); }
    bool chance(int percent) { return uniform(100) < percent; }
    int64_t anyId(int64_t limit) { return limit == 0 ? 0 : static_cast<int64_t>(rng_() % static_cast<uint64_t>(limit)); }
    std::string word();
    std::string statement(bool insideTransaction);
    std::string copyNodes();

    std::mt19937_64 rng_;
    const Scratch& dir_;
    bool withCopy_;
    int64_t nextN_ = 0, nextP_ = 0;
    int copies_ = 0;
};

inline std::string WriteWorkload::word() {
    static const std::vector<std::string> words{"red", "blue", "green", "x y", "tail", "", "a-b"};
    return words[rng_() % words.size()];
}

inline std::string WriteWorkload::copyNodes() {
    const auto path = dir_.file("w" + std::to_string(copies_++) + ".csv");
    std::ofstream out(path);
    const int rows = 1 + uniform(6);
    for (int i = 0; i < rows; i++) {
        out << nextN_++ << "," << rng_() % 100 << ",\"" << word() << "\"\n";
    }
    return "COPY N FROM '" + path + "'";
}

inline std::string WriteWorkload::statement(bool insideTransaction) {
    auto N = [&] { return std::to_string(anyId(nextN_)); };
    auto P = [&] { return std::to_string(anyId(nextP_)); };
    auto v = [&] { return std::to_string(rng_() % 100); };
    if (nextN_ < 4) {
        return "CREATE (:N {id: " + std::to_string(nextN_++) + ", x: " + v() + ", s: '" + word() + "'})";
    }
    switch (uniform(17)) {
    case 0:
    case 1:
    case 2:
        return "CREATE (:N {id: " + std::to_string(nextN_++) + ", x: " + v() + ", s: '" + word() + "'})";
    case 3:
        return "CREATE (:P {id: " + std::to_string(nextP_++) + ", y: " + std::to_string(uniform(100)) + ".5})";
    case 4:
        return "MATCH (n:N {id: " + N() + "}) SET n.x = " + v();
    case 5:
        return "MATCH (n:N) WHERE n.x % 5 = " + std::to_string(uniform(5)) + " SET n.s = '" + word() + "'";
    case 6:
        return "MATCH (n:N) WHERE n.x > " + v() + " SET n.x = n.x + 1";
    case 7:
        return "MATCH (n:N {id: " + N() + "}) DETACH DELETE n";
    case 8:
        return "MATCH (a:N {id: " + N() + "}), (b:N {id: " + N() + "}) CREATE (a)-[:E {w: " + v() + "}]->(b)";
    case 9:
        return "MATCH (a:N {id: " + N() + "}), (b:N {id: " + N() + "}) CREATE (a)-[:E {w: " + v() + "}]->(b)";
    case 10:
        return nextP_ == 0 ? "CREATE (:P {id: " + std::to_string(nextP_++) + ", y: 1.5})" :
                             "MATCH (a:N {id: " + N() + "}), (b:P {id: " + P() + "}) CREATE (a)-[:F {d: '" + word() + "'}]->(b)";
    case 11:
        return "MATCH (a:N {id: " + N() + "})-[e:E]->(b:N) SET e.w = " + v();
    case 12:
        return "MATCH (a:N {id: " + N() + "})-[e:E]->(b:N) DELETE e";
    case 13:
        // MERGE on the key: an existing or a new node (the counter moves in case it is new).
        if (chance(50)) {
            return "MERGE (n:N {id: " + N() + "}) ON MATCH SET n.x = n.x + 7 ON CREATE SET n.x = 1, n.s = 'made'";
        }
        return "MERGE (n:N {id: " + std::to_string(nextN_++) + "}) ON MATCH SET n.x = n.x + 7 ON CREATE SET n.x = 2, n.s = 'made'";
    case 14:
        return "UNWIND [1, 2, 3] AS i MATCH (n:N) WHERE n.id = i * " + std::to_string(1 + uniform(9)) + " SET n.x = n.x + i";
    case 15:
        if (withCopy_ && !insideTransaction) {
            return copyNodes();
        }
        return "MATCH (n:N) WHERE n.id % 7 = " + std::to_string(uniform(7)) + " SET n.s = coalesce(n.s, '') + '!'";
    default:
        return "MATCH (a:N)-[e:E]->(b:N) WHERE e.w % 9 = " + std::to_string(uniform(9)) + " DELETE e";
    }
}

inline WriteStep WriteWorkload::next() {
    WriteStep step;
    if (chance(20)) {
        const int count = 2 + uniform(4);
        step.statements.push_back("BEGIN TRANSACTION");
        for (int i = 0; i < count; i++) {
            step.statements.push_back(statement(true));
        }
        step.rollsBack = chance(25);
        step.statements.push_back(step.rollsBack ? "ROLLBACK" : "COMMIT");
    } else {
        step.statements.push_back(statement(false));
    }
    return step;
}

} // namespace creekdb::tsuite
