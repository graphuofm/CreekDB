// aiwork: retrieval for agent workloads through creekdb::Connection: many query vectors in one statement and
// in one batch (results equal one statement per query), cross-connection batching (own answers,
// interrupt, timeout), the incremental vector index (equal to a rebuilt one, snapshots, rollback, merge)
// and retrieval restricted in time.
#include <gtest/gtest.h>

#include <atomic>
#include <chrono>
#include <cmath>
#include <string>
#include <thread>
#include <vector>

#include <fstream>
#include <unistd.h>

#include "creekdb/creekdb.h"

using namespace creekdb;

namespace {

class RetrievalTest : public ::testing::Test {
protected:
    static constexpr int kDim = 6;
    static constexpr int kRows = 300;

    void SetUp() override {
        SystemConfig config;
        config.gpuMemoryLimit = uint64_t{1} << 30;
        db_ = std::make_unique<Database>(":memory:", config);
        conn_ = std::make_unique<Connection>(db_.get());
    }

    static std::string text(QueryResult& r) { return r.isSuccess() ? r.toString() : "ERROR " + r.getErrorMessage(); }
    std::string q(const std::string& query) { return q(*conn_, query); }
    static std::string q(Connection& conn, const std::string& query) {
        auto r = conn.query(query);
        QueryResult* last = r.get();
        for (QueryResult* x = r.get(); x; x = x->getNextResult()) {
            EXPECT_TRUE(x->isSuccess()) << query << "\n" << x->getErrorMessage();
            last = x;
        }
        return text(*last);
    }

    // Row i of the corpus / query j: fixed, spread over the sphere, no two at the same distance.
    static std::vector<double> vec(int i, double phase = 0) {
        std::vector<double> v;
        for (int d = 0; d < kDim; d++) v.push_back(std::round((std::sin(0.37 * (i + 1) * (d + 1) + phase) + 0.01 * d) * 1e4) / 1e4); // exact as text
        return v;
    }
    static std::string literal(const std::vector<double>& v) {
        std::string s = "[";
        for (size_t i = 0; i < v.size(); i++) s += (i ? ", " : "") + std::to_string(v[i]);
        return s + "]";
    }
    static Value value(const std::vector<double>& v) {
        std::vector<Value> e;
        for (double x : v) e.push_back(Value(x));
        return Value::nested(LogicalType::list(LogicalType(TypeID::DOUBLE)), e);
    }
    static const char* word(int i) {
        static const char* words[] = {"graph", "kernel", "memory", "vector", "agent", "index", "tensor"};
        return words[i % 7];
    }
    void insertRows(Connection& conn, int from, int to, double phase = 0) {
        for (int at = from; at < to; at += 100) {
            std::string s = "CREATE ";
            for (int i = at; i < std::min(to, at + 100); i++) {
                s += std::string(i > at ? ", " : "") + "(:Doc {id: " + std::to_string(i) + ", ts: " + std::to_string(i) +
                     ", body: '" + word(i) + " " + word(i / 7) + " note" + std::to_string(i % 13) + "', emb: " +
                     literal(vec(i, phase)) + "})";
            }
            q(conn, s);
        }
    }
    void corpus() {
        q("CREATE NODE TABLE Doc(id INT64, ts INT64, body STRING, emb DOUBLE[" + std::to_string(kDim) + "], PRIMARY KEY(id));");
        insertRows(*conn_, 0, kRows);
        q("CALL CREATE_VECTOR_INDEX('Doc', 'v', 'emb');");
        q("CALL CREATE_FTS_INDEX('Doc', 'f', ['body']);");
    }
    int64_t stat(const std::string& column) {
        return std::stoll(q("CALL VECTOR_INDEX_STATS('Doc', 'v') RETURN " + column));
    }

    std::unique_ptr<Database> db_;
    std::unique_ptr<Connection> conn_;
};

// N query vectors in one statement, and N parameter sets in one executeBatch, are one batched GPU search
// whose rows equal those of N statements; the same for the keyword and the hybrid query.
TEST_F(RetrievalTest, BatchesEqualSingleQueries) {
    corpus();
    const int n = 7;
    std::string vectorList = "[", textList = "[";
    std::vector<Parameters> sets;
    std::string singlesVector, singlesText, singlesHybrid;
    auto prefixed = [](int i, const std::string& rows) {
        std::string out;
        size_t at = 0;
        while (at < rows.size()) {
            auto end = rows.find('\n', at);
            if (end == std::string::npos) end = rows.size();
            out += std::to_string(i) + "|" + rows.substr(at, end - at) + "\n";
            at = end + 1;
        }
        return out;
    };
    for (int i = 0; i < n; i++) {
        const auto v = vec(1000 + 17 * i, 0.5);
        const std::string t = std::string(word(i)) + " note" + std::to_string(i);
        vectorList += (i ? ", " : "") + literal(v);
        textList += std::string(i ? ", " : "") + "'" + t + "'";
        sets.push_back({{"v", value(v)}, {"t", Value(t)}});
        singlesVector += prefixed(i, q("CALL QUERY_VECTOR_INDEX('Doc', 'v', " + literal(v) + ", 5) RETURN node.id, round(distance, 9) ORDER BY distance, node.id"));
        singlesText += prefixed(i, q("CALL QUERY_FTS_INDEX('Doc', 'f', '" + t + "', TOP := 5) RETURN node.id, round(score, 9) ORDER BY score DESC, node.id"));
        singlesHybrid += prefixed(i, q("CALL QUERY_HYBRID_INDEX('Doc', 'v', 'f', " + literal(v) + ", '" + t + "', 5) RETURN node.id, round(score, 9) ORDER BY score DESC, node.id"));
    }
    vectorList += "]";
    textList += "]";
    // One statement, a list of queries.
    auto before = stat("searches");
    EXPECT_EQ(q("CALL QUERY_VECTOR_INDEX_BATCH('Doc', 'v', " + vectorList + ", 5) RETURN query, node.id, round(distance, 9) ORDER BY query, distance, node.id") + "\n",
        singlesVector);
    EXPECT_EQ(stat("searches") - before, 1);
    EXPECT_EQ(q("CALL QUERY_FTS_INDEX_BATCH('Doc', 'f', " + textList + ", TOP := 5) RETURN query, node.id, round(score, 9) ORDER BY query, score DESC, node.id") + "\n",
        singlesText);
    EXPECT_EQ(q("CALL QUERY_HYBRID_INDEX_BATCH('Doc', 'v', 'f', " + vectorList + ", " + textList + ", 5) RETURN query, node.id, round(score, 9) ORDER BY query, score DESC, node.id") + "\n",
        singlesHybrid);
    // One prepared statement, a batch of parameter sets: also one search (not one per set).
    before = stat("searches");
    auto vs = conn_->prepare("CALL QUERY_VECTOR_INDEX('Doc', 'v', $v, 5) RETURN node.id, round(distance, 9) ORDER BY distance, node.id");
    auto r = conn_->executeBatch(vs.get(), sets);
    EXPECT_EQ(text(*r) + "\n", singlesVector);
    EXPECT_EQ(stat("searches") - before, 1);
    auto fs = conn_->prepare("CALL QUERY_FTS_INDEX('Doc', 'f', $t, TOP := 5) RETURN node.id, round(score, 9) ORDER BY score DESC, node.id");
    EXPECT_EQ(text(*conn_->executeBatch(fs.get(), sets)) + "\n", singlesText);
    before = stat("searches");
    auto hs = conn_->prepare("CALL QUERY_HYBRID_INDEX('Doc', 'v', 'f', $v, $t, 5) RETURN node.id, round(score, 9) ORDER BY score DESC, node.id");
    EXPECT_EQ(text(*conn_->executeBatch(hs.get(), sets)) + "\n", singlesHybrid);
    EXPECT_EQ(stat("searches") - before, 1);
    // The fused score is the reciprocal-rank sum of the two lists, as the query written out gives it.
    const auto v = vec(1000, 0.5);
    EXPECT_EQ(q("CALL QUERY_HYBRID_INDEX('Doc', 'v', 'f', " + literal(v) + ", 'graph note0', 5) RETURN node.id, round(score, 9) ORDER BY score DESC, node.id"),
        q("CALL { CALL QUERY_VECTOR_INDEX('Doc', 'v', " + literal(v) + ", 5) YIELD node, distance "
          "  RETURN node AS hit, 1.0 / (60 + rank() OVER (ORDER BY distance)) AS s "
          "  UNION ALL CALL QUERY_FTS_INDEX('Doc', 'f', 'graph note0', TOP := 5) YIELD node, score "
          "  RETURN node AS hit, 1.0 / (60 + rank() OVER (ORDER BY score DESC)) AS s } "
          "WITH hit, sum(s) AS rrf RETURN hit.id, round(rrf, 9) ORDER BY rrf DESC, hit.id LIMIT 5"));
    // A batch whose sets differ in more than the query runs set by set and still answers each.
    auto ks = conn_->prepare("CALL QUERY_VECTOR_INDEX('Doc', 'v', $v, $k) RETURN node.id ORDER BY distance, node.id");
    auto mixed = conn_->executeBatch(ks.get(), {{{"v", value(vec(1000, 0.5))}, {"k", Value(int64_t{1})}},
                                                   {{"v", value(vec(1017, 0.5))}, {"k", Value(int64_t{2})}}});
    ASSERT_TRUE(mixed->isSuccess()) << mixed->getErrorMessage();
    EXPECT_EQ(mixed->getNumRows(), 3u);
}

// Connections that execute the same prepared retrieval statement inside the batching window share one
// GPU search, and each gets its own rows. A waiter leaves on its own interrupt and on its own timeout
// without taking the others with it (security review G-22).
TEST_F(RetrievalTest, CrossConnectionBatching) {
    corpus();
    const std::string statement = "CALL QUERY_VECTOR_INDEX('Doc', 'v', $v, 4) RETURN node.id ORDER BY distance, node.id";
    constexpr int kThreads = 8;
    std::vector<std::string> expected(kThreads), actual(kThreads);
    for (int t = 0; t < kThreads; t++) {
        expected[t] = q("CALL QUERY_VECTOR_INDEX('Doc', 'v', " + literal(vec(2000 + t, 0.25)) + ", 4) RETURN node.id ORDER BY distance, node.id");
    }
    const auto before = stat("searches");
    {
        std::vector<std::thread> threads;
        for (int t = 0; t < kThreads; t++) {
            threads.emplace_back([&, t] {
                Connection conn(db_.get());
                conn.query("CALL gpu_batch_window_ms = 300");
                auto stmt = conn.prepare(statement);
                auto r = conn.execute(stmt.get(), {{"v", value(vec(2000 + t, 0.25))}});
                actual[t] = text(*r);
            });
        }
        for (auto& th : threads) th.join();
    }
    EXPECT_EQ(actual, expected);
    EXPECT_LT(stat("searches") - before, kThreads) << "no two connections shared a search";

    // Interrupt: the first connection leads a long window, the second waits in it and is interrupted.
    Connection leader(db_.get()), waiter(db_.get());
    leader.query("CALL gpu_batch_window_ms = 1500");
    waiter.query("CALL gpu_batch_window_ms = 1500");
    auto ls = leader.prepare(statement);
    auto ws = waiter.prepare(statement);
    std::string leaderRows, waiterRows;
    double waiterMs = 0;
    std::thread a([&] { leaderRows = text(*leader.execute(ls.get(), {{"v", value(vec(2000, 0.25))}})); });
    std::this_thread::sleep_for(std::chrono::milliseconds(100));
    std::thread b([&] {
        const auto start = std::chrono::steady_clock::now();
        waiterRows = text(*waiter.execute(ws.get(), {{"v", value(vec(2001, 0.25))}}));
        waiterMs = std::chrono::duration<double, std::milli>(std::chrono::steady_clock::now() - start).count();
    });
    std::this_thread::sleep_for(std::chrono::milliseconds(200));
    waiter.interrupt();
    b.join();
    a.join();
    EXPECT_NE(waiterRows.find("interrupted"), std::string::npos) << waiterRows;
    EXPECT_LT(waiterMs, 1000) << "the waiter stayed for the leader's window";
    EXPECT_EQ(leaderRows, expected[0]);

    // Timeout: a connection whose timeout is shorter than the window leaves with its own timeout.
    Connection hurried(db_.get());
    hurried.query("CALL gpu_batch_window_ms = 1500");
    hurried.setQueryTimeout(150);
    auto hs = hurried.prepare(statement);
    const auto start = std::chrono::steady_clock::now();
    auto r = hurried.execute(hs.get(), {{"v", value(vec(2002, 0.25))}});
    const double ms = std::chrono::duration<double, std::milli>(std::chrono::steady_clock::now() - start).count();
    EXPECT_FALSE(r->isSuccess());
    EXPECT_NE(r->getErrorMessage().find("timeout"), std::string::npos) << r->getErrorMessage();
    EXPECT_LT(ms, 1000);
}

// Inserts, updates and deletes do not rebuild the index: the main index, a delta and a removal mask
// answer as an index built from scratch does; a reader keeps its snapshot; a rollback leaves nothing; a
// large change merges.
TEST_F(RetrievalTest, IncrementalVectorIndex) {
    corpus();
    const auto builds = stat("builds");
    auto top = [&](Connection& conn, const std::string& index, int i) {
        return q(conn, "CALL QUERY_VECTOR_INDEX('Doc', '" + index + "', " + literal(vec(3000 + i, 0.75)) +
                           ", 8) RETURN node.id, round(distance, 9) ORDER BY distance, node.id");
    };
    insertRows(*conn_, kRows, kRows + 20, 0.75);                                         // inserts
    q("MATCH (d:Doc) WHERE d.id IN [3, 50, 120] SET d.emb = " + literal(vec(3001, 0.75))); // rewrites (now nearest to query 1)
    q("MATCH (d:Doc) WHERE d.id IN [7, 51, 300] DELETE d");                               // deletes (one of them new)
    EXPECT_EQ(stat("delta_rows"), 22);
    EXPECT_EQ(stat("main_rows"), kRows);
    EXPECT_EQ(stat("builds"), builds) << "the writes rebuilt the index";
    q("CALL CREATE_VECTOR_INDEX('Doc', 'fresh', 'emb');"); // built from scratch at this version
    for (int i = 0; i < 5; i++) {
        EXPECT_EQ(top(*conn_, "v", i), top(*conn_, "fresh", i)) << "query " << i;
    }
    EXPECT_EQ(top(*conn_, "v", 1).substr(0, 2), "3|");
    q("CALL DROP_VECTOR_INDEX('Doc', 'fresh');");

    // Snapshot isolation: a reader inside a transaction does not see a later commit.
    Connection reader(db_.get());
    q(reader, "BEGIN TRANSACTION READ ONLY");
    const auto seen = top(reader, "v", 2);
    q("CREATE (:Doc {id: 9000, ts: 9000, body: 'late', emb: " + literal(vec(3002, 0.75)) + "})");
    EXPECT_EQ(top(reader, "v", 2), seen);
    EXPECT_EQ(top(*conn_, "v", 2).substr(0, 5), "9000|");
    q(reader, "COMMIT");
    EXPECT_EQ(top(reader, "v", 2), top(*conn_, "v", 2));

    // Rollback: the writer sees its own row; afterwards nobody does.
    const auto committed = top(*conn_, "v", 3);
    q("BEGIN TRANSACTION");
    q("CREATE (:Doc {id: 9001, ts: 9001, body: 'undone', emb: " + literal(vec(3003, 0.75)) + "})");
    EXPECT_EQ(top(*conn_, "v", 3).substr(0, 5), "9001|");
    EXPECT_EQ(top(reader, "v", 3), committed);
    q("ROLLBACK");
    EXPECT_EQ(top(*conn_, "v", 3), committed);
    EXPECT_EQ(top(reader, "v", 3), committed);
    EXPECT_EQ(stat("builds"), builds + 1) << "only the index named fresh was built since";

    // A change larger than the merge threshold builds a new main index.
    q("UNWIND range(10000, 14999) AS i CREATE (:Doc {id: i, ts: i, body: 'bulk', emb: [sin(i * 0.1), cos(i * 0.2), sin(i * 0.3), "
      "cos(i * 0.4), sin(i * 0.5), cos(i * 0.6)]})");
    const auto afterBulk = top(*conn_, "v", 4);
    EXPECT_EQ(stat("delta_rows"), 0);
    EXPECT_EQ(stat("main_rows"), kRows + 20 - 3 + 1 + 5000);
    q("CALL CREATE_VECTOR_INDEX('Doc', 'fresh2', 'emb');");
    EXPECT_EQ(afterBulk, top(*conn_, "fresh2", 4));
}

// Retrieval restricted in time: a window over a column, the table's EVENT TIME column by default, and
// the rows valid at a time of a table with VALID TIME, as a candidate mask of the same search.
TEST_F(RetrievalTest, TimeWindowRetrieval) {
    corpus();
    const auto v = literal(vec(4000, 0.1));
    // Brute force over the same window through the query engine.
    auto reference = [&](const std::string& where) {
        return q("MATCH (d:Doc) WHERE " + where + " RETURN d.id ORDER BY 1 - array_cosine_similarity(d.emb, CAST(" + v +
                 " AS DOUBLE[" + std::to_string(kDim) + "])), d.id LIMIT 6");
    };
    EXPECT_EQ(q("CALL QUERY_VECTOR_INDEX('Doc', 'v', " + v + ", 6, time := 'ts', before := 100) RETURN node.id ORDER BY distance, node.id"),
        reference("d.ts < 100"));
    EXPECT_EQ(q("CALL QUERY_VECTOR_INDEX('Doc', 'v', " + v + ", 6, time := 'ts', after := 40, before := 60) RETURN node.id ORDER BY distance, node.id"),
        reference("d.ts >= 40 AND d.ts < 60"));
    EXPECT_NE(reference("d.ts < 100"), reference("true"));
    // The window also holds for rows written after the index was built (the delta).
    q("CREATE (:Doc {id: 9100, ts: 50, body: 'graph late', emb: " + v + "})");
    EXPECT_EQ(q("CALL QUERY_VECTOR_INDEX('Doc', 'v', " + v + ", 1, time := 'ts', after := 40, before := 60) RETURN node.id"), "9100");
    EXPECT_EQ(q("CALL QUERY_VECTOR_INDEX('Doc', 'v', " + v + ", 1, time := 'ts', before := 40) RETURN node.id"),
        q("MATCH (d:Doc) WHERE d.ts < 40 RETURN d.id ORDER BY 1 - array_cosine_similarity(d.emb, CAST(" + v + " AS DOUBLE[" +
          std::to_string(kDim) + "])), d.id LIMIT 1"));
    // Hybrid: both lists are cut inside the window.
    const auto hybrid = q("CALL QUERY_HYBRID_INDEX('Doc', 'v', 'f', " + v + ", 'graph', 5, time := 'ts', before := 30) RETURN node.ts ORDER BY node.ts");
    for (size_t at = 0; at < hybrid.size();) {
        auto end = hybrid.find('\n', at);
        if (end == std::string::npos) end = hybrid.size();
        EXPECT_LT(std::stoi(hybrid.substr(at, end - at)), 30);
        at = end + 1;
    }
    EXPECT_FALSE(hybrid.empty());

    // EVENT TIME: after / before without naming the column; TIMESTAMP bounds given as strings.
    q("CREATE NODE TABLE Memo(id INT64, at TIMESTAMP, emb FLOAT[2], PRIMARY KEY(id), EVENT TIME (at));");
    q("CREATE (:Memo {id: 1, at: timestamp('2026-01-01 00:00:00'), emb: [1.0, 0.0]}), "
      "(:Memo {id: 2, at: timestamp('2026-03-01 00:00:00'), emb: [0.9, 0.1]}), "
      "(:Memo {id: 3, at: timestamp('2026-06-01 00:00:00'), emb: [1.0, 0.01]})");
    q("CALL CREATE_VECTOR_INDEX('Memo', 'm', 'emb');");
    EXPECT_EQ(q("CALL QUERY_VECTOR_INDEX('Memo', 'm', [1.0, 0.0], 1, before := '2026-01-01 00:00:01') RETURN node.id"), "1");
    EXPECT_EQ(q("CALL QUERY_VECTOR_INDEX('Memo', 'm', [1.0, 0.0], 1, after := '2026-02-01 00:00:00') RETURN node.id"), "3");
    EXPECT_EQ(q("CALL QUERY_VECTOR_INDEX('Memo', 'm', [1.0, 0.0], 1, after := '2026-02-01 00:00:00', before := timestamp('2026-05-01 00:00:00')) RETURN node.id"), "2");

    // VALID TIME: what was known at t.
    q("CREATE NODE TABLE Fact(id INT64, emb FLOAT[2], vf INT64, vt INT64, PRIMARY KEY(id), VALID TIME (vf, vt));");
    q("CREATE (:Fact {id: 1, emb: [1.0, 0.0], vf: 0, vt: 10}), (:Fact {id: 2, emb: [0.99, 0.05], vf: 10}), "
      "(:Fact {id: 3, emb: [0.0, 1.0], vf: 0})");
    q("CALL CREATE_VECTOR_INDEX('Fact', 'k', 'emb');");
    EXPECT_EQ(q("CALL QUERY_VECTOR_INDEX('Fact', 'k', [1.0, 0.0], 2, valid_at := 5) RETURN node.id ORDER BY distance"), "1\n3");
    EXPECT_EQ(q("CALL QUERY_VECTOR_INDEX('Fact', 'k', [1.0, 0.0], 2, valid_at := 10) RETURN node.id ORDER BY distance"), "2\n3");
    auto bad = conn_->query("CALL QUERY_VECTOR_INDEX('Doc', 'v', " + v + ", 1, valid_at := 5) RETURN node.id");
    EXPECT_FALSE(bad->isSuccess());
}

} // namespace

// KERN-E7: QUERY_VECTOR_INDEX_BATCH and QUERY_FTS_INDEX_BATCH answer each query of 1, 17 and 1025 (more
// than one slice of 1024) as the query alone does: same rows, same order, same scores.
TEST_F(RetrievalTest, LargeBatchesEqualSingleQueries) {
    corpus();
    for (int n : {1, 17, 1025}) {
        std::string vectorList = "[", textList = "[";
        std::vector<std::string> texts;
        for (int i = 0; i < n; i++) {
            texts.push_back(std::string(word(i * 3)) + " " + word(i / 5) + " note" + std::to_string(i % 13));
            vectorList += (i ? ", " : "") + literal(vec(5000 + i, 0.3));
            textList += std::string(i ? ", " : "") + "'" + texts.back() + "'";
        }
        vectorList += "]";
        textList += "]";
        const auto vectorRows = q("CALL QUERY_VECTOR_INDEX_BATCH('Doc', 'v', " + vectorList +
                                  ", 5) RETURN query, node.id, distance");
        const auto textRows = q("CALL QUERY_FTS_INDEX_BATCH('Doc', 'f', " + textList +
                                ", TOP := 5) RETURN query, node.id, score");
        // Rows of query i, in the order the batch returned them.
        auto rowsOf = [](const std::string& all, int i) {
            std::string out, prefix = std::to_string(i) + "|";
            size_t at = 0;
            while (at < all.size()) {
                auto end = all.find('\n', at);
                if (end == std::string::npos) end = all.size();
                if (all.compare(at, prefix.size(), prefix) == 0) out += all.substr(at + prefix.size(), end - at - prefix.size()) + "\n";
                at = end + 1;
            }
            return out;
        };
        for (int i = 0; i < n; i++) {
            if (n > 17 && !(i % 200 == 0 || i == 1023 || i == 1024)) continue;
            const auto v = q("CALL QUERY_VECTOR_INDEX('Doc', 'v', " + literal(vec(5000 + i, 0.3)) + ", 5) RETURN node.id, distance");
            const auto t = q("CALL QUERY_FTS_INDEX('Doc', 'f', '" + texts[i] + "', TOP := 5) RETURN node.id, score");
            EXPECT_EQ(rowsOf(vectorRows, i), v.empty() ? v : v + "\n") << "vector n=" << n << " query " << i;
            EXPECT_EQ(rowsOf(textRows, i), t.empty() ? t : t + "\n") << "fts n=" << n << " query " << i;
            EXPECT_FALSE(t.empty()) << i;
        }
    }
    // BM25 parameters out of range are a bind error, not NaN or negative scores.
    for (const char* bad : {"K := -1", "K := 0.0 / 0.0", "B := 1.5", "B := -0.1", "B := 0.0 / 0.0"}) {
        auto r = conn_->query(std::string("CALL QUERY_FTS_INDEX('Doc', 'f', 'graph', ") + bad + ") RETURN count(*)");
        ASSERT_FALSE(r->isSuccess()) << bad;
        EXPECT_NE(r->getErrorMessage().find(bad[0] == 'K' ? "K must be" : "B must be"), std::string::npos)
            << bad << ": " << r->getErrorMessage();
    }
    EXPECT_EQ(q("CALL QUERY_FTS_INDEX('Doc', 'f', 'graph', K := 0, B := 1) RETURN count(*) > 0"), "true");
}

// KERN-E7 timing harness (not run by ctest): batched retrieval on a synthetic corpus, whole statements.
// build/release/test/graph/graph_test --gtest_also_run_disabled_tests --gtest_filter='*DISABLED_BatchTiming'
TEST_F(RetrievalTest, DISABLED_BatchTiming) {
    const int rows = std::getenv("CREEKDB_E7_ROWS") ? std::atoi(std::getenv("CREEKDB_E7_ROWS")) : 20000;
    const int dim = std::getenv("CREEKDB_E7_DIM") ? std::atoi(std::getenv("CREEKDB_E7_DIM")) : 64;
    q("CREATE NODE TABLE D(id INT64, body STRING, emb FLOAT[" + std::to_string(dim) + "], PRIMARY KEY(id));");
    static const char* vocab[] = {"graph", "kernel", "memory", "vector", "agent", "index", "tensor", "query", "batch",
        "cache", "stream", "sort", "merge", "scan", "join", "plan", "edge", "node", "path", "rank", "score", "token",
        "model", "search", "hash", "page", "disk", "row", "column", "table"};
    auto w = [&](long x) { return std::string(vocab[x % 30]); };
    auto ev = [&](int i, double phase) {
        std::vector<double> v;
        for (int d = 0; d < dim; d++) v.push_back(std::round(std::sin(0.37 * (i + 1) * (d + 1) + phase) * 1e4) / 1e4);
        return v;
    };
    auto ms = [](auto a) { return std::chrono::duration<double, std::milli>(std::chrono::steady_clock::now() - a).count(); };
    auto t0 = std::chrono::steady_clock::now();
    char dirTemplate[] = "/tmp/creekdb_e7_XXXXXX";
    const std::string dir = mkdtemp(dirTemplate);
    {
        std::ofstream csv(dir + "/d.csv");
        for (int i = 0; i < rows; i++) {
            long h = (long)i * 2654435761L;
            csv << i << "," << w(h) << " " << w(h >> 5) << " " << w(h >> 10) << " " << w(i) << " t" << (i % 997) << "\n";
        }
    }
    q("COPY D(id, body) FROM '" + dir + "/d.csv'");
    std::remove((dir + "/d.csv").c_str());
    rmdir(dir.c_str());
    std::string embExpr = "[";
    for (int d = 0; d < dim; d++) embExpr += std::string(d ? ", " : "") + "round(sin(0.37 * (x.id + 1) * " + std::to_string(d + 1) + "), 4)";
    q("MATCH (x:D) SET x.emb = CAST(" + embExpr + "] AS FLOAT[" + std::to_string(dim) + "])");
    q("CALL CREATE_VECTOR_INDEX('D', 'v', 'emb');");
    q("CALL CREATE_FTS_INDEX('D', 'f', ['body']);");

    std::printf("load %.0f ms\n", ms(t0));
    auto timed = [&](const std::string& label, auto&& fn) {
        fn(); // warm
        auto a = std::chrono::steady_clock::now();
        fn();
        std::printf("%-40s %10.1f ms\n", label.c_str(), ms(a));
        std::fflush(stdout);
    };
    for (int n : {1, 16, 256, 4096}) {
        std::vector<Value> texts, vecs;
        std::string textList = "[", vecList = "[";
        for (int i = 0; i < n; i++) {
            long h = (long)(i + 7) * 40503L;
            std::string t = w(h) + " " + w(h >> 4) + " t" + std::to_string(i % 997);
            texts.push_back(Value(t));
            vecs.push_back(value(ev(50000 + i, 0.5)));
            textList += std::string(i ? ", " : "") + "'" + t + "'";
            vecList += std::string(i ? ", " : "") + literal(ev(50000 + i, 0.5));
        }
        textList += "]";
        vecList += "]";
        auto tl = Value::nested(LogicalType::list(LogicalType(TypeID::STRING)), texts);
        auto vl = Value::nested(LogicalType::list(LogicalType::list(LogicalType(TypeID::DOUBLE))), vecs);
        auto fs = conn_->prepare("CALL QUERY_FTS_INDEX_BATCH('D', 'f', $t, TOP := 10) RETURN count(*)");
        auto vs = conn_->prepare("CALL QUERY_VECTOR_INDEX_BATCH('D', 'v', $v, 10) RETURN count(*)");
        auto ps = conn_->prepare("RETURN size($v)");
        timed("fts batch param n=" + std::to_string(n), [&] { ASSERT_TRUE(conn_->execute(fs.get(), {{"t", tl}})->isSuccess()); });
        timed("fts batch literal n=" + std::to_string(n), [&] { q("CALL QUERY_FTS_INDEX_BATCH('D', 'f', " + textList + ", TOP := 10) RETURN count(*)"); });
        timed("vec batch param n=" + std::to_string(n), [&] { ASSERT_TRUE(conn_->execute(vs.get(), {{"v", vl}})->isSuccess()); });
        timed("vec param only (RETURN size) n=" + std::to_string(n), [&] { ASSERT_TRUE(conn_->execute(ps.get(), {{"v", vl}})->isSuccess()); });
        timed("vec batch literal n=" + std::to_string(n), [&] { q("CALL QUERY_VECTOR_INDEX_BATCH('D', 'v', " + vecList + ", 10) RETURN count(*)"); });
        if (n <= 16) {
            timed("fts single x n=" + std::to_string(n), [&] { for (auto& t : texts) q("CALL QUERY_FTS_INDEX('D', 'f', '" + t.toString() + "', TOP := 10) RETURN count(*)"); });
        }
    }
}
