// Regression tests of the security review of 2026-11-17 (issues/SECURITY_2026-11-17_input_memory.md
// M-*, issues/SECURITY_2026-11-17_graph_dos_isolation.md G-*), through creekdb::Connection.
//
// The out-of-bounds writes of M-1 / M-4 / M-5 are never triggered here: every case asks for a size
// just over a limit and expects the error that is raised before anything is allocated.

#include <gtest/gtest.h>

#include <chrono>
#include <cstdint>
#include <cstdlib>
#include <cstring>
#include <filesystem>
#include <fstream>
#include <memory>
#include <string>
#include <thread>
#include <vector>

#include <cudf/column/column_view.hpp>
#include <cudf/filling.hpp>
#include <cudf/reduction.hpp>
#include <cudf/scalar/scalar.hpp>
#include <cudf/table/table.hpp>

#include "common/gpu.h"
#include "common/limits.h"
#include "creekdb/exception.h"
#include "creekdb/creekdb.h"
#include "graph/query_slices.h"
#include "processor/exec_context.h"

using namespace creekdb;
namespace fs = std::filesystem;

namespace {

class SecMem : public ::testing::Test {
protected:
    void SetUp() override {
        SystemConfig config;
        config.gpuMemoryLimit = uint64_t{1} << 30;
        config.hostMemoryLimit = uint64_t{256} << 20;
        db = std::make_unique<Database>(":memory:", config);
        conn = std::make_unique<Connection>(db.get());
        char pattern[] = "/tmp/creekdb_secmem_XXXXXX";
        dir = mkdtemp(pattern);
    }
    void TearDown() override {
        conn.reset();
        db.reset();
        std::error_code ec;
        fs::remove_all(dir, ec);
    }

    std::string q(const std::string& text) {
        auto r = conn->query(text);
        EXPECT_TRUE(r->isSuccess()) << text.substr(0, 200) << "\n" << r->getErrorMessage();
        return r->isSuccess() ? r->toString() : "<error>";
    }
    // The error of a statement that must fail (and must not crash).
    std::string err(const std::string& text) {
        auto r = conn->query(text);
        EXPECT_FALSE(r->isSuccess()) << text.substr(0, 200);
        return r->isSuccess() ? "" : r->getErrorMessage();
    }
    static bool has(const std::string& s, const std::string& part) { return s.find(part) != std::string::npos; }
    std::string file(const std::string& name, const std::string& bytes) {
        const std::string path = dir + "/" + name;
        std::ofstream(path, std::ios::binary) << bytes;
        return path;
    }
    static std::string repeated(const std::string& unit, size_t n) {
        std::string s;
        s.reserve(unit.size() * n);
        for (size_t i = 0; i < n; i++) {
            s += unit;
        }
        return s;
    }
    // An .npy file (format 1.0) with the given header dict and data bytes.
    std::string npy(const std::string& name, const std::string& descr, const std::string& shape, const std::string& data) {
        std::string header = "{'descr': '" + descr + "', 'fortran_order': False, 'shape': " + shape + ", }";
        while ((10 + header.size() + 1) % 64 != 0) {
            header += ' ';
        }
        header += '\n';
        std::string bytes("\x93NUMPY\x01\x00", 8);
        const uint16_t n = static_cast<uint16_t>(header.size());
        bytes.append(reinterpret_cast<const char*>(&n), 2);
        return file(name, bytes + header + data);
    }

    std::unique_ptr<Database> db;
    std::unique_ptr<Connection> conn;
    std::string dir;
};

// ---------------------------------------------------------------------------------- M-1, M-5

TEST_F(SecMem, PadAndRepeatSizesAre64Bit) {
    EXPECT_EQ(q("RETURN lpad('ab', 5, 'xy'), rpad('ab', 5, 'xy'), lpad('abc', 2, 'x'), repeat('ab', 3)"), "xyxab|abxyx|ab|ababab");
    // 2^32 + 1 used to wrap to a 1-byte buffer; a multi-byte fill wraps below 2^31 characters.
    for (const std::string e : {"lpad('', 4294967297, 'a')", "rpad('', 4294967297, 'a')", "lpad('', 1431655766, '€')",
             "rpad('ab', 2147483648, 'x')", "lpad('', 9223372036854775807, 'ab')", "repeat('ab', 2147483647)",
             "repeat('abc', 1431655766)", "repeat('a', 9223372036854775807)"}) {
        EXPECT_TRUE(has(err("RETURN size(" + e + ")"), "2 GiB")) << e;
    }
    // The same through columns, so that the kernels see per-row values.
    for (const std::string e : {"UNWIND ['', 'q'] AS s RETURN size(lpad(s, 4294967297, 'a'))",
             "UNWIND [4294967297, 3] AS w RETURN size(rpad('', w, 'a'))",
             "UNWIND ['€', 'a'] AS f RETURN size(lpad('', 1431655766, f))",
             "UNWIND [2147483647, 1] AS k RETURN size(repeat('ab', k))",
             "UNWIND ['abc', ''] AS s RETURN size(repeat(s, 1431655766))"}) {
        EXPECT_TRUE(has(err(e), "2 GiB")) << e;
    }
    EXPECT_EQ(q("UNWIND [1, 3] AS k RETURN repeat('ab', k), lpad('x', k + 1, 'yz')"), "ab|yx\nababab|yzyx");
    // Escaping writers kept their results (their lengths are 64 bits now).
    EXPECT_EQ(q("RETURN CAST(CAST('a\\\\x01b' AS BLOB) AS STRING)"), "a\\x01b");
}

// ---------------------------------------------------------------------------------- M-2, M-6

TEST_F(SecMem, CrossProductElementTypesAndRowLengths) {
    EXPECT_EQ(q("RETURN array_cross_product(CAST([1,2,3] AS INT64[3]), CAST([4,5,6] AS INT64[3]))"), "[-3, 6, -3]");
    EXPECT_EQ(q("RETURN array_cross_product(CAST([1,2,3] AS UINT8[3]), CAST([4,5,6] AS UINT8[3]))"), "[253, 6, 253]");
    EXPECT_EQ(q("RETURN array_cross_product(CAST([1,2,3] AS UINT16[3]), CAST([4,5,6] AS UINT16[3]))"), "[65533, 6, 65533]");
    EXPECT_EQ(q("RETURN array_cross_product(CAST([1,2,3] AS UINT32[3]), CAST([4,5,6] AS UINT32[3]))"),
        "[4294967293, 6, 4294967293]");
    EXPECT_EQ(q("UNWIND range(1, 3) AS i RETURN array_cross_product(CAST([i,2,3] AS UINT8[3]), CAST([4,5,6] AS UINT8[3]))"),
        "[253, 6, 253]\n[253, 0, 2]\n[253, 250, 7]");
    EXPECT_EQ(q("RETURN array_cross_product([1,0,0], [0,1,0])"), "[0, 0, 1]");
    // LIST arguments carry no size: every row is checked before it is read.
    EXPECT_TRUE(has(err("UNWIND range(1, 5) AS i RETURN array_cross_product([1,0,0], [i])"), "3 elements"));
    EXPECT_TRUE(has(err("UNWIND range(1, 5) AS i RETURN array_cross_product([1,0,0], CAST([] AS INT64[]))"), "3 elements"));
    EXPECT_TRUE(has(err("UNWIND range(1, 5) AS i RETURN array_cross_product([i,0,0,7], [1,2,3])"), "3 elements"));
}

// ---------------------------------------------------------------------------------- M-16

TEST_F(SecMem, Int64MinIndexes) {
    EXPECT_EQ(q("UNWIND ['abc', 'xyz'] AS s RETURN array_extract(s, -9223372036854775807 - 1)"), "a\nx");
    EXPECT_EQ(q("UNWIND ['abc', 'xyz'] AS s RETURN right(s, -9223372036854775807 - 1)"), "\n");
    EXPECT_TRUE(has(err("UNWIND [1, 2] AS i RETURN list_extract([i,2,3], -9223372036854775807 - 1)"), "out of range"));
}

// ---------------------------------------------------------------------------------- M-7

TEST_F(SecMem, DeepStatementsAreErrorsNotCrashes) {
    // Long flat chains of generated queries work: 5,000 terms, as constants and over a column, on this
    // thread and on a thread the client made.
    auto chains = [&] {
        EXPECT_EQ(q("RETURN 1" + repeated("+1", 4999)), "5000");
        EXPECT_EQ(q("RETURN false" + repeated(" OR false", 4998) + " OR true"), "true");
        EXPECT_EQ(q("UNWIND [1, 2] AS x RETURN x" + repeated("+1", 4999)), "5000\n5001");
        EXPECT_EQ(q("UNWIND [1, 5000, 7000] AS x RETURN x = 0" + [&] {
            std::string s;
            for (int i = 2; i <= 5000; i++) {
                s += " OR x = " + std::to_string(i);
            }
            return s;
        }()), "false\ntrue\nfalse");
    };
    chains();
    std::thread(chains).join();
    for (const std::string text : {"RETURN 1" + repeated("+1", 20000), "RETURN true" + repeated(" AND true", 20000),
             "RETURN [1]" + repeated("[0:1]", 20000), "WITH {a: 1} AS m RETURN m" + repeated(".a", 20000),
             "RETURN 1" + repeated(" IS NULL", 20000), "RETURN (1" + repeated("+1", 5000) + ")" + repeated("+1", 5000)}) {
        EXPECT_TRUE(has(err(text), "nested too deeply")) << text.substr(0, 40);
    }
    q("CREATE NODE TABLE N(id INT64, PRIMARY KEY(id))");
    q("CREATE REL TABLE E(FROM N TO N)");
    EXPECT_TRUE(has(err("MATCH (a:N)" + repeated("-[:E]->()", 5000) + " RETURN count(*)"), "too many clauses"));
    EXPECT_TRUE(has(err("WITH 1 AS x " + repeated("WITH x ", 30000) + "RETURN x"), "too many clauses"));
    // Many short queries joined by UNION are not one chain.
    EXPECT_EQ(q("RETURN 1 AS x" + repeated(" UNION ALL RETURN 1 AS x", 3000) + ";").substr(0, 3), "1\n1");
    // A chain under the limit plans and runs.
    EXPECT_EQ(q("WITH 1 AS x " + repeated("WITH x ", 300) + "RETURN x"), "1");
}

// ---------------------------------------------------------------------------------- M-8, M-9

TEST_F(SecMem, DeepTypeNamesAndNestedCells) {
    const size_t deep = 100000;
    EXPECT_TRUE(has(err("RETURN CAST(NULL, '" + repeated("LIST(", deep) + "INT64" + repeated(")", deep) + "')"), "nested"));
    EXPECT_TRUE(has(err("RETURN CAST(NULL, 'INT64" + repeated("[]", deep) + "')"), "nested"));
    EXPECT_TRUE(has(err("RETURN CAST(NULL AS INT64" + repeated("[]", deep) + ")"), "nested"));
    EXPECT_FALSE(conn->query("RETURN CAST('" + repeated("[", 3000) + repeated("]", 3000) + "', '" +
                             repeated("LIST(", 3000) + "INT64" + repeated(")", 3000) + "')")
                     ->isSuccess());
    EXPECT_EQ(q("RETURN CAST('[[1,2],[3]]', 'INT64[][]'), CAST(NULL, 'LIST(LIST(INT64))')"), "[[1, 2], [3]]|");
    EXPECT_FALSE(conn->query("RETURN CAST(NULL, 'INT64[99999999999999999999]')")->isSuccess()); // M-18: was "stoul"
    EXPECT_FALSE(has(err("RETURN CAST(NULL, 'INT64[99999999999999999999]')"), "stoul"));
    // A CSV header cell name:TYPE with a hostile type: an error, not a crash.
    auto header = file("h.csv", "a:" + repeated("LIST(", deep) + "INT64" + repeated(")", deep) + "\n1\n");
    EXPECT_FALSE(conn->query("LOAD FROM '" + header + "' (HEADER=true) RETURN count(*)")->isSuccess());
    auto typed = file("h2.csv", "a:INT64[]\n\"[1,2]\"\n");
    EXPECT_EQ(q("LOAD FROM '" + typed + "' (HEADER=true) RETURN typeof(a)"), "INT64[]");
    // M-9: the type guessed from a cell is at most MAX_SNIFFED_NESTING deep; deeper cells are text.
    auto nested = file("s.csv", repeated("[", 20000) + "1" + repeated("]", 20000) + "\n");
    const auto start = std::chrono::steady_clock::now();
    EXPECT_EQ(q("LOAD FROM '" + nested + "' (HEADER=false) RETURN count(*), typeof(column0)"), "1|STRING");
    EXPECT_LT(std::chrono::steady_clock::now() - start, std::chrono::seconds(30));
    auto shallow = file("t.csv", "[[1,2],[3]]|x\n");
    EXPECT_EQ(q("LOAD FROM '" + shallow + "' (HEADER=false, DELIM='|') RETURN typeof(column0)"), "INT64[][]");
}

// ---------------------------------------------------------------------------------- M-10

TEST_F(SecMem, MacroExpansionIsBounded) {
    q("CREATE MACRO addTen(x) AS x + 10");
    EXPECT_EQ(q("RETURN addTen(addTen(1))"), "21");
    q("CREATE MACRO f(x) AS f(x) + 1");
    EXPECT_TRUE(has(err("RETURN f(1)"), "recursive"));
    q("CREATE MACRO a(x) AS x + x");
    q("CREATE MACRO b(x) AS a(a(a(a(a(a(a(a(x))))))))");
    q("CREATE MACRO c(x) AS b(b(b(x)))");
    const auto start = std::chrono::steady_clock::now();
    // 2^24 copies of the parameter: refused, or answered at once when the copies fold to a constant.
    auto r = conn->query("UNWIND [1, 2] AS v RETURN c(v)");
    EXPECT_LT(std::chrono::steady_clock::now() - start, std::chrono::seconds(30));
    if (r->isSuccess()) {
        EXPECT_EQ(r->toString(), "16777216\n33554432");
    } else {
        EXPECT_TRUE(has(r->getErrorMessage(), "too large")) << r->getErrorMessage();
    }
}

// ---------------------------------------------------------------------------------- M-3, M-12, M-17, M-18

TEST_F(SecMem, NpyHeadersAreChecked) {
    std::string eight(64, '\0');
    // M-3: 4294967299 * 6148914691236517206 wraps to 2 (mod 2^64); numpy rejects the file too.
    auto wrap = npy("wrap.npy", "<i8", "(4294967299, 6148914691236517206)", eight);
    EXPECT_TRUE(has(err("LOAD FROM '" + wrap + "' RETURN count(*)"), "2^31-1"));
    auto wide = npy("wide.npy", "<i8", "(3, 3074457345618258603)", eight);
    EXPECT_TRUE(has(err("LOAD FROM '" + wide + "' RETURN count(*)"), "2^31-1"));
    // M-18: a dimension above 2^64 used to give the message "stoull".
    auto huge = npy("huge.npy", "<i8", "(99999999999999999999999,)", eight);
    const auto message = err("LOAD FROM '" + huge + "' RETURN count(*)");
    EXPECT_TRUE(has(message, "huge.npy") && !has(message, "stoull")) << message;
    // M-12: rows without elements are bounded by the file; a v2 header length is bounded by it too.
    auto empty = npy("empty.npy", "<i8", "(100000000, 0)", "");
    EXPECT_TRUE(has(err("LOAD FROM '" + empty + "' RETURN count(*)"), "empty rows"));
    auto longHeader = file("long.npy", std::string("\x93NUMPY\x02\x00\xff\xff\xff\xff", 12));
    EXPECT_TRUE(has(err("LOAD FROM '" + longHeader + "' RETURN count(*)"), "cut short"));
    // Sound files still load, lists included.
    std::string values;
    for (int64_t v = 1; v <= 6; v++) {
        values.append(reinterpret_cast<const char*>(&v), 8);
    }
    auto ok = npy("ok.npy", "<i8", "(3, 2)", values);
    EXPECT_EQ(q("LOAD FROM '" + ok + "' RETURN column0"), "[1, 2]\n[3, 4]\n[5, 6]");
    // M-17: any non-zero byte is true, and all trues are the same value.
    auto bools = npy("bool.npy", "|b1", "(5,)", std::string("\x00\x01\x02\xff\x80", 5));
    EXPECT_EQ(q("LOAD FROM '" + bools + "' RETURN count(DISTINCT column0), sum(CAST(column0 AS INT64))"), "2|4");
}

TEST_F(SecMem, CompressedFilesExpandWithinTheHostLimit) {
    // A sound .gz loads.
    {
        std::ofstream(dir + "/ok.csv") << "1,a\n2,b\n";
        ASSERT_EQ(std::system(("gzip -k '" + dir + "/ok.csv'").c_str()), 0);
        EXPECT_EQ(q("LOAD FROM '" + dir + "/ok.csv.gz' (HEADER=false) RETURN count(*)"), "2");
    }
    // M-12: 400 MiB of zeros (about 400 KiB compressed) against a host limit of 256 MiB.
    {
        std::ofstream out(dir + "/bomb.csv", std::ios::binary);
        const std::string block(1 << 20, '0');
        for (int i = 0; i < 400; i++) {
            out << block;
        }
    }
    ASSERT_EQ(std::system(("gzip '" + dir + "/bomb.csv'").c_str()), 0);
    EXPECT_TRUE(has(err("LOAD FROM '" + dir + "/bomb.csv.gz' (HEADER=false) RETURN count(*)"), "host memory limit"));
}

// ---------------------------------------------------------------------------------- M-11

TEST_F(SecMem, JsonAllNullColumnIsInt64) {
    std::string rows;
    for (int i = 0; i < 1000; i++) {
        rows += "{\"a\": null, \"b\": " + std::to_string(i) + "}\n";
    }
    auto path = file("allnull.json", rows);
    conn->query("LOAD EXTENSION json");
    EXPECT_EQ(q("LOAD FROM '" + path + "' RETURN typeof(a), count(a), count(*), sum(b)"), "INT64|0|1000|499500");
    auto r = conn->query("LOAD FROM '" + path + "' RETURN a ORDER BY b LIMIT 2");
    ASSERT_TRUE(r->isSuccess()) << r->getErrorMessage();
    EXPECT_TRUE(r->getValue(0, 0).isNull());
    q("CREATE NODE TABLE J(b INT64, a INT64, PRIMARY KEY(b))");
    q("COPY J FROM (LOAD FROM '" + path + "' RETURN b, a)");
    EXPECT_EQ(q("MATCH (j:J) RETURN count(*), count(j.a)"), "1000|0");
}

// ---------------------------------------------------------------------------------- M-20 and the pattern

TEST_F(SecMem, ElementCountsOfOneColumnAreChecked) {
    // A chunk of 2^20 rows of a 5000-element list is 5.2e9 elements: more than one column holds. The
    // count used to be multiplied in 32 bits.
    EXPECT_TRUE(has(err("UNWIND range(1, 3000000) AS i RETURN sum(size([" + repeated("1,", 4999) + "i]))"),
        "one column holds at most"));
}

// ---------------------------------------------------------------------------------- G-5, G-6, G-7, G-19

class SecGraph : public SecMem {
protected:
    void build(int vertices) {
        q("CREATE NODE TABLE N(id INT64, PRIMARY KEY(id))");
        q("CREATE REL TABLE E(FROM N TO N, ts INT64, EVENT TIME (ts))");
        q("UNWIND range(0, " + std::to_string(vertices - 1) + ") AS i CREATE (:N {id: i})");
        q("MATCH (a:N), (b:N) WHERE b.id = (a.id + 1) % " + std::to_string(vertices) + " OR b.id = (a.id * 7 + 3) % " +
            std::to_string(vertices) + " CREATE (a)-[:E {ts: a.id + 1}]->(b)");
        q("CALL PROJECT_GRAPH('G', ['N'], ['E'])");
        q("CALL PROJECT_TEMPORAL_GRAPH('TG', ['N'], ['E'], 'ts')");
    }
    double seconds(std::chrono::steady_clock::time_point since) {
        return std::chrono::duration<double>(std::chrono::steady_clock::now() - since).count();
    }
};

TEST_F(SecGraph, IterationArgumentsAreBounded) {
    build(20);
    EXPECT_TRUE(has(err("CALL PAGE_RANK('G', maxIterations := 9000000000000000000, tolerance := -1.0) RETURN count(*)"),
        "between"));
    EXPECT_TRUE(has(err("CALL PAGE_RANK('G', maxIterations := -1) RETURN count(*)"), "between"));
    EXPECT_TRUE(has(err("CALL LOUVAIN('G', maxPhases := 100001) RETURN count(*)"), "between"));
    EXPECT_TRUE(has(err("CALL T_SNAPSHOT_PAGERANK('TG', times := [5], max_iterations := 9000000000000000000) RETURN count(*)"),
        "must be in"));
    EXPECT_EQ(q("CALL PAGE_RANK('G', maxIterations := 50) RETURN count(*)"), "20");
}

TEST_F(SecGraph, TableFunctionsHonourTimeoutAndInterrupt) {
    build(20);
    // 100,000 iterations that never converge: far longer than the timeout. The bound is generous (the
    // GPU is shared); without the check the statement ran all its iterations (tens of seconds).
    conn->setQueryTimeout(500);
    auto start = std::chrono::steady_clock::now();
    EXPECT_TRUE(has(err("CALL PAGE_RANK('G', maxIterations := 100000, tolerance := -1.0) RETURN count(*)"), "timeout"));
    EXPECT_LT(seconds(start), 15.0);
    start = std::chrono::steady_clock::now();
    EXPECT_TRUE(has(err("CALL T_SNAPSHOT_PAGERANK('TG', times := range(1, 20), max_iterations := 100000, tolerance := -1.0) "
                        "RETURN count(*)"),
        "timeout"));
    EXPECT_LT(seconds(start), 15.0);
    conn->setQueryTimeout(0);
    start = std::chrono::steady_clock::now();
    std::thread interrupter([&] {
        std::this_thread::sleep_for(std::chrono::milliseconds(500));
        conn->interrupt();
    });
    EXPECT_TRUE(has(err("CALL PAGE_RANK('G', maxIterations := 100000, tolerance := -1.0) RETURN count(*)"), "interrupted"));
    interrupter.join();
    EXPECT_LT(seconds(start), 15.0);
}

// G-5 remainder: a batched retrieval call runs in slices with the interrupt / timeout checked before each. An
// interrupt raised while the first slice runs stops the call before the second; without it, the shifted
// query rows of the slices are those of one call.
TEST_F(SecMem, RetrievalSlicesStopOnInterrupt) {
    gpu::bindThread();
    auto queries = cudf::sequence(5, cudf::numeric_scalar<int32_t>(0, true, gpu::stream()),
        cudf::numeric_scalar<int32_t>(1, true, gpu::stream()), gpu::stream());
    processor::ExecContext ec;
    int calls = 0;
    auto run = [&](cudf::column_view slice) {
        ++calls;
        std::vector<std::unique_ptr<cudf::column>> columns;
        columns.push_back(cudf::sequence(slice.size(), cudf::numeric_scalar<int32_t>(0, true, gpu::stream()),
            cudf::numeric_scalar<int32_t>(1, true, gpu::stream()), gpu::stream()));
        return std::make_unique<cudf::table>(std::move(columns));
    };
    auto hits = graph::runQuerySlices(ec, queries->view(), 2, run);
    EXPECT_EQ(calls, 3);
    ASSERT_EQ(hits->num_rows(), 5);
    auto sum = cudf::reduce(hits->view().column(0), *cudf::make_sum_aggregation<cudf::reduce_aggregation>(),
        cudf::data_type{cudf::type_id::INT64}, gpu::stream());
    EXPECT_EQ(static_cast<cudf::numeric_scalar<int64_t>&>(*sum).value(gpu::stream()), 0 + 1 + 2 + 3 + 4);

    calls = 0;
    auto interrupting = [&](cudf::column_view slice) {
        ec.interruptState().interrupted = true; // as interrupt() from another thread during the slice
        return run(slice);
    };
    EXPECT_THROW(graph::runQuerySlices(ec, queries->view(), 2, interrupting), InterruptException);
    EXPECT_EQ(calls, 1);
}

TEST_F(SecGraph, RetrievalBatchesHonourTimeout) {
    q("CREATE NODE TABLE Doc(id INT64, body STRING, emb DOUBLE[2], PRIMARY KEY(id))");
    q("CREATE (:Doc {id: 0, body: 'alpha', emb: [1.0, 0.0]}), (:Doc {id: 1, body: 'beta', emb: [0.0, 1.0]}), "
      "(:Doc {id: 2, body: 'gamma', emb: [-1.0, 0.0]})");
    q("CALL CREATE_VECTOR_INDEX('Doc', 'v', 'emb')");
    q("CALL CREATE_FTS_INDEX('Doc', 'f', ['body'])");
    // More queries than one slice: query i asks for doc i % 3; the rows of the later slices keep their positions.
    const int n = graph::RETRIEVAL_SLICE_ROWS * 2 + 500;
    const char* words[] = {"alpha", "beta", "gamma"};
    const char* vectors[] = {"[1.0, 0.0]", "[0.0, 1.0]", "[-1.0, 0.0]"};
    std::string texts = "[", vecs = "[";
    for (int i = 0; i < n; i++) {
        texts += std::string(i ? ", " : "") + "'" + words[i % 3] + "'";
        vecs += std::string(i ? ", " : "") + vectors[i % 3];
    }
    texts += "]";
    vecs += "]";
    const std::string fts = "CALL QUERY_FTS_INDEX_BATCH('Doc', 'f', " + texts + ")";
    const std::string vector = "CALL QUERY_VECTOR_INDEX_BATCH('Doc', 'v', " + vecs + ", 1)";
    const std::string check = " WITH query, node RETURN count(*), sum(CASE WHEN node.id = query % 3 THEN 1 ELSE 0 END), "
                              "max(query)";
    const std::string expected = std::to_string(n) + "|" + std::to_string(n) + "|" + std::to_string(n - 1);
    EXPECT_EQ(q(fts + check), expected);
    EXPECT_EQ(q(vector + check), expected);
    // A timeout that has passed by the time the call runs: the timeout error, not rows.
    conn->setQueryTimeout(1);
    auto start = std::chrono::steady_clock::now();
    EXPECT_TRUE(has(err(fts + check), "timeout"));
    EXPECT_TRUE(has(err(vector + check), "timeout"));
    EXPECT_LT(seconds(start), 15.0);
    conn->setQueryTimeout(0);
}

TEST_F(SecGraph, TemporalArgumentsAreRangeChecked) {
    build(20);
    // G-6
    EXPECT_TRUE(has(err("CALL T_GRAPH_STATS('TG', 1000000) RETURN count(*)"), "must be in"));
    EXPECT_TRUE(has(err("CALL T_GRAPH_STATS('TG', quantiles := 2147483647) RETURN count(*)"), "must be in"));
    EXPECT_EQ(q("CALL T_GRAPH_STATS('TG', quantiles := 3) RETURN count(*)"), "2");
    EXPECT_TRUE(has(err("CALL TEMPORAL_STATS('E', 100000000) RETURN count(*)"), "between 1 and 4096"));
    // G-19: 2^32 used to be taken as 0, 2^32 + 1 as 1.
    EXPECT_TRUE(has(err("CALL T_KHOP('TG', seeds := [{v: 0, t0: 0}], k := 4294967296) RETURN count(*)"), "must be in"));
    EXPECT_TRUE(has(err("CALL T_WALK('TG', seeds := [{v: 0, t0: 0}], length := 4294967296) RETURN count(*)"), "must be in"));
    EXPECT_TRUE(has(err("CALL T_SAMPLE_RECENT('TG', seeds := [{v: 0, t0: 100}], fanouts := [4294967297]) RETURN count(*)"),
        "out of range"));
    EXPECT_NE(q("CALL T_KHOP('TG', seeds := [{v: 0, t0: 0}], k := 2) RETURN count(*)"), "<error>");
    // G-7: the stride is checked as the 64-bit value it was given as, and by type.
    for (const std::string args : {"min_degree := 0, stride := 4294967296", "min_degree := 0, stride := 2147483648",
             "min_degree := 1.9, stride := 2.9", "min_degree := 'x', stride := 2", "min_degree := 0, stride := 0"}) {
        EXPECT_FALSE(conn->query("CALL CREATE_TEMPORAL_SHORTCUTS('E', " + args + ") RETURN *")->isSuccess()) << args;
    }
    EXPECT_EQ(q("CALL SHOW_INDEXES() RETURN count(*)"), "0");
    EXPECT_EQ(q("CALL CREATE_TEMPORAL_SHORTCUTS('E', min_degree := 1, stride := 2) RETURN *"), "1|2");
}

// ---------------------------------------------------------------------------------- G-25

TEST_F(SecGraph, CountOfWalksDoesNotWrap) {
    q("CREATE NODE TABLE N(id INT64, PRIMARY KEY(id))");
    q("CREATE REL TABLE E(FROM N TO N)");
    q("UNWIND range(0, 6) AS i CREATE (:N {id: i})");
    q("MATCH (a:N), (b:N) WHERE a.id <> b.id CREATE (a)-[:E]->(b)"); // 6-regular
    EXPECT_EQ(q("MATCH (a:N {id: 0})-[e:E*3..3]->(b:N) RETURN count(*)"), "216");
    // 6 + 6^2 + ... + 6^30 does not fit INT64: an error, not 4644615150647899986.
    EXPECT_TRUE(has(err("MATCH (a:N {id: 0})-[e:E*1..30]->(b:N) RETURN count(*)"), "does not fit"));
}

// KERN-A1 (= G-25): the review's script (complete graph on 6 nodes), and walks over several
// variable-length levels, whose multiplicities are multiplied per row before any aggregate sees
// them. Each level fits INT64, the products do not: they used to wrap to negative counts.
TEST_F(SecGraph, CountOfWalksAcrossLevelsDoesNotWrap) {
    q("CREATE NODE TABLE N(id INT64, PRIMARY KEY(id))");
    q("CREATE REL TABLE E(FROM N TO N)");
    q("UNWIND range(0, 5) AS i CREATE (:N {id: i})");
    q("MATCH (a:N), (b:N) WHERE a.id <> b.id CREATE (a)-[:E]->(b)");
    EXPECT_EQ(q("MATCH (a:N {id: 0})-[:E*1..26]->(b) RETURN count(*)"), "1862645149230957030");
    EXPECT_TRUE(has(err("MATCH (a:N {id: 0})-[:E*1..27]->(b) RETURN count(*)"), "does not fit"));
    // 5^40 walks: was -4369436395329424031.
    const std::string two = "MATCH (a:N {id: 0})-[:E*20..20]->(b)-[:E*20..20]->(c) ";
    EXPECT_TRUE(has(err(two + "RETURN count(*)"), "does not fit"));
    EXPECT_TRUE(has(err(two + "RETURN b.id, count(*)"), "does not fit"));
    EXPECT_TRUE(has(err(two + "RETURN c.id, count(*)"), "does not fit"));
    // 5^27 per row: was 7378061867779487305.
    EXPECT_TRUE(has(err("MATCH (a:N {id: 0})-[:E*27..27]->(b)-[:E*27..27]->(c) RETURN count(*)"), "does not fit"));
    // Three levels, 5^42: was 1444554559021708921.
    EXPECT_TRUE(has(err("MATCH (a:N {id: 0})-[:E*14..14]->(b)-[:E*14..14]->(c)-[:E*14..14]->(d) RETURN count(*)"),
        "does not fit"));
    // Rows of walks are repeated by their multiplicity when they are returned or reach an aggregate
    // that cannot weigh them. A saturated multiplicity used to wrap that scan (bad repeat, or about
    // 2^63 / chunk rows iterations).
    const std::string many = "MATCH (a:N {id: 0})-[:E*1..30]->(b) ";
    EXPECT_TRUE(has(err(many + "RETURN b.id"), "does not fit"));
    // KERN-E10: with a LIMIT the search stops at level 2 (25 walks), before any count saturates.
    EXPECT_EQ(q(many + "RETURN b.id LIMIT 10"), "1\n2\n3\n4\n5\n0\n0\n0\n0\n0");
    EXPECT_TRUE(has(err(many + "RETURN b.id, sum(1.5), count(*)"), "does not fit"));
    // Every group fits though the total (5^28) does not: exact counts, no error.
    EXPECT_EQ(q("MATCH (a:N {id: 0})-[:E*28..28]->(b) WITH b.id AS b, count(*) AS c RETURN b, c ORDER BY b"),
        "0|6208817164103190105\n1|6208817164103190104\n2|6208817164103190104\n3|6208817164103190104\n"
        "4|6208817164103190104\n5|6208817164103190104");
}

// ---------------------------------------------------------------------------------- G-8

TEST_F(SecMem, WriteLockWaitsHonourTheTimeout) {
    q("CREATE NODE TABLE N(id INT64, PRIMARY KEY(id))");
    Connection other(db.get());
    ASSERT_TRUE(other.query("BEGIN TRANSACTION")->isSuccess());
    ASSERT_TRUE(other.query("CREATE (:N {id: 1})")->isSuccess());
    // The setting makes a writer wait up to a minute for the other one; the statement's own timeout
    // (700 ms) must end the wait.
    q("CALL debug_enable_multi_writes = true");
    conn->setQueryTimeout(700);
    const auto start = std::chrono::steady_clock::now();
    auto r = conn->query("CREATE (:N {id: 2})");
    const double waited = std::chrono::duration<double>(std::chrono::steady_clock::now() - start).count();
    EXPECT_FALSE(r->isSuccess());
    EXPECT_LT(waited, 20.0) << r->getErrorMessage();
    ASSERT_TRUE(other.query("ROLLBACK")->isSuccess());
    conn->setQueryTimeout(0);
    EXPECT_EQ(q("CREATE (:N {id: 2}) RETURN 1"), "1");
}

// ---------------------------------------------------------------------------------- G-10

TEST_F(SecMem, ExportedBuffersHoldZerosUnderNulls) {
    q("CREATE NODE TABLE T(id INT64, maybe INT64, PRIMARY KEY(id))");
    q("UNWIND range(1, 300000) AS i CREATE (:T {id: i, maybe: CASE WHEN i % 3 = 0 THEN i ELSE NULL END})");
    // Another query leaves a recognisable pattern in the pool.
    q("UNWIND range(1, 3000000) AS x WITH x + 6828060217188352000 AS s RETURN max(s)");
    auto r = conn->query("MATCH (n:T) RETURN n.maybe + 1 AS c, CASE WHEN n.id % 2 = 0 THEN {a: n.id} ELSE NULL END AS s");
    ASSERT_TRUE(r->isSuccess()) << r->getErrorMessage();
    auto table = r->releaseDeviceTable();
    ASSERT_TRUE(table);
    auto stale = [&](cudf::column_view values, cudf::column_view mask) {
        const auto n = static_cast<size_t>(values.size());
        std::vector<int64_t> host(n);
        std::vector<cudf::bitmask_type> bits((n + 31) / 32);
        gpu::stream().sync();
        cudaMemcpy(host.data(), values.data<int64_t>(), n * 8, cudaMemcpyDeviceToHost);
        cudaMemcpy(bits.data(), mask.null_mask(), bits.size() * 4, cudaMemcpyDeviceToHost);
        size_t nulls = 0, nonZero = 0;
        for (size_t i = 0; i < n; i++) {
            if (!((bits[i / 32] >> (i % 32)) & 1u)) {
                nulls++;
                nonZero += host[i] != 0;
            }
        }
        EXPECT_GT(nulls, 0u);
        return nonZero;
    };
    const auto c = table->view().column(0);
    ASSERT_EQ(c.null_count(), 200000);
    EXPECT_EQ(stale(c, c), 0u);
    const auto s = table->view().column(1);
    ASSERT_EQ(s.null_count(), 150000);
    EXPECT_EQ(stale(s.child(0), s), 0u); // a field under a NULL struct
}

} // namespace
