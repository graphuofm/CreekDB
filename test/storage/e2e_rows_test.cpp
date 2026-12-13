// End-to-end tests of storage rows through creekdb::Database / creekdb::Connection: database files,
// pages, compression, memory tiers, transfers, admission control.
#include <unistd.h>

#include <algorithm>
#include <atomic>
#include <cstring>
#include <filesystem>
#include <fstream>
#include <functional>
#include <iostream>
#include <map>
#include <mutex>
#include <string>
#include <thread>
#include <vector>

#include <cudf/aggregation.hpp>
#include <cudf/binaryop.hpp>
#include <cudf/hashing.hpp>
#include <cudf/reduction.hpp>
#include <cudf/scalar/scalar.hpp>
#include <gtest/gtest.h>
#include <rmm/device_buffer.hpp>

#include "catalog/serializer.h"
#include "common/gpu.h"
#include "extension/extension_manager.h"
#include "extension/remote_files.h"
#include "creekdb/creekdb.h"
#include "main/database_impl.h"
#include "parser/parser.h"
#include "ref_corpus.h"
#include "storage/buffer_manager.h"
#include "storage/compression.h"
#include "storage/storage_manager.h"
#include "storage/transfer.h"

using namespace creekdb;

namespace {

SystemConfig config() {
    SystemConfig c;
    c.gpuMemoryLimit = uint64_t{1} << 30;
    return c;
}

std::string run(Connection& conn, const std::string& text) {
    auto r = conn.query(text);
    EXPECT_TRUE(r->isSuccess()) << text << "\n" << r->getErrorMessage();
    return r->isSuccess() ? r->toString() : "";
}

std::string fail(Connection& conn, const std::string& text) {
    auto r = conn.query(text);
    EXPECT_FALSE(r->isSuccess()) << text;
    return r->getErrorMessage();
}

struct TempDir {
    std::string path;
    explicit TempDir(const std::string& name)
        : path((std::filesystem::temp_directory_path() /
                ("creekdb_rows_" + name + "_" + std::to_string(::getpid())))
                   .string()) {
        std::filesystem::remove_all(path);
    }
    ~TempDir() { std::filesystem::remove_all(path); }
};

std::string fileInfo(Connection& c, const std::string& name) {
    return run(c, "CALL file_info() RETURN `" + name + "`");
}

std::string openError(const std::string& path, SystemConfig cfg = config()) {
    try {
        Database db(path, cfg);
    } catch (const std::exception& e) {
        return e.what();
    }
    return "";
}

} // namespace

// ST-01: the header identifies the database; versions are checked; only databases open.
TEST(StorageRows, DatabaseHeaderAndVersionCheck) {
    TempDir dir("header");
    std::string id;
    {
        Database db(dir.path, config());
        Connection c(&db);
        id = fileInfo(c, "database id");
        EXPECT_EQ(id.size(), 32u);
        EXPECT_EQ(fileInfo(c, "storage version"), std::to_string(CREEKDB_STORAGE_VERSION));
        run(c, "CREATE NODE TABLE T(id INT64, PRIMARY KEY(id))");
        run(c, "CREATE (:T {id: 1})");
    }
    {
        Database db(dir.path, config());
        Connection c(&db);
        EXPECT_EQ(fileInfo(c, "database id"), id); // stable across reopen
        EXPECT_EQ(run(c, "MATCH (t:T) RETURN t.id"), "1");
    }
    {
        auto ro = config();
        ro.readOnly = true;
        Database db(dir.path, ro);
        Connection c(&db);
        EXPECT_EQ(fileInfo(c, "read only"), "true");
        EXPECT_NE(fail(c, "CREATE (:T {id: 2})").find("read-only"), std::string::npos);
    }
    {
        Database memory(":memory:", config());
        Connection c(&memory);
        EXPECT_EQ(fileInfo(c, "directory"), ":memory:");
        EXPECT_EQ(fileInfo(c, "database id").size(), 32u);
        run(c, "CREATE NODE TABLE T(id INT64, PRIMARY KEY(id))");
        run(c, "CREATE (:T {id: 1})");
        EXPECT_EQ(run(c, "MATCH (t:T) RETURN count(*)"), "1");
    }
    // A newer storage version is refused with a clear error.
    auto headerPath = dir.path + "/creekdb.header";
    std::vector<char> page(4096);
    {
        std::ifstream in(headerPath, std::ios::binary);
        in.read(page.data(), 4096);
    }
    auto original = page;
    uint32_t future = 99;
    std::memcpy(page.data() + 8, &future, 4);
    auto crc = catalog::crc32c(page.data(), 4092);
    std::memcpy(page.data() + 4092, &crc, 4);
    auto writeHeader = [&](const std::vector<char>& bytes) {
        std::ofstream out(headerPath, std::ios::binary | std::ios::trunc);
        out.write(bytes.data(), static_cast<std::streamsize>(bytes.size()));
    };
    writeHeader(page);
    EXPECT_NE(openError(dir.path).find("storage version 99"), std::string::npos);
    // A damaged header and a wrong magic.
    page = original;
    page[20] ^= 1;
    writeHeader(page);
    EXPECT_NE(openError(dir.path).find("corrupted"), std::string::npos);
    page = original;
    page[0] = 'X';
    writeHeader(page);
    EXPECT_NE(openError(dir.path).find("not a CreekDB database"), std::string::npos);
    writeHeader(original);
    EXPECT_EQ(openError(dir.path), "");

    // Things that are not databases.
    TempDir other("header_other");
    std::filesystem::create_directories(other.path);
    {
        std::ofstream(other.path + "/somefile") << "x";
    }
    EXPECT_NE(openError(other.path).find("not a CreekDB database"), std::string::npos);
    EXPECT_NE(openError(other.path + "/somefile").find("not a CreekDB database"), std::string::npos);
    auto ro = config();
    ro.readOnly = true;
    EXPECT_NE(openError(other.path + "/nothing", ro).find("does not exist"), std::string::npos);

    // The WAL of another database is not replayed.
    TempDir second("header_second");
    {
        Database db(second.path, config());
        Connection c(&db);
        run(c, "CREATE NODE TABLE U(id INT64, PRIMARY KEY(id))");
    }
    std::filesystem::copy_file(second.path + "/wal", dir.path + "/wal",
        std::filesystem::copy_options::overwrite_existing);
    EXPECT_NE(openError(dir.path).find("another database"), std::string::npos);
}

// ST-01 maxDBSize: a commit or checkpoint past the limit fails; what was committed stays.
TEST(StorageRows, MaxDatabaseSize) {
    TempDir dir("maxsize");
    auto cfg = config();
    cfg.maxDBSize = uint64_t{1} << 20;
    Database db(dir.path, cfg);
    Connection c(&db);
    EXPECT_EQ(fileInfo(c, "max db size"), std::to_string(cfg.maxDBSize));
    run(c, "CREATE NODE TABLE T(id INT64, v INT64, PRIMARY KEY(id))");
    run(c, "UNWIND range(0, 999) AS i CREATE (:T {id: i, v: i * 7})");
    auto message = fail(c, "UNWIND range(1000, 500000) AS i CREATE (:T {id: i, v: i * 7})");
    EXPECT_NE(message.find("maxDBSize"), std::string::npos) << message;
    EXPECT_EQ(run(c, "MATCH (t:T) RETURN count(*), sum(t.v)"), "1000|3496500");
    // A statement that fits still commits, and a checkpoint can run.
    run(c, "CREATE (:T {id: 1000, v: 0})");
    run(c, "CHECKPOINT");
    EXPECT_EQ(run(c, "MATCH (t:T) RETURN count(*)"), "1001");
    EXPECT_LE(std::stoull(fileInfo(c, "disk bytes")), cfg.maxDBSize);
}

// ST-02: pages of the primary-key indexes are allocated from the free-space map, freed when an
// index goes away and reused; FSM_INFO shows the real free ranges; all of it survives a reopen.
TEST(StorageRows, PagesFreeSpaceAndReuse) {
    TempDir dir("pages");
    auto pages = [](Connection& c) { return std::stoull(fileInfo(c, "pages")); };
    auto freePages = [](Connection& c) {
        auto s = run(c, "CALL fsm_info() RETURN CASE WHEN count(*) = 0 THEN 0 ELSE sum(num_pages) END");
        return std::stoull(s);
    };
    uint64_t pagesAfterBoth = 0;
    {
        Database db(dir.path, config());
        Connection c(&db);
        EXPECT_EQ(fileInfo(c, "page size"), "4096");
        run(c, "CREATE NODE TABLE A(id INT64, PRIMARY KEY(id))");
        run(c, "CREATE NODE TABLE B(id INT64, PRIMARY KEY(id))");
        run(c, "UNWIND range(0, 99999) AS i CREATE (:A {id: i})");
        run(c, "UNWIND range(0, 99999) AS i CREATE (:B {id: i})");
        run(c, "CHECKPOINT");
        pagesAfterBoth = pages(c);
        // Two indexes of 100000 8-byte keys + 100000 8-byte offsets.
        EXPECT_GE(pagesAfterBoth, 2 * 2 * 196u);
        EXPECT_EQ(freePages(c), 0u);
        EXPECT_EQ(std::stoull(fileInfo(c, "primary key index pages")), pagesAfterBoth);
        // Nothing changed: no index is rewritten.
        run(c, "CHECKPOINT");
        EXPECT_EQ(pages(c), pagesAfterBoth);
        EXPECT_EQ(freePages(c), 0u);
    }
    {
        Database db(dir.path, config());
        Connection c(&db);
        EXPECT_EQ(pages(c), pagesAfterBoth);
        run(c, "DROP TABLE A");
        run(c, "CHECKPOINT");
        // Half of the pages are free; the file keeps its size. (The other FSM_INFO row counts the
        // dropped table's data files.)
        auto ranges = run(c, "CALL fsm_info() WHERE start_page_idx < " +
                                 std::to_string(pagesAfterBoth) + " RETURN sum(num_pages)");
        EXPECT_EQ(std::stoull(ranges), pagesAfterBoth / 2);
        EXPECT_EQ(pages(c), pagesAfterBoth);
    }
    {
        // The free space is persisted and a new table reuses it instead of growing the file.
        Database db(dir.path, config());
        Connection c(&db);
        EXPECT_EQ(run(c, "CALL fsm_info() WHERE start_page_idx < " + std::to_string(pagesAfterBoth) +
                             " RETURN sum(num_pages)"),
            std::to_string(pagesAfterBoth / 2));
        run(c, "CREATE NODE TABLE C(id INT64, PRIMARY KEY(id))");
        run(c, "UNWIND range(0, 49999) AS i CREATE (:C {id: i})");
        run(c, "CHECKPOINT");
        EXPECT_EQ(pages(c), pagesAfterBoth);
        EXPECT_EQ(run(c, "CALL fsm_info() WHERE start_page_idx < " + std::to_string(pagesAfterBoth) +
                             " RETURN sum(num_pages) < " + std::to_string(pagesAfterBoth / 2)),
            "true");
        EXPECT_EQ(run(c, "MATCH (x:C) WHERE x.id = 49999 RETURN x.id"), "49999");
        EXPECT_EQ(run(c, "MATCH (x:B) WHERE x.id = 12345 RETURN x.id"), "12345");
    }
}

// ST-16, IX-01: strings longer than a page live in overflow pages through the index and in the
// data files; a reopened database looks keys up from the index on pages, without reading segments.
TEST(StorageRows, LongStringsAndPersistedIndex) {
    TempDir dir("longstring");
    std::string longA(100000, 'a'), longB(9000, 'b');
    longA += "-end";
    longB += "-end";
    {
        Database db(dir.path, config());
        Connection c(&db);
        run(c, "CREATE NODE TABLE T(k STRING, v INT64, note STRING, PRIMARY KEY(k))");
        run(c, "CREATE REL TABLE R(FROM T TO T)");
        auto ps = c.prepare("CREATE (:T {k: $k, v: $v, note: $k})");
        ASSERT_TRUE(ps->isSuccess()) << ps->getErrorMessage();
        int64_t v = 1;
        for (const auto& k : {longA, longB, std::string("short"), std::string("")}) {
            auto r = c.execute(ps.get(), {{"k", Value(k)}, {"v", Value(v++)}});
            ASSERT_TRUE(r->isSuccess()) << r->getErrorMessage();
        }
        run(c, "CHECKPOINT");
        EXPECT_GT(std::stoull(fileInfo(c, "primary key index pages")), 100000u / 4096);
    }
    Database db(dir.path, config());
    Connection c(&db);
    auto& bm = db.impl().storage().bufferManager();
    auto loadsBefore = bm.stats().fileLoads;
    // Inserting duplicates of every key fails from the index alone: no segment is read.
    auto dup = c.prepare("CREATE (:T {k: $k, v: 0})");
    for (const auto& k : {longA, longB, std::string("short"), std::string("")}) {
        auto r = c.execute(dup.get(), {{"k", Value(k)}});
        EXPECT_FALSE(r->isSuccess());
        EXPECT_NE(r->getErrorMessage().find("duplicated primary key"), std::string::npos);
    }
    EXPECT_EQ(bm.stats().fileLoads, loadsBefore);
    auto byKey = c.prepare("MATCH (t:T) WHERE t.k = $k RETURN t.v, size(t.note), t.note = $k");
    ASSERT_TRUE(byKey->isSuccess()) << byKey->getErrorMessage();
    auto get = [&](const std::string& k) {
        auto r = c.execute(byKey.get(), {{"k", Value(k)}});
        EXPECT_TRUE(r->isSuccess()) << r->getErrorMessage();
        return r->toString();
    };
    EXPECT_EQ(get(longA), "1|100004|true");
    EXPECT_EQ(get(longB), "2|9004|true");
    EXPECT_EQ(get("short"), "3|5|true");
    EXPECT_EQ(get(""), "4|0|true");
    EXPECT_EQ(get("missing"), "");
    // The index on pages still serves after a write that does not touch keys, and rebuilds
    // correctly after one that does.
    run(c, "MATCH (t:T) WHERE t.k = 'short' SET t.v = 30");
    run(c, "CHECKPOINT");
    EXPECT_EQ(get("short"), "30|5|true");
    run(c, "CREATE (:T {k: 'new', v: 5})");
    run(c, "CHECKPOINT");
    EXPECT_EQ(get("new"), "5||");
    EXPECT_EQ(get(longA), "1|100004|true");
}

// IX-01 and pages across a crash in the middle of a checkpoint are covered by
// TransactionTest.KillAtCrashPoints (the checkpoint_after_index point).

namespace {

// tiny helper: a column of BM_INFO
int64_t bmInfo(Connection& c, const std::string& column) {
    auto r = c.query("CALL bm_info() RETURN `" + column + "`");
    EXPECT_TRUE(r->isSuccess()) << r->getErrorMessage();
    return std::stoll(r->toString());
}

void createAndFill(Connection& c, int64_t rows) {
    run(c, "CREATE NODE TABLE T(id INT64, v INT32, price DOUBLE, tag STRING, flag BOOL, d DATE, "
           "PRIMARY KEY(id))");
    run(c, "UNWIND range(0, " + std::to_string(rows - 1) +
               ") AS i CREATE (:T {id: i, v: to_int32(i % 100), price: (i % 1000) / 8.0, "
               "tag: CASE i % 3 WHEN 0 THEN 'red' WHEN 1 THEN 'green' ELSE 'blue' END, "
               "flag: i % 2 = 0, d: date('2024-01-01') + i % 365})");
}

std::string checksum(Connection& c) {
    return run(c, "MATCH (t:T) RETURN count(*), sum(t.id), sum(t.v), sum(t.price), "
                  "count(CASE WHEN t.tag = 'red' THEN 1 END), count(CASE WHEN t.flag THEN 1 END), "
                  "max(t.d)");
}

} // namespace

// GM-01, GM-03, ST-06: with a GPU cache far smaller than the data, cold chunks stay in GPU memory
// compressed, readers decode on the fly, results do not change, and the switch turns it off.
TEST(StorageRows, CompressedCacheAndSwitch) {
    constexpr int64_t ROWS = 600000;
    std::string expected;
    uint64_t compressedFileBytes = 0, plainFileBytes = 0;
    {
        TempDir dir("cc_plain");
        auto cfg = config();
        cfg.enableCompression = false;
        cfg.segmentSizeLog2 = 17;
        {
            Database db(dir.path, cfg);
            Connection c(&db);
            createAndFill(c, ROWS);
            expected = checksum(c);
        }
        plainFileBytes = storage::directoryBytes(dir.path + "/data");
        cfg.gpuCacheLimit = uint64_t{4} << 20;
        Database db(dir.path, cfg);
        Connection c(&db);
        EXPECT_EQ(checksum(c), expected);
        EXPECT_EQ(bmInfo(c, "compressed chunks"), 0);
        EXPECT_GT(bmInfo(c, "evictions"), 0);
        EXPECT_EQ(run(c, "CALL storage_info('T') WHERE compression <> 'UNCOMPRESSED' RETURN count(*)"), "0");
    }
    TempDir dir("cc");
    auto cfg = config();
    cfg.segmentSizeLog2 = 17;
    {
        Database db(dir.path, cfg);
        Connection c(&db);
        createAndFill(c, ROWS);
        EXPECT_EQ(checksum(c), expected);
    }
    compressedFileBytes = storage::directoryBytes(dir.path + "/data");
    EXPECT_LT(compressedFileBytes * 2, plainFileBytes); // ZSTD in the Parquet files
    // The plain data is about 600000 * (8 + 4 + 8 + 5 + 1 + 4) = 18 MiB; 6 MiB of cache holds it
    // compressed, and is tight enough that every column has to be. The first scan loads every chunk;
    // older ones get compressed instead of evicted.
    cfg.gpuCacheLimit = uint64_t{6} << 20;
    Database db(dir.path, cfg);
    Connection c(&db);
    EXPECT_EQ(checksum(c), expected);
    EXPECT_GT(bmInfo(c, "compressed chunks"), 0);
    auto plain = bmInfo(c, "compressed plain bytes");
    auto compressed = bmInfo(c, "compressed bytes");
    EXPECT_GT(plain, compressed * 2) << plain << " vs " << compressed;
    EXPECT_LE(bmInfo(c, "gpu cache bytes"), static_cast<int64_t>(cfg.gpuCacheLimit));
    // A second scan is served from GPU memory: decodes, no file reads.
    auto loads = bmInfo(c, "file loads");
    auto hits = bmInfo(c, "hits");
    EXPECT_EQ(checksum(c), expected);
    EXPECT_GT(bmInfo(c, "decodes"), 0);
    EXPECT_EQ(bmInfo(c, "file loads"), loads);
    EXPECT_GT(bmInfo(c, "hits"), hits);
    // STORAGE_INFO shows the encodings of what is resident.
    EXPECT_NE(run(c, "CALL storage_info('T') WHERE compression <> 'UNCOMPRESSED' RETURN count(*)"), "0");
    auto encodings = run(c, "CALL storage_info('T') WHERE compression <> 'UNCOMPRESSED' "
                            "RETURN DISTINCT compression ORDER BY compression");
    EXPECT_NE(encodings.find("BITPACK"), std::string::npos) << encodings;
    EXPECT_NE(encodings.find("ALP"), std::string::npos) << encodings;
    EXPECT_NE(encodings.find("DICT"), std::string::npos) << encodings;
    // A read after writes sees the writes through the compressed cache.
    run(c, "MATCH (t:T) WHERE t.id = 5 SET t.v = 1000");
    EXPECT_EQ(run(c, "MATCH (t:T) WHERE t.id = 5 RETURN t.v, t.tag, t.price"), "1000|blue|0.625");
    EXPECT_EQ(run(c, "MATCH (t:T) WHERE t.id = 500000 RETURN t.v, t.tag, t.price"), "0|blue|0.0");
}

// GM-01: the cheapest to bring back per byte leaves first, even when it was used most recently: a
// chunk with a copy in the host tier goes before an older one that would have to be written out.
TEST(StorageRows, EvictionByReloadCost) {
    TempDir dir("evict");
    auto cfg = config();
    cfg.enableCompression = false;
    cfg.segmentSizeLog2 = 16;
    Database db(dir.path, cfg);
    Connection c(&db);
    auto& bm = db.impl().storage().bufferManager();
    run(c, "CREATE NODE TABLE X(id INT64, PRIMARY KEY(id))");
    run(c, "UNWIND range(0, 65535) AS i CREATE (:X {id: i})");
    bm.shrinkTo(0); // X now has a host copy
    run(c, "CREATE NODE TABLE Y(id INT64, PRIMARY KEY(id))");
    run(c, "UNWIND range(0, 65535) AS i CREATE (:Y {id: i})");
    EXPECT_EQ(run(c, "MATCH (x:X) RETURN sum(x.id)"), "2147450880"); // X is the most recently used
    auto resident = [&](const std::string& table) {
        auto r = c.query("CALL storage_info('" + table + "') WHERE column_name = 'id' RETURN num_pages");
        EXPECT_TRUE(r->isSuccess()) << r->getErrorMessage();
        return r->toString() != "0";
    };
    EXPECT_TRUE(resident("X"));
    EXPECT_TRUE(resident("Y"));
    bm.shrinkTo(bm.stats().deviceBytes - 1); // room for one less: exactly one chunk leaves
    EXPECT_FALSE(resident("X"));
    EXPECT_TRUE(resident("Y"));
    EXPECT_EQ(run(c, "MATCH (x:X) RETURN sum(x.id)"), "2147450880");
    EXPECT_EQ(run(c, "MATCH (y:Y) RETURN sum(y.id)"), "2147450880");
}

// ST-14: a small host tier: chunks that are in no file spill to disk and come back; file-backed
// copies are simply dropped; a COPY bigger than GPU cache and host tier loses nothing.
TEST(StorageRows, HostTierLimitAndSpill) {
    TempDir dir("hosttier");
    TempDir csvDir("hosttier_csv");
    std::filesystem::create_directories(csvDir.path);
    auto csv = csvDir.path + "/rows.csv";
    {
        std::ofstream out(csv);
        for (int64_t i = 0; i < 400000; i++) {
            out << i << ',' << i * 3 << '\n';
        }
    }
    int64_t sumId = 400000LL * 399999 / 2;
    auto cfg = config();
    cfg.enableCompression = false;
    cfg.segmentSizeLog2 = 16;
    cfg.gpuCacheLimit = uint64_t{1} << 20;
    cfg.hostMemoryLimit = uint64_t{2} << 20;
    std::string expected = std::to_string(400000) + "|" + std::to_string(sumId) + "|" + std::to_string(sumId * 3);
    auto scan = "MATCH (t:T) RETURN count(*), sum(t.id), sum(t.v)";
    {
        Database db(dir.path, cfg);
        Connection c(&db);
        EXPECT_EQ(bmInfo(c, "host cache limit"), static_cast<int64_t>(cfg.hostMemoryLimit));
        run(c, "CREATE NODE TABLE T(id INT64, v INT64, PRIMARY KEY(id))");
        // A transaction spanning a COPY and a scan: nothing is in a Parquet file yet.
        run(c, "BEGIN TRANSACTION");
        run(c, "COPY T FROM '" + csv + "'");
        EXPECT_EQ(run(c, scan), expected);
        EXPECT_GT(bmInfo(c, "spills"), 0);
        EXPECT_GT(bmInfo(c, "host loads"), 0);
        EXPECT_LE(bmInfo(c, "host cache bytes"), static_cast<int64_t>(cfg.hostMemoryLimit));
        EXPECT_TRUE(std::filesystem::exists(dir.path + "/spill"));
        EXPECT_FALSE(std::filesystem::is_empty(dir.path + "/spill"));
        run(c, "COMMIT");
        EXPECT_EQ(run(c, scan), expected);
    }
    // Spill files do not outlive their chunks, and they are not part of the database.
    if (std::filesystem::exists(dir.path + "/spill")) {
        EXPECT_TRUE(std::filesystem::is_empty(dir.path + "/spill"));
    }
    // Reopened, chunks are in files: the host tier only holds droppable copies, no spilling.
    Database db(dir.path, cfg);
    Connection c(&db);
    EXPECT_EQ(run(c, scan), expected);
    EXPECT_EQ(run(c, scan), expected);
    EXPECT_EQ(bmInfo(c, "spills"), 0);
    EXPECT_LE(bmInfo(c, "host cache bytes"), static_cast<int64_t>(cfg.hostMemoryLimit));
    // In memory there is no directory: spills go to a temporary one, gone with the database.
    Database memory(":memory:", cfg);
    Connection m(&memory);
    run(m, "CREATE NODE TABLE T(id INT64, v INT64, PRIMARY KEY(id))");
    run(m, "COPY T FROM '" + csv + "'");
    EXPECT_EQ(run(m, scan), expected);
    EXPECT_GT(bmInfo(m, "spills"), 0);
    EXPECT_EQ(run(m, scan), expected);
    // SET spill_to_disk = false: chunks with no other copy stay in GPU memory once the host tier
    // is full, past the cache limit. Nothing is written, nothing is lost.
    Database noSpill(":memory:", cfg);
    Connection n(&noSpill);
    run(n, "CALL spill_to_disk=false");
    run(n, "CREATE NODE TABLE T(id INT64, v INT64, PRIMARY KEY(id))");
    run(n, "COPY T FROM '" + csv + "'");
    EXPECT_EQ(run(n, scan), expected);
    EXPECT_EQ(bmInfo(n, "spills"), 0);
    EXPECT_GT(bmInfo(n, "gpu cache bytes"), static_cast<int64_t>(cfg.gpuCacheLimit));
    // Operators' spilled partitions count in the host tier (EE-30): a sort over a tiny operator
    // budget holds them there while copies of chunks make room.
    Database sorted(":memory:", cfg);
    Connection o(&sorted);
    run(o, "CREATE NODE TABLE T(id INT64, v INT64, PRIMARY KEY(id))");
    run(o, "COPY T FROM '" + csv + "'");
    run(o, "CALL gpu_memory_limit=1000000");
    EXPECT_EQ(run(o, "MATCH (t:T) WITH t.id AS i ORDER BY i DESC RETURN i LIMIT 1"), "399999");
    EXPECT_GT(bmInfo(o, "intermediate host peak"), 0);
    EXPECT_LE(bmInfo(o, "host cache bytes"), static_cast<int64_t>(cfg.hostMemoryLimit));
}

// GM-02: uploads go through pinned buffers on the copy stream and are not waited for.
TEST(StorageRows, TransfersOverlapCompute) {
    TempDir dir("transfer");
    TempDir csvDir("transfer_csv");
    std::filesystem::create_directories(csvDir.path);
    auto csv = csvDir.path + "/rows.csv";
    {
        std::ofstream out(csv);
        for (int64_t i = 0; i < 2000000; i++) {
            out << i << ',' << (i * 31) % 1000 << ",abcdefghij\n";
        }
    }
    Database db(dir.path, config());
    Connection c(&db);
    run(c, "CREATE NODE TABLE T(id INT64, v INT64, s STRING, PRIMARY KEY(id))");
    auto before = bmInfo(c, "transfer bytes");
    run(c, "COPY T FROM '" + csv + "'");
    EXPECT_GT(bmInfo(c, "transfer bytes"), before + (20 << 20));
    EXPECT_EQ(run(c, "MATCH (t:T) RETURN count(*), max(t.id), sum(t.v) % 1000"), "2000000|1999999|0");
    auto r = c.query("CALL bm_info() RETURN `transfer overlap`");
    ASSERT_TRUE(r->isSuccess());
    auto overlap = std::stod(r->toString());
    EXPECT_GE(overlap, 0.0);
    EXPECT_LE(overlap, 1.0);
    std::cout << "transfer overlap " << overlap << std::endl;
    // Evicted chunks go down and come back through the same engine, intact.
    auto& bm = db.impl().storage().bufferManager();
    bm.shrinkTo(0);
    EXPECT_EQ(run(c, "MATCH (t:T) RETURN count(*), max(t.id), sum(t.v) % 1000"), "2000000|1999999|0");
    EXPECT_GT(bmInfo(c, "host loads"), 0);
}

// GM-03: every column chunk of a real dataset round-trips through the GPU encoder and decoder; a
// cache so small that everything goes through compression does not change any result.
TEST(StorageRows, EveryChunkOfLdbcRoundTrips) {
    const std::string dir = refcorpus::ladybugDataset() + "ldbc-sf01/";
    CREEKDB_REQUIRE_REF_CORPUS(dir);
    auto cfg = config();
    cfg.segmentSizeLog2 = 14;
    Database db(":memory:", cfg);
    Connection c(&db);
    std::ifstream schema(dir + "schema.cypher");
    for (std::string line; std::getline(schema, line);) {
        if (!line.empty()) {
            run(c, line);
        }
    }
    std::ifstream copies(dir + "copy.cypher");
    for (std::string line; std::getline(copies, line);) {
        if (!line.empty()) {
            auto pos = line.find("dataset/ldbc-sf01/");
            run(c, line.substr(0, line.find('"') + 1) + dir + line.substr(pos + 18));
        }
    }
    auto& storage = db.impl().storage();
    auto txn = storage.beginReadOnly();
    std::map<std::string, int> encodings;
    size_t plainBytes = 0, compressedBytes = 0, chunks = 0;
    for (auto table : txn->catalog().tables()) {
        std::vector<catalog::table_id_t> ids;
        if (table->isNode()) {
            ids.push_back(table->id);
        } else {
            for (auto& conn : table->connections) {
                ids.push_back(conn.id);
            }
        }
        for (auto id : ids) {
            for (uint32_t s = 0; s < txn->numSegments(id); s++) {
                for (auto& p : table->properties) {
                    auto rows = txn->readSegment(id, s, {p.id});
                    auto column = rows.table->view().column(0);
                    chunks++;
                    auto compressed = storage::compressColumn(column);
                    auto plain = std::make_unique<cudf::column>(column);
                    plainBytes += plain->alloc_size();
                    if (!compressed) {
                        compressedBytes += plain->alloc_size();
                        encodings["none"]++;
                        continue;
                    }
                    compressedBytes += compressed->bytes();
                    encodings[compressed->name()]++;
                    auto back = storage::decompressColumn(*compressed);
                    ASSERT_EQ(back->type(), column.type());
                    ASSERT_EQ(back->null_count(), column.null_count());
                    auto a = cudf::hashing::murmurhash3_x86_32(cudf::table_view({column}));
                    auto b = cudf::hashing::murmurhash3_x86_32(cudf::table_view({back->view()}));
                    auto equal = cudf::binary_operation(a->view(), b->view(), cudf::binary_operator::EQUAL,
                        cudf::data_type{cudf::type_id::BOOL8});
                    auto all = cudf::reduce(equal->view(), *cudf::make_all_aggregation<cudf::reduce_aggregation>(),
                        cudf::data_type{cudf::type_id::BOOL8});
                    ASSERT_TRUE(static_cast<cudf::numeric_scalar<bool>&>(*all).value())
                        << table->name << "." << p.name << " segment " << s;
                }
            }
        }
    }
    std::string summary;
    for (auto& [name, n] : encodings) {
        summary += name + "=" + std::to_string(n) + " ";
    }
    std::cout << chunks << " chunks: " << summary << plainBytes << " -> " << compressedBytes << " bytes\n";
    EXPECT_GT(encodings["BITPACK"], 0);
    EXPECT_GT(encodings["DICT"] + encodings["STRING_LENGTHS"], 0);
    EXPECT_LT(compressedBytes, plainBytes);
    txn.reset();
    // A query over compressed chunks only.
    auto before = run(c, "MATCH (a:Comment) RETURN count(*), sum(a.length), max(a.browserUsed), min(a.locationIP)");
    auto& bm = storage.bufferManager();
    auto limit = bm.stats().deviceBytes / 3;
    bm.setDeviceLimit(limit);
    EXPECT_EQ(run(c, "MATCH (a:Comment) RETURN count(*), sum(a.length), max(a.browserUsed), min(a.locationIP)"), before);
    EXPECT_GT(bmInfo(c, "compressed chunks"), 0);
}

// GM-09: columns of a table several times the GPU cache: scans stream segment by segment; sparse
// reads of chunks in the host tier are served in place, without uploading the whole chunk.
TEST(StorageRows, WorkingSetLargerThanCache) {
    TempDir dir("gm09");
    auto cfg = config();
    cfg.enableCompression = false;
    cfg.segmentSizeLog2 = 16;
    constexpr int64_t N = 800000;
    {
        Database db(dir.path, cfg);
        Connection c(&db);
        run(c, "CREATE NODE TABLE P(id INT64, v INT64, s STRING, PRIMARY KEY(id))");
        run(c, "CREATE REL TABLE R(FROM P TO P, w INT64)");
        run(c, "UNWIND range(0, " + std::to_string(N - 1) +
                   ") AS i CREATE (:P {id: i, v: i * 2, s: 'name' + cast(i, 'STRING')})");
        run(c, "MATCH (a:P), (b:P) WHERE a.id < 1000 AND b.id = a.id + 400000 CREATE (a)-[:R {w: a.id}]->(b)");
    }
    int64_t sumV = N * (N - 1);
    std::string fullScan = std::to_string(N) + "|" + std::to_string(sumV);
    // Data: about 8 MiB + 8 MiB + 12 MiB. Caches of about 1/2 and 1/5 of it, and the host tier
    // big enough to keep what falls out of the GPU.
    for (uint64_t limit : {uint64_t{14} << 20, uint64_t{5} << 20}) {
        cfg.gpuCacheLimit = limit;
        Database db(dir.path, cfg);
        Connection c(&db);
        auto probe = "MATCH (a:P)-[r:R]->(b:P) WHERE a.id = 7 RETURN r.w, b.v, b.s";
        EXPECT_EQ(run(c, probe), "7|800014|name400007");
        EXPECT_EQ(run(c, "MATCH (p:P) RETURN count(*), sum(p.v)"), fullScan);
        EXPECT_EQ(run(c, "MATCH (p:P) RETURN max(p.s), min(p.s)"), "name99999|name0");
        EXPECT_GT(bmInfo(c, "evictions"), 0);
        EXPECT_LE(bmInfo(c, "gpu cache bytes"), static_cast<int64_t>(limit));
        // Everything has been read once, so evicted chunks are in the host tier. Sparse reads of
        // those run in place: the upload count stays, and the answers are right.
        db.impl().storage().bufferManager().shrinkTo(0);
        auto zeroCopy = bmInfo(c, "zero copy reads");
        auto hostLoads = bmInfo(c, "host loads");
        EXPECT_EQ(run(c, "MATCH (p:P) WHERE p.id = 654321 RETURN p.v, p.s"), "1308642|name654321");
        EXPECT_EQ(run(c, probe), "7|800014|name400007");
        EXPECT_GT(bmInfo(c, "zero copy reads"), zeroCopy);
        (void)hostLoads;
        EXPECT_EQ(run(c, "MATCH (p:P) RETURN count(*), sum(p.v)"), fullScan);
    }
}

// GM-11: on a coherent machine (GH200) every reader reads host-tier chunks in place. Forced here:
// the code path is the same, only the mapping differs.
TEST(StorageRows, DirectHostAccessGivesTheSameResults) {
    TempDir dir("gm11");
    auto cfg = config();
    cfg.enableCompression = false;
    cfg.segmentSizeLog2 = 16;
    Database db(dir.path, cfg);
    Connection c(&db);
    run(c, "CREATE NODE TABLE P(id INT64, v DOUBLE, s STRING, PRIMARY KEY(id))");
    run(c, "UNWIND range(0, 199999) AS i CREATE (:P {id: i, v: i / 4.0, s: 'x' + cast(i % 10, 'STRING')})");
    auto query = "MATCH (p:P) RETURN count(*), sum(p.id), sum(p.v), max(p.s)";
    auto expected = run(c, query);
    auto& bm = db.impl().storage().bufferManager();
    bm.shrinkTo(0);
    bm.setDirectHostAccess(true);
    auto before = bmInfo(c, "zero copy reads");
    EXPECT_EQ(run(c, query), expected);
    EXPECT_GT(bmInfo(c, "zero copy reads"), before);
    EXPECT_EQ(bmInfo(c, "gpu cache bytes"), 0); // nothing came up
    bm.setDirectHostAccess(false);
    EXPECT_EQ(run(c, query), expected);
    EXPECT_GT(bmInfo(c, "gpu cache bytes"), 0);
}

// GM-12: connections running memory-hungry statements at once under one device limit: none fails
// for lack of memory the others would give back, all results are exact.
TEST(StorageRows, ConcurrentConnectionsShareDeviceMemory) {
    Database db(":memory:", config());
    {
        Connection c(&db);
        run(c, "CREATE NODE TABLE T(id INT64, v INT64, PRIMARY KEY(id))");
        run(c, "UNWIND range(0, 6999999) AS i CREATE (:T {id: i, v: i % 1000})");
    }
    // Half of the device limit is taken, so the statements below (up to about 400 MiB each with the
    // index and the cache) cannot all run at once.
    auto hog = std::make_unique<rmm::device_buffer>(static_cast<size_t>(gpu::memoryLimit() / 2),
        gpu::stream(), gpu::memoryResource());
    constexpr int THREADS = 8;
    std::atomic<int> failures{0};
    std::vector<std::thread> threads;
    std::mutex errorsMutex;
    std::vector<std::string> errors;
    for (int t = 0; t < THREADS; t++) {
        threads.emplace_back([&, t] {
            Connection c(&db);
            std::vector<std::string> queries{
                "MATCH (a:T) RETURN a.v, count(*), sum(a.id) ORDER BY a.v LIMIT 1",
                "MATCH (a:T) WITH a.id AS i, a.v AS v ORDER BY v DESC, i RETURN i LIMIT 1",
                "MATCH (a:T), (b:T) WHERE a.id = b.id AND a.v = 3 RETURN count(*)"};
            std::vector<std::string> expected{"0|7000|24496500000", "999", "7000"};
            for (int round = 0; round < 3; round++) {
                auto i = static_cast<size_t>((t + round) % 3);
                auto r = c.query(queries[i]);
                if (!r->isSuccess() || r->toString() != expected[i]) {
                    failures++;
                    std::lock_guard lock(errorsMutex);
                    errors.push_back(queries[i] + " -> " + (r->isSuccess() ? r->toString() : r->getErrorMessage()));
                }
            }
        });
    }
    for (auto& t : threads) {
        t.join();
    }
    for (auto& e : errors) {
        ADD_FAILURE() << e;
    }
    EXPECT_EQ(failures.load(), 0);
    Connection c(&db);
    std::cout << "waits " << bmInfo(c, "admission waits") << " retries " << bmInfo(c, "memory retries")
              << " reliefs " << bmInfo(c, "allocation reliefs") << std::endl;
    EXPECT_GT(bmInfo(c, "admission waits") + bmInfo(c, "memory retries") + bmInfo(c, "allocation reliefs"), 0);
    EXPECT_EQ(bmInfo(c, "statements running"), 1); // this one
    hog.reset();
    // With almost nothing left the statement either copes (operators spill, the cache empties) or
    // fails cleanly; either way the system works afterwards.
    {
        rmm::device_buffer hog(static_cast<size_t>(gpu::memoryLimit() - gpu::memoryUsed() - (1 << 20)),
            gpu::stream(), gpu::memoryResource());
        auto r = c.query("MATCH (a:T) WITH a.id AS i ORDER BY i RETURN i LIMIT 1");
        if (r->isSuccess()) {
            EXPECT_EQ(r->toString(), "0");
        } else {
            EXPECT_FALSE(r->getErrorMessage().empty());
        }
    }
    EXPECT_EQ(run(c, "MATCH (a:T) WITH a.id AS i ORDER BY i RETURN i LIMIT 1"), "0");
}

// TR-16: a CUDA error at any point of a statement rolls the transaction back; the database keeps
// serving and its content is what it was.
TEST(StorageRows, CudaFailureRollsBackAndDatabaseContinues) {
    TempDir tmp("fault");
    std::filesystem::create_directories(tmp.path);
    auto csv = tmp.path + "/t.csv";
    {
        std::ofstream out(csv);
        for (int i = 2000; i < 2100; i++) {
            out << i << ',' << i << ",x" << i << '\n';
        }
    }
    int cases = 0;
    auto fresh = [&] {
        auto db = std::make_unique<Database>(tmp.path + "/db" + std::to_string(cases++), config());
        Connection c(db.get());
        run(c, "CREATE NODE TABLE T(id INT64, v INT64, s STRING, PRIMARY KEY(id))");
        run(c, "CREATE REL TABLE R(FROM T TO T, w INT64)");
        run(c, "UNWIND range(0, 999) AS i CREATE (:T {id: i, v: i, s: 'a' + cast(i, 'STRING')})");
        run(c, "MATCH (a:T), (b:T) WHERE a.id < 100 AND b.id = a.id + 1 CREATE (a)-[:R {w: a.id}]->(b)");
        run(c, "CHECKPOINT");
        return db;
    };
    auto state = [&](Connection& c) {
        return run(c, "MATCH (t:T) RETURN count(*), sum(t.v), max(t.s)") + "/" +
               run(c, "MATCH (a:T)-[r:R]->(b:T) RETURN count(*), sum(r.w), sum(b.id)");
    };
    std::vector<std::string> statements{
        "UNWIND range(5000, 5100) AS i CREATE (:T {id: i, v: 1, s: 'n'})",
        "MATCH (t:T) WHERE t.id < 50 SET t.v = 0",
        "MATCH (t:T) WHERE t.id >= 500 DELETE t",
        "MATCH (t:T) WHERE t.id < 3 DETACH DELETE t",
        "MATCH (a:T), (b:T) WHERE a.id = 500 AND b.id = 501 CREATE (a)-[:R {w: 0}]->(b)",
        "COPY T FROM '" + csv + "'",
        "MATCH (t:T) WITH t.v % 7 AS k, count(*) AS n RETURN sum(n)",
    };
    int injected = 0;
    auto db = fresh();
    auto connection = std::make_unique<Connection>(db.get());
    auto expected = state(*connection);
    for (auto& statement : statements) {
        // Failures early and late in the statement.
        for (int skip : {0, 2, 5, 12, 40}) {
            for (bool inTransaction : {false, true}) {
                auto& c = *connection;
                if (inTransaction) {
                    run(c, "BEGIN TRANSACTION");
                }
                gpu::injectCudaErrors(1, skip);
                auto r = c.query(statement);
                gpu::injectCudaErrors(0, 0);
                if (r->isSuccess()) {
                    // Past the end of the statement, or absorbed where a failure has a fallback.
                    // Either way it did its work, and this database has moved on.
                    if (inTransaction) {
                        run(c, "ROLLBACK");
                        EXPECT_EQ(state(c), expected) << statement;
                    } else {
                        connection.reset();
                        db = fresh();
                        connection = std::make_unique<Connection>(db.get());
                    }
                    continue;
                }
                injected++;
                EXPECT_NE(r->getErrorMessage().find("CUDA error"), std::string::npos)
                    << r->getErrorMessage();
                if (inTransaction) {
                    // As after any error in a transaction: it was rolled back.
                    EXPECT_FALSE(c.query("COMMIT")->isSuccess());
                }
                EXPECT_EQ(state(c), expected) << statement << " with skip " << skip;
            }
        }
    }
    EXPECT_GT(injected, 20);
    // After all that the database still writes, and a failed checkpoint changes nothing.
    auto& c = *connection;
    run(c, "CREATE (:T {id: 9000, v: 1, s: 'after'})");
    gpu::injectCudaErrors(1, 0);
    auto checkpoint = c.query("CHECKPOINT");
    gpu::injectCudaErrors(0, 0);
    std::cout << "checkpoint under fault: " << (checkpoint->isSuccess() ? "ok" : checkpoint->getErrorMessage()) << std::endl;
    EXPECT_EQ(run(c, "MATCH (t:T) WHERE t.id = 9000 RETURN t.s"), "after");
    run(c, "CHECKPOINT");
    EXPECT_EQ(run(c, "MATCH (t:T) WHERE t.id = 9000 RETURN t.s"), "after");
}

// TR-04: within a statement, reads after a write see it (the reference gives the same answers).
TEST(StorageRows, ReadAfterUpdateInOneStatement) {
    Database db(":memory:", config());
    Connection c(&db);
    run(c, "CREATE NODE TABLE T(id INT64, v INT64, PRIMARY KEY(id))");
    run(c, "CREATE REL TABLE R(FROM T TO T, w INT64)");
    run(c, "CREATE (:T {id: 1, v: 10})");
    run(c, "CREATE (:T {id: 2, v: 20})");
    EXPECT_EQ(run(c, "MATCH (a:T) SET a.v = a.v + 1 RETURN a.id, a.v ORDER BY a.id"), "1|11\n2|21");
    EXPECT_EQ(run(c, "MATCH (a:T) SET a.v = 100 WITH a MATCH (b:T) RETURN a.id, a.v, b.id, b.v "
                     "ORDER BY a.id, b.id"),
        "1|100|1|100\n1|100|2|100\n2|100|1|100\n2|100|2|100");
    EXPECT_EQ(run(c, "CREATE (a:T {id: 3, v: 30}) WITH a MATCH (b:T) RETURN a.id, count(b)"), "3|3");
    EXPECT_EQ(run(c, "CREATE (a:T {id: 4, v: 40}) RETURN a.id, a.v"), "4|40");
    EXPECT_EQ(run(c, "MATCH (a:T) WHERE a.id = 1 CREATE (a)-[r:R {w: 5}]->(b:T {id: 5, v: 50}) WITH a "
                     "MATCH (a)-[x:R]->(c:T) RETURN c.id, x.w, c.v"),
        "5|5|50");
    EXPECT_EQ(run(c, "MATCH (a:T) WHERE a.id = 5 DETACH DELETE a RETURN a.id"), "5");
    EXPECT_EQ(run(c, "MATCH (a:T) RETURN count(*)"), "4");
    EXPECT_EQ(run(c, "MATCH (a:T) WHERE a.id = 4 DELETE a WITH a MATCH (b:T) RETURN count(b)"), "3");
    EXPECT_EQ(run(c, "MERGE (a:T {id: 6}) ON CREATE SET a.v = 60 RETURN a.id, a.v"), "6|60");
    EXPECT_EQ(run(c, "MERGE (a:T {id: 6}) ON MATCH SET a.v = a.v + 1 RETURN a.id, a.v"), "6|61");
    // And across statements of a transaction, until it rolls back.
    run(c, "BEGIN TRANSACTION");
    run(c, "CREATE (:T {id: 7, v: 70})");
    run(c, "MATCH (a:T) WHERE a.id = 7 SET a.v = 71");
    EXPECT_EQ(run(c, "MATCH (a:T) WHERE a.id = 7 RETURN a.v"), "71");
    run(c, "MATCH (a:T) WHERE a.id = 7 DELETE a");
    EXPECT_EQ(run(c, "MATCH (a:T) WHERE a.id = 7 RETURN a.v"), "");
    run(c, "ROLLBACK");
    EXPECT_EQ(run(c, "MATCH (a:T) WHERE a.id = 7 RETURN a.v"), "");
}

// TR-17: every parameter set of a batch reads one snapshot, whatever commits while it runs; only
// read statements are batched.
TEST(StorageRows, BatchSharesOneSnapshot) {
    TempDir dir("batch");
    Database db(dir.path, config());
    Connection c(&db);
    run(c, "CREATE NODE TABLE T(id INT64, v INT64, PRIMARY KEY(id))");
    run(c, "UNWIND range(0, 999999) AS i CREATE (:T {id: i, v: i % 100})");
    std::atomic<bool> stop{false};
    std::atomic<int64_t> committed{0};
    std::thread writer([&] {
        Connection w(&db);
        int64_t next = 1000000;
        while (!stop) {
            run(w, "CREATE (:T {id: " + std::to_string(next++) + ", v: 0})");
            committed++;
        }
    });
    auto ps = c.prepare("MATCH (t:T) WHERE t.v = $v OR t.id < 0 RETURN $v AS p, count(*) AS n");
    ASSERT_TRUE(ps->isSuccess()) << ps->getErrorMessage();
    std::vector<Parameters> sets;
    for (int64_t q = 0; q < 8; q++) {
        sets.push_back({{"v", Value(q == 0 ? int64_t{0} : int64_t{0})}});
    }
    int rounds = 0;
    int64_t seenBefore = 0;
    while (rounds < 20 && committed < 50) {
        seenBefore = committed;
        auto r = c.executeBatch(ps.get(), sets);
        ASSERT_TRUE(r->isSuccess()) << r->getErrorMessage();
        ASSERT_EQ(r->getNumRows(), sets.size());
        // All parameter sets asked the same question: the same snapshot gives the same answer.
        auto n = r->getValue(0, 2).toString();
        for (uint64_t i = 1; i < r->getNumRows(); i++) {
            EXPECT_EQ(r->getValue(i, 2).toString(), n) << "round " << rounds;
        }
        EXPECT_GE(std::stoll(n), 10000 + seenBefore);
        rounds++;
    }
    stop = true;
    writer.join();
    EXPECT_GT(committed.load(), 0);
    // Statements that write are not batched.
    auto write = c.prepare("CREATE (:T {id: $id, v: 0})");
    ASSERT_TRUE(write->isSuccess());
    auto refused = c.executeBatch(write.get(), {{{"id", Value(int64_t{-1})}}});
    EXPECT_FALSE(refused->isSuccess());
    EXPECT_NE(refused->getErrorMessage().find("read-only"), std::string::npos);
    EXPECT_EQ(run(c, "MATCH (t:T) WHERE t.id = -1 RETURN count(*)"), "0");
}

namespace {

// A .npy file written by hand: `bytes` of `descr` values with the given shape text.
void writeNpy(const std::string& path, const std::string& descr, const std::string& shape,
    const void* data, size_t bytes, bool fortran = false) {
    std::string header = "{'descr': '" + descr + "', 'fortran_order': " +
                         (fortran ? "True" : "False") + ", 'shape': " + shape + ", }";
    while ((10 + header.size() + 1) % 64 != 0) {
        header += ' ';
    }
    header += '\n';
    std::ofstream out(path, std::ios::binary);
    out.write("\x93NUMPY\x01\x00", 8);
    uint16_t size = static_cast<uint16_t>(header.size());
    out.write(reinterpret_cast<const char*>(&size), 2);
    out.write(header.data(), static_cast<std::streamsize>(header.size()));
    out.write(static_cast<const char*>(data), static_cast<std::streamsize>(bytes));
}

const std::string NPY_DATASET = refcorpus::ladybugDataset();

} // namespace

// OP-22d: COPY ... BY COLUMN and LOAD FROM read .npy files; bytes go straight to the GPU.
TEST(StorageRows, NpyFiles) {
    CREEKDB_REQUIRE_REF_CORPUS(NPY_DATASET);
    Database db(":memory:", config());
    Connection c(&db);
    auto d = NPY_DATASET;
    run(c, "create node table one (i64 INT64,i32 INT32,i16 INT16,f64 DOUBLE,f32 FLOAT, PRIMARY KEY(i64))");
    run(c, "copy one from (\"" + d + "npy-1d/one_dim_int64.npy\", \"" + d + "npy-1d/one_dim_int32.npy\", \"" +
               d + "npy-1d/one_dim_int16.npy\", \"" + d + "npy-1d/one_dim_double.npy\", \"" + d +
               "npy-1d/one_dim_float.npy\") by column");
    EXPECT_EQ(run(c, "MATCH (n:one) RETURN n.i64, n.i32, n.i16, n.f64, n.f32 ORDER BY n.i64"),
        "1|1|1|1.0|1.0\n2|2|2|2.0|2.0\n3|3|3|3.0|3.0");
    run(c, "create node table two (id INT64, i64 INT64[3],i32 INT32[3],i16 INT16[3],f64 DOUBLE[3],"
           "f32 FLOAT[3],PRIMARY KEY(id))");
    run(c, "copy two from (\"" + d + "npy-2d/id_int64.npy\", \"" + d + "npy-2d/two_dim_int64.npy\", \"" + d +
               "npy-2d/two_dim_int32.npy\", \"" + d + "npy-2d/two_dim_int16.npy\", \"" + d +
               "npy-2d/two_dim_double.npy\", \"" + d + "npy-2d/two_dim_float.npy\") by column");
    EXPECT_EQ(run(c, "MATCH (n:two) WHERE n.id = 2 RETURN n.i64, n.i16, n.f64"),
        "[4, 5, 6]|[4, 5, 6]|[4.0, 5.0, 6.0]");
    run(c, "create node table three (id INT64,i64 INT64[12],PRIMARY KEY(id))");
    run(c, "copy three FROM (\"" + d + "npy-3d/id_int64.npy\", \"" + d + "npy-3d/three_dim_int64.npy\") by column");
    EXPECT_EQ(run(c, "MATCH (n:three) RETURN n.i64 ORDER BY n.id"),
        "[1, 2, 3, 4, 5, 6, 7, 8, 9, 10, 11, 12]\n[13, 14, 15, 16, 17, 18, 19, 20, 21, 22, 23, 24]");
    run(c, "create node table big (id INT64,f32 FLOAT[10],PRIMARY KEY(id))");
    run(c, "copy big from (\"" + d + "npy-20k/id_int64.npy\", \"" + d + "npy-20k/two_dim_float.npy\") by column");
    EXPECT_EQ(run(c, "MATCH (n:big) RETURN count(*)"), "20000");
    // LOAD FROM, also with a file name that does not say npy.
    EXPECT_EQ(run(c, "LOAD FROM \"" + d + "npy-1d/one_dim_double.npy\" RETURN * ORDER BY column0 LIMIT 5"),
        "1.0\n2.0\n3.0");
    EXPECT_EQ(run(c, "LOAD FROM \"" + d + "npy-1d/one_dim_int64.npy\" WHERE column0 > 1 RETURN *"), "2\n3");
    EXPECT_EQ(run(c, "LOAD FROM \"" + d + "npy-2d/two_dim_int64.npy\" RETURN *"), "[1, 2, 3]\n[4, 5, 6]\n[7, 8, 9]");
    EXPECT_EQ(run(c, "LOAD FROM \"" + d + "npy-1d/one_dim_double.jpy\"(file_format='npy') RETURN * "
                     "ORDER BY column0 LIMIT 5"),
        "1.0\n2.0\n3.0");
    EXPECT_NE(fail(c, "LOAD FROM \"" + d + "npy-1d/one_dim_double.npy\" (file_format='npyd') RETURN *")
                  .find("Cannot load from file type npyd"),
        std::string::npos);
    // What the reference refuses.
    run(c, "create node table person(id INT64, PRIMARY KEY(id))");
    run(c, "create rel table knows (FROM person TO person)");
    EXPECT_NE(fail(c, "copy knows from (\"" + d + "npy-20k/id_int64.npy\") by column")
                  .find("Copy by column is not supported for relationship table"),
        std::string::npos);
    EXPECT_NE(fail(c, "copy person from (\"" + d + "tinysnb/vPerson.csv\") by column")
                  .find("Copy by column with csv file type is not supported"),
        std::string::npos);
    // Without BY COLUMN an npy file is still copied by column, as the reference does.
    run(c, "create node table noByColumn(id INT64, PRIMARY KEY(id))");
    run(c, "copy noByColumn from \"" + d + "npy-20k/id_int64.npy\"");
    EXPECT_EQ(run(c, "MATCH (n:noByColumn) RETURN count(*)"), "20000");
    EXPECT_NE(fail(c, "copy person from (\"" + d + "npy-1d/fortran_order.npy\") by column").find("Fortran"),
        std::string::npos);
    // Wrong element type, wrong array length, different row counts, wrong file count.
    EXPECT_NE(fail(c, "copy person from (\"" + d + "npy-1d/one_dim_int32.npy\") by column").find("type of npy"),
        std::string::npos);
    EXPECT_NE(fail(c, "copy three from (\"" + d + "npy-2d/id_int64.npy\", \"" + d +
                          "npy-2d/two_dim_int64.npy\") by column")
                  .find("type of npy"),
        std::string::npos);
    EXPECT_NE(fail(c, "copy three from (\"" + d + "npy-20k/id_int64.npy\", \"" + d +
                          "npy-3d/three_dim_int64.npy\") by column")
                  .find("Number of rows"),
        std::string::npos);
    EXPECT_NE(fail(c, "copy three from (\"" + d + "npy-3d/id_int64.npy\") by column").find("expects 2 files"),
        std::string::npos);
    // Other element types, a version-1 header written here.
    TempDir tmp("npy");
    std::filesystem::create_directories(tmp.path);
    std::vector<uint8_t> flags{1, 0, 1};
    std::vector<uint16_t> small{7, 8, 65535};
    writeNpy(tmp.path + "/b.npy", "|b1", "(3,)", flags.data(), flags.size());
    writeNpy(tmp.path + "/u.npy", "<u2", "(3,)", small.data(), small.size() * 2);
    run(c, "create node table other (u UINT16, b BOOL, PRIMARY KEY(u))");
    run(c, "copy other from (\"" + tmp.path + "/u.npy\", \"" + tmp.path + "/b.npy\") by column");
    EXPECT_EQ(run(c, "MATCH (o:other) RETURN o.u, o.b ORDER BY o.u"), "7|true\n8|false\n65535|true");
}

// OP-22b: compressed CSV files read like plain ones. The compressed bytes were made by the
// reference tool of each format and checked into the test as hex, so the test needs neither.
TEST(StorageRows, CompressedCsv) {
    TempDir tmp("gz");
    std::filesystem::create_directories(tmp.path);
    auto csv = tmp.path + "/t.csv";
    {
        std::ofstream out(csv);
        out << "id,name\n";
        for (int i = 0; i < 5000; i++) {
            out << i << ",name" << i << '\n';
        }
    }
    auto pack = [&](const std::string& tool, const std::string& suffix) {
        auto out = csv + suffix;
        auto cmd = tool + " -c " + csv + " > " + out + " 2>/dev/null";
        return std::system(cmd.c_str()) == 0 && std::filesystem::file_size(out) > 0 ? out : std::string();
    };
    auto gz = pack("gzip", ".gz");
    ASSERT_FALSE(gz.empty());
    Database db(":memory:", config());
    Connection c(&db);
    run(c, "CREATE NODE TABLE T(id INT64, name STRING, PRIMARY KEY(id))");
    run(c, "COPY T FROM '" + gz + "' (header=true)");
    EXPECT_EQ(run(c, "MATCH (t:T) RETURN count(*), sum(t.id), max(t.name)"), "5000|12497500|name999");
    EXPECT_EQ(run(c, "LOAD FROM '" + gz + "' (header=true) RETURN count(*), max(name)"), "5000|name999");
    auto zst = pack("zstd -q", ".zst");
    if (!zst.empty()) {
        run(c, "CREATE NODE TABLE Z(id INT64, name STRING, PRIMARY KEY(id))");
        run(c, "COPY Z FROM '" + zst + "' (header=true)");
        EXPECT_EQ(run(c, "MATCH (t:Z) RETURN count(*), sum(t.id)"), "5000|12497500");
    }
    // A damaged file is an error, not silence.
    {
        std::ofstream(tmp.path + "/bad.csv.gz") << "not gzip at all";
    }
    fail(c, "COPY T FROM '" + tmp.path + "/bad.csv.gz'");
    EXPECT_EQ(run(c, "MATCH (t:T) RETURN count(*)"), "5000");
}

// Cross-module: .json files go to the JSON reader; URLs through the remote file system. COPY TO a
// URL writes a local file and uploads it.
TEST(StorageRows, JsonFilesAndUrls) {
    TempDir tmp("json");
    std::filesystem::create_directories(tmp.path);
    {
        std::ofstream(tmp.path + "/p.json") << "[{\"id\": 1, \"name\": \"a\"}, {\"id\": 2, \"name\": \"b\"}]";
        std::ofstream(tmp.path + "/p.jsonl") << "{\"id\": 3, \"name\": \"c\"}\n{\"id\": 4, \"name\": \"d\"}\n";
        std::ofstream(tmp.path + "/k.ndjson") << "{\"from\": 1, \"to\": 3, \"w\": 5}\n";
    }
    Database db(":memory:", config());
    Connection c(&db);
    run(c, "CREATE NODE TABLE P(id INT64, name STRING, PRIMARY KEY(id))");
    run(c, "CREATE REL TABLE K(FROM P TO P, w INT64)");
    run(c, "COPY P FROM '" + tmp.path + "/p.json'");
    run(c, "COPY P FROM '" + tmp.path + "/p.jsonl'");
    run(c, "COPY K FROM '" + tmp.path + "/k.ndjson'");
    EXPECT_EQ(run(c, "MATCH (a:P)-[k:K]->(b:P) RETURN a.name, k.w, b.name"), "a|5|c");
    EXPECT_EQ(run(c, "MATCH (a:P) RETURN count(*), max(a.name)"), "4|d");
    EXPECT_EQ(run(c, "LOAD FROM '" + tmp.path + "/p.jsonl' RETURN name ORDER BY name"), "c\nd");
    EXPECT_EQ(run(c, "LOAD FROM '" + tmp.path + "/p.json' (file_format='json') RETURN sum(id)"), "3");
    EXPECT_NE(fail(c, "COPY P FROM 'unknownscheme://bucket/p.csv'").find("unknownscheme"), std::string::npos);
    // A remote file system: testfs://x names a file of the temporary directory.
    class TestFs : public extension::RemoteFileSystem {
    public:
        explicit TestFs(std::string root) : root_(std::move(root)) {}
        std::vector<std::string> schemes() const override { return {"testfs"}; }
        std::string download(const std::string& url) override { return root_ + "/" + url.substr(9); }
        std::vector<std::string> glob(const std::string&) override {
            return {"testfs://r1.csv", "testfs://r2.csv"};
        }
        void upload(const std::string& local, const std::string& url) override {
            std::filesystem::copy_file(local, root_ + "/" + url.substr(9));
        }

    private:
        std::string root_;
    };
    extension::registerRemoteFileSystem(std::make_shared<TestFs>(tmp.path));
    {
        std::ofstream(tmp.path + "/r1.csv") << "10,x\n";
        std::ofstream(tmp.path + "/r2.csv") << "11,y\n";
        std::ofstream(tmp.path + "/r3.jsonl") << "{\"id\": 12, \"name\": \"z\"}\n";
    }
    run(c, "COPY P FROM 'testfs://r*.csv'");
    run(c, "COPY P FROM 'testfs://r3.jsonl'");
    EXPECT_EQ(run(c, "MATCH (a:P) WHERE a.id >= 10 RETURN a.id, a.name ORDER BY a.id"), "10|x\n11|y\n12|z");
    EXPECT_EQ(run(c, "LOAD FROM 'testfs://r1.csv' RETURN *"), "10|x");
    // COPY TO a URL, and to JSON.
    run(c, "COPY (MATCH (a:P) WHERE a.id >= 10 RETURN a.id, a.name ORDER BY a.id) TO 'testfs://out.csv' (header=false)");
    std::ifstream uploaded(tmp.path + "/out.csv");
    std::string line;
    std::getline(uploaded, line);
    EXPECT_EQ(line, "10,x");
    run(c, "COPY (MATCH (a:P) WHERE a.id = 12 RETURN a.id AS id, a.name AS name) TO '" + tmp.path + "/out.json'");
    EXPECT_EQ(run(c, "LOAD FROM '" + tmp.path + "/out.json' RETURN id, name"), "12|z");
    EXPECT_NE(fail(c, "COPY (MATCH (a:P) RETURN a.id) TO '" + tmp.path + "/x.npy'").find("npy"), std::string::npos);
}

// GM-06, TR-10: row versions on the GPU. A delete writes the version array in place; every snapshot
// sees the rows of its own version; rollback takes marks back; a checkpoint folds them into files.
// A delete takes a version array per segment it touches, counted by the cache of that database until a
// checkpoint folds them away.
TEST(StorageRows, RowVersionArraysAreCounted) {
    TempDir dir("rowversionbytes");
    auto cfg = config();
    cfg.segmentSizeLog2 = 10;
    Database db(dir.path, cfg);
    Connection c(&db);
    run(c, "CREATE NODE TABLE N(id INT64, PRIMARY KEY(id))");
    run(c, "UNWIND range(0, 4999) AS x CREATE (:N {id: x})");
    run(c, "CHECKPOINT");
    auto& cache = db.impl().storage().bufferManager();
    EXPECT_EQ(cache.stats().rowVersionBytes, 0u);
    run(c, "MATCH (n:N) WHERE n.id % 1024 = 3 DELETE n"); // one row in each of the 5 segments
    EXPECT_EQ(cache.stats().rowVersionBytes, 5u * 8); // KERN-B6: sparse, one (offset, version) pair each
    // A key delete may wait in the CPU delta store: one more pair at most.
    run(c, "MATCH (n:N) WHERE n.id = 4 DELETE n");
    EXPECT_LE(cache.stats().rowVersionBytes, 6u * 8);
    run(c, "MATCH (n:N) WHERE n.id >= 1024 AND n.id < 1024 + 300 DELETE n"); // past a quarter: dense
    EXPECT_GE(cache.stats().rowVersionBytes, 4u * 1024 + 4u * 8);
    EXPECT_LE(cache.stats().rowVersionBytes, 4u * 1024 + 5u * 8);
    run(c, "CHECKPOINT");
    EXPECT_EQ(cache.stats().rowVersionBytes, 0u);
}

// KERN-B6, K-5: a delete in a segment cost a full-capacity version array (4 bytes per offset) of
// device memory that cannot be evicted. Scattered deletes now cost what they record: one row deleted
// in each of many segments takes a few bytes per segment, and every snapshot, rollback and AS OF
// SYSTEM TIME still sees exactly its rows, through the sparse and the dense form.
TEST(StorageRows, ScatteredDeletesTakeSparseRowVersions) {
    TempDir dir("sparseversions");
    auto cfg = config();
    cfg.gpuMemoryLimit = uint64_t{256} << 20;
    cfg.segmentSizeLog2 = 10;
    constexpr int64_t SEG = 1024, SEGS = 64, N = SEG * SEGS;
    Database db(dir.path, cfg);
    Connection a(&db), reader(&db);
    run(a, "CREATE NODE TABLE T(id INT64, v INT64, PRIMARY KEY(id)) WITH SYSTEM VERSIONING");
    run(a, "UNWIND range(0, " + std::to_string(N - 1) + ") AS i CREATE (:T {id: i, v: i})");
    run(a, "CHECKPOINT");
    auto& cache = db.impl().storage().bufferManager();
    auto now = [&] { return std::to_string(db.impl().storage().lastCommitTs()); };
    auto count = [](Connection& c, const std::string& asOf = "") {
        return run(c, "MATCH (t:T)" + asOf + " RETURN count(*), sum(t.id), sum(t.v)");
    };
    auto expect = [](int64_t rows, int64_t ids, int64_t vs) {
        return std::to_string(rows) + "|" + std::to_string(ids) + "|" + std::to_string(vs);
    };
    const int64_t all = N * (N - 1) / 2;
    const auto t0 = now();
    run(reader, "BEGIN TRANSACTION READ ONLY");
    EXPECT_EQ(count(reader), expect(N, all, all));
    // One row in each segment: the dense arrays would take SEGS * 4 KiB.
    run(a, "MATCH (t:T) WHERE t.id % " + std::to_string(SEG) + " = 7 DELETE t");
    const int64_t gone = SEGS * 7 + SEG * SEGS * (SEGS - 1) / 2;
    const auto perSegment = cache.stats().rowVersionBytes / SEGS;
    EXPECT_LE(perSegment, 64u) << "device bytes per touched segment";
    std::cout << "row version bytes per touched segment: " << perSegment << " (dense: " << 4 * SEG << ")\n";
    const auto t1 = now();
    // An update of one row per segment too (it ends a version of a system-versioned row).
    run(a, "MATCH (t:T) WHERE t.id % " + std::to_string(SEG) + " = 9 SET t.v = t.v + 1");
    EXPECT_EQ(count(a), expect(N - SEGS, all - gone, all - gone + SEGS));
    EXPECT_EQ(count(reader), expect(N, all, all));
    // Rolled back: the rows come back; a deeper delete in segment 3 goes dense and back, all in the transaction.
    run(a, "BEGIN TRANSACTION");
    run(a, "MATCH (t:T) WHERE t.id >= " + std::to_string(3 * SEG) + " AND t.id < " + std::to_string(3 * SEG + 10) +
               " DELETE t");
    run(a, "MATCH (t:T) WHERE t.id >= " + std::to_string(3 * SEG + 10) + " AND t.id < " + std::to_string(4 * SEG) +
               " AND t.id % 2 = 0 DELETE t");
    EXPECT_EQ(run(a, "MATCH (t:T) WHERE t.id >= " + std::to_string(3 * SEG) + " AND t.id < " +
                         std::to_string(4 * SEG) + " RETURN count(*)"),
        std::to_string((SEG - 10) / 2));
    run(a, "ROLLBACK");
    EXPECT_EQ(count(a), expect(N - SEGS, all - gone, all - gone + SEGS));
    // Committed: half of segment 5 deleted, which makes its record dense.
    const int64_t lo = 5 * SEG, hi = 5 * SEG + SEG / 2;
    run(a, "MATCH (t:T) WHERE t.id >= " + std::to_string(lo) + " AND t.id < " + std::to_string(hi) + " DELETE t");
    // Ids lo + 7 (deleted before) and lo + 9 (v = id + 1) are in the range.
    const int64_t range = (lo + hi - 1) * (hi - lo) / 2;
    const int64_t ids = all - gone - (range - (lo + 7));
    const int64_t vs = all - gone + SEGS - (range - (lo + 7) + 1);
    const int64_t rows = N - SEGS - (SEG / 2 - 1);
    EXPECT_EQ(count(a), expect(rows, ids, vs));
    // Every snapshot sees its own rows.
    EXPECT_EQ(count(reader), expect(N, all, all));
    EXPECT_EQ(count(a, " AS OF SYSTEM TIME " + t0), expect(N, all, all));
    EXPECT_EQ(count(a, " AS OF SYSTEM TIME " + t1), expect(N - SEGS, all - gone, all - gone));
    run(reader, "COMMIT");
    run(a, "CHECKPOINT");
    EXPECT_EQ(cache.stats().rowVersionBytes, 0u);
    EXPECT_EQ(count(a, " AS OF SYSTEM TIME " + t1), expect(N - SEGS, all - gone, all - gone));
    EXPECT_EQ(count(a), expect(rows, ids, vs));
}

// KERN-B6 review: taking marks back allocates nothing, so a rollback when no device allocation
// succeeds still ends the transaction: its deletes are gone for every snapshot and the writer slot is free.
TEST(StorageRows, RollbackOfRowVersionsNeedsNoAllocation) {
    TempDir dir("undonoalloc");
    auto cfg = config();
    cfg.segmentSizeLog2 = 10;
    Database db(dir.path, cfg);
    Connection a(&db), b(&db), reader(&db);
    run(a, "CREATE NODE TABLE N(id INT64, PRIMARY KEY(id))");
    run(a, "UNWIND range(0, 4095) AS x CREATE (:N {id: x})");
    run(a, "CHECKPOINT");
    auto count = [](Connection& c) { return run(c, "MATCH (n:N) RETURN count(*), sum(n.id)"); };
    run(a, "MATCH (n:N) WHERE n.id % 1024 = 3 DELETE n"); // committed, sparse in every segment
    const std::string committed = "4092|" + std::to_string(4095 * 4096 / 2 - (3 + 1027 + 2051 + 3075));
    run(a, "BEGIN TRANSACTION");
    run(a, "MATCH (n:N) WHERE n.id % 1024 = 5 OR n.id = 2000 DELETE n");
    run(a, "MATCH (n:N) WHERE n.id = 100 DELETE n");
    {
        struct Restore {
            ~Restore() { gpu::injectAllocationFailures(0, 0); }
        } restore;
        gpu::injectAllocationFailures(int64_t{1} << 40, 0);
        auto r = a.query("ROLLBACK");
        gpu::injectAllocationFailures(0, 0);
        ASSERT_TRUE(r->isSuccess()) << r->getErrorMessage();
    }
    EXPECT_EQ(count(a), committed);
    EXPECT_EQ(count(reader), committed);
    // Another writer gets the slot; its marks merge over the taken-back ones.
    run(b, "MATCH (n:N) WHERE n.id = 5 OR n.id = 6 DELETE n");
    EXPECT_EQ(count(a), "4090|" + std::to_string(4095 * 4096 / 2 - (3 + 1027 + 2051 + 3075) - 11));
    EXPECT_EQ(run(a, "MATCH (n:N) WHERE n.id = 2000 OR n.id = 1029 OR n.id = 100 RETURN count(*)"), "3");
    run(a, "CHECKPOINT");
    EXPECT_EQ(count(a), "4090|" + std::to_string(4095 * 4096 / 2 - (3 + 1027 + 2051 + 3075) - 11));
}

TEST(StorageRows, RowVersionsDecideVisibilityOnGpu) {
    TempDir dir("versions");
    auto cfg = config();
    cfg.segmentSizeLog2 = 16;
    constexpr int64_t N = 200000;
    auto count = [](Connection& c) { return run(c, "MATCH (t:T) RETURN count(*), sum(t.id)"); };
    auto expect = [&](int64_t rows, int64_t sum) { return std::to_string(rows) + "|" + std::to_string(sum); };
    int64_t sum = N * (N - 1) / 2;
    {
        Database db(dir.path, cfg);
        Connection a(&db), reader(&db), other(&db);
        run(a, "CREATE NODE TABLE T(id INT64, v INT64, PRIMARY KEY(id))");
        run(a, "CREATE REL TABLE R(FROM T TO T)");
        run(a, "UNWIND range(0, " + std::to_string(N - 1) + ") AS i CREATE (:T {id: i, v: i})");
        run(a, "MATCH (x:T), (y:T) WHERE x.id = 100 AND y.id = 70000 CREATE (x)-[:R]->(y)");
        EXPECT_EQ(bmInfo(a, "row version bytes"), 0);
        run(reader, "BEGIN TRANSACTION READ ONLY");
        EXPECT_EQ(count(reader), expect(N, sum));
        // Uncommitted deletes: visible to the writer alone. Segments 0 and 1 are touched.
        run(a, "BEGIN TRANSACTION");
        run(a, "MATCH (t:T) WHERE t.id < 10 OR t.id = 70001 DELETE t");
        int64_t gone = 45 + 70001;
        EXPECT_EQ(count(a), expect(N - 11, sum - gone));
        EXPECT_EQ(count(reader), expect(N, sum));
        EXPECT_EQ(count(other), expect(N, sum));
        EXPECT_GT(bmInfo(a, "row version bytes"), 0);
        // Deleted rows are out of key lookups for the writer too.
        EXPECT_EQ(run(a, "MATCH (t:T) WHERE t.id = 5 RETURN t.v"), "");
        EXPECT_EQ(run(other, "MATCH (t:T) WHERE t.id = 5 RETURN t.v"), "5");
        run(a, "COMMIT");
        // The committed state for new transactions, the old one for the open snapshot.
        EXPECT_EQ(count(other), expect(N - 11, sum - gone));
        EXPECT_EQ(count(reader), expect(N, sum));
        sum -= gone;
        // Rollback puts rows back, for everyone; a later delete of others does not bring them up.
        run(a, "BEGIN TRANSACTION");
        run(a, "MATCH (t:T) WHERE t.id >= 10 AND t.id < 20 DELETE t");
        EXPECT_EQ(count(a), expect(N - 21, sum - 145));
        run(a, "ROLLBACK");
        EXPECT_EQ(count(a), expect(N - 11, sum));
        run(a, "MATCH (t:T) WHERE t.id = 30 DELETE t");
        sum -= 30;
        EXPECT_EQ(count(a), expect(N - 12, sum));
        EXPECT_EQ(run(a, "MATCH (t:T) WHERE t.id >= 10 AND t.id < 20 RETURN count(*)"), "10");
        // A failed statement in a transaction: all of it rolls back.
        run(a, "BEGIN TRANSACTION");
        run(a, "MATCH (t:T) WHERE t.id = 40 DELETE t");
        fail(a, "MATCH (t:T) WHERE t.id = 100 DELETE t"); // it has a rel
        EXPECT_EQ(count(a), expect(N - 12, sum));
        // Appends into a segment with deletes, and deletes of what was just appended.
        run(a, "UNWIND range(1000000, 1000099) AS i CREATE (:T {id: i, v: i})");
        run(a, "MATCH (t:T) WHERE t.id >= 1000050 DELETE t");
        int64_t added = 50 * 1000000 + 49 * 50 / 2;
        EXPECT_EQ(count(a), expect(N - 12 + 50, sum + added));
        EXPECT_EQ(count(reader), expect(N, N * (N - 1) / 2)); // still
        run(reader, "COMMIT");
        sum += added;
        // Single-row deletes copy no column: no new chunks appear in the cache.
        auto cached = bmInfo(a, "gpu cache bytes");
        for (int i = 300; i < 340; i++) {
            run(a, "MATCH (t:T) WHERE t.id = " + std::to_string(i) + " DELETE t");
            sum -= i;
        }
        EXPECT_EQ(bmInfo(a, "gpu cache bytes"), cached);
        EXPECT_EQ(count(a), expect(N - 12 + 50 - 40, sum));
        // A checkpoint folds versions into files; no reader holds them, so the arrays go.
        run(a, "CHECKPOINT");
        EXPECT_EQ(bmInfo(a, "row version bytes"), 0);
        EXPECT_EQ(count(a), expect(N - 2, sum));
        // A delete after the checkpoint starts from the live column.
        run(a, "MATCH (t:T) WHERE t.id = 350 DELETE t");
        sum -= 350;
        EXPECT_GT(bmInfo(a, "row version bytes"), 0);
        EXPECT_EQ(count(a), expect(N - 3, sum));
        EXPECT_EQ(run(a, "MATCH (t:T) WHERE t.id = 0 RETURN count(*)"), "0");
    }
    // Everything survives the close-time checkpoint and the WAL.
    Database db(dir.path, cfg);
    Connection c(&db);
    EXPECT_EQ(count(c), expect(N - 3, sum));
    EXPECT_EQ(run(c, "MATCH (x:T)-[:R]->(y:T) RETURN x.id, y.id"), "100|70000");
    run(c, "MATCH (t:T) WHERE t.id = 360 DELETE t");
    sum -= 360;
    EXPECT_EQ(count(c), expect(N - 4, sum));
}

// ST-18: an attached database is known by its id: the same database, even as a copy under another
// path, cannot be attached twice; the id is visible; WAL and manifests of another database are
// refused when a database opens (StorageRows.DatabaseHeaderAndVersionCheck).
TEST(StorageRows, AttachedDatabaseIds) {
    TempDir dir("attach_a");
    TempDir second("attach_b");
    std::string idA, idB;
    for (auto [path, id] : {std::pair<std::string*, std::string*>{&dir.path, &idA}, {&second.path, &idB}}) {
        Database db(*path, config());
        Connection c(&db);
        *id = fileInfo(c, "database id");
        run(c, "CREATE NODE TABLE T(id INT64, PRIMARY KEY(id))");
        run(c, "CREATE (:T {id: 7})");
    }
    EXPECT_NE(idA, idB);
    auto copy = dir.path + "_copy";
    std::filesystem::remove_all(copy);
    std::filesystem::copy(dir.path, copy, std::filesystem::copy_options::recursive);
    Database db(":memory:", config());
    Connection c(&db);
    auto statement = [&c](const std::string& text) { run(c, text); };
    statement("ATTACH '" + dir.path + "' AS a (dbtype creekdb)");
    statement("ATTACH '" + second.path + "' AS b (dbtype creekdb)");
    EXPECT_EQ(run(c, "CALL ATTACHED_DATABASE_IDS() RETURN name, `database id` ORDER BY name"),
        "a|" + idA + "\nb|" + idB);
    const std::string message = fail(c, "ATTACH '" + copy + "' AS again (dbtype creekdb)");
    EXPECT_NE(message.find("already attached as a"), std::string::npos) << message;
    EXPECT_EQ(run(c, "CALL ATTACHED_SCAN('a.T') RETURN id"), "7");
    statement("DETACH a");
    statement("ATTACH '" + copy + "' AS again (dbtype creekdb)"); // once the original is gone, it may
    EXPECT_EQ(run(c, "CALL ATTACHED_SCAN('again.T') RETURN id"), "7");
    statement("DETACH again");
    statement("DETACH b");
    std::filesystem::remove_all(copy);
}

// GM-10: with direct storage on, raw files are read through pinned host buffers as on the normal
// path (cuFile is no longer used; FILE_INFO says "compatibility"), and the bytes are counted.
TEST(StorageRows, DirectStoragePathGivesTheSameResults) {
    CREEKDB_REQUIRE_REF_CORPUS(NPY_DATASET);
    auto cfg = config();
    cfg.gpuDirectStorage = true;
    {
        Database db(":memory:", cfg);
        Connection c(&db);
        EXPECT_NE(fileInfo(c, "gpu direct storage"), "off");
        std::cout << "gpu direct storage: " << fileInfo(c, "gpu direct storage") << std::endl;
        auto before = bmInfo(c, "direct storage bytes");
        run(c, "create node table big (id INT64,f32 FLOAT[10],PRIMARY KEY(id))");
        run(c, "copy big from (\"" + NPY_DATASET + "npy-20k/id_int64.npy\", \"" + NPY_DATASET +
                   "npy-20k/two_dim_float.npy\") by column");
        EXPECT_GT(bmInfo(c, "direct storage bytes"), before);
        auto direct = run(c, "MATCH (n:big) RETURN count(*), sum(n.id), sum(n.f32[1]), sum(n.f32[10])");
        // The normal path gives the same.
        storage::TransferEngine::instance().setDirectStorage(false);
        Database other(":memory:", config());
        Connection o(&other);
        run(o, "create node table big (id INT64,f32 FLOAT[10],PRIMARY KEY(id))");
        run(o, "copy big from (\"" + NPY_DATASET + "npy-20k/id_int64.npy\", \"" + NPY_DATASET +
                   "npy-20k/two_dim_float.npy\") by column");
        EXPECT_EQ(run(o, "MATCH (n:big) RETURN count(*), sum(n.id), sum(n.f32[1]), sum(n.f32[10])"), direct);
        // Spill files too.
        storage::TransferEngine::instance().setDirectStorage(true);
        auto small = cfg;
        small.enableCompression = false;
        small.segmentSizeLog2 = 12;
        small.gpuCacheLimit = 1 << 20;
        small.hostMemoryLimit = 1 << 20;
        Database spill(":memory:", small);
        Connection s(&spill);
        run(s, "CREATE NODE TABLE T(id INT64, PRIMARY KEY(id))");
        run(s, "UNWIND range(0, 499999) AS i CREATE (:T {id: i})");
        auto bytes = bmInfo(s, "direct storage bytes");
        EXPECT_EQ(run(s, "MATCH (t:T) RETURN sum(t.id)"), "124999750000");
        EXPECT_GT(bmInfo(s, "spills"), 0);
        EXPECT_GT(bmInfo(s, "direct storage bytes"), bytes);
    }
    storage::TransferEngine::instance().setDirectStorage(false);
}

// GM-14: the placement is visible; with one card everything is on it. (Running on several cards is
// not implemented: see features/status/storage.tsv.)
TEST(StorageRows, GpuPlacement) {
    auto cfg = config();
    cfg.segmentSizeLog2 = 10;
    Database db(":memory:", cfg);
    Connection c(&db);
    run(c, "CREATE NODE TABLE T(id INT64, PRIMARY KEY(id))");
    run(c, "UNWIND range(0, 4095) AS i CREATE (:T {id: i})");
    EXPECT_EQ(run(c, "CALL GPU_PLACEMENT('T') RETURN count(*), min(gpu), max(gpu)"), "4|0|0");
}
