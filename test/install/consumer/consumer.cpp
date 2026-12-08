// Uses the installed headers and library the way a program does, GPU result handed to cuDF included.
#include <cstdio>
#include <cstring>

#include <cudf/table/table.hpp>

#include "creekdb/diagnostics.h"
#include "creekdb/creekdb.h"
#include "creekdb/creekdb_c.h"
#include "creekdb/version.h"

#if CREEKDB_VERSION_NUMBER < CREEKDB_MAKE_VERSION(0, 1, 0)
#error "the version macros do not work"
#endif

int main() {
    if (std::strcmp(creekdb::libraryVersion(), CREEKDB_VERSION) != 0) {
        std::fprintf(stderr, "compiled against %s, runs on %s\n", CREEKDB_VERSION, creekdb::libraryVersion());
        return 1;
    }
    creekdb::setLogLevel(creekdb::LogLevel::Warn);
    creekdb::SystemConfig config;
    config.gpuMemoryLimit = uint64_t{1} << 30;
    creekdb::Database db(":memory:", config);
    creekdb::Connection conn(&db);
    conn.query("CREATE NODE TABLE T(id INT64 PRIMARY KEY, name STRING)");
    conn.query("CREATE (:T {id: 1, name: 'one'}); CREATE (:T {id: 2, name: 'two'})");
    auto statement = conn.prepare("MATCH (t:T) WHERE t.id = $id RETURN t.name");
    auto result = conn.execute(statement.get(), {{"id", creekdb::Value(int64_t{2})}});
    if (!result->isSuccess() || result->toString() != "two") {
        std::fprintf(stderr, "wrong result: %s %s\n", result->getErrorMessage().c_str(), result->toString().c_str());
        return 1;
    }
    auto future = conn.queryAsync("MATCH (t:T) RETURN t.id ORDER BY t.id");
    auto table = future.get()->releaseDeviceTable();
    if (!table || table->num_rows() != 2 || table->num_columns() != 1) {
        std::fprintf(stderr, "wrong device table\n");
        return 1;
    }
    creekdb::ConnectionPool pool(&db, 2);
    if (pool.queryAsync("RETURN 7").get()->toString() != "7") {
        std::fprintf(stderr, "wrong result from the pool\n");
        return 1;
    }
    std::printf("consumer_cpp ok, creekdb %s\n", creekdb::libraryVersion());
    return 0;
}
