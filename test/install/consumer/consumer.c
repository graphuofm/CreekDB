/* A C99 program against the installed C API. */
#include <stdio.h>
#include <string.h>

#include "creekdb/creekdb_c.h"

int main(void) {
    creekdb_system_config config = creekdb_default_system_config();
    creekdb_database* db = NULL;
    creekdb_connection* conn = NULL;
    creekdb_query_result* result = NULL;
    char* text = NULL;
    char* error = NULL;
    int ok;

    if (strcmp(creekdb_get_version(), CREEKDB_VERSION) != 0) {
        fprintf(stderr, "compiled against %s, runs on %s\n", CREEKDB_VERSION, creekdb_get_version());
        return 1;
    }
    config.gpu_memory_limit = (uint64_t)1 << 30;
    if (creekdb_database_open(NULL, &config, &db, &error) != CREEKDB_SUCCESS) {
        fprintf(stderr, "%s\n", error);
        return 1;
    }
    if (creekdb_connection_open(db, &conn) != CREEKDB_SUCCESS ||
        creekdb_connection_query(conn, "UNWIND [20, 22] AS x RETURN sum(x) AS s", &result) != CREEKDB_SUCCESS) {
        fprintf(stderr, "%s\n", creekdb_get_last_error());
        return 1;
    }
    text = creekdb_query_result_to_string(result);
    ok = strcmp(text, "42") == 0;
    if (!ok) {
        fprintf(stderr, "wrong result: %s\n", text);
    }
    creekdb_free(text);
    creekdb_query_result_destroy(result);
    creekdb_connection_close(conn);
    creekdb_database_close(db);
    if (ok) {
        printf("consumer_c ok, creekdb %s\n", creekdb_get_version());
    }
    return ok ? 0 : 1;
}
