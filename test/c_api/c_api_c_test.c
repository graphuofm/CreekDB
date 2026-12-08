/* A plain C99 program using the C API: checks that creekdb_c.h is valid C (compiled with -pedantic
 * -Werror) and that a C caller can run the basic workflow. Exit status 0 = success. */
#include <stdio.h>
#include <string.h>

#include "creekdb/creekdb_c.h"

#define CHECK(cond)                                                                                \
    do {                                                                                           \
        if (!(cond)) {                                                                             \
            fprintf(stderr, "%s:%d: check failed: %s (%s)\n", __FILE__, __LINE__, #cond,         \
                creekdb_get_last_error());                                                            \
            return 1;                                                                              \
        }                                                                                          \
    } while (0)

static bool on_progress(const creekdb_query_progress* progress, void* user_data) {
    int* calls = (int*)user_data;
    (void)progress;
    ++*calls;
    return true;
}

static int run(creekdb_connection* conn, const char* text) {
    creekdb_query_result* result = NULL;
    const creekdb_state state = creekdb_connection_query(conn, text, &result);
    creekdb_query_result_destroy(result);
    return state == CREEKDB_SUCCESS;
}

int main(void) {
    creekdb_system_config config = creekdb_default_system_config();
    creekdb_database* db = NULL;
    creekdb_connection* conn = NULL;
    creekdb_prepared_statement* statement = NULL;
    creekdb_query_result* result = NULL;
    creekdb_flat_tuple* tuple = NULL;
    creekdb_value* value = NULL;
    char* text = NULL;
    int64_t number = 0;
    uint64_t rows = 0;
    uint64_t set = 0;
    int progress_calls = 0;
    creekdb_query_future* future = NULL;
    creekdb_connection_pool* pool = NULL;
    creekdb_connection* leased = NULL;

    config.gpu_memory_limit = (uint64_t)1 << 30;
    config.enable_checksums = true;
    CHECK(creekdb_database_open(":memory:", &config, &db, NULL) == CREEKDB_SUCCESS);
    CHECK(creekdb_connection_open(db, &conn) == CREEKDB_SUCCESS);
    CHECK(creekdb_connection_unregister_table(conn, "nothing registered") == CREEKDB_ERROR);
    CHECK(run(conn, "CREATE NODE TABLE T(id INT64 PRIMARY KEY, name STRING)"));
    CHECK(run(conn, "CREATE (:T {id: 1, name: 'one'}); CREATE (:T {id: 2, name: 'two'})"));

    CHECK(creekdb_connection_prepare(conn, "MATCH (t:T) WHERE t.id >= $min RETURN t.id, t.name ORDER BY t.id",
              &statement) == CREEKDB_SUCCESS);
    CHECK(creekdb_prepared_statement_bind_int64(statement, "min", 1) == CREEKDB_SUCCESS);
    CHECK(creekdb_connection_execute(conn, statement, &result) == CREEKDB_SUCCESS);
    CHECK(creekdb_query_result_get_num_columns(result) == 2);
    while (creekdb_query_result_has_next(result)) {
        CHECK(creekdb_query_result_get_next(result, &tuple) == CREEKDB_SUCCESS);
        CHECK(creekdb_flat_tuple_get_value(tuple, 0, &value) == CREEKDB_SUCCESS);
        CHECK(creekdb_value_get_int64(value, &number) == CREEKDB_SUCCESS);
        CHECK(number == (int64_t)rows + 1);
        creekdb_value_destroy(value);
        CHECK(creekdb_flat_tuple_get_value(tuple, 1, &value) == CREEKDB_SUCCESS);
        CHECK(creekdb_value_get_string(value, &text) == CREEKDB_SUCCESS);
        CHECK(strcmp(text, rows == 0 ? "one" : "two") == 0);
        creekdb_free(text);
        creekdb_value_destroy(value);
        creekdb_flat_tuple_destroy(tuple);
        ++rows;
    }
    CHECK(rows == 2);
    creekdb_query_result_destroy(result);
    creekdb_prepared_statement_destroy(statement);

    CHECK(creekdb_connection_query(conn, "RETURN undefined_variable", &result) == CREEKDB_ERROR);
    text = creekdb_query_result_get_error_message(result);
    CHECK(text != NULL && strlen(text) > 0);
    creekdb_free(text);
    creekdb_query_result_destroy(result);

    /* Which parameter sets of a batch failed. */
    CHECK(creekdb_connection_prepare(conn, "MATCH (t:T) WHERE t.id = $id RETURN t.id / $d AS x", &statement) == CREEKDB_SUCCESS);
    CHECK(creekdb_prepared_statement_bind_int64(statement, "id", 1) == CREEKDB_SUCCESS);
    CHECK(creekdb_prepared_statement_bind_int64(statement, "d", 1) == CREEKDB_SUCCESS);
    CHECK(creekdb_prepared_statement_add_batch(statement) == CREEKDB_SUCCESS);
    CHECK(creekdb_prepared_statement_bind_int64(statement, "id", 2) == CREEKDB_SUCCESS);
    CHECK(creekdb_prepared_statement_bind_int64(statement, "d", 0) == CREEKDB_SUCCESS);
    CHECK(creekdb_prepared_statement_add_batch(statement) == CREEKDB_SUCCESS);
    CHECK(creekdb_connection_execute_batch(conn, statement, &result) == CREEKDB_SUCCESS);
    CHECK(creekdb_query_result_get_num_rows(result) == 1);
    CHECK(creekdb_query_result_get_batch_error_count(result) == 1);
    CHECK(creekdb_query_result_get_batch_error(result, 0, &set, &text) == CREEKDB_SUCCESS);
    CHECK(set == 1 && strlen(text) > 0);
    creekdb_free(text);
    creekdb_query_result_destroy(result);
    creekdb_prepared_statement_destroy(statement);

    /* Async calls, a pool, the progress callback. */
    CHECK(creekdb_get_storage_version() == CREEKDB_STORAGE_VERSION);
    creekdb_connection_set_progress_callback(conn, on_progress, &progress_calls);
    CHECK(creekdb_connection_query_async(conn, "MATCH (t:T) RETURN count(*)", &future) == CREEKDB_SUCCESS);
    CHECK(creekdb_query_future_wait(future, UINT64_MAX));
    CHECK(creekdb_query_future_get(future, &result) == CREEKDB_SUCCESS);
    creekdb_query_future_destroy(future);
    text = creekdb_query_result_to_string(result);
    CHECK(strcmp(text, "2") == 0);
    creekdb_free(text);
    creekdb_query_result_destroy(result);
    CHECK(progress_calls > 0);
    creekdb_connection_set_progress_callback(conn, NULL, NULL);

    CHECK(creekdb_connection_pool_open(db, 2, &pool) == CREEKDB_SUCCESS);
    CHECK(creekdb_connection_pool_query_async(pool, "RETURN 42", &future) == CREEKDB_SUCCESS);
    CHECK(creekdb_query_future_get(future, &result) == CREEKDB_SUCCESS);
    creekdb_query_future_destroy(future);
    text = creekdb_query_result_to_string(result);
    CHECK(strcmp(text, "42") == 0);
    creekdb_free(text);
    creekdb_query_result_destroy(result);
    CHECK(creekdb_connection_pool_acquire(pool, 1000, &leased) == CREEKDB_SUCCESS);
    CHECK(run(leased, "RETURN 1"));
    creekdb_connection_close(leased);
    creekdb_connection_pool_close(pool);

    creekdb_connection_close(conn);
    creekdb_database_close(db);
    printf("ok\n");
    return 0;
}
