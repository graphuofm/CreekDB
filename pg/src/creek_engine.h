/* creek_engine.h: the worker's interface to creekdb (see creek_engine.c). Worker process only. */
#ifndef CREEK_ENGINE_H
#define CREEK_ENGINE_H

#include "postgres.h"

#include "lib/stringinfo.h"
#include "utils/jsonb.h"

/* Types and the Arrow C data interface only: no symbol of libcreekdb is linked. */
#define CREEKDB_C_API_IMPLEMENTATION /* skip the inline helper that would reference the library */
#include "creekdb/creekdb_c.h"

typedef struct CreekGraphDb CreekGraphDb;
typedef struct CreekCursor CreekCursor;
typedef struct CreekStatement CreekStatement;

/* Errors come back as palloc'd strings in *error. */
extern bool creek_engine_load(const char *path, char **error);
extern const char *creek_engine_version(void);
extern bool creek_engine_error_is_fatal(const char *message);
extern void creek_engine_enter(void);
extern void creek_engine_leave(void);
extern void creek_engine_reset_after_error(void);

extern CreekGraphDb *creek_engine_open_graph(uint64 gpu_bytes, uint64 host_bytes, int timeout_ms, char **error);
extern bool creek_engine_finish(CreekGraphDb *g, const char *projection, char **error);
extern void creek_engine_close_graph(CreekGraphDb *g);
extern bool creek_engine_exec(CreekGraphDb *g, const char *cypher, char **error);
extern bool creek_engine_register_arrow(CreekGraphDb *g, const char *name, const struct ArrowSchema *schema,
										const struct ArrowArray *array, char **error);
extern void creek_engine_unregister(CreekGraphDb *g, const char *name);

extern CreekCursor *creek_engine_query(CreekGraphDb *g, const char *cypher, int timeout_ms, char **error);
extern uint64 creek_engine_cursor_rows(CreekCursor *c);
/* Appends the next row as a JSON object; false at the end. A batch cursor's rows also give the index
 * of their parameter set in *q (the "q" column is not part of the object), set before the row is
 * built: after an ERROR building it, *q names the set whose row failed. */
extern bool creek_engine_next_json(CreekCursor *c, StringInfo out, int64 *q, char **error);
extern void creek_engine_cursor_close(CreekCursor *c);

/* Parameters ($name) and cross-request batches: prepare once, add each request's parameters (a jsonb
 * object) as a set, execute once. creek_engine_params with s == NULL only checks the parameters and
 * appends their signature; requests with the same graph, query and signature can share a batch. */
extern CreekStatement *creek_engine_prepare(CreekGraphDb *g, const char *cypher, char **error);
extern bool creek_engine_params(CreekStatement *s, Jsonb *params, bool as_set, StringInfo sig, char **error);
extern CreekCursor *creek_engine_execute(CreekStatement *s, int timeout_ms, char ***set_errors, char **error);
extern void creek_engine_statement_close(CreekStatement *s);

#endif
