/*
 * creek_engine.c: the worker's door to creekdb. libcreekdb is dlopen'ed here, in the worker, after the
 * fork: creek.so has no link-time dependency on it, so the postmaster and the backends never map
 * CUDA, RMM or the engine (loading libcreekdb maps libcuda.so through libcublasLt's constructor; it
 * starts no thread and creates no context, but the postmaster should not carry it either).
 *
 * Only the C API (creekdb/creekdb_c.h) is used, through function pointers resolved with dlsym.
 *
 * Signals: the engine starts threads (CUDA, its own pools). PostgreSQL's signal handlers must run on
 * the worker's main thread, so every engine call runs with PostgreSQL's asynchronous signals blocked;
 * threads started inside inherit that mask and never take them. Pending signals arrive on the main
 * thread when the call returns.
 */
#include "creek_engine.h"
#include "creek.h"

#include <dlfcn.h>
#include <errno.h>
#include <math.h>
#include <pthread.h>
#include <signal.h>

#include "lib/stringinfo.h"
#include "miscadmin.h"
#include "utils/builtins.h"
#include "utils/json.h"
#include "utils/jsonb.h"
#include "utils/memutils.h"

#define CREEK_ENGINE_FUNCS(X) \
	X(creekdb_get_version) \
	X(creekdb_free) \
	X(creekdb_system_config_init) \
	X(creekdb_database_open) \
	X(creekdb_database_close) \
	X(creekdb_connection_open) \
	X(creekdb_connection_close) \
	X(creekdb_connection_query) \
	X(creekdb_connection_set_query_timeout) \
	X(creekdb_connection_set_restricted) \
	X(creekdb_connection_is_restricted) \
	X(creekdb_connection_register_arrow) \
	X(creekdb_connection_unregister_table) \
	X(creekdb_get_last_error) \
	X(creekdb_connection_prepare) \
	X(creekdb_prepared_statement_is_success) \
	X(creekdb_prepared_statement_get_error_message) \
	X(creekdb_prepared_statement_destroy) \
	X(creekdb_prepared_statement_bind_value) \
	X(creekdb_prepared_statement_add_batch) \
	X(creekdb_prepared_statement_clear_bindings) \
	X(creekdb_prepared_statement_clear_batch) \
	X(creekdb_connection_execute) \
	X(creekdb_connection_execute_batch) \
	X(creekdb_query_result_get_batch_error_count) \
	X(creekdb_query_result_get_batch_error) \
	X(creekdb_value_create_null) \
	X(creekdb_value_create_bool) \
	X(creekdb_value_create_int64) \
	X(creekdb_value_create_double) \
	X(creekdb_value_create_string) \
	X(creekdb_value_create_list) \
	X(creekdb_value_create_struct) \
	X(creekdb_query_result_is_success) \
	X(creekdb_query_result_get_error_message) \
	X(creekdb_query_result_get_num_columns) \
	X(creekdb_query_result_get_num_rows) \
	X(creekdb_query_result_get_column_name) \
	X(creekdb_query_result_has_next) \
	X(creekdb_query_result_get_next) \
	X(creekdb_query_result_has_next_query_result) \
	X(creekdb_query_result_destroy) \
	X(creekdb_flat_tuple_get_value) \
	X(creekdb_flat_tuple_destroy) \
	X(creekdb_value_is_null) \
	X(creekdb_value_get_type_id) \
	X(creekdb_value_get_bool) \
	X(creekdb_value_get_int8) \
	X(creekdb_value_get_int16) \
	X(creekdb_value_get_int32) \
	X(creekdb_value_get_int64) \
	X(creekdb_value_get_uint8) \
	X(creekdb_value_get_uint16) \
	X(creekdb_value_get_uint32) \
	X(creekdb_value_get_uint64) \
	X(creekdb_value_get_int128) \
	X(creekdb_value_get_uint128) \
	X(creekdb_int128_to_string) \
	X(creekdb_uint128_to_string) \
	X(creekdb_value_get_float) \
	X(creekdb_value_get_double) \
	X(creekdb_value_get_decimal_string) \
	X(creekdb_value_get_string) \
	X(creekdb_value_get_child_count) \
	X(creekdb_value_get_child) \
	X(creekdb_value_get_field_name) \
	X(creekdb_node_get_id) \
	X(creekdb_node_get_label) \
	X(creekdb_rel_get_id) \
	X(creekdb_rel_get_src_id) \
	X(creekdb_rel_get_dst_id) \
	X(creekdb_rel_get_label) \
	X(creekdb_graph_value_get_property_count) \
	X(creekdb_graph_value_get_property_name) \
	X(creekdb_graph_value_get_property_value) \
	X(creekdb_value_to_string) \
	X(creekdb_value_destroy)

#define CREEK_DECLARE(f) static __typeof__(f) *p_##f;
CREEK_ENGINE_FUNCS(CREEK_DECLARE)
#define G(f) (p_##f)

static void *engine_handle = NULL;

/* Two connections per graph: `loader` builds the tables (DDL, COPY from Arrow; only the worker's own
 * statements run on it), `conn` runs the Cypher of PostgreSQL roles and is restricted (engine
 * restricted mode: read-only queries over this database only, no files, extensions, ATTACH, settings). */
struct CreekGraphDb
{
	creekdb_database *db;
	creekdb_connection *loader;
	creekdb_connection *conn;
	int			timeout_ms;		/* the query timeout set on conn (creek.query_timeout_ms when last used) */
};

struct CreekCursor
{
	creekdb_query_result *result;
	uint64		ncols;
	char	  **names;
	bool		batch;			/* column 0 is "q", the index of the row's parameter set */
};

/* A statement prepared on a graph's query connection, with parameter sets added for a batch. */
struct CreekStatement
{
	CreekGraphDb *g;
	creekdb_prepared_statement *stmt;
	uint64		nsets;			/* sets added by creek_engine_params(..., as_set = true, ...) */
};

/* --- signals ------------------------------------------------------------------------------- */

static int	engine_depth = 0;
static sigset_t engine_saved_mask;

void
creek_engine_enter(void)
{
	if (engine_depth++ == 0)
	{
		sigset_t	block;

		sigfillset(&block);
		/* Synchronous faults must stay deliverable. */
		sigdelset(&block, SIGSEGV);
		sigdelset(&block, SIGBUS);
		sigdelset(&block, SIGFPE);
		sigdelset(&block, SIGILL);
		sigdelset(&block, SIGABRT);
		sigdelset(&block, SIGTRAP);
		pthread_sigmask(SIG_BLOCK, &block, &engine_saved_mask);
	}
}

void
creek_engine_leave(void)
{
	if (--engine_depth == 0)
		pthread_sigmask(SIG_SETMASK, &engine_saved_mask, NULL);
}

/* After an ERROR thrown between enter and leave (palloc, a row too large): the depth is back to 0 and
 * the mask is PostgreSQL's again, whatever depth the error left. */
void
creek_engine_reset_after_error(void)
{
	if (engine_depth > 0)
	{
		engine_depth = 0;
		pthread_sigmask(SIG_SETMASK, &engine_saved_mask, NULL);
	}
}

/* --- loading ------------------------------------------------------------------------------- */

/* Copies an engine string into palloc'd memory and frees it; the engine string is freed also when
 * the copy fails. */
static char *
take_engine_string(char *s)
{
	char	   *copy = NULL;

	if (!s)
		return pstrdup("");
	PG_TRY();
	{
		copy = pstrdup(s);
	}
	PG_FINALLY();
	{
		G(creekdb_free) (s);
	}
	PG_END_TRY();
	return copy;
}

/* A result row is capped (CREEK_MAX_ROW_BYTES): more could not travel as one jsonb anyway. */
static void
check_row_size(StringInfo out)
{
	if (out->len > CREEK_MAX_ROW_BYTES)
		ereport(ERROR, (errcode(ERRCODE_PROGRAM_LIMIT_EXCEEDED),
						errmsg("result row larger than %d MB", CREEK_MAX_ROW_BYTES / (1024 * 1024))));
}

bool
creek_engine_load(const char *path, char **error)
{
	if (engine_handle)
		return true;
	creek_engine_enter();
	engine_handle = dlopen(path, RTLD_NOW | RTLD_LOCAL);
	creek_engine_leave();
	if (!engine_handle)
	{
		*error = psprintf("cannot load the engine library %s: %s", path, dlerror());
		return false;
	}
#define CREEK_RESOLVE(f) \
	p_##f = (__typeof__(f) *) dlsym(engine_handle, #f); \
	if (!p_##f) \
	{ \
		*error = psprintf("the engine library %s lacks %s", path, #f); \
		engine_handle = NULL; \
		return false; \
	}
	CREEK_ENGINE_FUNCS(CREEK_RESOLVE)
#undef CREEK_RESOLVE
	return true;
}

const char *
creek_engine_version(void)
{
	return engine_handle ? G(creekdb_get_version) () : NULL;
}

bool
creek_engine_error_is_fatal(const char *message)
{
	return message && strstr(message, "GPU context of this process was lost") != NULL;
}

/* --- databases ----------------------------------------------------------------------------- */

CreekGraphDb *
creek_engine_open_graph(uint64 gpu_bytes, uint64 host_bytes, int timeout_ms, char **error)
{
	creekdb_system_config config;
	creekdb_database *db = NULL;
	creekdb_connection *loader = NULL;
	creekdb_connection *conn = NULL;
	char	   *err = NULL;
	CreekGraphDb *g;

	/* Allocated first: nothing below may fail between engine calls with engine objects open. */
	g = MemoryContextAlloc(TopMemoryContext, sizeof(CreekGraphDb));
	creek_engine_enter();
	G(creekdb_system_config_init) (&config, (uint32_t) sizeof(config));
	/* One device memory pool per process (engine): the limit is the worker's total, for all graphs. */
	config.gpu_memory_limit = gpu_bytes;
	config.host_memory_limit = host_bytes;
	if (G(creekdb_database_open) (":memory:", &config, &db, &err) != CREEKDB_SUCCESS)
	{
		creek_engine_leave();
		pfree(g);
		*error = take_engine_string(err);
		return NULL;
	}
	/* conn is restricted by creek_engine_finish, after the tables are loaded and projected. */
	if (G(creekdb_connection_open) (db, &loader) != CREEKDB_SUCCESS ||
		G(creekdb_connection_open) (db, &conn) != CREEKDB_SUCCESS)
	{
		const char *last = G(creekdb_get_last_error) ();

		G(creekdb_connection_close) (conn);
		G(creekdb_connection_close) (loader);
		G(creekdb_database_close) (db);
		creek_engine_leave();
		pfree(g);
		*error = psprintf("opening the graph's connections failed: %s", last ? last : "unknown error");
		return NULL;
	}
	if (timeout_ms > 0)
	{
		G(creekdb_connection_set_query_timeout) (conn, (uint64_t) timeout_ms);
	}
	creek_engine_leave();
	g->db = db;
	g->loader = loader;
	g->conn = conn;
	g->timeout_ms = timeout_ms;
	return g;
}

/* Runs `projection` (PROJECT_GRAPH) on the connection creek.cypher uses, then restricts it. Until this
 * succeeds the graph must not be served. */
bool
creek_engine_finish(CreekGraphDb *g, const char *projection, char **error)
{
	creekdb_query_result *result = NULL;
	bool		ok;

	creek_engine_enter();
	ok = G(creekdb_connection_query) (g->conn, projection, &result) == CREEKDB_SUCCESS;
	if (!ok)
	{
		char	   *message = result ? G(creekdb_query_result_get_error_message) (result) : NULL;

		if (result)
			G(creekdb_query_result_destroy) (result);
		creek_engine_leave();
		*error = message ? take_engine_string(message) : pstrdup(G(creekdb_get_last_error) ());
		return false;
	}
	G(creekdb_query_result_destroy) (result);
	if (G(creekdb_connection_set_restricted) (g->conn) != CREEKDB_SUCCESS || !G(creekdb_connection_is_restricted) (g->conn))
	{
		const char *last = G(creekdb_get_last_error) ();

		creek_engine_leave();
		*error = psprintf("restricting the graph's query connection failed: %s", last ? last : "unknown error");
		return false;
	}
	creek_engine_leave();
	return true;
}

void
creek_engine_close_graph(CreekGraphDb *g)
{
	if (!g)
		return;
	creek_engine_enter();
	G(creekdb_connection_close) (g->conn);
	G(creekdb_connection_close) (g->loader);
	G(creekdb_database_close) (g->db);
	creek_engine_leave();
	pfree(g);
}

/* Runs statements whose rows are not wanted (DDL, COPY). */
bool
creek_engine_exec(CreekGraphDb *g, const char *cypher, char **error)
{
	creekdb_query_result *result = NULL;
	bool		ok;

	creek_engine_enter();
	ok = G(creekdb_connection_query) (g->loader, cypher, &result) == CREEKDB_SUCCESS;
	if (!ok)
		*error = result ? take_engine_string(G(creekdb_query_result_get_error_message) (result))
			: pstrdup(G(creekdb_get_last_error) ());
	if (result)
		G(creekdb_query_result_destroy) (result);
	creek_engine_leave();
	return ok;
}

bool
creek_engine_register_arrow(CreekGraphDb *g, const char *name, const struct ArrowSchema *schema,
							const struct ArrowArray *array, char **error)
{
	bool		ok;

	creek_engine_enter();
	ok = G(creekdb_connection_register_arrow) (g->loader, name, schema, array) == CREEKDB_SUCCESS;
	if (!ok)
		*error = pstrdup(G(creekdb_get_last_error) ());
	creek_engine_leave();
	return ok;
}

void
creek_engine_unregister(CreekGraphDb *g, const char *name)
{
	creek_engine_enter();
	(void) G(creekdb_connection_unregister_table) (g->loader, name);
	creek_engine_leave();
}

/* --- queries ------------------------------------------------------------------------------- */

/* creek.query_timeout_ms may have changed (SIGHUP) since the copy was loaded. Inside enter/leave. */
static void
apply_timeout(CreekGraphDb *g, int timeout_ms)
{
	if (timeout_ms != g->timeout_ms)
	{
		G(creekdb_connection_set_query_timeout) (g->conn, (uint64_t) (timeout_ms > 0 ? timeout_ms : 0));
		g->timeout_ms = timeout_ms;
	}
}

/* Wraps a successful result. Inside enter/leave; the result is destroyed also when this fails. */
static CreekCursor *
make_cursor(creekdb_query_result *result, bool batch)
{
	CreekCursor *volatile c = NULL;

	PG_TRY();
	{
		c = palloc0(sizeof(CreekCursor));
		c->result = result;
		c->batch = batch;
		c->ncols = G(creekdb_query_result_get_num_columns) (result);
		c->names = palloc0(sizeof(char *) * (c->ncols + 1));
		for (uint64 i = 0; i < c->ncols; i++)
		{
			char	   *name = NULL;

			if (G(creekdb_query_result_get_column_name) (result, i, &name) == CREEKDB_SUCCESS)
				c->names[i] = take_engine_string(name);
			else
				c->names[i] = psprintf("column%llu", (unsigned long long) i);
		}
	}
	PG_CATCH();
	{
		G(creekdb_query_result_destroy) (result);
		if (c)
		{
			if (c->names)
			{
				for (uint64 i = 0; i < c->ncols; i++)
					if (c->names[i])
						pfree(c->names[i]);
				pfree(c->names);
			}
			pfree(c);
		}
		PG_RE_THROW();
	}
	PG_END_TRY();
	return c;
}

/* The message of a failed call that may or may not have produced a result; destroys the result. */
static char *
failure_message(creekdb_query_result *result)
{
	char	   *message;

	if (!result)
		return pstrdup(G(creekdb_get_last_error) ());
	PG_TRY();
	{
		message = take_engine_string(G(creekdb_query_result_get_error_message) (result));
	}
	PG_FINALLY();
	{
		G(creekdb_query_result_destroy) (result);
	}
	PG_END_TRY();
	return message;
}

CreekCursor *
creek_engine_query(CreekGraphDb *g, const char *cypher, int timeout_ms, char **error)
{
	creekdb_query_result *result = NULL;
	CreekCursor *c;

	creek_engine_enter();
	apply_timeout(g, timeout_ms);
	if (G(creekdb_connection_query) (g->conn, cypher, &result) != CREEKDB_SUCCESS)
	{
		*error = failure_message(result);
		creek_engine_leave();
		return NULL;
	}
	if (G(creekdb_query_result_has_next_query_result) (result))
	{
		G(creekdb_query_result_destroy) (result);
		creek_engine_leave();
		*error = pstrdup("creek.cypher runs one statement at a time");
		return NULL;
	}
	c = make_cursor(result, false);
	creek_engine_leave();
	return c;
}

/* --- prepared statements and batches ----------------------------------------------------------- */

CreekStatement *
creek_engine_prepare(CreekGraphDb *g, const char *cypher, char **error)
{
	creekdb_prepared_statement *stmt = NULL;
	CreekStatement *s;

	s = palloc0(sizeof(CreekStatement));	/* first: nothing may fail with the engine object open */
	creek_engine_enter();
	if (G(creekdb_connection_prepare) (g->conn, cypher, &stmt) != CREEKDB_SUCCESS ||
		!G(creekdb_prepared_statement_is_success) (stmt))
	{
		char	   *message = stmt ? G(creekdb_prepared_statement_get_error_message) (stmt) : NULL;

		*error = message ? take_engine_string(message) : pstrdup(G(creekdb_get_last_error) ());
		G(creekdb_prepared_statement_destroy) (stmt);
		creek_engine_leave();
		pfree(s);
		return NULL;
	}
	creek_engine_leave();
	s->g = g;
	s->stmt = stmt;
	return s;
}

void
creek_engine_statement_close(CreekStatement *s)
{
	if (!s)
		return;
	creek_engine_enter();
	G(creekdb_prepared_statement_destroy) (s->stmt);
	creek_engine_leave();
	pfree(s);
}

/*
 * Parameters arrive as a jsonb object: null, true/false, strings, numbers (written without fraction or
 * exponent: INT64, an error outside its range; otherwise DOUBLE, an error when infinite), arrays (LIST;
 * elements of one type) and objects (STRUCT). json_value builds the engine value of `v` (only when
 * `make`) and appends its type to `sig`, the key creek groups requests by: names are length-prefixed,
 * a list whose elements all have one type is written once ("[i]" for any length). NULL with *error on a
 * value the engine cannot take.
 */
static creekdb_value *json_value(JsonbValue *v, bool make, StringInfo sig, char **error);

static creekdb_value *
json_container(JsonbContainer *container, bool make, StringInfo sig, char **error)
{
	JsonbIterator *it = JsonbIteratorInit(container);
	JsonbIteratorToken tok;
	JsonbValue	v;
	bool		object = false;
	volatile int n = 0;
	int			cap = 8;
	creekdb_value **volatile values = palloc0(sizeof(creekdb_value *) * cap);
	char	  **volatile names = palloc0(sizeof(char *) * cap);
	char	   *name = NULL;
	creekdb_value *volatile out = NULL;
	StringInfoData elem;		/* signature of the current element */
	char	   *first = NULL;	/* of the first element (arrays) */
	bool		uniform = true;	/* every element's signature equals the first's */
	StringInfoData all;			/* the elements' signatures, comma-separated */

	initStringInfo(&elem);
	initStringInfo(&all);
	PG_TRY();
	{
		while ((tok = JsonbIteratorNext(&it, &v, true)) != WJB_DONE)
		{
			if (tok == WJB_BEGIN_OBJECT)
				object = true;
			else if (tok == WJB_KEY)
				name = pnstrdup(v.val.string.val, v.val.string.len);
			else if (tok == WJB_VALUE || tok == WJB_ELEM)
			{
				creekdb_value *x;

				if (n == cap)
				{
					/* grown before the value exists: nothing to leak if this fails */
					values = repalloc0(values, sizeof(creekdb_value *) * cap, sizeof(creekdb_value *) * cap * 2);
					names = repalloc0(names, sizeof(char *) * cap, sizeof(char *) * cap * 2);
					cap *= 2;
				}
				resetStringInfo(&elem);
				x = json_value(&v, make, &elem, error);
				if (*error)
					break;
				values[n] = x;
				names[n] = name;
				n++;			/* before anything else can fail: FINALLY destroys values[0 .. n) */
				if (all.len)
					appendStringInfoChar(&all, ',');
				if (object)
					appendStringInfo(&all, "%d:%s:", (int) strlen(name), name);
				appendBinaryStringInfo(&all, elem.data, elem.len);
				if (!object)
				{
					if (!first)
						first = pstrdup(elem.data);
					else if (strcmp(first, elem.data) != 0)
						uniform = false;
				}
				name = NULL;
			}
		}
		if (!*error)
		{
			if (object)
				appendStringInfo(sig, "{%s}", all.data);
			else if (uniform)
				appendStringInfo(sig, "[%s]", first ? first : "");
			else
				appendStringInfo(sig, "[(%s)]", all.data);
		}
		if (!*error && make)
		{
			creek_engine_enter();
			out = object ? G(creekdb_value_create_struct) ((const char *const *) names, (const creekdb_value *const *) values, n)
				: G(creekdb_value_create_list) ((const creekdb_value *const *) values, n);
			creek_engine_leave();
			if (!out)
				*error = pstrdup(object ? "an object parameter could not be built"
								 : "the elements of a list parameter must have one type");
		}
	}
	PG_FINALLY();
	{
		creek_engine_enter();
		for (int i = 0; i < n; i++)
			if (values[i])
				G(creekdb_value_destroy) (values[i]);
		creek_engine_leave();
	}
	PG_END_TRY();
	return out;
}

static creekdb_value *
json_value(JsonbValue *v, bool make, StringInfo sig, char **error)
{
	creekdb_value *out = NULL;

	check_stack_depth();		/* nested arrays and objects recurse */

	switch (v->type)
	{
		case jbvNull:
			appendStringInfoChar(sig, 'n');
			if (make)
			{
				creek_engine_enter();
				out = G(creekdb_value_create_null) ();
				creek_engine_leave();
			}
			return out;
		case jbvBool:
			appendStringInfoChar(sig, 'b');
			if (make)
			{
				creek_engine_enter();
				out = G(creekdb_value_create_bool) (v->val.boolean);
				creek_engine_leave();
			}
			return out;
		case jbvString:
			appendStringInfoChar(sig, 's');
			if (make)
			{
				char	   *text = pnstrdup(v->val.string.val, v->val.string.len);

				if (strlen(text) != (size_t) v->val.string.len)
				{
					*error = pstrdup("a string parameter contains a NUL character");
					return NULL;
				}
				creek_engine_enter();
				out = G(creekdb_value_create_string) (text);
				creek_engine_leave();
				pfree(text);
			}
			return out;
		case jbvNumeric:
			{
				char	   *text = DatumGetCString(DirectFunctionCall1(numeric_out, NumericGetDatum(v->val.numeric)));
				bool		integral = strpbrk(text, ".eEnNiI") == NULL;
				int64		i = 0;
				double		d = 0;

				if (integral)
				{
					char	   *end;

					errno = 0;
					i = strtoll(text, &end, 10);
					if (errno == ERANGE || *end != '\0')
					{
						*error = psprintf("the number %s is out of range for a 64-bit integer parameter", text);
						return NULL;
					}
				}
				else
				{
					d = strtod(text, NULL);
					if (isinf(d))
					{
						*error = psprintf("the number %s is out of range for a double parameter", text);
						return NULL;
					}
				}
				appendStringInfoChar(sig, integral ? 'i' : 'd');
				if (make)
				{
					creek_engine_enter();
					out = integral ? G(creekdb_value_create_int64) (i) : G(creekdb_value_create_double) (d);
					creek_engine_leave();
				}
				return out;
			}
		case jbvBinary:
			return json_container(v->val.binary.data, make, sig, error);
		default:
			*error = psprintf("unsupported JSON value in the parameters");
			return NULL;
	}
}

/*
 * Checks the parameters (an object) and appends their signature (names and types) to `sig`; with a
 * statement, also binds them, and with as_set adds them as the statement's next parameter set of a
 * batch. False with *error when a value cannot be a parameter or binding fails.
 */
bool
creek_engine_params(CreekStatement *s, Jsonb *params, bool as_set, StringInfo sig, char **error)
{
	JsonbIterator *it;
	JsonbIteratorToken tok;
	JsonbValue	v;
	char	   *name = NULL;
	bool		make = s != NULL;

	*error = NULL;
	if (!JB_ROOT_IS_OBJECT(params))
	{
		*error = pstrdup("the parameters must be a JSON object, as in '{\"id\": 42}'");
		return false;
	}
	it = JsonbIteratorInit(&params->root);
	while ((tok = JsonbIteratorNext(&it, &v, true)) != WJB_DONE)
	{
		if (tok == WJB_KEY)
		{
			name = pnstrdup(v.val.string.val, v.val.string.len);
			appendStringInfo(sig, "%d:%s=", (int) strlen(name), name);
		}
		else if (tok == WJB_VALUE)
		{
			creekdb_value *x = json_value(&v, make, sig, error);
			bool		bound = true;

			if (*error)
			{
				char	   *inner = *error;

				*error = psprintf("parameter $%s: %s", name, inner);
				if (make)
				{
					creek_engine_enter();
					G(creekdb_prepared_statement_clear_bindings) (s->stmt);
					creek_engine_leave();
				}
				return false;
			}
			if (!make)
			{
				appendStringInfoChar(sig, ';');
				continue;
			}
			creek_engine_enter();
			bound = G(creekdb_prepared_statement_bind_value) (s->stmt, name, x) == CREEKDB_SUCCESS;
			if (!bound)
			{
				const char *last = G(creekdb_get_last_error) ();

				G(creekdb_prepared_statement_clear_bindings) (s->stmt);
				G(creekdb_value_destroy) (x);
				creek_engine_leave();
				*error = psprintf("parameter $%s: %s", name, last ? last : "binding failed");
				return false;
			}
			G(creekdb_value_destroy) (x);
			creek_engine_leave();
			appendStringInfoChar(sig, ';');	/* after the value is gone: nothing leaks if this fails */
		}
	}
	if (make && as_set)
	{
		bool		added;

		creek_engine_enter();
		added = G(creekdb_prepared_statement_add_batch) (s->stmt) == CREEKDB_SUCCESS;
		if (!added)
			G(creekdb_prepared_statement_clear_bindings) (s->stmt);
		creek_engine_leave();
		if (!added)
			*error = pstrdup("adding a parameter set to the batch failed");
		if (!added)
			return false;
		s->nsets++;
	}
	return true;
}

/*
 * No set added: runs the statement once with its current bindings (rows without "q"). Otherwise one
 * batched execution (creekdb_connection_execute_batch) for every set added (index i = the i-th set
 * added); rows carry the set's index (creek_engine_next_json gives it).
 * set_errors (palloc'd, s->nsets entries) gets the message of each set that failed on its own, NULL
 * for the others. Returns NULL with *error when the execution as a whole failed (set_errors may still
 * name each set's own failure). The sets are cleared.
 */
CreekCursor *
creek_engine_execute(CreekStatement *s, int timeout_ms, char ***set_errors, char **error)
{
	creekdb_query_result *volatile result = NULL;
	CreekCursor *c = NULL;
	bool		batch = s->nsets > 0;
	uint64		nsets = s->nsets;
	bool		ok;
	uint64		nerrors;

	*set_errors = palloc0(sizeof(char *) * Max(s->nsets, 1));
	creek_engine_enter();
	apply_timeout(s->g, timeout_ms);
	{
		creekdb_query_result *r = NULL;

		if (batch)
			ok = G(creekdb_connection_execute_batch) (s->g->conn, s->stmt, &r) == CREEKDB_SUCCESS;
		else
			ok = G(creekdb_connection_execute) (s->g->conn, s->stmt, &r) == CREEKDB_SUCCESS;
		result = r;
	}
	G(creekdb_prepared_statement_clear_batch) (s->stmt);
	s->nsets = 0;
	nerrors = result && batch ? G(creekdb_query_result_get_batch_error_count) (result) : 0;
	PG_TRY();
	{
		for (uint64 i = 0; i < nerrors; i++)
		{
			uint64_t	set = 0;
			char	   *message = NULL;

			if (G(creekdb_query_result_get_batch_error) (result, i, &set, &message) != CREEKDB_SUCCESS)
				continue;
			if (set >= nsets)
			{
				G(creekdb_free) (message);
				continue;
			}
			(*set_errors)[set] = take_engine_string(message);	/* frees the engine string either way */
		}
	}
	PG_CATCH();
	{
		G(creekdb_query_result_destroy) (result);	/* out of memory copying a message */
		PG_RE_THROW();
	}
	PG_END_TRY();
	if (!ok)
	{
		*error = failure_message(result);
		creek_engine_leave();
		return NULL;
	}
	c = make_cursor(result, batch);
	creek_engine_leave();
	return c;
}

uint64
creek_engine_cursor_rows(CreekCursor *c)
{
	uint64		n;

	creek_engine_enter();
	n = G(creekdb_query_result_get_num_rows) (c->result);
	creek_engine_leave();
	return n;
}

static void value_json(StringInfo out, const creekdb_value *v);
static void owned_value_json(StringInfo out, creekdb_value *v);
static void append_engine_number(StringInfo out, char *s);

static void
id_json(StringInfo out, const creekdb_internal_id *id)
{
	appendStringInfo(out, "\"%llu:%llu\"", (unsigned long long) id->table_id,
					 (unsigned long long) id->offset);
}

static void
append_engine_string_json(StringInfo out, char *s)
{
	if (!s)
	{
		escape_json(out, "");
		return;
	}
	PG_TRY();
	{
		escape_json(out, s);
		check_row_size(out);
	}
	PG_FINALLY();
	{
		G(creekdb_free) (s);
	}
	PG_END_TRY();
}

/* Appends a child value; the child is destroyed also when appending fails. */
static void
owned_value_json(StringInfo out, creekdb_value *v)
{
	PG_TRY();
	{
		value_json(out, v);
		check_row_size(out);
	}
	PG_FINALLY();
	{
		G(creekdb_value_destroy) (v);
	}
	PG_END_TRY();
}

static void
graph_value_json(StringInfo out, const creekdb_value *v, bool rel)
{
	creekdb_internal_id id;
	char	   *label = NULL;
	uint64		n = G(creekdb_graph_value_get_property_count) (v);

	appendStringInfoString(out, "{\"_label\":");
	if ((rel ? G(creekdb_rel_get_label) (v, &label) : G(creekdb_node_get_label) (v, &label)) == CREEKDB_SUCCESS)
		append_engine_string_json(out, label);
	else
		appendStringInfoString(out, "null");
	if ((rel ? G(creekdb_rel_get_id) (v, &id) : G(creekdb_node_get_id) (v, &id)) == CREEKDB_SUCCESS)
	{
		appendStringInfoString(out, ",\"_id\":");
		id_json(out, &id);
	}
	if (rel && G(creekdb_rel_get_src_id) (v, &id) == CREEKDB_SUCCESS)
	{
		appendStringInfoString(out, ",\"_src\":");
		id_json(out, &id);
	}
	if (rel && G(creekdb_rel_get_dst_id) (v, &id) == CREEKDB_SUCCESS)
	{
		appendStringInfoString(out, ",\"_dst\":");
		id_json(out, &id);
	}
	for (uint64 i = 0; i < n; i++)
	{
		char	   *name = NULL;
		creekdb_value *pv = NULL;

		if (G(creekdb_graph_value_get_property_name) (v, i, &name) != CREEKDB_SUCCESS)
			continue;
		appendStringInfoChar(out, ',');
		append_engine_string_json(out, name);
		appendStringInfoChar(out, ':');
		if (G(creekdb_graph_value_get_property_value) (v, i, &pv) == CREEKDB_SUCCESS)
			owned_value_json(out, pv);
		else
			appendStringInfoString(out, "null");
	}
	appendStringInfoChar(out, '}');
}

/* An engine-made number string as a JSON number; freed also when appending fails. */
static void
append_engine_number(StringInfo out, char *s)
{
	if (!s)
	{
		appendStringInfoString(out, "null");
		return;
	}
	PG_TRY();
	{
		appendStringInfoString(out, s);
	}
	PG_FINALLY();
	{
		G(creekdb_free) (s);
	}
	PG_END_TRY();
}

static void
double_json(StringInfo out, double d, bool single)
{
	if (isfinite(d))
		appendStringInfo(out, single ? "%.9g" : "%.17g", d);
	else
		escape_json(out, isnan(d) ? "NaN" : (d > 0 ? "Infinity" : "-Infinity"));
}

static void
value_json(StringInfo out, const creekdb_value *v)
{
	union
	{
		bool		b;
		int8_t		i8;
		int16_t		i16;
		int32_t		i32;
		int64_t		i64;
		uint8_t		u8;
		uint16_t	u16;
		uint32_t	u32;
		uint64_t	u64;
		float		f;
		double		d;
		creekdb_int128 i128;
		creekdb_uint128 u128;
	}			x;
	char	   *s = NULL;

	if (G(creekdb_value_is_null) (v))
	{
		appendStringInfoString(out, "null");
		return;
	}
	switch (G(creekdb_value_get_type_id) (v))
	{
		case CREEKDB_TYPE_BOOL:
			G(creekdb_value_get_bool) (v, &x.b);
			appendStringInfoString(out, x.b ? "true" : "false");
			return;
		case CREEKDB_TYPE_INT8:
			G(creekdb_value_get_int8) (v, &x.i8);
			appendStringInfo(out, "%d", (int) x.i8);
			return;
		case CREEKDB_TYPE_INT16:
			G(creekdb_value_get_int16) (v, &x.i16);
			appendStringInfo(out, "%d", (int) x.i16);
			return;
		case CREEKDB_TYPE_INT32:
			G(creekdb_value_get_int32) (v, &x.i32);
			appendStringInfo(out, "%d", (int) x.i32);
			return;
		case CREEKDB_TYPE_INT64:
			G(creekdb_value_get_int64) (v, &x.i64);
			appendStringInfo(out, "%lld", (long long) x.i64);
			return;
		case CREEKDB_TYPE_UINT8:
			G(creekdb_value_get_uint8) (v, &x.u8);
			appendStringInfo(out, "%u", (unsigned) x.u8);
			return;
		case CREEKDB_TYPE_UINT16:
			G(creekdb_value_get_uint16) (v, &x.u16);
			appendStringInfo(out, "%u", (unsigned) x.u16);
			return;
		case CREEKDB_TYPE_UINT32:
			G(creekdb_value_get_uint32) (v, &x.u32);
			appendStringInfo(out, "%u", (unsigned) x.u32);
			return;
		case CREEKDB_TYPE_UINT64:
			G(creekdb_value_get_uint64) (v, &x.u64);
			appendStringInfo(out, "%llu", (unsigned long long) x.u64);
			return;
		case CREEKDB_TYPE_INT128:
			G(creekdb_value_get_int128) (v, &x.i128);
			append_engine_number(out, G(creekdb_int128_to_string) (x.i128));
			return;
		case CREEKDB_TYPE_UINT128:
			G(creekdb_value_get_uint128) (v, &x.u128);
			append_engine_number(out, G(creekdb_uint128_to_string) (x.u128));
			return;
		case CREEKDB_TYPE_FLOAT:
			G(creekdb_value_get_float) (v, &x.f);
			double_json(out, x.f, true);
			return;
		case CREEKDB_TYPE_DOUBLE:
			G(creekdb_value_get_double) (v, &x.d);
			double_json(out, x.d, false);
			return;
		case CREEKDB_TYPE_DECIMAL:
			if (G(creekdb_value_get_decimal_string) (v, &s) == CREEKDB_SUCCESS)
			{
				append_engine_number(out, s);	/* exact, as a JSON number */
				return;
			}
			break;
		case CREEKDB_TYPE_STRING:
			if (G(creekdb_value_get_string) (v, &s) == CREEKDB_SUCCESS)
			{
				append_engine_string_json(out, s);
				return;
			}
			break;
		case CREEKDB_TYPE_LIST:
		case CREEKDB_TYPE_ARRAY:
			{
				uint64		n = G(creekdb_value_get_child_count) (v);

				appendStringInfoChar(out, '[');
				for (uint64 i = 0; i < n; i++)
				{
					creekdb_value *child = NULL;

					if (i)
						appendStringInfoChar(out, ',');
					if (G(creekdb_value_get_child) (v, i, &child) == CREEKDB_SUCCESS)
						owned_value_json(out, child);
					else
						appendStringInfoString(out, "null");
				}
				appendStringInfoChar(out, ']');
				return;
			}
		case CREEKDB_TYPE_STRUCT:
			{
				uint64		n = G(creekdb_value_get_child_count) (v);

				appendStringInfoChar(out, '{');
				for (uint64 i = 0; i < n; i++)
				{
					creekdb_value *child = NULL;
					char	   *name = NULL;

					if (i)
						appendStringInfoChar(out, ',');
					if (G(creekdb_value_get_field_name) (v, i, &name) == CREEKDB_SUCCESS)
						append_engine_string_json(out, name);
					else
						appendStringInfo(out, "\"f%llu\"", (unsigned long long) i);
					appendStringInfoChar(out, ':');
					if (G(creekdb_value_get_child) (v, i, &child) == CREEKDB_SUCCESS)
						owned_value_json(out, child);
					else
						appendStringInfoString(out, "null");
				}
				appendStringInfoChar(out, '}');
				return;
			}
		case CREEKDB_TYPE_NODE:
			graph_value_json(out, v, false);
			return;
		case CREEKDB_TYPE_REL:
			graph_value_json(out, v, true);
			return;
		default:
			break;
	}
	/* Everything else (dates, timestamps, intervals, maps, paths, ...) as its text. */
	append_engine_string_json(out, G(creekdb_value_to_string) (v));
}

/* Appends the next row as a JSON object; false at the end. An ERROR while building it (out of
 * memory, a row over CREEK_MAX_ROW_BYTES) destroys the engine objects of the row; the caller resets
 * the signal mask (creek_engine_reset_after_error) and closes the cursor. */
bool
creek_engine_next_json(CreekCursor *c, StringInfo out, int64 *q, char **error)
{
	creekdb_flat_tuple *tuple = NULL;

	creek_engine_enter();
	if (!G(creekdb_query_result_has_next) (c->result))
	{
		creek_engine_leave();
		return false;
	}
	if (G(creekdb_query_result_get_next) (c->result, &tuple) != CREEKDB_SUCCESS)
	{
		const char *last = G(creekdb_get_last_error) ();

		creek_engine_leave();
		*error = pstrdup(last ? last : "reading a result row failed");
		return false;
	}
	PG_TRY();
	{
		uint64		first = 0;

		if (c->batch)
		{
			creekdb_value *v = NULL;
			int64_t		set = -1;

			if (G(creekdb_flat_tuple_get_value) (tuple, 0, &v) == CREEKDB_SUCCESS)
			{
				G(creekdb_value_get_int64) (v, &set);
				G(creekdb_value_destroy) (v);
			}
			first = 1;
			if (q)
				*q = set;
		}
		appendStringInfoChar(out, '{');
		for (uint64 i = first; i < c->ncols; i++)
		{
			creekdb_value *v = NULL;

			if (i > first)
				appendStringInfoChar(out, ',');
			escape_json(out, c->names[i]);
			appendStringInfoChar(out, ':');
			if (G(creekdb_flat_tuple_get_value) (tuple, i, &v) == CREEKDB_SUCCESS)
				owned_value_json(out, v);
			else
				appendStringInfoString(out, "null");
		}
		appendStringInfoChar(out, '}');
	}
	PG_FINALLY();
	{
		G(creekdb_flat_tuple_destroy) (tuple);
	}
	PG_END_TRY();
	creek_engine_leave();
	return true;
}

void
creek_engine_cursor_close(CreekCursor *c)
{
	if (!c)
		return;
	creek_engine_enter();
	G(creekdb_query_result_destroy) (c->result);
	creek_engine_leave();
	if (c->names)
	{
		for (uint64 i = 0; i < c->ncols; i++)
			if (c->names[i])
				pfree(c->names[i]);
		pfree(c->names);
	}
	pfree(c);
}
