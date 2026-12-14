/*
 * creek_worker.c: the background worker that owns the GPU.
 *
 * Requests are taken from the queue together (handle_requests); creek.cypher calls with parameters and
 * the same graph, query text and parameter types run as one batch (serve_batch), the rest one at a
 * time (serve_one). A refresh reads the graph's mapped tables with SPI in one REPEATABLE READ
 * transaction into host column buffers, commits (no PostgreSQL lock or snapshot is held while the
 * engine works), then builds a fresh in-memory creekdb database for the graph from Arrow record batches
 * (Connection::registerArrow + COPY). A Cypher request runs on that database and streams one JSON
 * object per row back to the backend.
 */
#include "creek.h"
#include "creek_engine.h"

#include <time.h>

#include <signal.h>

#include "access/htup_details.h"
#include "access/relation.h"
#include "access/xact.h"
#include "catalog/namespace.h"
#include "catalog/pg_class.h"
#include "catalog/pg_collation.h"
#include "catalog/pg_namespace.h"
#include "commands/extension.h"
#include "common/int.h"
#include "mb/pg_wchar.h"
#include "utils/acl.h"
#include "utils/formatting.h"
#include "utils/guc.h"
#include "utils/numeric.h"
#include "storage/lmgr.h"
#include "utils/rel.h"
#include "utils/syscache.h"
#include "catalog/pg_type.h"
#include "commands/dbcommands.h"
#include "datatype/timestamp.h"
#include "executor/spi.h"
#include "fmgr.h"
#include "miscadmin.h"
#include "pgstat.h"
#include "postmaster/bgworker.h"
#include "postmaster/interrupt.h"
#include "storage/ipc.h"
#include "storage/latch.h"
#include "storage/proc.h"
#include "tcop/tcopprot.h"
#include "utils/builtins.h"
#include "utils/date.h"
#include "utils/json.h"
#include "utils/lsyscache.h"
#include "utils/memutils.h"
#include "utils/resowner.h"
#include "utils/snapmgr.h"
#include "utils/wait_event.h"

#define CREEK_MAX_GRAPHS 32
#define CREEK_FETCH_ROWS 10000

typedef struct LoadedGraph
{
	char		name[NAMEDATALEN];
	CreekGraphDb *db;
	char	   *stats;			/* JSON of the last refresh, in TopMemoryContext */
	Oid		   *relids;			/* the tables this copy was read from (TopMemoryContext) */
	int			nrelids;
	int64		generation;		/* creek.graphs.generation of the definition the copy was built from */
} LoadedGraph;

static LoadedGraph graphs[CREEK_MAX_GRAPHS];
static char *engine_error = NULL;	/* why the engine could not be loaded */
static char *database_name = NULL;	/* read once at start: catalog access needs a transaction */
static bool exit_after_reply = false;
static double last_sweep = 0;
static uint64 batch_count = 0;	/* batched engine executions (worker_status) */
static uint64 batched_requests = 0;	/* requests answered by them */

static void
unload_slot(LoadedGraph *g)
{
	if (g->db)
		creek_engine_close_graph(g->db);
	g->db = NULL;
	if (g->stats)
		pfree(g->stats);
	g->stats = NULL;
	if (g->relids)
		pfree(g->relids);
	g->relids = NULL;
	g->nrelids = 0;
	g->generation = 0;
	g->name[0] = '\0';
}

static double
now_ms(void)
{
	struct timespec ts;

	clock_gettime(CLOCK_MONOTONIC, &ts);
	return ts.tv_sec * 1e3 + ts.tv_nsec / 1e6;
}

static LoadedGraph *
find_graph(const char *name)
{
	for (int i = 0; i < CREEK_MAX_GRAPHS; i++)
		if (graphs[i].db && strcmp(graphs[i].name, name) == 0)
			return &graphs[i];
	return NULL;
}

static bool looks_like_out_of_memory(const char *message);

/*
 * An engine error that says memory ran out, with what a PostgreSQL user can do about it. The engine
 * names its own settings ("Raise gpuMemoryLimit or hostMemoryLimit, ..."); that sentence is replaced
 * by creek's (creek.gpu_memory_mb, creek.host_memory_mb). Raising them helps only when creek's limit
 * was what ran out, so when pinned host memory failed, or the message does not say the limit was
 * reached (other processes may fill the GPU), it says so. Other messages pass unchanged.
 */
static const char *
with_memory_hint(const char *message)
{
	static const char engine_advice[] =
		"Raise gpuMemoryLimit or hostMemoryLimit, or make the query's intermediate results smaller.";
	const char *at;

	if (!looks_like_out_of_memory(message))
		return message;
	if (strstr(message, "cannot pin more host memory"))
		return psprintf("%s (creek: what did not fit into creek.gpu_memory_mb = %d MiB of GPU memory goes to "
						"pinned host memory, and the system refused more: free host memory, or map smaller tables)",
						message, creek_gpu_memory_mb);
	at = strstr(message, engine_advice);
	if (at)
		return psprintf("%.*screek's limits are creek.gpu_memory_mb = %d MiB of GPU memory and creek.host_memory_mb "
						"= %d MiB of host memory: if the GPU has that much more free (nvidia-smi), raise them in "
						"postgresql.conf and restart the server; or make the query's intermediate results smaller.%s",
						(int) (at - message), message, creek_gpu_memory_mb, creek_host_memory_mb,
						at + sizeof(engine_advice) - 1);
	return psprintf("%s (creek: if creek.gpu_memory_mb = %d MiB was reached, raise it in postgresql.conf and "
					"restart the server; if other processes fill the GPU, nvidia-smi lists them)",
					message, creek_gpu_memory_mb);
}

static void
engine_failed(const char *what, char *message)
{
	if (creek_engine_error_is_fatal(message))
		exit_after_reply = true;
	ereport(ERROR, (errcode(ERRCODE_EXTERNAL_ROUTINE_EXCEPTION),
					errmsg("%s", with_memory_hint(message)), errcontext("%s", what)));
}

/*
 * The text a caller of creek.cypher reads for an engine error. The engine's restricted mode names
 * itself ("Restricted connection: ..."), which means nothing to a PostgreSQL user: say that
 * creek.cypher is read-only. An out-of-memory message gets with_memory_hint; others pass unchanged.
 */
static char *
cypher_error_text(const char *message)
{
	static const char marker[] = "Restricted connection: ";
	static const char tail[] = " (a restricted connection runs read-only queries over the database only).";
	const char *at = strstr(message, marker);
	char	   *rest;
	size_t		len;

	if (!at)
		return pstrdup(with_memory_hint(message));
	rest = pstrdup(at + sizeof(marker) - 1);
	len = strlen(rest);
	if (len >= sizeof(tail) - 1 && strcmp(rest + len - (sizeof(tail) - 1), tail) == 0)
		rest[len - (sizeof(tail) - 1)] = '\0';
	len = strlen(rest);
	while (len > 0 && (rest[len - 1] == '.' || rest[len - 1] == ' '))
		rest[--len] = '\0';
	return psprintf("creek.cypher is read-only: %s", rest);
}

/* An engine error while preparing or running the Cypher of creek.cypher. */
static void
cypher_failed(char *message)
{
	if (creek_engine_error_is_fatal(message))
		exit_after_reply = true;
	ereport(ERROR, (errcode(ERRCODE_EXTERNAL_ROUTINE_EXCEPTION), errmsg("%s", cypher_error_text(message))));
}

/* ---------------------------------------------------------------------------------------------
 * Host column buffers -> Arrow C data interface.
 */

typedef enum ColKind
{
	CK_BOOL, CK_I16, CK_I32, CK_I64, CK_F32, CK_F64, CK_TEXT, CK_DATE, CK_TS, CK_OTHER,
	CK_TSTZ,					/* timestamptz: TIMESTAMP_TZ (UTC microseconds) */
	CK_NAME,					/* name: fixed 64-byte NUL-padded, not a varlena */
	CK_BPCHAR,					/* character(n): trailing blanks are not part of the value */
	CK_DECIMAL					/* numeric(p, s), p <= 38: DECIMAL(p, s) as Arrow decimal128 */
} ColKind;

typedef struct Buf
{
	char	   *p;
	Size		len;
	Size		cap;
} Buf;

typedef struct Column
{
	char	   *name;
	ColKind		kind;
	int			precision;		/* CK_DECIMAL */
	int			scale;
	FmgrInfo	out;			/* CK_OTHER: printed with the type's output function */
	Buf			data;
	Buf			offsets;		/* CK_TEXT / CK_OTHER: int32 offsets */
	Buf			valid;			/* one byte per row; bitmap built at the end */
	int64		nulls;
	/* Arrow structs pointing into the buffers above */
	char	   *validity_bitmap;
	char	   *bool_bitmap;
	const void *buffers[3];
} Column;

static MemoryContext column_context;	/* where column buffers grow */

static void
buf_append(Buf *b, const void *src, Size n)
{
	if (b->len + n > b->cap)
	{
		Size		cap = Max(b->cap * 2, Max(b->len + n, (Size) 4096));

		b->p = b->p ? repalloc_huge(b->p, cap) : MemoryContextAllocHuge(column_context, cap);
		b->cap = cap;
	}
	memcpy(b->p + b->len, src, n);
	b->len += n;
}

/* The kind a column is loaded as, from its type and typmod (domains by their base type). Every kind
 * but CK_OTHER reads the Datum directly, so each must match the type's in-memory form. */
static ColKind
kind_of(Oid typid, int32 typmod, int *precision, int *scale)
{
	Oid			base = getBaseTypeAndTypmod(typid, &typmod);

	switch (base)
	{
		case BOOLOID:
			return CK_BOOL;
		case INT2OID:
			return CK_I16;
		case INT4OID:
			return CK_I32;
		case INT8OID:
			return CK_I64;
		case FLOAT4OID:
			return CK_F32;
		case FLOAT8OID:
			return CK_F64;
		case TEXTOID:
		case VARCHAROID:
			return CK_TEXT;
		case BPCHAROID:
			return CK_BPCHAR;
		case NAMEOID:
			return CK_NAME;
		case DATEOID:
			return CK_DATE;
		case TIMESTAMPOID:
			return CK_TS;
		case TIMESTAMPTZOID:
			return CK_TSTZ;
		case NUMERICOID:
			if (typmod >= (int32) VARHDRSZ)
			{
				int			p = ((typmod - VARHDRSZ) >> 16) & 0xffff;
				int			sc = (int) (int16) ((typmod - VARHDRSZ) & 0xffff);

				if (p >= 1 && p <= 38 && sc >= 0 && sc <= p)
				{
					*precision = p;
					*scale = sc;
					return CK_DECIMAL;
				}
			}
			return CK_OTHER;	/* unconstrained numeric: its text */
		default:
			return CK_OTHER;
	}
}

static const char *
creekdb_type_of(const Column *c)
{
	static const char *names[] = {"BOOL", "INT16", "INT32", "INT64", "FLOAT", "DOUBLE", "STRING", "DATE",
	"TIMESTAMP", "STRING", "TIMESTAMP_TZ", "STRING", "STRING", NULL};

	if (c->kind == CK_DECIMAL)
		return psprintf("DECIMAL(%d, %d)", c->precision, c->scale);
	return names[c->kind];
}

static const char *
arrow_format_of(const Column *c)
{
	static const char *formats[] = {"b", "s", "i", "l", "f", "g", "u", "tdD", "tsu:", "u", "tsu:UTC", "u", "u", NULL};

	if (c->kind == CK_DECIMAL)
		return psprintf("d:%d,%d", c->precision, c->scale);
	return formats[c->kind];
}

static bool
is_string_kind(ColKind k)
{
	return k == CK_TEXT || k == CK_OTHER || k == CK_NAME || k == CK_BPCHAR;
}

/* numeric(p, s) -> the 128-bit integer value * 10^s (numeric_out prints exactly s decimals). */
static void
decimal_append(Column *c, Datum d)
{
	char	   *s = DatumGetCString(DirectFunctionCall1(numeric_out, d));
	__int128	v = 0;
	bool		neg = false;
	int			frac = -1;

	if (*s == '-')
	{
		neg = true;
		s++;
	}
	if (!isdigit((unsigned char) *s))
		ereport(ERROR, (errcode(ERRCODE_FEATURE_NOT_SUPPORTED),
						errmsg("creek: column %s holds %s, which DECIMAL cannot hold", c->name, s)));
	for (; *s; s++)
	{
		if (*s == '.')
		{
			frac = 0;
			continue;
		}
		v = v * 10 + (*s - '0');
		if (frac >= 0)
			frac++;
	}
	for (frac = Max(frac, 0); frac < c->scale; frac++)
		v *= 10;
	if (neg)
		v = -v;
	buf_append(&c->data, &v, sizeof(v));
}

/* PostgreSQL timestamps count from 2000-01-01, the engine's from 1970-01-01. */
static int64
unix_micros(const Column *c, Timestamp ts)
{
	int64		x;

	if (TIMESTAMP_NOT_FINITE(ts))
		ereport(ERROR, (errcode(ERRCODE_FEATURE_NOT_SUPPORTED),
						errmsg("creek: column %s holds an infinite timestamp", c->name)));
	if (pg_add_s64_overflow(ts, (int64) (POSTGRES_EPOCH_JDATE - UNIX_EPOCH_JDATE) * USECS_PER_DAY, &x))
		ereport(ERROR, (errcode(ERRCODE_DATETIME_VALUE_OUT_OF_RANGE),
						errmsg("creek: column %s holds a timestamp the engine cannot represent", c->name)));
	return x;
}

static void
column_append(Column *c, Datum d, bool isnull)
{
	uint8		v = isnull ? 0 : 1;
	int32		off;

	buf_append(&c->valid, &v, 1);
	if (isnull)
		c->nulls++;
	switch (c->kind)
	{
		case CK_BOOL:
			{
				uint8		b = isnull ? 0 : DatumGetBool(d);

				buf_append(&c->data, &b, 1);
				break;
			}
		case CK_I16:
			{
				int16		x = isnull ? 0 : DatumGetInt16(d);

				buf_append(&c->data, &x, sizeof(x));
				break;
			}
		case CK_I32:
			{
				int32		x = isnull ? 0 : DatumGetInt32(d);

				buf_append(&c->data, &x, sizeof(x));
				break;
			}
		case CK_I64:
			{
				int64		x = isnull ? 0 : DatumGetInt64(d);

				buf_append(&c->data, &x, sizeof(x));
				break;
			}
		case CK_F32:
			{
				float4		x = isnull ? 0 : DatumGetFloat4(d);

				buf_append(&c->data, &x, sizeof(x));
				break;
			}
		case CK_F64:
			{
				float8		x = isnull ? 0 : DatumGetFloat8(d);

				buf_append(&c->data, &x, sizeof(x));
				break;
			}
		case CK_DATE:
			{
				int32		x = 0;

				if (!isnull)
				{
					DateADT		date = DatumGetDateADT(d);

					if (DATE_NOT_FINITE(date))
						ereport(ERROR, (errcode(ERRCODE_FEATURE_NOT_SUPPORTED),
										errmsg("creek: column %s holds an infinite date", c->name)));
					x = date + (POSTGRES_EPOCH_JDATE - UNIX_EPOCH_JDATE);
				}
				buf_append(&c->data, &x, sizeof(x));
				break;
			}
		case CK_TS:
		case CK_TSTZ:
			{
				int64		x = isnull ? 0 : unix_micros(c, DatumGetTimestamp(d));

				buf_append(&c->data, &x, sizeof(x));
				break;
			}
		case CK_DECIMAL:
			{
				if (isnull)
				{
					__int128	zero = 0;

					buf_append(&c->data, &zero, sizeof(zero));
				}
				else
					decimal_append(c, d);
				break;
			}
		case CK_TEXT:
		case CK_OTHER:
		case CK_NAME:
		case CK_BPCHAR:
			{
				if (c->offsets.len == 0)
				{
					int32		zero = 0;

					buf_append(&c->offsets, &zero, sizeof(zero));
				}
				if (!isnull)
				{
					if (c->kind == CK_TEXT)
					{
						text	   *t = DatumGetTextPP(d);

						buf_append(&c->data, VARDATA_ANY(t), VARSIZE_ANY_EXHDR(t));
					}
					else if (c->kind == CK_BPCHAR)
					{
						text	   *t = DatumGetTextPP(d);
						const char *p = VARDATA_ANY(t);
						Size		n = VARSIZE_ANY_EXHDR(t);

						while (n > 0 && p[n - 1] == ' ')
							n--;
						buf_append(&c->data, p, n);
					}
					else if (c->kind == CK_NAME)
					{
						const char *p = NameStr(*DatumGetName(d));

						buf_append(&c->data, p, strnlen(p, NAMEDATALEN));
					}
					else
					{
						char	   *s = OutputFunctionCall(&c->out, d);

						buf_append(&c->data, s, strlen(s));
					}
				}
				if (c->data.len > PG_INT32_MAX)
					ereport(ERROR, (errcode(ERRCODE_PROGRAM_LIMIT_EXCEEDED),
									errmsg("creek: column %s holds more than 2 GB of text", c->name)));
				off = (int32) c->data.len;
				buf_append(&c->offsets, &off, sizeof(off));
				break;
			}
	}
}

static char *
bitmap_of(const Buf *bytes, int64 rows)
{
	char	   *bits = MemoryContextAllocHuge(CurrentMemoryContext, (rows + 7) / 8 + 1);

	memset(bits, 0, (rows + 7) / 8 + 1);
	for (int64 i = 0; i < rows; i++)
		if (bytes->p[i])
			bits[i / 8] |= (char) (1 << (i % 8));
	return bits;
}

static void
arrow_release_schema(struct ArrowSchema *s)
{
	s->release = NULL;			/* memory belongs to the refresh's memory context */
}

static void
arrow_release_array(struct ArrowArray *a)
{
	a->release = NULL;
}

/* A record batch over the columns; everything lives in CurrentMemoryContext. */
static void
make_arrow(Column *cols, int ncols, int64 rows, struct ArrowSchema *schema, struct ArrowArray *array)
{
	struct ArrowSchema **cs = palloc0(sizeof(void *) * ncols);
	struct ArrowArray **ca = palloc0(sizeof(void *) * ncols);
	static const void *no_buffers[1] = {NULL};
	static char empty_text[1] = {0};
	static int32 zero_offset[1] = {0};

	for (int i = 0; i < ncols; i++)
	{
		Column	   *c = &cols[i];

		cs[i] = palloc0(sizeof(struct ArrowSchema));
		cs[i]->format = arrow_format_of(c);
		cs[i]->name = c->name;
		cs[i]->flags = ARROW_FLAG_NULLABLE;
		cs[i]->release = arrow_release_schema;

		ca[i] = palloc0(sizeof(struct ArrowArray));
		ca[i]->length = rows;
		ca[i]->null_count = c->nulls;
		ca[i]->release = arrow_release_array;
		c->validity_bitmap = c->nulls ? bitmap_of(&c->valid, rows) : NULL;
		c->buffers[0] = c->validity_bitmap;
		if (is_string_kind(c->kind))
		{
			ca[i]->n_buffers = 3;
			c->buffers[1] = c->offsets.len ? (const void *) c->offsets.p : (const void *) zero_offset;
			c->buffers[2] = c->data.len ? (const void *) c->data.p : (const void *) empty_text;
		}
		else
		{
			ca[i]->n_buffers = 2;
			if (c->kind == CK_BOOL)
				c->bool_bitmap = bitmap_of(&c->data, rows);
			if (c->kind == CK_DECIMAL && c->data.len)
			{
				/* 128-bit values: 16-byte aligned for the reader */
				char	   *raw = MemoryContextAllocHuge(CurrentMemoryContext, c->data.len + 16);
				char	   *aligned = (char *) TYPEALIGN(16, raw);

				memcpy(aligned, c->data.p, c->data.len);
				c->buffers[1] = aligned;
			}
			else
				c->buffers[1] = c->kind == CK_BOOL ? c->bool_bitmap : (c->data.p ? c->data.p : empty_text);
		}
		ca[i]->buffers = c->buffers;
	}
	memset(schema, 0, sizeof(*schema));
	schema->format = "+s";
	schema->name = "";
	schema->n_children = ncols;
	schema->children = cs;
	schema->release = arrow_release_schema;
	memset(array, 0, sizeof(*array));
	array->length = rows;
	array->n_buffers = 1;
	array->buffers = no_buffers;
	array->n_children = ncols;
	array->children = ca;
	array->release = arrow_release_array;
}

/* ---------------------------------------------------------------------------------------------
 * Refresh: PostgreSQL tables -> creekdb tables.
 */

typedef struct TableToLoad
{
	bool		is_rel;
	char	   *label;
	Oid			relid;
	char	   *key;			/* node: key column; rel: source column */
	char	   *dst;			/* rel: target column */
	char	   *src_label;
	char	   *dst_label;
	char	   *relname;		/* for messages */
	char	   *valid_from;		/* valid time: the column a row holds from; NULL = the table has none */
	char	   *valid_to;		/* the column it holds until (exclusive); NULL = no end */
	ColKind		time_kind;		/* of the period the copy keeps: CK_TS, CK_DATE or CK_I64 */
	int			ncols;
	Column	   *cols;			/* rel: source, target, then the properties; with valid time, the
								 * period in CREEK_VALID_FROM / CREEK_VALID_TO comes last */
	int64		rows;
} TableToLoad;

/*
 * Valid time. A table mapped with valid_from gets two more properties in the GPU copy, the same
 * names and one type in every table of a graph, declared VALID TIME (and EVENT TIME on rel tables):
 *   _valid_from  the valid_from column: timestamptz / timestamp -> TIMESTAMP (UTC), date -> DATE,
 *                bigint / integer / smallint -> INT64. Never NULL (a NULL fails the refresh): the
 *                engine treats a NULL start differently in different query shapes.
 *   _valid_to    the valid_to column; NULL for no column, a NULL value or 'infinity' (still valid);
 *                a value before _valid_from is stored as _valid_from (an empty period: in no snapshot,
 *                as the comparison valid_from <= t AND t < valid_to says).
 * The mapped columns themselves stay properties under their own names and types, as before. One pair
 * of names lets a pattern over several tables take a time clause (the engine needs equal names there)
 * and one temporal projection cover every rel table.
 */
#define CREEK_VALID_FROM "_valid_from"
#define CREEK_VALID_TO "_valid_to"

/* The kind of period a valid-time column gives (CK_TS, CK_DATE, CK_I64); ERROR for other types. */
static ColKind
time_kind_of(const TableToLoad *t, const char *column, Oid typid, int32 typmod)
{
	int			precision,
				scale;

	switch (kind_of(typid, typmod, &precision, &scale))
	{
		case CK_TS:
		case CK_TSTZ:
			return CK_TS;
		case CK_DATE:
			return CK_DATE;
		case CK_I16:
		case CK_I32:
		case CK_I64:
			return CK_I64;
		default:
			break;
	}
	ereport(ERROR, (errcode(ERRCODE_DATATYPE_MISMATCH),
					errmsg("creek: column %s of %s is %s, which cannot hold a valid time", column, t->relname,
						   format_type_be(typid)),
					errhint("Valid-time columns are timestamptz, timestamp, date, bigint, integer or smallint.")));
	return CK_OTHER;			/* not reached */
}

static const char *
time_kind_name(ColKind k)
{
	return k == CK_TS ? "timestamp" : k == CK_DATE ? "date" : "integer";
}

/*
 * Checks the valid-time declarations of a graph's tables against the tables as they are now (the
 * mapping checked them when it was made; columns can have changed since) and sets time_kind. Returns
 * whether the graph uses time. Needs the tables locked.
 */
static bool
resolve_valid_time(List *tables, const char *graph)
{
	ListCell   *lc;
	TableToLoad *first = NULL;

	foreach(lc, tables)
	{
		TableToLoad *t = lfirst(lc);
		Relation	rel;
		TupleDesc	desc;
		ColKind		kinds[2];
		const char *columns[2] = {t->valid_from, t->valid_to};

		if (!t->valid_from)
		{
			if (t->valid_to)
				ereport(ERROR, (errcode(ERRCODE_INVALID_PARAMETER_VALUE),
								errmsg("creek: table %s is mapped with valid_to but no valid_from", t->relname)));
			continue;
		}
		if (t->valid_to && strcmp(t->valid_from, t->valid_to) == 0)
			ereport(ERROR, (errcode(ERRCODE_INVALID_PARAMETER_VALUE),
							errmsg("creek: valid_from and valid_to of table %s are the same column", t->relname)));
		rel = relation_open(t->relid, AccessShareLock);
		desc = RelationGetDescr(rel);
		for (int k = 0; k < 2; k++)
		{
			bool		found = false;

			if (!columns[k])
				continue;
			for (int i = 0; i < desc->natts && !found; i++)
			{
				Form_pg_attribute att = TupleDescAttr(desc, i);

				if (att->attisdropped || strcmp(NameStr(att->attname), columns[k]) != 0)
					continue;
				kinds[k] = time_kind_of(t, columns[k], att->atttypid, att->atttypmod);
				found = true;
			}
			if (!found)
				ereport(ERROR, (errcode(ERRCODE_UNDEFINED_COLUMN),
								errmsg("creek: table %s has no column %s (its valid-time column)", t->relname, columns[k])));
		}
		relation_close(rel, NoLock);
		if (t->valid_to && kinds[1] != kinds[0])
			ereport(ERROR, (errcode(ERRCODE_DATATYPE_MISMATCH),
							errmsg("creek: in table %s valid_from (%s) is a %s and valid_to (%s) is a %s", t->relname,
								   t->valid_from, time_kind_name(kinds[0]), t->valid_to, time_kind_name(kinds[1]))));
		t->time_kind = kinds[0];
		if (first && first->time_kind != t->time_kind)
			ereport(ERROR, (errcode(ERRCODE_DATATYPE_MISMATCH),
							errmsg("creek: graph \"%s\" mixes kinds of valid time: %s of %s is a %s, %s of %s is a %s", graph,
								   first->valid_from, first->relname, time_kind_name(first->time_kind),
								   t->valid_from, t->relname, time_kind_name(t->time_kind)),
							errhint("All valid-time columns of a graph are timestamps, or dates, or integers.")));
		if (!first)
			first = t;
	}
	if (!first)
		return false;
	/* The period's two property names must be free in every table of the graph. */
	foreach(lc, tables)
	{
		TableToLoad *t = lfirst(lc);

		if (get_attnum(t->relid, CREEK_VALID_FROM) != InvalidAttrNumber ||
			get_attnum(t->relid, CREEK_VALID_TO) != InvalidAttrNumber)
			ereport(ERROR, (errcode(ERRCODE_DUPLICATE_COLUMN),
							errmsg("creek: table %s has a column named %s or %s; a graph with valid time keeps those names for itself",
								   t->relname, CREEK_VALID_FROM, CREEK_VALID_TO)));
	}
	return true;
}

/* A valid-time value as the period stores it: microseconds since 1970 (CK_TS), days since 1970
 * (CK_DATE) or the integer. *infinite: +1 / -1 for 'infinity' / '-infinity' (then no value). */
static int64
time_value(const Column *c, Datum d, int *infinite)
{
	*infinite = 0;
	switch (c->kind)
	{
		case CK_TS:
		case CK_TSTZ:
			{
				Timestamp	ts = DatumGetTimestamp(d);

				if (TIMESTAMP_NOT_FINITE(ts))
				{
					*infinite = TIMESTAMP_IS_NOEND(ts) ? 1 : -1;
					return 0;
				}
				return unix_micros(c, ts);
			}
		case CK_DATE:
			{
				DateADT		date = DatumGetDateADT(d);

				if (DATE_NOT_FINITE(date))
				{
					*infinite = DATE_IS_NOEND(date) ? 1 : -1;
					return 0;
				}
				return (int64) date + (POSTGRES_EPOCH_JDATE - UNIX_EPOCH_JDATE);
			}
		case CK_I16:
			return DatumGetInt16(d);
		case CK_I32:
			return DatumGetInt32(d);
		case CK_I64:
			return DatumGetInt64(d);
		default:
			elog(ERROR, "creek: column %s is not a valid-time column", c->name);
	}
	return 0;
}

/* Appends to a period column (CK_TS, CK_I64: 8 bytes; CK_DATE: 4). */
static void
period_append(Column *c, int64 value, bool isnull)
{
	uint8		v = isnull ? 0 : 1;

	buf_append(&c->valid, &v, 1);
	if (isnull)
	{
		c->nulls++;
		value = 0;
	}
	if (c->kind == CK_DATE)
	{
		int32		x = (int32) value;

		buf_append(&c->data, &x, sizeof(x));
	}
	else
		buf_append(&c->data, &value, sizeof(value));
}

static char *
backquote(const char *ident)
{
	StringInfoData s;

	initStringInfo(&s);
	appendStringInfoChar(&s, '`');
	for (const char *p = ident; *p; p++)
	{
		if (*p == '`')
			appendStringInfoChar(&s, '`');
		appendStringInfoChar(&s, *p);
	}
	appendStringInfoChar(&s, '`');
	return s.data;
}

static char *
spi_text(int row, int col)
{
	return SPI_getvalue(SPI_tuptable->vals[row], SPI_tuptable->tupdesc, col);
}

/* Columns of the table in attribute order, the given ones first. Names come from the relation's
 * descriptor, types (and typmods) from the cursor's result descriptor. */
static void
read_table(TableToLoad *t, MemoryContext keep)
{
	StringInfoData sql;
	int			n = 0;
	char	  **names;
	int			first = t->is_rel ? 2 : 1;
	const char *firsts[2] = {t->key, t->dst};
	Portal		portal;
	MemoryContext batch = AllocSetContextCreate(CurrentMemoryContext, "creek batch", ALLOCSET_DEFAULT_SIZES);
	Datum	   *values;
	bool	   *nulls;
	Relation	rel;
	TupleDesc	desc;
	TupleDesc	result;
	int			from_at = -1,	/* the valid-time columns among the n read */
				to_at = -1;
	int			total;			/* n, plus the period's two columns */

	rel = relation_open(t->relid, AccessShareLock);
	if (rel->rd_rel->relkind != RELKIND_RELATION && rel->rd_rel->relkind != RELKIND_PARTITIONED_TABLE)
		ereport(ERROR, (errcode(ERRCODE_WRONG_OBJECT_TYPE),
						errmsg("creek: %s is not a table (creek maps ordinary and partitioned tables only)", t->relname)));
	desc = RelationGetDescr(rel);
	names = palloc0(sizeof(char *) * Max(desc->natts, 1));
	{
		int			k = first;
		int			live = 0;

		for (int i = 0; i < desc->natts; i++)
			if (!TupleDescAttr(desc, i)->attisdropped)
				live++;
		for (int i = 0; i < desc->natts; i++)
		{
			Form_pg_attribute att = TupleDescAttr(desc, i);
			const char *name = NameStr(att->attname);
			int			slot = -1;

			if (att->attisdropped)
				continue;
			for (int f = 0; f < first; f++)
				if (strcmp(name, firsts[f]) == 0)
					slot = f;
			if (slot < 0)
			{
				if (k >= live)
					ereport(ERROR, (errcode(ERRCODE_UNDEFINED_COLUMN),
									errmsg("creek: table %s lacks a mapped key or endpoint column", t->relname)));
				slot = k++;
			}
			names[slot] = MemoryContextStrdup(keep, name);
		}
		if (k != live)
			ereport(ERROR, (errcode(ERRCODE_UNDEFINED_COLUMN),
							errmsg("creek: table %s lacks a mapped key or endpoint column", t->relname)));
		n = live;
	}
	relation_close(rel, NoLock);	/* the lock stays to the end of the transaction */

	initStringInfo(&sql);
	appendStringInfoString(&sql, "SELECT ");
	for (int i = 0; i < n; i++)
		appendStringInfo(&sql, "%s%s", i ? ", " : "", quote_identifier(names[i]));
	appendStringInfo(&sql, " FROM %s",
					 quote_qualified_identifier(get_namespace_name(get_rel_namespace(t->relid)),
												get_rel_name(t->relid)));

	portal = SPI_cursor_open_with_args(NULL, sql.data, 0, NULL, NULL, NULL, true, 0);
	result = portal->tupDesc;
	if (result->natts != n)
		elog(ERROR, "creek: reading %s returned %d columns, expected %d", t->relname, result->natts, n);
	total = n + (t->valid_from ? 2 : 0);
	t->ncols = total;
	t->cols = MemoryContextAllocZero(keep, sizeof(Column) * total);
	for (int i = 0; i < n; i++)
	{
		Column	   *c = &t->cols[i];
		Form_pg_attribute att = TupleDescAttr(result, i);

		c->name = names[i];
		c->kind = kind_of(att->atttypid, att->atttypmod, &c->precision, &c->scale);
		if (c->kind == CK_OTHER)
		{
			Oid			outfn;
			bool		varlena;

			getTypeOutputInfo(att->atttypid, &outfn, &varlena);
			fmgr_info_cxt(outfn, &c->out, keep);
		}
		/* The types are those resolve_valid_time saw: the table has been locked since. */
		if (t->valid_from && strcmp(names[i], t->valid_from) == 0)
			from_at = i;
		if (t->valid_to && strcmp(names[i], t->valid_to) == 0)
			to_at = i;
		if ((i == from_at || i == to_at) &&
			time_kind_of(t, names[i], att->atttypid, att->atttypmod) != t->time_kind)
			elog(ERROR, "creek: valid-time column %s of %s changed its type during the refresh", names[i], t->relname);
	}
	if (t->valid_from)
	{
		if (from_at < 0 || (t->valid_to && to_at < 0))
			ereport(ERROR, (errcode(ERRCODE_UNDEFINED_COLUMN),
							errmsg("creek: table %s lacks a mapped valid-time column", t->relname)));
		t->cols[n].name = MemoryContextStrdup(keep, CREEK_VALID_FROM);
		t->cols[n].kind = t->time_kind;
		t->cols[n + 1].name = MemoryContextStrdup(keep, CREEK_VALID_TO);
		t->cols[n + 1].kind = t->time_kind;
	}

	values = palloc(sizeof(Datum) * n);
	nulls = palloc(sizeof(bool) * n);
	column_context = keep;
	for (;;)
	{
		SPI_cursor_fetch(portal, true, CREEK_FETCH_ROWS);
		if (SPI_processed == 0)
			break;
		for (uint64 r = 0; r < SPI_processed; r++)
		{
			/* detoasting and printing allocate in the batch context; buffers grow in `keep` */
			MemoryContext old = MemoryContextSwitchTo(batch);

			heap_deform_tuple(SPI_tuptable->vals[r], SPI_tuptable->tupdesc, values, nulls);
			if (from_at >= 0)
			{
				int			infinite = 0;
				int64		from,
							to = 0;
				bool		open_end = true;

				if (nulls[from_at])
					ereport(ERROR, (errcode(ERRCODE_NOT_NULL_VIOLATION),
									errmsg("creek: column %s of %s is NULL in a row; a valid_from column needs a value in every row",
										   t->valid_from, t->relname),
									errhint("Give those rows a start, or map the table without valid time.")));
				from = time_value(&t->cols[from_at], values[from_at], &infinite);
				if (infinite)
					ereport(ERROR, (errcode(ERRCODE_FEATURE_NOT_SUPPORTED),
									errmsg("creek: column %s of %s holds an infinite value; a valid_from column needs a finite value in every row",
										   t->valid_from, t->relname)));
				if (to_at >= 0 && !nulls[to_at])
				{
					to = time_value(&t->cols[to_at], values[to_at], &infinite);
					if (infinite)
						nulls[to_at] = true;	/* the engine has no infinite value: the property reads NULL */
					if (infinite < 0)
						to = from;		/* '-infinity': ended before it began, an empty period */
					open_end = infinite > 0;	/* 'infinity': no end */
				}
				if (!open_end && to < from)
					to = from;
				period_append(&t->cols[n], from, false);
				period_append(&t->cols[n + 1], to, open_end);
			}
			for (int i = 0; i < n; i++)
				column_append(&t->cols[i], values[i], nulls[i]);
			MemoryContextSwitchTo(old);
			t->rows++;
		}
		SPI_freetuptable(SPI_tuptable);
		MemoryContextReset(batch);
		CHECK_FOR_INTERRUPTS();
	}
	SPI_cursor_close(portal);
	MemoryContextDelete(batch);
}

static void
load_into_engine(CreekGraphDb *db, TableToLoad *t)
{
	StringInfoData ddl;
	char	   *error = NULL;
	struct ArrowSchema schema;
	struct ArrowArray array;
	char	   *source = psprintf("creek_load_%s", t->label);
	int			first = t->is_rel ? 2 : 1;

	initStringInfo(&ddl);
	if (t->is_rel)
		appendStringInfo(&ddl, "CREATE REL TABLE %s(FROM %s TO %s", backquote(t->label),
						 backquote(t->src_label), backquote(t->dst_label));
	else
		appendStringInfo(&ddl, "CREATE NODE TABLE %s(", backquote(t->label));
	for (int i = t->is_rel ? first : 0; i < t->ncols; i++)
		appendStringInfo(&ddl, "%s%s %s", (i > 0) ? ", " : "", backquote(t->cols[i].name),
						 creekdb_type_of(&t->cols[i]));
	if (!t->is_rel)
		appendStringInfo(&ddl, ", PRIMARY KEY(%s)", backquote(t->key));
	if (t->valid_from)
	{
		appendStringInfo(&ddl, ", VALID TIME (%s, %s)", backquote(CREEK_VALID_FROM), backquote(CREEK_VALID_TO));
		/* the start is also the moment a relationship happens, for time-respecting paths */
		if (t->is_rel)
			appendStringInfo(&ddl, ", EVENT TIME (%s)", backquote(CREEK_VALID_FROM));
	}
	appendStringInfoChar(&ddl, ')');
	if (!creek_engine_exec(db, ddl.data, &error))
		engine_failed(ddl.data, error);

	make_arrow(t->cols, t->ncols, t->rows, &schema, &array);
	if (!creek_engine_register_arrow(db, source, &schema, &array, &error))
		engine_failed(psprintf("loading table %s", t->relname), error);
	if (!creek_engine_exec(db, psprintf("COPY %s FROM %s", backquote(t->label), backquote(source)), &error))
	{
		creek_engine_unregister(db, source);
		engine_failed(psprintf("loading table %s", t->relname), error);
	}
	creek_engine_unregister(db, source);
}

/* Needs a transaction. Errors when `roleid` may not read every table of the copy (they may have been
 * unmapped since the refresh: the copy still holds their rows). */
static void
check_loaded_access(LoadedGraph *g, Oid roleid)
{
	for (int i = 0; i < g->nrelids; i++)
		creek_check_relation(g->relids[i], roleid, g->name);
}

/* The same as a yes/no, for worker_status. Needs a transaction. */
static bool
loaded_readable(LoadedGraph *g, Oid roleid)
{
	for (int i = 0; i < g->nrelids; i++)
	{
		HeapTuple	tuple = SearchSysCache1(RELOID, ObjectIdGetDatum(g->relids[i]));
		Form_pg_class form;
		bool		ok;

		if (!HeapTupleIsValid(tuple))
			return false;
		form = (Form_pg_class) GETSTRUCT(tuple);
		ok = !form->relrowsecurity &&
			object_aclcheck(NamespaceRelationId, form->relnamespace, roleid, ACL_USAGE) == ACLCHECK_OK &&
			pg_class_aclcheck(g->relids[i], roleid, ACL_SELECT) == ACLCHECK_OK;
		ReleaseSysCache(tuple);
		if (!ok)
			return false;
	}
	return true;
}

static bool
looks_like_out_of_memory(const char *message)
{
	static const char *const needles[] = {"out of memory", "memory limit", "memoryallocation", "bad_alloc",
	"out of device memory"};
	char	   *lower;
	bool		found = false;

	if (!message)
		return false;
	lower = str_tolower(message, strlen(message), C_COLLATION_OID);
	for (int i = 0; i < lengthof(needles) && !found; i++)
		found = strstr(lower, needles[i]) != NULL;
	pfree(lower);
	return found;
}

/* A new GPU database with the tables, or NULL with the error in *err (the error state is flushed:
 * this runs outside any transaction). */
static char *
string_literal(const char *s)
{
	StringInfoData out;

	initStringInfo(&out);
	appendStringInfoChar(&out, '\'');
	for (const char *p = s; *p; p++)
	{
		if (*p == '\'' || *p == '\\')
			appendStringInfoChar(&out, '\\');
		appendStringInfoChar(&out, *p);
	}
	appendStringInfoChar(&out, '\'');
	return out.data;
}

/* PROJECT_GRAPH('<graph>', [node tables], [rel tables]): one projected graph named after the graph,
 * made on the connection creek.cypher uses before it is restricted (projected graphs are per connection
 * and a restricted connection cannot make one), so the graph algorithms can run on it. */
static char *
projection_statement(const char *graph, List *tables)
{
	StringInfoData q;
	ListCell   *lc;
	bool		first;

	initStringInfo(&q);
	appendStringInfo(&q, "CALL PROJECT_GRAPH(%s, [", string_literal(graph));
	first = true;
	foreach(lc, tables)
	{
		TableToLoad *t = lfirst(lc);

		if (t->is_rel)
			continue;
		appendStringInfo(&q, "%s%s", first ? "" : ", ", string_literal(t->label));
		first = false;
	}
	appendStringInfoString(&q, "], [");
	first = true;
	foreach(lc, tables)
	{
		TableToLoad *t = lfirst(lc);

		if (!t->is_rel)
			continue;
		appendStringInfo(&q, "%s%s", first ? "" : ", ", string_literal(t->label));
		first = false;
	}
	appendStringInfoString(&q, "])");
	return q.data;
}

/*
 * PROJECT_TEMPORAL_GRAPH('<graph>', [their end node tables], [rel tables with valid time], '_valid_from'):
 * the graph the T_* functions walk in time order, each relationship at its valid_from. Temporal
 * projections belong to the engine database (one per graph here), so the loading connection defines it
 * and the restricted one, which can neither define nor drop one, reads it. NULL when no rel table has
 * valid time.
 */
static char *
temporal_projection_statement(const char *graph, List *tables)
{
	StringInfoData q;
	StringInfoData rels;
	ListCell   *lc;
	ListCell   *lc2;
	bool		first = true;

	initStringInfo(&rels);
	foreach(lc, tables)
	{
		TableToLoad *t = lfirst(lc);

		if (!t->is_rel || !t->valid_from)
			continue;
		appendStringInfo(&rels, "%s%s", rels.len ? ", " : "", string_literal(t->label));
	}
	if (rels.len == 0)
		return NULL;
	initStringInfo(&q);
	appendStringInfo(&q, "CALL PROJECT_TEMPORAL_GRAPH(%s, [", string_literal(graph));
	foreach(lc, tables)
	{
		TableToLoad *n = lfirst(lc);
		bool		used = false;

		if (n->is_rel)
			continue;
		foreach(lc2, tables)
		{
			TableToLoad *r = lfirst(lc2);

			if (r->is_rel && r->valid_from &&
				(strcmp(r->src_label, n->label) == 0 || strcmp(r->dst_label, n->label) == 0))
				used = true;
		}
		if (!used)
			continue;
		appendStringInfo(&q, "%s%s", first ? "" : ", ", string_literal(n->label));
		first = false;
	}
	appendStringInfo(&q, "], [%s], %s)", rels.data, string_literal(CREEK_VALID_FROM));
	return q.data;
}

/* *temporal_note: why the graph has no temporal projection although rel tables have valid time (the
 * engine refuses one over node or rel tables whose properties of one name differ in type); NULL
 * otherwise. The graph is served either way: only T_*('<graph>', ...) is missing then. */
static CreekGraphDb *
build_graph_db(const char *graph, List *tables, MemoryContext work, ErrorData **err, char **temporal_note)
{
	CreekGraphDb *volatile db = NULL;

	*temporal_note = NULL;
	PG_TRY();
	{
		char	   *error = NULL;
		char	   *temporal = temporal_projection_statement(graph, tables);
		ListCell   *lc;

		db = creek_engine_open_graph((uint64) creek_gpu_memory_mb << 20, (uint64) creek_host_memory_mb << 20,
									 creek_query_timeout_ms, &error);
		if (!db)
			engine_failed("opening the graph's GPU database", error);
		/* node tables first (ORDER BY is_rel) */
		foreach(lc, tables)
			load_into_engine(db, lfirst(lc));
		if (temporal && !creek_engine_exec(db, temporal, &error))
		{
			if (creek_engine_error_is_fatal(error) || looks_like_out_of_memory(error))
				engine_failed("projecting the graph for the temporal functions", error);
			*temporal_note = MemoryContextStrdup(work, error);
			error = NULL;
		}
		if (!creek_engine_finish(db, projection_statement(graph, tables), &error))
			engine_failed("projecting the graph for the algorithms", error);
	}
	PG_CATCH();
	{
		creek_engine_reset_after_error();
		MemoryContextSwitchTo(work);
		*err = CopyErrorData();
		FlushErrorState();
		if (db)
			creek_engine_close_graph(db);
		db = NULL;
	}
	PG_END_TRY();
	return db;
}

/*
 * Refresh. Failure modes:
 *   - reading PostgreSQL fails (privileges, a dropped table, a bad value): nothing changes, the old
 *     copy (if any) is still served;
 *   - building the new copy fails: the old copy is still served (both are in GPU memory while the new
 *     one loads); if it failed for lack of memory and an old copy exists, the old copy is dropped and
 *     the load tried once more; should that fail too, the graph is not loaded and the error says so.
 */
static char *
do_refresh(const char *graph, Oid roleid)
{
	MemoryContext work = AllocSetContextCreate(TopMemoryContext, "creek refresh", ALLOCSET_DEFAULT_SIZES);
	MemoryContext old = MemoryContextSwitchTo(work);
	char	   *result = NULL;

	PG_TRY();
	{
		Oid			argtypes[1] = {TEXTOID};
		Datum		args[1] = {CStringGetTextDatum(graph)};
		List	   *tables = NIL;
		ListCell   *lc;
		double		t0 = now_ms(),
					t_read,
					t_load;
		CreekGraphDb *db;
		LoadedGraph *slot;
		StringInfoData stats;
		bool		firstitem;
		ErrorData  *err = NULL;
		Oid		   *relids;
		int			nrelids = 0;
		int64		generation = 0;
		Oid			owner = InvalidOid;
		bool		uses_time;
		char	   *temporal_note = NULL;

		if (engine_error)
			ereport(ERROR, (errcode(ERRCODE_OBJECT_NOT_IN_PREREQUISITE_STATE), errmsg("%s", engine_error)));
		if (GetDatabaseEncoding() != PG_UTF8)
			ereport(ERROR, (errcode(ERRCODE_FEATURE_NOT_SUPPORTED),
							errmsg("the database encoding is %s; creek needs UTF8", GetDatabaseEncodingName())));

		/*
		 * 1. Read every mapped table under one snapshot, after checking the caller may read them. The
		 * transaction starts in the request's context: commit and abort go back to the context current
		 * at its start, and `work` is gone by the time an error aborts it.
		 */
		MemoryContextSwitchTo(old);
		SetCurrentStatementStartTimestamp();
		StartTransactionCommand();
		MemoryContextSwitchTo(work);
		XactIsoLevel = XACT_REPEATABLE_READ;
		if (SPI_connect() != SPI_OK_CONNECT)
			elog(ERROR, "creek: SPI_connect failed");
		PushActiveSnapshot(GetTransactionSnapshot());
		pgstat_report_activity(STATE_RUNNING, "creek refresh");

		/* The definition: its generation, and its owner (only the owner or a superuser may replace the copy). */
		if (SPI_execute_with_args("SELECT generation, owner::pg_catalog.oid FROM creek.graphs "
								  "WHERE name OPERATOR(pg_catalog.=) $1", 1, argtypes, args, NULL, true, 1) != SPI_OK_SELECT)
			elog(ERROR, "creek: reading creek.graphs failed");
		if (SPI_processed == 0)
			ereport(ERROR, (errcode(ERRCODE_UNDEFINED_OBJECT), errmsg("graph \"%s\" does not exist", graph)));
		{
			bool		isnull;

			generation = DatumGetInt64(SPI_getbinval(SPI_tuptable->vals[0], SPI_tuptable->tupdesc, 1, &isnull));
			owner = DatumGetObjectId(SPI_getbinval(SPI_tuptable->vals[0], SPI_tuptable->tupdesc, 2, &isnull));
		}

		if (SPI_execute_with_args("SELECT false, label, relid::pg_catalog.oid, key_column::pg_catalog.text, NULL, NULL, NULL, "
								  "relid::pg_catalog.text, valid_from::pg_catalog.text, valid_to::pg_catalog.text "
								  "FROM creek.node_tables WHERE graph OPERATOR(pg_catalog.=) $1 "
								  "UNION ALL SELECT true, label, relid::pg_catalog.oid, src_column::pg_catalog.text, "
								  "dst_column::pg_catalog.text, src_label, dst_label, relid::pg_catalog.text, "
								  "valid_from::pg_catalog.text, valid_to::pg_catalog.text "
								  "FROM creek.rel_tables WHERE graph OPERATOR(pg_catalog.=) $1 "
								  "ORDER BY 1, 2", 1, argtypes, args, NULL, true, 0) != SPI_OK_SELECT)
			elog(ERROR, "creek: reading the graph catalog failed");
		if (SPI_processed == 0)
			ereport(ERROR, (errcode(ERRCODE_UNDEFINED_OBJECT),
							errmsg("graph \"%s\" has no tables (or does not exist)", graph)));
		relids = MemoryContextAlloc(work, sizeof(Oid) * SPI_processed);
		for (uint64 i = 0; i < SPI_processed; i++)
		{
			TableToLoad *t = MemoryContextAllocZero(work, sizeof(TableToLoad));
			MemoryContext spi = MemoryContextSwitchTo(work);

			t->is_rel = strcmp(spi_text(i, 1), "t") == 0;
			t->label = MemoryContextStrdup(work, spi_text(i, 2));
			t->relid = (Oid) strtoul(spi_text(i, 3), NULL, 10);
			t->key = MemoryContextStrdup(work, spi_text(i, 4));
			if (t->is_rel)
			{
				t->dst = MemoryContextStrdup(work, spi_text(i, 5));
				t->src_label = MemoryContextStrdup(work, spi_text(i, 6));
				t->dst_label = MemoryContextStrdup(work, spi_text(i, 7));
			}
			if (spi_text(i, 9))
				t->valid_from = MemoryContextStrdup(work, spi_text(i, 9));
			if (spi_text(i, 10))
				t->valid_to = MemoryContextStrdup(work, spi_text(i, 10));
			tables = lappend(tables, t);
			MemoryContextSwitchTo(spi);
			t->relname = MemoryContextStrdup(work, spi_text(i, 8));
			relids[nrelids++] = t->relid;
		}
		/* the same tables the caller's backend checked, now as this transaction sees the mapping */
		foreach(lc, tables)
			creek_check_relation(((TableToLoad *) lfirst(lc))->relid, roleid, graph);
		creek_check_owner(roleid, owner, graph);
		/*
		 * No partition or inheritance child may be a foreign table. ShareUpdateExclusiveLock on the
		 * tables and every member keeps new ones from being attached until this transaction ends (it
		 * does not block reads or writes; it waits for a running VACUUM or CREATE INDEX CONCURRENTLY).
		 */
		foreach(lc, tables)
		{
			Oid			relid = ((TableToLoad *) lfirst(lc))->relid;

			LockRelationOid(relid, ShareUpdateExclusiveLock);
			creek_check_members(relid, graph, ShareUpdateExclusiveLock);
		}
		uses_time = resolve_valid_time(tables, graph);
		foreach(lc, tables)
			read_table(lfirst(lc), work);
		SPI_finish();
		PopActiveSnapshot();
		CommitTransactionCommand();
		MemoryContextSwitchTo(work);
		t_read = now_ms();

		/* 2. Build the new GPU copy beside the old one, then replace it. */
		slot = find_graph(graph);
		if (!slot)
		{
			for (int i = 0; i < CREEK_MAX_GRAPHS && !slot; i++)
				if (!graphs[i].db)
					slot = &graphs[i];
			if (!slot)
				ereport(ERROR, (errcode(ERRCODE_PROGRAM_LIMIT_EXCEEDED),
								errmsg("the worker holds %d graphs already", CREEK_MAX_GRAPHS)));
		}
		db = build_graph_db(graph, tables, work, &err, &temporal_note);
		if (!db && slot->db && !exit_after_reply && looks_like_out_of_memory(err->message))
		{
			ereport(LOG, (errmsg("creek worker: refreshing graph \"%s\" ran out of memory beside its old copy; "
								 "dropping the old copy and trying again", graph)));
			unload_slot(slot);
			err = NULL;
			db = build_graph_db(graph, tables, work, &err, &temporal_note);
			if (!db)
				ereport(ERROR, (errcode(err->sqlerrcode), errmsg("%s", err->message),
								errdetail("The old copy was dropped to make room, so graph \"%s\" is not loaded now.", graph),
								err->context ? errcontext("%s", err->context) : 0));
		}
		if (!db)
			ereport(ERROR, (errcode(err->sqlerrcode), errmsg("%s", err->message),
							slot->db ? errdetail("The previous copy of graph \"%s\" is still served.", graph)
							: errdetail("Graph \"%s\" is not loaded.", graph),
							err->context ? errcontext("%s", err->context) : 0));
		t_load = now_ms();

		initStringInfo(&stats);
		appendStringInfoString(&stats, "{\"graph\":");
		escape_json(&stats, graph);
		appendStringInfoString(&stats, ",\"nodes\":{");
		firstitem = true;
		foreach(lc, tables)
		{
			TableToLoad *t = lfirst(lc);

			if (t->is_rel)
				continue;
			appendStringInfoString(&stats, firstitem ? "" : ",");
			escape_json(&stats, t->label);
			appendStringInfo(&stats, ":%lld", (long long) t->rows);
			firstitem = false;
		}
		appendStringInfoString(&stats, "},\"rels\":{");
		firstitem = true;
		foreach(lc, tables)
		{
			TableToLoad *t = lfirst(lc);

			if (!t->is_rel)
				continue;
			appendStringInfoString(&stats, firstitem ? "" : ",");
			escape_json(&stats, t->label);
			appendStringInfo(&stats, ":%lld", (long long) t->rows);
			firstitem = false;
		}
		appendStringInfoChar(&stats, '}');
		if (uses_time)
		{
			/* "time": the tables with valid time, [valid_from, valid_to] each, and the temporal projection. */
			bool		projected = false;
			ColKind		kind = CK_I64;

			appendStringInfoString(&stats, ",\"time\":{\"tables\":{");
			firstitem = true;
			foreach(lc, tables)
			{
				TableToLoad *t = lfirst(lc);

				if (!t->valid_from)
					continue;
				kind = t->time_kind;
				projected = projected || t->is_rel;
				appendStringInfoString(&stats, firstitem ? "" : ",");
				escape_json(&stats, t->label);
				appendStringInfoString(&stats, ":[");
				escape_json(&stats, t->valid_from);
				appendStringInfoChar(&stats, ',');
				if (t->valid_to)
					escape_json(&stats, t->valid_to);
				else
					appendStringInfoString(&stats, "null");
				appendStringInfoChar(&stats, ']');
				firstitem = false;
			}
			appendStringInfo(&stats, "},\"kind\":\"%s\",\"temporal_graph\":", time_kind_name(kind));
			if (projected && !temporal_note)
				escape_json(&stats, graph);
			else
				appendStringInfoString(&stats, "null");
			if (temporal_note)
			{
				appendStringInfoString(&stats, ",\"temporal_graph_error\":");
				escape_json(&stats, temporal_note);
			}
			appendStringInfoChar(&stats, '}');
		}
		appendStringInfo(&stats, ",\"read_ms\":%.3f,\"load_ms\":%.3f,\"total_ms\":%.3f}",
						 t_read - t0, t_load - t_read, t_load - t0);

		unload_slot(slot);
		strlcpy(slot->name, graph, NAMEDATALEN);
		slot->db = db;
		slot->stats = MemoryContextStrdup(TopMemoryContext, stats.data);
		slot->relids = MemoryContextAlloc(TopMemoryContext, sizeof(Oid) * nrelids);
		memcpy(slot->relids, relids, sizeof(Oid) * nrelids);
		slot->nrelids = nrelids;
		slot->generation = generation;
	}
	PG_CATCH();
	{
		MemoryContextSwitchTo(old);
		MemoryContextDelete(work);
		PG_RE_THROW();
	}
	PG_END_TRY();
	MemoryContextSwitchTo(old);
	result = pstrdup(find_graph(graph)->stats);
	MemoryContextDelete(work);
	return result;
}

/* The generation of graph `name`'s definition, or false when it is not defined. Needs a transaction,
 * an active snapshot and SPI. */
static bool
defined_generation(const char *name, int64 *generation)
{
	Oid			argtypes[1] = {TEXTOID};
	Datum		args[1];
	bool		isnull;

	args[0] = CStringGetTextDatum(name);
	if (SPI_execute_with_args("SELECT generation FROM creek.graphs WHERE name OPERATOR(pg_catalog.=) $1",
							  1, argtypes, args, NULL, true, 1) != SPI_OK_SELECT)
		elog(ERROR, "creek: reading creek.graphs failed");
	if (SPI_processed == 0)
		return false;
	*generation = DatumGetInt64(SPI_getbinval(SPI_tuptable->vals[0], SPI_tuptable->tupdesc, 1, &isnull));
	return true;
}

/*
 * Frees the copies of graphs that are no longer defined: drop_graph (also by DELETE on creek.graphs),
 * DROP EXTENSION. Runs when idle (every 10 s), and before refresh and status.
 */
static void
sweep_graphs(void)
{
	MemoryContext caller = CurrentMemoryContext;
	bool		any = false;

	last_sweep = now_ms();
	for (int i = 0; i < CREEK_MAX_GRAPHS; i++)
		any = any || graphs[i].db != NULL;
	if (!any)
		return;
	SetCurrentStatementStartTimestamp();
	StartTransactionCommand();
	PushActiveSnapshot(GetTransactionSnapshot());
	if (!OidIsValid(get_extension_oid("creek", true)))
	{
		for (int i = 0; i < CREEK_MAX_GRAPHS; i++)
			if (graphs[i].db)
			{
				ereport(LOG, (errmsg("creek worker: extension creek is gone; freeing graph \"%s\"", graphs[i].name)));
				unload_slot(&graphs[i]);
			}
	}
	else
	{
		if (SPI_connect() != SPI_OK_CONNECT)
			elog(ERROR, "creek: SPI_connect failed");
		for (int i = 0; i < CREEK_MAX_GRAPHS; i++)
		{
			int64		generation;

			if (!graphs[i].db)
				continue;
			if (!defined_generation(graphs[i].name, &generation) || generation != graphs[i].generation)
			{
				ereport(LOG, (errmsg("creek worker: graph \"%s\" is no longer defined as when it was loaded; freeing its copy",
									 graphs[i].name)));
				unload_slot(&graphs[i]);
			}
		}
		SPI_finish();
	}
	PopActiveSnapshot();
	CommitTransactionCommand();
	MemoryContextSwitchTo(caller);	/* PostgreSQL 17 and older: the commit left TopMemoryContext current */
	pgstat_report_activity(STATE_IDLE, NULL);
}

/* ---------------------------------------------------------------------------------------------
 * Requests.
 */

static bool
send_message(shm_mq_handle *mqh, char tag, const char *body, Size len, bool flush)
{
	shm_mq_iovec iov[2];

	iov[0].data = &tag;
	iov[0].len = 1;
	iov[1].data = body;
	iov[1].len = len;
	return shm_mq_sendv(mqh, iov, 2, false, flush) == SHM_MQ_SUCCESS;
}

/* Sends an error as the backend reads it: SQLSTATE, then the message. */
static void
send_error_text(shm_mq_handle *mqh, int sqlerrcode, const char *text)
{
	StringInfoData msg;

	initStringInfo(&msg);
	appendStringInfoString(&msg, unpack_sql_state(sqlerrcode));
	appendStringInfoString(&msg, text);
	send_message(mqh, CREEK_MSG_ERROR, msg.data, msg.len, true);
	pfree(msg.data);
}

static void
send_error_data(shm_mq_handle *mqh, ErrorData *edata)
{
	StringInfoData msg;

	initStringInfo(&msg);
	appendStringInfoString(&msg, edata->message ? edata->message : "unknown error");
	if (edata->detail)
		appendStringInfo(&msg, " (%s)", edata->detail);
	if (edata->context)
		appendStringInfo(&msg, " (while %s)", edata->context);
	send_error_text(mqh, edata->sqlerrcode, msg.data);
	pfree(msg.data);
}

/* After an ERROR caught in a request: the error as data, the transaction aborted, back in `ctx`. */
static ErrorData *
recover_from_error(MemoryContext ctx)
{
	ErrorData  *edata;

	creek_engine_reset_after_error();	/* the signal mask, whatever depth the error left */
	MemoryContextSwitchTo(ctx);
	edata = CopyErrorData();
	FlushErrorState();
	if (IsTransactionState() || IsAbortedTransactionBlockState())
		AbortCurrentTransaction();
	MemoryContextSwitchTo(ctx);	/* the abort went back to the context its transaction began in */
	return edata;
}

/*
 * The loaded copy of `graph` that creek.cypher may run on for every role in `roles`: the engine is
 * loaded, the copy belongs to the graph's current definition (not one dropped and created again under
 * the same name since; such a copy is freed), and each role may read the tables it was read from.
 * ERROR otherwise.
 */
static LoadedGraph *
cypher_graph(const char *graph, const Oid *roles, int nroles)
{
	LoadedGraph *g = find_graph(graph);
	MemoryContext caller = CurrentMemoryContext;

	if (engine_error)
		ereport(ERROR, (errcode(ERRCODE_OBJECT_NOT_IN_PREREQUISITE_STATE), errmsg("%s", engine_error)));
	if (GetDatabaseEncoding() != PG_UTF8)
		ereport(ERROR, (errcode(ERRCODE_FEATURE_NOT_SUPPORTED),
						errmsg("the database encoding is %s; creek needs UTF8", GetDatabaseEncodingName())));
	if (!g)
		ereport(ERROR, (errcode(ERRCODE_OBJECT_NOT_IN_PREREQUISITE_STATE),
						errmsg("graph \"%s\" is not loaded on the GPU", graph),
						errhint("Run SELECT creek.refresh('%s') first; the worker keeps graphs in memory only.", graph)));
	SetCurrentStatementStartTimestamp();
	StartTransactionCommand();
	PushActiveSnapshot(GetTransactionSnapshot());
	if (SPI_connect() != SPI_OK_CONNECT)
		elog(ERROR, "creek: SPI_connect failed");
	{
		int64		generation;
		bool		same = defined_generation(graph, &generation) && generation == g->generation;

		SPI_finish();
		if (!same)
		{
			unload_slot(g);
			ereport(ERROR, (errcode(ERRCODE_OBJECT_NOT_IN_PREREQUISITE_STATE),
							errmsg("graph \"%s\" is not loaded on the GPU", graph),
							errdetail("The graph was dropped or defined again since its copy was loaded; the copy was freed."),
							errhint("Run SELECT creek.refresh('%s').", graph)));
		}
	}
	for (int i = 0; i < nroles; i++)
	{
		bool		seen = false;

		for (int j = 0; j < i && !seen; j++)
			seen = roles[j] == roles[i];
		if (!seen)
			check_loaded_access(g, roles[i]);
	}
	PopActiveSnapshot();
	CommitTransactionCommand();
	MemoryContextSwitchTo(caller);	/* PostgreSQL 17 and older: the commit left TopMemoryContext current */
	return g;
}

static void
do_cypher(shm_mq_handle *mqh, const char *graph, const char *query, Jsonb *params, Oid roleid)
{
	LoadedGraph *g = cypher_graph(graph, &roleid, 1);
	char	   *error = NULL;
	CreekCursor *volatile cursor = NULL;
	CreekStatement *volatile stmt = NULL;
	StringInfoData row;
	bool		attached = true;

	PG_TRY();
	{
		if (params)
		{
			StringInfoData sig;
			char	  **set_errors = NULL;

			initStringInfo(&sig);
			stmt = creek_engine_prepare(g->db, query, &error);
			if (!stmt)
				cypher_failed(error);
			if (!creek_engine_params(stmt, params, false, &sig, &error))
				ereport(ERROR, (errcode(ERRCODE_INVALID_PARAMETER_VALUE), errmsg("%s", error)));
			cursor = creek_engine_execute(stmt, creek_query_timeout_ms, &set_errors, &error);
		}
		else
			cursor = creek_engine_query(g->db, query, creek_query_timeout_ms, &error);
		if (!cursor)
			cypher_failed(error);
		initStringInfo(&row);
		for (;;)
		{
			resetStringInfo(&row);
			if (!creek_engine_next_json(cursor, &row, NULL, &error))
				break;
			if (!send_message(mqh, CREEK_MSG_ROW, row.data, row.len, false))
			{
				attached = false;	/* the backend went away */
				break;
			}
			CHECK_FOR_INTERRUPTS();	/* pg_terminate_backend while rows stream */
		}
		if (error)
			engine_failed("reading a Cypher result", error);
	}
	PG_FINALLY();
	{
		creek_engine_reset_after_error();
		creek_engine_cursor_close(cursor);
		creek_engine_statement_close(stmt);
	}
	PG_END_TRY();
	if (attached)
		send_message(mqh, CREEK_MSG_DONE, "", 0, true);
}

static char *
status_json(Oid roleid)
{
	MemoryContext caller = CurrentMemoryContext;
	StringInfoData s;
	bool		firstitem = true;

	initStringInfo(&s);
	appendStringInfo(&s, "{\"pid\":%d,\"database\":", MyProcPid);
	escape_json(&s, database_name ? database_name : "");
	appendStringInfoString(&s, ",\"engine\":");
	if (creek_engine_version())
		escape_json(&s, creek_engine_version());
	else
		appendStringInfoString(&s, "null");
	appendStringInfoString(&s, ",\"engine_error\":");
	if (engine_error)
		escape_json(&s, engine_error);
	else
		appendStringInfoString(&s, "null");
	appendStringInfo(&s, ",\"gpu_memory_mb\":%d,\"batches\":" UINT64_FORMAT ",\"batched_requests\":" UINT64_FORMAT
					 ",\"graphs\":[", creek_gpu_memory_mb, batch_count, batched_requests);
	SetCurrentStatementStartTimestamp();
	StartTransactionCommand();
	for (int i = 0; i < CREEK_MAX_GRAPHS; i++)
		if (graphs[i].db && loaded_readable(&graphs[i], roleid))
		{
			appendStringInfoString(&s, firstitem ? "" : ",");
			appendStringInfoString(&s, graphs[i].stats ? graphs[i].stats : "null");
			firstitem = false;
		}
	CommitTransactionCommand();
	MemoryContextSwitchTo(caller);	/* PostgreSQL 17 and older: the commit left TopMemoryContext current */
	appendStringInfoString(&s, "]}");
	return s.data;
}

/* A request taken from the queue, attached. */
typedef struct Pending
{
	dsm_segment *seg;
	CreekRequest *req;
	shm_mq_handle *mqh;
	Jsonb	   *params;			/* creek.cypher parameters (in the segment), or NULL */
	char	   *sig;			/* parameter names and types when the request can join a batch */
	bool		done;
} Pending;

/* Attaches a queued request; false when it is not there any more or not ours. */
static bool
attach_request(CreekSlot slot, Pending *p)
{
	ResourceOwner saved = CurrentResourceOwner;
	dsm_segment *seg;
	CreekRequest *req;
	shm_mq	   *mq;
	Size		maplen;

	memset(p, 0, sizeof(Pending));
	/* Session lifetime: the mapping must survive the refresh's transaction. */
	CurrentResourceOwner = NULL;
	seg = dsm_attach(slot.handle);
	CurrentResourceOwner = saved;
	if (seg == NULL)
		return false;			/* the backend gave up already */
	req = dsm_segment_address(seg);
	maplen = dsm_segment_map_length(seg);
	/* A handle reused by a later segment (its own slot comes later) or not a request: not ours. */
	if (maplen < sizeof(CreekRequest) || req->magic != CREEK_REQUEST_MAGIC ||
		req->generation != slot.generation || req->mq_offset >= maplen)
	{
		dsm_detach(seg);
		return false;
	}
	mq = (shm_mq *) ((char *) req + req->mq_offset);
	shm_mq_set_sender(mq, MyProc);
	p->seg = seg;
	p->req = req;
	p->mqh = shm_mq_attach(mq, seg, NULL);
	if (req->kind == CREEK_REQ_CYPHER && req->params_offset != 0)
	{
		Jsonb	   *params = (Jsonb *) ((char *) req + req->params_offset);

		/* written by our own backend code; checked anyway, it is read in place */
		if (req->params_offset + req->params_len > req->mq_offset || req->params_len < VARHDRSZ ||
			VARSIZE(params) != req->params_len)
		{
			p->done = true;
			send_error_text(p->mqh, ERRCODE_PROTOCOL_VIOLATION, "malformed parameters in the request");
			return true;
		}
		p->params = params;
		if (!engine_error && req->dboid == MyDatabaseId)
		{
			MemoryContext ctx = CurrentMemoryContext;

			/* An ERROR here (out of memory) must not end the worker: the request then runs alone. */
			PG_TRY();
			{
				StringInfoData sig;
				char	   *error = NULL;

				initStringInfo(&sig);
				if (creek_engine_params(NULL, params, false, &sig, &error))
					p->sig = sig.data;	/* otherwise it runs alone and reports the error */
			}
			PG_CATCH();
			{
				FreeErrorData(recover_from_error(ctx));
				p->sig = NULL;
			}
			PG_END_TRY();
		}
	}
	return true;
}

/* Handles one request in `ctx` and answers it. */
static void
serve_one(Pending *p, MemoryContext ctx)
{
	CreekRequest *req = p->req;
	shm_mq_handle *mqh = p->mqh;

	p->done = true;
	MemoryContextSwitchTo(ctx);
	PG_TRY();
	{
		if (req->dboid != MyDatabaseId)
			ereport(ERROR, (errcode(ERRCODE_FEATURE_NOT_SUPPORTED),
							errmsg("the creek worker serves database \"%s\" only (setting creek.database)",
								   database_name)));
		if (req->kind == CREEK_REQ_REFRESH)
		{
			char	   *stats;

			sweep_graphs();
			stats = do_refresh(req->graph, req->roleid);
			send_message(mqh, CREEK_MSG_DONE, stats, strlen(stats), true);
		}
		else if (req->kind == CREEK_REQ_CYPHER)
		{
			pgstat_report_activity(STATE_RUNNING, req->query);
			do_cypher(mqh, req->graph, req->query, p->params, req->roleid);
		}
		else if (req->kind == CREEK_REQ_STATUS)
		{
			char	   *s;

			sweep_graphs();
			s = status_json(req->roleid);
			send_message(mqh, CREEK_MSG_DONE, s, strlen(s), true);
		}
		else if (req->kind == CREEK_REQ_UNLOAD)
		{
			LoadedGraph *g = find_graph(req->graph);

			if (g)
				unload_slot(g);
			send_message(mqh, CREEK_MSG_DONE, "", 0, true);
		}
		else
			elog(ERROR, "unknown creek request %d", req->kind);
	}
	PG_CATCH();
	{
		ErrorData  *edata = recover_from_error(ctx);

		send_error_data(mqh, edata);
		ereport(LOG, (errmsg("creek worker: request failed: %s", edata->message)));
	}
	PG_END_TRY();
	pgstat_report_activity(STATE_IDLE, NULL);
}

/* False when the backend withdrew the request (canceled, timed out) after the worker took it. */
static bool
still_wanted(Pending *p)
{
	bool		wanted = false;

	SpinLockAcquire(&creek_shared->mutex);
	for (int i = 0; i < creek_shared->ninflight && !wanted; i++)
		wanted = creek_shared->inflight[i] == p->req->generation;
	SpinLockRelease(&creek_shared->mutex);
	return wanted;
}

/*
 * Runs creek.cypher requests with the same graph, query text and parameter signature as one batched
 * engine execution: rows go to the request of their parameter set; a set that fails alone, or whose
 * row cannot be sent (too large), fails only its request. When the shared checks fail, or the batch
 * fails as a whole without an error of its own for each set (EXPLAIN, a timeout of the set-by-set
 * rerun, out of memory), each request runs alone and gets its own answer.
 */
static void
serve_batch(Pending **members, int n, MemoryContext ctx)
{
	CreekRequest *first = members[0]->req;
	Oid		   *roles = palloc(sizeof(Oid) * n);
	int		   *set_member = palloc(sizeof(int) * n);	/* parameter set -> member */
	bool	   *attached = palloc(sizeof(bool) * n);
	char	  **member_error = palloc0(sizeof(char *) * n);
	int		   *member_code = palloc0(sizeof(int) * n);
	bool	   *alone = palloc0(sizeof(bool) * n);	/* to be run by serve_one afterwards */
	volatile int nsets = 0;
	LoadedGraph *volatile g = NULL;
	CreekStatement *volatile stmt = NULL;
	CreekCursor *volatile cursor = NULL;
	char	   *error = NULL;
	char	  **set_errors = NULL;
	int64	   *q = palloc(sizeof(int64));	/* set by creek_engine_next_json, read after an ERROR */

	MemoryContextSwitchTo(ctx);
	for (int i = 0; i < n; i++)
	{
		roles[i] = members[i]->req->roleid;
		attached[i] = true;
	}
	PG_TRY();
	{
		g = cypher_graph(first->graph, roles, n);
	}
	PG_CATCH();
	{
		FreeErrorData(recover_from_error(ctx));
		g = NULL;
	}
	PG_END_TRY();
	if (!g)
	{
		/* Members skipped here stay not done: handle_requests answers (GPU lost) or drops (withdrawn) them. */
		for (int i = 0; i < n; i++)
			if (!exit_after_reply && still_wanted(members[i]))
				serve_one(members[i], ctx);
		return;
	}

	pgstat_report_activity(STATE_RUNNING, first->query);
	PG_TRY();
	{
		StringInfoData row;
		StringInfoData sig;

		initStringInfo(&sig);
		stmt = creek_engine_prepare(g->db, first->query, &error);
		if (!stmt)
			cypher_failed(error);
		for (int i = 0; i < n; i++)
		{
			resetStringInfo(&sig);
			if (creek_engine_params(stmt, members[i]->params, true, &sig, &error))
				set_member[nsets++] = i;
			else
			{
				member_error[i] = error;
				member_code[i] = ERRCODE_INVALID_PARAMETER_VALUE;	/* as do_cypher reports it */
			}
		}
		if (nsets > 0)
		{
			bool		own_errors = false;

			batch_count++;
			batched_requests += nsets;
			cursor = creek_engine_execute(stmt, creek_query_timeout_ms, &set_errors, &error);
			for (int k = 0; k < nsets; k++)
				own_errors |= set_errors[k] != NULL;
			if (!cursor && creek_engine_error_is_fatal(error))
			{
				exit_after_reply = true;
				for (int k = 0; k < nsets; k++)
				{
					member_error[set_member[k]] = error;
					member_code[set_member[k]] = ERRCODE_EXTERNAL_ROUTINE_EXCEPTION;
				}
			}
			else if (!cursor && own_errors)
			{
				/* every set failed alone (the engine re-ran them one by one): each its own error */
				for (int k = 0; k < nsets; k++)
				{
					member_error[set_member[k]] = set_errors[k] ? set_errors[k] : error;
					member_code[set_member[k]] = ERRCODE_EXTERNAL_ROUTINE_EXCEPTION;
				}
			}
			else if (!cursor)
			{
				ereport(LOG, (errmsg("creek worker: batch of %d requests failed as a whole, running them one by one: %s",
									 nsets, error)));
				for (int k = 0; k < nsets; k++)
					alone[set_member[k]] = true;
			}
			else
			{
				initStringInfo(&row);
				for (;;)
				{
					bool		more = false;

					*q = -1;
					resetStringInfo(&row);
					/* An ERROR building one row (larger than CREEK_MAX_ROW_BYTES) fails only its request. */
					PG_TRY();
					{
						more = creek_engine_next_json(cursor, &row, q, &error);
					}
					PG_CATCH();
					{
						ErrorData  *edata;

						if (*q < 0 || *q >= nsets)
							PG_RE_THROW();
						creek_engine_reset_after_error();
						MemoryContextSwitchTo(ctx);
						edata = CopyErrorData();
						FlushErrorState();
						if (!member_error[set_member[*q]])
						{
							member_error[set_member[*q]] = edata->message;
							member_code[set_member[*q]] = edata->sqlerrcode;
						}
						more = true;
						*q = -2;	/* row dropped */
					}
					PG_END_TRY();
					if (!more)
						break;
					if (*q == -2)
						continue;
					if (*q < 0 || *q >= nsets)
						elog(ERROR, "creek: batch row of parameter set " INT64_FORMAT " of %d", *q, nsets);
					{
						int			m = set_member[*q];

						if (attached[m] && !member_error[m] &&
							!send_message(members[m]->mqh, CREEK_MSG_ROW, row.data, row.len, false))
							attached[m] = false;	/* that backend went away */
					}
					CHECK_FOR_INTERRUPTS();
				}
				if (error)
					engine_failed("reading a Cypher result", error);
				for (int k = 0; k < nsets; k++)
					if (set_errors[k] && !member_error[set_member[k]])
					{
						member_error[set_member[k]] = set_errors[k];
						member_code[set_member[k]] = ERRCODE_EXTERNAL_ROUTINE_EXCEPTION;
					}
			}
		}
	}
	PG_CATCH();
	{
		ErrorData  *edata = recover_from_error(ctx);

		for (int i = 0; i < n; i++)
			if (attached[i] && !members[i]->done)
				send_error_data(members[i]->mqh, edata);
		for (int i = 0; i < n; i++)
			members[i]->done = true;
		ereport(LOG, (errmsg("creek worker: batch of %d requests failed: %s", n, edata->message)));
	}
	PG_END_TRY();
	creek_engine_cursor_close(cursor);
	creek_engine_statement_close(stmt);
	pgstat_report_activity(STATE_IDLE, NULL);
	for (int i = 0; i < n; i++)
	{
		if (members[i]->done || alone[i])
			continue;
		members[i]->done = true;
		if (!attached[i])
			continue;
		if (member_error[i])
		{
			char	   *text = member_code[i] == ERRCODE_EXTERNAL_ROUTINE_EXCEPTION
				? cypher_error_text(member_error[i]) : member_error[i];

			send_error_text(members[i]->mqh, member_code[i], text);
			ereport(LOG, (errmsg("creek worker: request failed: %s", member_error[i])));
		}
		else
			send_message(members[i]->mqh, CREEK_MSG_DONE, "", 0, true);
	}
	for (int i = 0; i < n; i++)
		if (alone[i] && !members[i]->done && !exit_after_reply && still_wanted(members[i]))
			serve_one(members[i], ctx);
}

static bool
same_batch(Pending *a, Pending *b)
{
	return a->sig && b->sig && !a->done && !b->done && a->req->dboid == b->req->dboid &&
		strcmp(a->req->graph, b->req->graph) == 0 && strcmp(a->req->query, b->req->query) == 0 &&
		strcmp(a->sig, b->sig) == 0;
}

/*
 * Handles the requests taken from the queue together, in their order; a batchable creek.cypher request
 * runs together with every later one of the same batch key.
 */
static void
handle_requests(CreekSlot *slots, int nslots, MemoryContext reqctx)
{
	Pending    *pending;
	Pending   **members;
	int			n = 0;
	MemoryContext itemctx;

	MemoryContextSwitchTo(reqctx);
	itemctx = AllocSetContextCreate(reqctx, "creek request item", ALLOCSET_DEFAULT_SIZES);
	pending = palloc0(sizeof(Pending) * nslots);
	members = palloc(sizeof(Pending *) * nslots);
	for (int i = 0; i < nslots; i++)
		if (attach_request(slots[i], &pending[n]))
			n++;
	for (int i = 0; i < n; i++)
	{
		int			k = 0;

		if (pending[i].done)
			continue;
		if (exit_after_reply)
		{
			/* The GPU context is lost: nothing more runs on it; the new worker serves a retry. */
			pending[i].done = true;
			send_error_text(pending[i].mqh, ERRCODE_CONNECTION_FAILURE,
							"the creek worker lost its GPU context and restarts; run the statement again");
			continue;
		}
		if (!still_wanted(&pending[i]))
		{
			pending[i].done = true;	/* canceled after it was taken: nobody waits for it */
			continue;
		}
		members[k++] = &pending[i];
		for (int j = i + 1; j < n; j++)
			if (same_batch(&pending[i], &pending[j]) && still_wanted(&pending[j]))
				members[k++] = &pending[j];
		if (k > 1)
			serve_batch(members, k, itemctx);
		else
			serve_one(&pending[i], itemctx);
		MemoryContextSwitchTo(reqctx);
		MemoryContextReset(itemctx);
		CHECK_FOR_INTERRUPTS();
	}
	for (int i = 0; i < n; i++)
		dsm_detach(pending[i].seg);
	MemoryContextSwitchTo(TopMemoryContext);
	MemoryContextReset(reqctx);

	if (exit_after_reply)
	{
		ereport(LOG, (errmsg("creek worker: the GPU context is lost; exiting so that a new worker starts")));
		proc_exit(1);
	}
}

/* Takes every queued request (withdrawn ones are skipped) and marks them as being handled. */
static int
dequeue_all(CreekSlot *out)
{
	int			n = 0;

	SpinLockAcquire(&creek_shared->mutex);
	while (creek_shared->count > 0)
	{
		CreekSlot	slot = creek_shared->queue[creek_shared->head];

		creek_shared->head = (creek_shared->head + 1) % CREEK_QUEUE_SIZE;
		creek_shared->count--;
		if (slot.handle == DSM_HANDLE_INVALID)
			continue;
		out[n] = slot;
		creek_shared->inflight[n] = slot.generation;
		n++;
	}
	creek_shared->ninflight = n;
	SpinLockRelease(&creek_shared->mutex);
	return n;
}

static void
requests_done(void)
{
	SpinLockAcquire(&creek_shared->mutex);
	creek_shared->ninflight = 0;
	SpinLockRelease(&creek_shared->mutex);
}

static void
worker_exit(int code, Datum arg)
{
	SpinLockAcquire(&creek_shared->mutex);
	creek_shared->worker_pid = 0;
	creek_shared->worker_procno = INVALID_PROC_NUMBER;
	creek_shared->ninflight = 0;
	SpinLockRelease(&creek_shared->mutex);
}

void
creek_worker_main(Datum arg)
{
	MemoryContext reqctx;
	char	   *error = NULL;
	CreekSlot	slots[CREEK_QUEUE_SIZE];
	int			nslots;

	pqsignal(SIGHUP, SignalHandlerForConfigReload);
	pqsignal(SIGTERM, die);
	/*
	 * pg_cancel_backend on the worker would end it (an ERROR outside a request has no handler) and lose
	 * every graph; a backend cancels its own wait instead. SIGFPE: PostgreSQL's handler ereports, which
	 * must never happen on an engine thread or inside engine frames; PostgreSQL's own code does not trap
	 * (float exceptions are masked, integer division is checked), so the default action stays.
	 */
	pqsignal(SIGINT, SIG_IGN);
	pqsignal(SIGFPE, SIG_DFL);
	BackgroundWorkerUnblockSignals();
	BackgroundWorkerInitializeConnection(creek_database, NULL, 0);
	/* Every name the worker's SQL uses is qualified; nothing of the users' schemas is searched. */
	SetConfigOption("search_path", "pg_catalog", PGC_SUSET, PGC_S_OVERRIDE);
	StartTransactionCommand();
	database_name = MemoryContextStrdup(TopMemoryContext, get_database_name(MyDatabaseId));
	CommitTransactionCommand();

	on_shmem_exit(worker_exit, (Datum) 0);
	SpinLockAcquire(&creek_shared->mutex);
	creek_shared->worker_pid = MyProcPid;
	creek_shared->worker_procno = MyProcNumber;
	creek_shared->worker_dboid = MyDatabaseId;
	creek_shared->ninflight = 0;
	creek_shared->worker_starts++;
	SpinLockRelease(&creek_shared->mutex);

	/* Load the engine now (it creates no CUDA context until the first refresh opens a database). */
	if (!creek_engine_load(creek_engine_library, &error))
	{
		engine_error = MemoryContextStrdup(TopMemoryContext, error);
		ereport(LOG, (errmsg("creek worker: %s", error)));
	}
	else
		ereport(LOG, (errmsg("creek worker: engine %s loaded from %s, GPU memory limit %d MiB (all graphs)",
							 creek_engine_version(), creek_engine_library, creek_gpu_memory_mb)));

	reqctx = AllocSetContextCreate(TopMemoryContext, "creek request", ALLOCSET_DEFAULT_SIZES);
	for (;;)
	{
		(void) WaitLatch(MyLatch, WL_LATCH_SET | WL_TIMEOUT | WL_EXIT_ON_PM_DEATH, 1000, PG_WAIT_EXTENSION);
		ResetLatch(MyLatch);
		CHECK_FOR_INTERRUPTS();
		if (ConfigReloadPending)
		{
			ConfigReloadPending = false;
			ProcessConfigFile(PGC_SIGHUP);
		}
		while ((nslots = dequeue_all(slots)) > 0)
		{
			handle_requests(slots, nslots, reqctx);
			requests_done();
			CHECK_FOR_INTERRUPTS();
		}
		if (now_ms() - last_sweep > 10000)
		{
			/* An error here must not end the worker (and lose every graph). */
			PG_TRY();
			{
				sweep_graphs();
			}
			PG_CATCH();
			{
				MemoryContextSwitchTo(TopMemoryContext);
				EmitErrorReport();
				FlushErrorState();
				if (IsTransactionState() || IsAbortedTransactionBlockState())
					AbortCurrentTransaction();
			}
			PG_END_TRY();
		}
	}
}
