/*
 * creek.c: module setup (GUCs, shared memory, the worker) and the SQL functions backends run.
 * Backends never touch the engine: they check privileges and talk to the worker.
 */
#include "creek.h"

#include <time.h>

#include "access/htup_details.h"
#include "catalog/namespace.h"
#include "catalog/pg_class.h"
#include "catalog/pg_inherits.h"
#include "catalog/pg_namespace.h"
#include "mb/pg_wchar.h"
#include "utils/snapmgr.h"
#include "catalog/pg_type.h"
#include "commands/dbcommands.h"
#include "executor/spi.h"
#include "fmgr.h"
#include "funcapi.h"
#include "miscadmin.h"
#include "postmaster/bgworker.h"
#include "storage/ipc.h"
#include "storage/latch.h"
#include "storage/lwlock.h"
#include "storage/proc.h"
#include "storage/shmem.h"
#include "utils/acl.h"
#include "utils/builtins.h"
#include "utils/guc.h"
#include "utils/jsonb.h"
#include "utils/lsyscache.h"
#include "utils/syscache.h"
#include "utils/tuplestore.h"
#include "utils/wait_event.h"

#if PG_VERSION_NUM >= 180000
PG_MODULE_MAGIC_EXT(.name = "creek", .version = "0.1");
#else
PG_MODULE_MAGIC;
#endif

CreekShared *creek_shared = NULL;
char	   *creek_database = NULL;
char	   *creek_engine_library = NULL;
int			creek_gpu_memory_mb = 1024;
int			creek_host_memory_mb = 2048;
int			creek_query_timeout_ms = 60000;

#if PG_VERSION_NUM >= 150000
static shmem_request_hook_type prev_shmem_request_hook = NULL;
#endif
static shmem_startup_hook_type prev_shmem_startup_hook = NULL;

#ifndef CREEK_DEFAULT_ENGINE
#define CREEK_DEFAULT_ENGINE "libcreekdb.so"
#endif

#if PG_VERSION_NUM >= 150000
static void
creek_shmem_request(void)
{
	if (prev_shmem_request_hook)
		prev_shmem_request_hook();
	RequestAddinShmemSpace(MAXALIGN(sizeof(CreekShared)));
}
#endif

static void
creek_shmem_startup(void)
{
	bool		found;

	if (prev_shmem_startup_hook)
		prev_shmem_startup_hook();
	LWLockAcquire(AddinShmemInitLock, LW_EXCLUSIVE);
	creek_shared = ShmemInitStruct("creek", sizeof(CreekShared), &found);
	if (!found)
	{
		memset(creek_shared, 0, sizeof(CreekShared));
		SpinLockInit(&creek_shared->mutex);
		creek_shared->worker_procno = INVALID_PROC_NUMBER;
	}
	LWLockRelease(AddinShmemInitLock);
}

void
_PG_init(void)
{
	BackgroundWorker worker;

	/*
	 * Only the preloaded library has a worker. Loaded later (CREATE EXTENSION without the preload),
	 * the functions report that the worker is missing.
	 */
	if (!process_shared_preload_libraries_in_progress)
		return;

	DefineCustomStringVariable("creek.database",
							   "Database whose tables the creek worker reads.",
							   NULL, &creek_database, "postgres",
							   PGC_POSTMASTER, 0, NULL, NULL, NULL);
	DefineCustomStringVariable("creek.engine_library",
							   "Path of the creekdb engine library the worker loads.",
							   NULL, &creek_engine_library, CREEK_DEFAULT_ENGINE,
							   PGC_POSTMASTER, 0, NULL, NULL, NULL);
	DefineCustomIntVariable("creek.gpu_memory_mb",
							"GPU memory limit of the creek worker, in MiB.",
							NULL, &creek_gpu_memory_mb, 1024, 256, 1024 * 1024,
							PGC_POSTMASTER, 0, NULL, NULL, NULL);
	DefineCustomIntVariable("creek.host_memory_mb",
							"Host memory limit of the engine in the creek worker, in MiB.",
							NULL, &creek_host_memory_mb, 2048, 256, 1024 * 1024,
							PGC_POSTMASTER, 0, NULL, NULL, NULL);
	DefineCustomIntVariable("creek.query_timeout_ms",
							"Engine-side timeout of one Cypher query, in ms (0 = none).",
							NULL, &creek_query_timeout_ms, 60000, 0, INT_MAX,
							PGC_SIGHUP, 0, NULL, NULL, NULL);
	MarkGUCPrefixReserved("creek");

#if PG_VERSION_NUM >= 150000
	prev_shmem_request_hook = shmem_request_hook;
	shmem_request_hook = creek_shmem_request;
#else
	RequestAddinShmemSpace(MAXALIGN(sizeof(CreekShared)));	/* PostgreSQL 14: no request hook */
#endif
	prev_shmem_startup_hook = shmem_startup_hook;
	shmem_startup_hook = creek_shmem_startup;

	memset(&worker, 0, sizeof(worker));
	worker.bgw_flags = BGWORKER_SHMEM_ACCESS | BGWORKER_BACKEND_DATABASE_CONNECTION;
	worker.bgw_start_time = BgWorkerStart_RecoveryFinished;
	worker.bgw_restart_time = 5;
	snprintf(worker.bgw_library_name, BGW_MAXLEN, "creek");
	snprintf(worker.bgw_function_name, BGW_MAXLEN, "creek_worker_main");
	snprintf(worker.bgw_name, BGW_MAXLEN, "creek gpu worker");
	snprintf(worker.bgw_type, BGW_MAXLEN, "creek gpu worker");
	RegisterBackgroundWorker(&worker);
}

/* ---------------------------------------------------------------------------------------------
 * Privileges: the worker reads as a superuser, so the caller's rights are checked. Here, against the
 * graph's current mapping in the latest catalog state (not the caller's transaction snapshot, which
 * under REPEATABLE READ may be old); the worker checks again, for the same role, against the tables
 * it actually reads (refresh) or serves (the loaded copy), so a mapping changed since the last
 * refresh cannot widen what the copy shows (creek_worker.c, worker_check_access).
 */

/* The checks shared with the worker: SELECT on the table, USAGE on its schema, no row-level
 * security, an ordinary or partitioned table. Errors name the graph. */
void
creek_check_relation(Oid relid, Oid roleid, const char *graph)
{
	HeapTuple	tuple = SearchSysCache1(RELOID, ObjectIdGetDatum(relid));
	Form_pg_class form;
	char	   *name;
	bool		rls;
	char		relkind;
	Oid			nsp;

	if (!HeapTupleIsValid(tuple))
		ereport(ERROR, (errcode(ERRCODE_UNDEFINED_TABLE),
						errmsg("creek: graph \"%s\" maps a table (oid %u) that no longer exists", graph, relid)));
	form = (Form_pg_class) GETSTRUCT(tuple);
	rls = form->relrowsecurity;
	relkind = form->relkind;
	nsp = form->relnamespace;
	name = pstrdup(NameStr(form->relname));
	ReleaseSysCache(tuple);
	if (relkind != RELKIND_RELATION && relkind != RELKIND_PARTITIONED_TABLE)
		ereport(ERROR, (errcode(ERRCODE_WRONG_OBJECT_TYPE),
						errmsg("creek: %s is not a table", name),
						errdetail("Graph \"%s\" maps it; creek maps ordinary and partitioned tables only (no views, foreign tables or materialized views).",
								  graph)));
	if (object_aclcheck(NamespaceRelationId, nsp, roleid, ACL_USAGE) != ACLCHECK_OK)
		ereport(ERROR, (errcode(ERRCODE_INSUFFICIENT_PRIVILEGE),
						errmsg("creek: permission denied for schema %s", get_namespace_name(nsp)),
						errdetail("Graph \"%s\" maps table %s; querying or refreshing it needs USAGE on its schema.",
								  graph, name)));
	if (pg_class_aclcheck(relid, roleid, ACL_SELECT) != ACLCHECK_OK)
		ereport(ERROR, (errcode(ERRCODE_INSUFFICIENT_PRIVILEGE),
						errmsg("creek: permission denied for table %s", name),
						errdetail("Graph \"%s\" maps table %s; querying or refreshing it needs SELECT on every mapped table.",
								  graph, name)));
	if (rls)
		ereport(ERROR, (errcode(ERRCODE_FEATURE_NOT_SUPPORTED),
						errmsg("creek: table %s has row-level security enabled", name),
						errdetail("Graph \"%s\" maps it; creek does not apply row-level security, so it refuses such graphs.",
								  graph)));
	creek_check_members(relid, graph, NoLock);
}

/*
 * Every partition (at any level) and inheritance child of a mapped table must be an ordinary or
 * partitioned table too: reading the parent reads them, and a foreign table would reach another server
 * or run its FDW's code as the worker's superuser. Privileges are checked on the parent only, as
 * PostgreSQL does for a query of the parent. `lockmode`: NoLock in backends (the worker checks again);
 * the worker passes ShareUpdateExclusiveLock, which keeps partitions and children from being attached
 * (ATTACH PARTITION, CREATE ... PARTITION OF, ALTER TABLE ... INHERIT) until its transaction ends.
 */
void
creek_check_members(Oid relid, const char *graph, LOCKMODE lockmode)
{
	List	   *members = find_all_inheritors(relid, lockmode, NULL);
	ListCell   *lc;

	foreach(lc, members)
	{
		Oid			member = lfirst_oid(lc);
		char		relkind = get_rel_relkind(member);

		if (member == relid || relkind == '\0')	/* the table itself; or dropped meanwhile (NoLock) */
			continue;
		if (relkind != RELKIND_RELATION && relkind != RELKIND_PARTITIONED_TABLE)
			ereport(ERROR, (errcode(ERRCODE_WRONG_OBJECT_TYPE),
							errmsg("creek: %s, a partition or inheritance child of %s, is not a table",
								   get_rel_name(member), get_rel_name(relid)),
							errdetail("Graph \"%s\" maps %s; every partition and child of a mapped table must be an ordinary or partitioned table (no foreign tables).",
									  graph, get_rel_name(relid))));
	}
	list_free(members);
}

/* Data crosses into the engine as UTF-8 without conversion. */
static void
creek_require_utf8(void)
{
	if (GetDatabaseEncoding() != PG_UTF8)
		ereport(ERROR, (errcode(ERRCODE_FEATURE_NOT_SUPPORTED),
						errmsg("creek: the database encoding is %s; creek needs UTF8", GetDatabaseEncodingName())));
}

static void
creek_check_graph_name(const char *graph)
{
	if (strlen(graph) >= NAMEDATALEN)
		ereport(ERROR, (errcode(ERRCODE_NAME_TOO_LONG),
						errmsg("creek: graph name \"%s\" is too long (at most %d bytes)", graph, NAMEDATALEN - 1)));
}

/* A refresh replaces the copy every reader of the graph is served: only its owner may do it. */
void
creek_check_owner(Oid roleid, Oid owner, const char *graph)
{
	if (superuser_arg(roleid) || has_privs_of_role(roleid, owner))
		return;
	ereport(ERROR, (errcode(ERRCODE_INSUFFICIENT_PRIVILEGE),
					errmsg("creek: permission denied to refresh graph \"%s\"", graph),
					errdetail("Only the graph's owner (role %s) and superusers may refresh it or change its mapping.",
							  GetUserNameFromId(owner, true) ? GetUserNameFromId(owner, true) : "unknown")));
}

/* Fails unless the graph exists and the current role may read every table mapped into it now; with
 * `owner_only`, also unless it is the graph's owner (or a superuser). */
static void
creek_check_graph_access(const char *graph, bool owner_only)
{
	Oid			argtypes[1] = {TEXTOID};
	Datum		args[1];
	int			ret;
	uint64		n;
	Oid		   *relids;
	Oid			owner = InvalidOid;
	MemoryContext caller = CurrentMemoryContext;

	creek_require_utf8();
	creek_check_graph_name(graph);
	args[0] = CStringGetTextDatum(graph);
	if (SPI_connect() != SPI_OK_CONNECT)
		elog(ERROR, "creek: SPI_connect failed");
	/* The latest committed catalog: read_only SPI uses the active snapshot. */
	PushActiveSnapshot(GetLatestSnapshot());
	ret = SPI_execute_with_args("SELECT owner::pg_catalog.oid FROM creek.graphs WHERE name OPERATOR(pg_catalog.=) $1",
								1, argtypes, args, NULL, true, 1);
	if (ret != SPI_OK_SELECT)
		elog(ERROR, "creek: reading creek.graphs failed");
	if (SPI_processed == 0)
		ereport(ERROR, (errcode(ERRCODE_UNDEFINED_OBJECT),
						errmsg("creek: graph \"%s\" does not exist", graph)));
	{
		bool		isnull;

		owner = DatumGetObjectId(SPI_getbinval(SPI_tuptable->vals[0], SPI_tuptable->tupdesc, 1, &isnull));
	}
	ret = SPI_execute_with_args("SELECT relid::pg_catalog.oid FROM creek.node_tables WHERE graph OPERATOR(pg_catalog.=) $1 "
								"UNION SELECT relid::pg_catalog.oid FROM creek.rel_tables WHERE graph OPERATOR(pg_catalog.=) $1",
								1, argtypes, args, NULL, true, 0);
	if (ret != SPI_OK_SELECT)
		elog(ERROR, "creek: reading the graph catalog failed");
	n = SPI_processed;
	relids = MemoryContextAlloc(caller, sizeof(Oid) * (n + 1));
	for (uint64 i = 0; i < n; i++)
	{
		bool		isnull;

		relids[i] = DatumGetObjectId(SPI_getbinval(SPI_tuptable->vals[i], SPI_tuptable->tupdesc, 1, &isnull));
	}
	PopActiveSnapshot();
	SPI_finish();

	for (uint64 i = 0; i < n; i++)
		creek_check_relation(relids[i], GetUserId(), graph);
	pfree(relids);
	if (owner_only)
		creek_check_owner(GetUserId(), owner, graph);
}

/* ---------------------------------------------------------------------------------------------
 * Talking to the worker.
 */

typedef struct CreekReply
{
	Tuplestorestate *rows;		/* rows go here when set */
	TupleDesc	desc;
	char	   *done;			/* text of the DONE message */
} CreekReply;

static double
now_seconds(void)
{
	struct timespec ts;

	clock_gettime(CLOCK_MONOTONIC, &ts);
	return ts.tv_sec + ts.tv_nsec / 1e9;
}

static void
creek_require_worker(void)
{
	pid_t		pid;
	Oid			dboid;

	if (creek_shared == NULL)
		ereport(ERROR, (errcode(ERRCODE_OBJECT_NOT_IN_PREREQUISITE_STATE),
						errmsg("creek: the creek worker is not running"),
						errhint("Add creek to shared_preload_libraries in postgresql.conf "
								 "(shared_preload_libraries = 'creek', keeping any libraries listed there) "
								 "and restart the server.")));
	SpinLockAcquire(&creek_shared->mutex);
	pid = creek_shared->worker_pid;
	dboid = creek_shared->worker_dboid;
	SpinLockRelease(&creek_shared->mutex);
	/* No worker yet (starting, or restarting after a failure): the request waits in the queue. */
	if (pid != 0 && dboid != MyDatabaseId)
		ereport(ERROR, (errcode(ERRCODE_FEATURE_NOT_SUPPORTED),
						errmsg("creek: the creek worker serves database \"%s\" only",
							   get_database_name(dboid)),
						errhint("Set creek.database to choose it.")));
}

/* Takes a request out of the queue, or out of the worker's taken list (the backend gives up on it). */
static void
creek_withdraw(uint64 generation)
{
	SpinLockAcquire(&creek_shared->mutex);
	for (int i = 0; i < creek_shared->count; i++)
	{
		CreekSlot  *slot = &creek_shared->queue[(creek_shared->head + i) % CREEK_QUEUE_SIZE];

		if (slot->generation == generation)
			slot->handle = DSM_HANDLE_INVALID;
	}
	/* Taken by the worker but not started: it checks this list before running a request. */
	for (int i = 0; i < creek_shared->ninflight; i++)
		if (creek_shared->inflight[i] == generation)
			creek_shared->inflight[i] = 0;
	SpinLockRelease(&creek_shared->mutex);
}

/* Neither queued nor being handled: the worker took the request and is gone. */
static bool
creek_request_lost(uint64 generation)
{
	bool		queued = false;
	bool		handling;

	SpinLockAcquire(&creek_shared->mutex);
	for (int i = 0; i < creek_shared->count && !queued; i++)
		queued = creek_shared->queue[(creek_shared->head + i) % CREEK_QUEUE_SIZE].generation == generation;
	handling = false;
	if (creek_shared->worker_pid != 0)
		for (int i = 0; i < creek_shared->ninflight && !handling; i++)
			handling = creek_shared->inflight[i] == generation;
	SpinLockRelease(&creek_shared->mutex);
	return !queued && !handling;
}

static void
creek_call_worker(CreekRequestKind kind, const char *graph, const char *query, Jsonb *params,
				  CreekReply *reply)
{
	Size		qlen = query ? strlen(query) : 0;
	Size		params_offset = MAXALIGN(offsetof(CreekRequest, query) + qlen + 1);
	Size		params_len = params ? VARSIZE(params) : 0;
	Size		mq_offset = MAXALIGN(params_offset + params_len);
	dsm_segment *seg;
	CreekRequest *req;
	shm_mq	   *mq;
	shm_mq_handle *mqh;
	bool		queued = false;
	ProcNumber	procno;
	uint64		generation = 0;

	creek_require_worker();
	seg = dsm_create(mq_offset + CREEK_MQ_SIZE, 0);
	req = dsm_segment_address(seg);
	req->magic = CREEK_REQUEST_MAGIC;
	req->kind = kind;
	req->dboid = MyDatabaseId;
	req->roleid = GetUserId();
	strlcpy(req->graph, graph ? graph : "", NAMEDATALEN);
	req->mq_offset = mq_offset;
	req->query_len = qlen;
	if (qlen)
		memcpy(req->query, query, qlen);
	req->query[qlen] = '\0';
	req->params_offset = params ? params_offset : 0;
	req->params_len = params_len;
	if (params)
		memcpy((char *) req + params_offset, params, params_len);
	mq = shm_mq_create((char *) req + mq_offset, CREEK_MQ_SIZE);
	shm_mq_set_receiver(mq, MyProc);
	mqh = shm_mq_attach(mq, seg, NULL);

	SpinLockAcquire(&creek_shared->mutex);
	if (creek_shared->count < CREEK_QUEUE_SIZE)
	{
		CreekSlot  *slot = &creek_shared->queue[(creek_shared->head + creek_shared->count) % CREEK_QUEUE_SIZE];

		generation = ++creek_shared->next_generation;
		req->generation = generation;	/* before the slot is visible: the worker reads it after attaching */
		slot->handle = dsm_segment_handle(seg);
		slot->generation = generation;
		creek_shared->count++;
		queued = true;
	}
	procno = creek_shared->worker_procno;
	SpinLockRelease(&creek_shared->mutex);
	if (!queued)
		ereport(ERROR, (errcode(ERRCODE_TOO_MANY_CONNECTIONS),
						errmsg("creek: too many requests waiting for the worker (%d)", CREEK_QUEUE_SIZE)));
	if (procno != INVALID_PROC_NUMBER)
		SetLatch(&GetPGProcByNumber(procno)->procLatch);

	PG_TRY();
	{
		double		missing_since = 0;
		bool		last_look = false;

		for (;;)
		{
			Size		len;
			void	   *data;
			shm_mq_result res = shm_mq_receive(mqh, &len, &data, true);

			if (res == SHM_MQ_SUCCESS)
			{
				const char *msg = data;

				if (len < 1)
					ereport(ERROR, (errcode(ERRCODE_PROTOCOL_VIOLATION),
									errmsg("creek: empty message from the worker")));
				if (msg[0] == CREEK_MSG_ROW)
				{
					if (reply->rows)
					{
						char	   *text = pnstrdup(msg + 1, len - 1);
						Datum		value = DirectFunctionCall1(jsonb_in, CStringGetDatum(text));
						bool		isnull = false;

						tuplestore_putvalues(reply->rows, reply->desc, &value, &isnull);
						pfree(DatumGetPointer(value));	/* the tuplestore keeps its own copy */
						pfree(text);
					}
					continue;
				}
				if (msg[0] == CREEK_MSG_DONE)
				{
					reply->done = pnstrdup(msg + 1, len - 1);
					break;
				}
				if (msg[0] == CREEK_MSG_ERROR && len >= 6)
				{
					char	   *text = pnstrdup(msg + 6, len - 6);

					if (strncmp(text, "creek: ", 7) == 0)
						text += 7;	/* the worker's own messages carry the prefix already */
					ereport(ERROR, (errcode(MAKE_SQLSTATE(msg[1], msg[2], msg[3], msg[4], msg[5])),
									errmsg("creek: %s", text)));
				}
				ereport(ERROR, (errcode(ERRCODE_PROTOCOL_VIOLATION),
								errmsg("creek: malformed message from the worker")));
			}
			if (res == SHM_MQ_DETACHED)
				ereport(ERROR, (errcode(ERRCODE_CONNECTION_FAILURE),
								errmsg("creek: the creek worker exited while handling the request"),
								errhint("It restarts on its own; see the server log. Graphs must be refreshed again.")));
			/* SHM_MQ_WOULD_BLOCK. A worker that took the request and died before attaching never answers. */
			if (creek_request_lost(generation))
			{
				if (last_look)
					ereport(ERROR, (errcode(ERRCODE_CONNECTION_FAILURE),
									errmsg("creek: the creek worker exited while handling the request"),
									errhint("It restarts on its own; see the server log. Graphs must be refreshed again.")));
				last_look = true;	/* what it sent before it went is still in the queue */
				continue;
			}
			/* Give up when no worker has run for a minute. */
			SpinLockAcquire(&creek_shared->mutex);
			procno = creek_shared->worker_pid != 0 ? creek_shared->worker_procno : INVALID_PROC_NUMBER;
			SpinLockRelease(&creek_shared->mutex);
			if (procno == INVALID_PROC_NUMBER)
			{
				if (missing_since == 0)
					missing_since = now_seconds();
				else if (now_seconds() - missing_since > 60)
					ereport(ERROR, (errcode(ERRCODE_CONNECTION_FAILURE),
									errmsg("creek: no creek worker has been running for a minute")));
			}
			else
				missing_since = 0;
			(void) WaitLatch(MyLatch, WL_LATCH_SET | WL_TIMEOUT | WL_EXIT_ON_PM_DEATH, 200, PG_WAIT_EXTENSION);
			ResetLatch(MyLatch);
			CHECK_FOR_INTERRUPTS();
		}
	}
	PG_CATCH();
	{
		/* Canceled, timed out or failed: a request still queued must not be served later. */
		creek_withdraw(generation);
		PG_RE_THROW();
	}
	PG_END_TRY();
	dsm_detach(seg);
}

/* ---------------------------------------------------------------------------------------------
 * SQL functions.
 */

PG_FUNCTION_INFO_V1(creek_refresh);
Datum
creek_refresh(PG_FUNCTION_ARGS)
{
	char	   *graph = text_to_cstring(PG_GETARG_TEXT_PP(0));
	CreekReply	reply = {0};

	creek_check_graph_access(graph, true);
	creek_call_worker(CREEK_REQ_REFRESH, graph, NULL, NULL, &reply);
	PG_RETURN_DATUM(DirectFunctionCall1(jsonb_in, CStringGetDatum(reply.done)));
}

/*
 * creek.cypher(graph, query [, params jsonb]): params is an object whose keys are the query's $names.
 * Concurrent calls with the same graph, query text and parameter types run as one batch in the worker.
 * NULL graph or query: no rows (as a strict function); NULL params: none.
 */
PG_FUNCTION_INFO_V1(creek_cypher);
Datum
creek_cypher(PG_FUNCTION_ARGS)
{
	ReturnSetInfo *rsinfo = (ReturnSetInfo *) fcinfo->resultinfo;
	char	   *graph;
	char	   *query;
	Jsonb	   *params = NULL;
	CreekReply	reply = {0};
	MemoryContext old;

	if (rsinfo == NULL || !IsA(rsinfo, ReturnSetInfo) || !(rsinfo->allowedModes & SFRM_Materialize))
		ereport(ERROR, (errcode(ERRCODE_FEATURE_NOT_SUPPORTED),
						errmsg("creek.cypher must be called in a context that accepts a set")));
	if (PG_ARGISNULL(0) || PG_ARGISNULL(1))
	{
		old = MemoryContextSwitchTo(rsinfo->econtext->ecxt_per_query_memory);
		reply.desc = CreateTemplateTupleDesc(1);
		TupleDescInitEntry(reply.desc, (AttrNumber) 1, "cypher", JSONBOID, -1, 0);
		reply.desc = BlessTupleDesc(reply.desc);
		reply.rows = tuplestore_begin_heap(true, false, work_mem);
		MemoryContextSwitchTo(old);
		rsinfo->returnMode = SFRM_Materialize;
		rsinfo->setResult = reply.rows;
		rsinfo->setDesc = reply.desc;
		return (Datum) 0;
	}
	graph = text_to_cstring(PG_GETARG_TEXT_PP(0));
	query = text_to_cstring(PG_GETARG_TEXT_PP(1));
	if (PG_NARGS() > 2 && !PG_ARGISNULL(2))
	{
		params = PG_GETARG_JSONB_P(2);
		if (!JB_ROOT_IS_OBJECT(params))
			ereport(ERROR, (errcode(ERRCODE_INVALID_PARAMETER_VALUE),
							errmsg("creek: the parameters must be a JSON object, as in '{\"id\": 42}'")));
	}
	creek_check_graph_access(graph, false);

	old = MemoryContextSwitchTo(rsinfo->econtext->ecxt_per_query_memory);
	reply.desc = CreateTemplateTupleDesc(1);
	TupleDescInitEntry(reply.desc, (AttrNumber) 1, "cypher", JSONBOID, -1, 0);
	reply.desc = BlessTupleDesc(reply.desc);
	reply.rows = tuplestore_begin_heap(true, false, work_mem);
	MemoryContextSwitchTo(old);

	creek_call_worker(CREEK_REQ_CYPHER, graph, query, params, &reply);

	rsinfo->returnMode = SFRM_Materialize;
	rsinfo->setResult = reply.rows;
	rsinfo->setDesc = reply.desc;
	return (Datum) 0;
}

/* The graph's GPU copy goes (drop_graph, after its DELETE: only roles that may change the catalog). */
PG_FUNCTION_INFO_V1(creek_unload);
Datum
creek_unload(PG_FUNCTION_ARGS)
{
	char	   *graph = text_to_cstring(PG_GETARG_TEXT_PP(0));
	CreekReply	reply = {0};

	creek_check_graph_name(graph);
	if (creek_shared == NULL)
		PG_RETURN_VOID();		/* no worker: nothing loaded */
	creek_call_worker(CREEK_REQ_UNLOAD, graph, NULL, NULL, &reply);
	PG_RETURN_VOID();
}

/* Lists only the graphs whose loaded tables the caller may SELECT (all of them for superusers). */
PG_FUNCTION_INFO_V1(creek_worker_status);
Datum
creek_worker_status(PG_FUNCTION_ARGS)
{
	CreekReply	reply = {0};

	creek_call_worker(CREEK_REQ_STATUS, NULL, NULL, NULL, &reply);
	PG_RETURN_DATUM(DirectFunctionCall1(jsonb_in, CStringGetDatum(reply.done)));
}
