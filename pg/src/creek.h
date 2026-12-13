/*
 * creek: PostgreSQL extension that runs Cypher on creekdb's GPU engine.
 *
 * Process layout
 *   postmaster   loads creek.so (shared_preload_libraries): GUCs, shared memory, registers the
 *                worker. creek.so does not link the engine, so nothing here touches CUDA or starts
 *                a thread before a fork.
 *   backends     creek.cypher / creek.refresh check privileges, put a request into a DSM segment,
 *                queue its handle in shared memory, wake the worker and read the answer from a
 *                shm_mq in the same segment.
 *   worker       one background worker owns the GPU: it dlopens libcreekdb (creek_engine.c) after it
 *                has forked and reads the mapped tables with SPI. It takes all queued requests at
 *                once; creek.cypher requests with parameters, the same graph, query text and
 *                parameter types run as one batched engine execution, the rest one at a time.
 */
#ifndef CREEK_H
#define CREEK_H

#include "postgres.h"

#include "storage/dsm.h"
#include "storage/lockdefs.h"
#include "storage/spin.h"
#include "storage/shm_mq.h"

#include "creek_compat.h"

#define CREEK_QUEUE_SIZE 64
#define CREEK_MQ_SIZE (256 * 1024)

#define CREEK_REQUEST_MAGIC 0x43524b31	/* "CRK1" */
#define CREEK_MAX_ROW_BYTES (64 * 1024 * 1024)	/* one result row as JSON */

typedef enum CreekRequestKind
{
	CREEK_REQ_REFRESH = 1,
	CREEK_REQ_CYPHER = 2,
	CREEK_REQ_STATUS = 3,
	CREEK_REQ_UNLOAD = 4		/* drop_graph: free the graph's GPU copy */
} CreekRequestKind;

/* Message tags on the worker -> backend queue: the first byte of each message. */
#define CREEK_MSG_ROW 'R'		/* a result row as JSON text */
#define CREEK_MSG_ERROR 'E'		/* 5-byte SQLSTATE, then the message */
#define CREEK_MSG_DONE 'D'		/* end of the answer; optional JSON text */

/* Start of the DSM segment of one request; the shm_mq follows at mq_offset. */
typedef struct CreekRequest
{
	uint32		magic;			/* CREEK_REQUEST_MAGIC */
	uint64		generation;		/* equals the queue slot's: a reused DSM handle is never served */
	int32		kind;
	Oid			dboid;
	Oid			roleid;			/* the caller's current user: the worker checks its privileges */
	char		graph[NAMEDATALEN];
	Size		mq_offset;
	Size		params_offset;	/* creek.cypher parameters: a Jsonb at this offset; 0 = none */
	Size		params_len;
	Size		query_len;
	char		query[FLEXIBLE_ARRAY_MEMBER];	/* NUL-terminated */
} CreekRequest;

/* A queued request: the DSM handle and the generation written into the request header. */
typedef struct CreekSlot
{
	dsm_handle	handle;			/* DSM_HANDLE_INVALID: withdrawn by its backend */
	uint64		generation;
} CreekSlot;

typedef struct CreekShared
{
	slock_t		mutex;
	pid_t		worker_pid;		/* 0 when no worker runs */
	ProcNumber	worker_procno;
	Oid			worker_dboid;
	uint64		worker_starts;	/* how many times a worker has started */
	uint64		next_generation;
	int			ninflight;		/* requests the worker took from the queue and has not answered */
	uint64		inflight[CREEK_QUEUE_SIZE];	/* their generations */
	int			head;			/* next to dequeue */
	int			count;
	CreekSlot	queue[CREEK_QUEUE_SIZE];
} CreekShared;

extern CreekShared *creek_shared;
extern char *creek_database;
extern char *creek_engine_library;
extern int	creek_gpu_memory_mb;
extern int	creek_host_memory_mb;
extern int	creek_query_timeout_ms;

/* creek.c: SELECT, schema USAGE, no RLS, ordinary or partitioned table; ERROR otherwise. Needs a
 * transaction. Used by backends and by the worker (for the role that sent the request). */
extern void creek_check_relation(Oid relid, Oid roleid, const char *graph);
/* creek.c: every partition and inheritance child of relid is an ordinary or partitioned table; ERROR
 * otherwise. Locks them with `lockmode`. Called by creek_check_relation with NoLock. */
extern void creek_check_members(Oid relid, const char *graph, LOCKMODE lockmode);
/* creek.c: ERROR unless roleid is a superuser or has the privileges of the graph's owner. */
extern void creek_check_owner(Oid roleid, Oid owner, const char *graph);

/* creek_worker.c */
extern PGDLLEXPORT void creek_worker_main(Datum arg);

#endif
