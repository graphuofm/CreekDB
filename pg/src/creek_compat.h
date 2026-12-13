/*
 * creek_compat.h: the PostgreSQL interfaces creek uses that differ between server versions 14 to 18.
 * The sources are written against PostgreSQL 18; this header supplies the newer names on older servers.
 * Included by creek.h after the server headers it names (storage/shm_mq.h among them). Differences
 * that are not a matter of names (module magic, the shared-memory request hook) are under
 * #if PG_VERSION_NUM where they are used.
 *
 *   PostgreSQL 17  ProcNumber, INVALID_PROC_NUMBER, MyProcNumber (16 and older: pgprocno of PGPROC)
 *   PostgreSQL 16  object_aclcheck (15 and older: pg_namespace_aclcheck), repalloc0
 *   PostgreSQL 15  shmem_request_hook, MarkGUCPrefixReserved, shm_mq_sendv's force_flush argument
 *   PostgreSQL 18  PG_MODULE_MAGIC_EXT; StartTransactionCommand remembers the memory context current at
 *                  that moment and the commit or abort returns to it (17 and older: to TopMemoryContext,
 *                  so the worker switches back itself after every transaction it ends)
 */
#ifndef CREEK_COMPAT_H
#define CREEK_COMPAT_H

#if PG_VERSION_NUM < 140000
#error "creek needs PostgreSQL 14 or newer"
#endif

#if PG_VERSION_NUM < 170000
typedef int ProcNumber;
#define INVALID_PROC_NUMBER (-1)
#define MyProcNumber (MyProc->pgprocno)	/* storage/proc.h at the place of use */
#endif

#if PG_VERSION_NUM < 160000
#define object_aclcheck(classid, objectid, roleid, mode) \
	(AssertMacro((classid) == NamespaceRelationId), pg_namespace_aclcheck((objectid), (roleid), (mode)))

static inline void *
creek_repalloc0(void *pointer, Size oldsize, Size size)
{
	char	   *p = repalloc(pointer, size);

	if (size > oldsize)
		memset(p + oldsize, 0, size - oldsize);
	return p;
}
#define repalloc0 creek_repalloc0
#endif

#if PG_VERSION_NUM < 150000
/*
 * PostgreSQL 14 only warns about creek.* settings that no module defines; it does not reserve the
 * prefix, so SET creek.<misspelt name> still creates a placeholder there instead of failing.
 */
#define MarkGUCPrefixReserved(prefix) EmitWarningsOnPlaceholders(prefix)
/* PostgreSQL 14 always notifies the receiver; 15 added the choice. */
#define shm_mq_sendv(mqh, iov, iovcnt, nowait, force_flush) shm_mq_sendv((mqh), (iov), (iovcnt), (nowait))
#endif

#endif
