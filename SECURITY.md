# Security

## Who is trusted

The CreekDB engine is an embedded library. On an ordinary connection, **anyone who can run Cypher has
the rights of the process** that opened the database. A statement can read and write files (`LOAD FROM`,
`COPY`, `EXPORT` / `IMPORT DATABASE`), reach the network (`httpfs`, `ATTACH`, embedding providers), load
native code (`LOAD EXTENSION`, `INSTALL`) and change database-wide settings. Do not pass Cypher written
by an untrusted party (a remote user, an LLM acting on untrusted input) to such a connection in a process
running under an account that matters. Use a restricted connection (below), or a process that the
operating system confines.

## What is not provided

- No authentication, no users or roles, no access control between connections.
- No encryption at rest, and none in transit beyond TLS of the `https://` URLs a statement names.
- No sandbox on an ordinary connection: no restriction of the files, hosts or libraries a statement
  may name.
- Query history, the slow-query log and the issue ledger keep statement text. Passwords in common
  forms are replaced by `***`, but this is best effort, and parameter values are recorded.
- A database directory, an export directory or an attached database from someone you do not trust is
  not safe to open.

## What does hold

- A restricted connection (`Connection::setRestricted`, `creekdb_connection_set_restricted`) runs only
  read-only queries over its own database: no writes, DDL, `COPY`, `LOAD FROM`, file or network access,
  extensions, `ATTACH`, settings, transactions or functions with side effects. It cannot be switched
  off again. It limits what a query can reach, not the time or memory the query takes. `docs/api.md`
  has the details.
- The creek PostgreSQL extension runs every `creek.cypher` query on a restricted connection, and a
  role can query a graph only if it may `SELECT` every table the graph maps.
- Connections of one process do not change each other's session: `USE`, session settings, client tables
  and projected graphs belong to one connection, and a connection returned to a `ConnectionPool` starts
  clean. Settings that act on the database are shared on purpose (`docs/configuration.md`).
- Databases of one process do not share temporal projections or user functions.
- Extension names are plain names: `INSTALL` / `UNINSTALL` touch only the extension directory.

## Deferred

A security review on 2026-11-17 covered the engine. Its findings about untrusted query authors on
ordinary connections (file and network access, code loading, redaction, limits a session cannot
loosen) are known and deferred until the project has users who need that boundary.

## Reporting a problem

Open an [issue](https://github.com/graphuofm/CreekDB/issues). If the problem should not be public
before a fix, use "Report a vulnerability" on the repository's Security tab instead, which reaches the
maintainers privately. Include the version (`creekdb --version`), the statements, and what happened.
