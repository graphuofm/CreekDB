#pragma once

// Restricted connections (Connection::setRestricted, creekdb_connection_set_restricted): for a host that
// runs queries written by someone it does not fully trust (the creek PostgreSQL extension runs the
// queries of PostgreSQL roles). A statement runs only if
//   1. it is a query (MATCH / UNWIND / WITH / RETURN / CALL of an allowed table function), or EXPLAIN /
//      PROFILE of one, with no updating clause, no LOAD FROM, no CALL { } IN TRANSACTIONS, and none of
//      the words CREATE, MERGE, SET, DELETE, DETACH, REMOVE, FOREACH, LOAD, COPY, ATTACH, USE, INSTALL ...
//      where the parser starts a statement or clause (Statement::clauseStarts; nested subqueries and
//      macro bodies included). A name spelled like one of them (`RETURN 1 AS use`) is fine;
//   2. every table function it calls is marked TableFunction::restrictedSafe — an ALLOW-list, false by
//      default (graph algorithms over projected graphs, the catalog listings of this database, the
//      read-only temporal functions T_* over a rel table or temporal projection: those take their
//      seeds as a list only, TableFunctionContext::restricted refuses seeds := 'file' at bind time);
//      every scalar function it calls is a built-in without FN_SIDE_EFFECTS — a DENY-list: a new scalar
//      function is allowed unless it carries the flag, so one that reaches outside the query (files,
//      network, sequences, session state, process state) must get FN_SIDE_EFFECTS. User functions are
//      refused, macros are checked through their bodies, qualified names (`ns.f(...)`) are refused.
//      test/c_api/restricted_registry_test.cpp pins both lists: adding a function fails it until
//      someone has looked at the new function and updated the list;
//   3. after binding, the bound statement is a read-only QUERY (or EXPLAIN / PROFILE of one).
// Checks 1 and 2 run on the text before binding, because binding itself can reach outside (LOAD FROM
// reads a file's header, a constant CREATE_EMBEDDING calls its provider). Everything else is refused:
// DDL, COPY, EXPORT / IMPORT, ATTACH / DETACH / USE, extensions, CALL setting = value, transactions.
// The mode is one way; it survives Connection::resetSession and cannot be entered inside an explicit
// transaction. A statement prepared before the switch is checked again when it runs.

#include "binder/bound_statement.h"
#include "catalog/catalog.h"
#include "parser/ast/statement.h"

namespace creekdb::main {

// Throws BinderException ("Restricted connection: ...") when the statement may not run on a
// restricted connection. `catalog`: for macro bodies.
void checkRestrictedStatement(const parser::Statement& statement, const catalog::Catalog& catalog);

// Check 3: a read-only query, or EXPLAIN / PROFILE of one.
bool restrictedBoundAllowed(const binder::BoundStatement& bound);

} // namespace creekdb::main
