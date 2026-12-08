'use strict';
// Node.js binding of creekdb; native code in src/creekdb_node.cc. Calls are synchronous: a query
// blocks the event loop until the GPU is done.
//
//   const creekdb = require('creekdb');
//   const db = new creekdb.Database('/path/to/db', {gpuMemoryLimit: 1 << 30}); // or ':memory:'
//   const conn = new creekdb.Connection(db);
//   const result = conn.query('MATCH (p:Person) RETURN p.name, p.age');     // throws on failure
//   result.columns; result.columnTypes; result.numRows;
//   for (const row of result) { ... }                                       // or getAll(), getAllObjects()
//   const s = conn.prepare('MATCH (p:Person) WHERE p.age > $min RETURN p.name');
//   conn.execute(s, {min: 30});
//   conn.executeBatch(s, [{min: 30}, {min: 40}]);                           // leading column "q"
//
// Failures are Errors with code 'CREEKDB_ERROR'. Values: INT64 and wider are BigInt, smaller integers
// Number, DECIMAL its exact text, BLOB a Buffer, DATE a Date at midnight UTC, timestamps a Date with
// the exact time in `.micros` (and `.nanos`), INTERVAL {months, days, micros}, PERIOD {start, end},
// LIST an Array, MAP an Array of {key, value}, STRUCT / NODE / REL / PATH an object of their fields,
// UNION {tag, value}. Parameters: integral Number or BigInt, other Number, string, boolean, null,
// Date, Buffer / Uint8Array, Array, plain object (STRUCT).
const native = require('./build/Release/creekdb_node.node');

const { QueryResult } = native;

// Rows as arrays: `for (const row of result)`. Starts from the first row.
QueryResult.prototype[Symbol.iterator] = function* () {
  this.resetIterator();
  for (let row = this.next(); row !== null; row = this.next()) {
    yield row;
  }
};

QueryResult.prototype.getAll = function () {
  return Array.from(this);
};

// Rows as objects keyed by column name.
QueryResult.prototype.getAllObjects = function () {
  const columns = this.columns;
  return this.getAll().map((row) => Object.fromEntries(columns.map((name, i) => [name, row[i]])));
};

module.exports = native;
