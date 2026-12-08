'use strict';
// Driver test of the Node.js binding, on the GPU with a database on disk. Run by ctest as
// bindings.node through tools/bindings/run_driver_test.sh, which sets CREEKDB_TEST_DATA / CREEKDB_TEST_DIR.
const assert = require('node:assert/strict');
const { spawnSync } = require('node:child_process');
const { Worker } = require('node:worker_threads');
const path = require('node:path');
const creekdb = require('..');

const data = process.env.CREEKDB_TEST_DATA;
const dbPath = path.join(process.env.CREEKDB_TEST_DIR, 'db');
const options = { gpuMemoryLimit: 1 << 30 };

assert.equal(typeof creekdb.version(), 'string');

// The test runs in a child process, so that everything it opened is gone; then this process opens
// the database again and finds what the child wrote.
if (process.argv[2] !== 'child') {
  const child = spawnSync(process.execPath, [__filename, 'child'], { stdio: 'inherit' });
  assert.equal(child.status, 0);
  const db = new creekdb.Database(dbPath, options);
  const conn = new creekdb.Connection(db);
  assert.deepEqual(conn.query('MATCH (p:Person) WHERE p.id >= 4 RETURN p.name, p.age ORDER BY p.id').getAll(),
    [['Dee', 30], ['Eve', 22]]);
  console.log('bindings.node passed, library version', creekdb.version());
  process.exit(0);
}

async function child() {
let db = new creekdb.Database(dbPath, options);
let conn = new creekdb.Connection(db);

// Create and load.
conn.query('CREATE NODE TABLE Person(id INT64 PRIMARY KEY, name STRING, age INT32, score DOUBLE, born DATE)');
conn.query('CREATE REL TABLE Knows(FROM Person TO Person, since INT64)');
conn.query(`COPY Person FROM '${data}/person.csv' (HEADER=true)`);
conn.query(`COPY Knows FROM '${data}/knows.csv' (HEADER=true)`);

// Query: rows, columns, types.
let result = conn.query(
  'MATCH (a:Person)-[k:Knows]->(b:Person) RETURN a.name AS a, b.name AS b, k.since AS since ORDER BY since');
assert.equal(result.numRows, 4);
assert.equal(result.numColumns, 3);
assert.deepEqual(result.columns, ['a', 'b', 'since']);
assert.deepEqual(result.columnTypes, ['STRING', 'STRING', 'INT64']);
assert.deepEqual(result.getAll(), [
  ['Ada', 'Bob', 2010n], ['Bob', 'Cid', 2015n], ['Cid', 'Dee', 2020n], ['Ada', 'Dee', 2021n]]);
assert.deepEqual(result.getAllObjects()[0], { a: 'Ada', b: 'Bob', since: 2010n });
assert.equal(result.getValue(3, 1), 'Dee');
assert.ok(result.executionTimeMs >= 0 && result.compileTimeMs >= 0);
assert.match(result.toString(), /Ada\|Bob\|2010/);
// The cursor.
result.resetIterator();
assert.equal(result.hasNext(), true);
assert.deepEqual(result.next(), ['Ada', 'Bob', 2010n]);
result.close();
assert.throws(() => result.numRows, /closed/);

// Value types, read back through the row cursor.
result = conn.query(`RETURN NULL AS n, true AS b, CAST(7 AS INT8) AS i8, CAST(250 AS UINT8) AS u8,
    9007199254740993 AS big, CAST(18446744073709551615 AS UINT64) AS u64,
    CAST(-170141183460469231731687303715884105728 AS INT128) AS i128,
    CAST(1.5 AS FLOAT) AS f, 2.25 AS d, CAST('12.50' AS DECIMAL(6,2)) AS dec,
    'text' AS s, BLOB('ab') AS bin, UUID('a0eebc99-9c0b-4ef8-bb6d-6bb9bd380a11') AS id,
    DATE('2024-02-29') AS day, TIMESTAMP('2024-02-29 12:00:00.123456') AS ts,
    INTERVAL('1 month 2 days') AS iv, [1, 2, 3] AS l, {x: 1, y: 'two'} AS st,
    MAP(['k'], [1]) AS m`);
const row = result.next();
assert.equal(row[0], null);
assert.equal(row[1], true);
assert.equal(row[2], 7);
assert.equal(row[3], 250);
assert.equal(row[4], 9007199254740993n);
assert.equal(row[5], 18446744073709551615n);
assert.equal(row[6], -170141183460469231731687303715884105728n);
assert.equal(row[7], 1.5);
assert.equal(row[8], 2.25);
assert.equal(row[9], '12.50');
assert.equal(row[10], 'text');
assert.deepEqual([...row[11]], [97, 98]);
assert.ok(Buffer.isBuffer(row[11]));
assert.equal(row[12], 'a0eebc99-9c0b-4ef8-bb6d-6bb9bd380a11');
assert.equal(row[13].toISOString(), '2024-02-29T00:00:00.000Z');
assert.equal(row[14].toISOString(), '2024-02-29T12:00:00.123Z');
assert.equal(row[14].micros, 1709208000123456n);
assert.deepEqual(row[15], { months: 1, days: 2, micros: 0n });
assert.deepEqual(row[16], [1n, 2n, 3n]);
assert.deepEqual(row[17], { x: 1n, y: 'two' });
assert.deepEqual(row[18], [{ key: 'k', value: 1n }]);
result.close();

// A node, a relationship and a path.
result = conn.query(
  'MATCH p = (a:Person)-[k:Knows]->(b:Person) WHERE a.id = 1 AND b.id = 2 RETURN a, k, p, id(a)');
const [node, rel, walk, nodeId] = result.next();
assert.equal(node.name, 'Ada');
assert.equal(node._LABEL, 'Person');
assert.equal(rel.since, 2010n);
assert.equal(rel._LABEL, 'Knows');
assert.equal(walk._NODES.length, 2);
assert.equal(walk._RELS.length, 1);
assert.equal(nodeId.offset, 0);
assert.equal(typeof nodeId.tableId, 'number');
result.close();

// Prepared statement with parameters.
const byAge = conn.prepare('MATCH (p:Person) WHERE p.age >= $min RETURN p.name ORDER BY p.id');
assert.deepEqual(conn.execute(byAge, { min: 35 }).getAll(), [['Ada'], ['Cid']]);
assert.deepEqual(conn.execute(byAge, { min: 40n }).getAll(), [['Cid']]);
byAge.bind('min', 100);
assert.equal(conn.execute(byAge).numRows, 0);

// Each parameter type reaches the engine and comes back with the same value.
const echo = conn.prepare('RETURN $v AS v');
for (const [input, expected] of [
  [true, true],
  [42, 42n],
  [2.5, 2.5],
  ['héllo', 'héllo'],
  [9007199254740993n, 9007199254740993n],
  [18446744073709551615n, 18446744073709551615n],
  [-170141183460469231731687303715884105728n, -170141183460469231731687303715884105728n],
  [340282366920938463463374607431768211455n, 340282366920938463463374607431768211455n],
  [null, null],
  [[1, 2], [1n, 2n]],
  [[], []],
  [{ a: 1, b: 'x' }, { a: 1n, b: 'x' }],
]) {
  assert.deepEqual(conn.execute(echo, { v: input }).getValue(0, 0), expected);
}
const stamp = conn.execute(echo, { v: new Date('2024-01-02T03:04:05.678Z') }).getValue(0, 0);
assert.equal(stamp.micros, 1704164645678000n);
assert.equal(conn.execute(echo, { v: stamp }).getValue(0, 0).micros, 1704164645678000n);
assert.deepEqual([...conn.execute(echo, { v: Buffer.from([1, 0, 255]) }).getValue(0, 0)], [1, 0, 255]);
assert.throws(() => conn.execute(echo, { v: () => 1 }), { code: 'CREEKDB_ERROR' });
assert.throws(() => conn.execute(echo, { v: 'a\0b' }), /NUL/);
echo.close();

// A batch: one execution for all the parameter sets, with the column q.
let batch = conn.executeBatch(byAge, [{ min: 35 }, { min: 40 }, { min: 100 }]);
assert.deepEqual(batch.columns, ['q', 'p.name']);
assert.deepEqual(batch.getAll(), [[0n, 'Ada'], [0n, 'Cid'], [1n, 'Cid']]);
byAge.clearBindings();
byAge.addBatch({ min: 40 });
assert.equal(byAge.batchSize, 1);
batch = conn.executeBatch(byAge);
assert.deepEqual(batch.getAll(), [[0n, 'Cid']]);
// A set that cannot be bound fails the call and leaves nothing for the next one (review W19).
assert.throws(() => conn.executeBatch(byAge, [{ min: 35 }, { min: 'a\0b' }]), /NUL/);
assert.equal(byAge.batchSize, 0);
assert.deepEqual(conn.executeBatch(byAge, [{ min: 40 }]).getAll(), [[0n, 'Cid']]);
byAge.close();
assert.throws(() => conn.execute(byAge), /closed/);

// Several statements in one call.
result = conn.query('RETURN 1 AS a; RETURN 2 AS b');
assert.equal(result.hasNextResult(), true);
assert.deepEqual(result.nextResult().getAll(), [[2n]]);

// Writes, then errors: each is a JavaScript exception with the database's message.
conn.query("CREATE (:Person {id: 5, name: 'Eve', age: 22})");
assert.throws(() => conn.query('MATCH (p:Person RETURN p'), (e) => e.code === 'CREEKDB_ERROR' && /Parser/i.test(e.message));
assert.throws(() => conn.query('MATCH (p:Nope) RETURN p'), (e) => e.code === 'CREEKDB_ERROR' && /Nope/.test(e.message));
assert.throws(() => conn.prepare('MATCH (p:Nope) WHERE p.x = $x RETURN p'), { code: 'CREEKDB_ERROR' });
assert.throws(() => conn.query("CREATE (:Person {id: 5, name: 'dup'})"), { code: 'CREEKDB_ERROR' });
assert.throws(() => new creekdb.Connection({}), { code: 'CREEKDB_ERROR' });
assert.throws(() => new creekdb.Database('/proc/nope/db', options), { code: 'CREEKDB_ERROR' });
assert.throws(() => new creekdb.Database(42), /must be a string/);

// The addon also loads in a worker thread, which has its own classes and its own database.
await new Promise((resolve, reject) => {
  const worker = new Worker(`
    const creekdb = require(${JSON.stringify(path.join(__dirname, '..'))});
    const db = new creekdb.Database(':memory:');
    const conn = new creekdb.Connection(db);
    conn.query('CREATE NODE TABLE T(id INT64 PRIMARY KEY)');
    conn.query('CREATE (:T {id: 7})');
    const s = conn.prepare('MATCH (t:T) WHERE t.id = $id RETURN t.id');
    require('node:worker_threads').parentPort.postMessage(conn.execute(s, { id: 7 }).getAll()[0][0]);
  `, { eval: true });
  worker.on('message', (value) => { assert.equal(value, 7n); resolve(); });
  worker.on('error', reject);
});
assert.equal(conn.query('RETURN 8').getValue(0, 0), 8n); // this thread's classes still work

// close() on a parent first is safe: the database stays open until its last child goes.
db.close();
assert.throws(() => new creekdb.Connection(db), /closed/);
assert.equal(conn.query('MATCH (p:Person) RETURN count(*)').getValue(0, 0), 5n);
conn.close();
}

child().catch((e) => {
  console.error(e);
  process.exit(1);
});
