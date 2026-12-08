// Package creekdb is the Go binding of creekdb, a GPU graph database, over its C API with cgo.
//
// Building needs the header and library: set CGO_CFLAGS=-I<include dir> and
// CGO_LDFLAGS="-L<lib dir> -lcreekdb -Wl,-rpath,<lib dir>", or use the deb / rpm layout under /opt/creekdb,
// which the flags below already point at.
//
//	db, err := creekdb.Open("/path/to/db", creekdb.Config{GPUMemoryLimit: 1 << 30}) // or ":memory:"
//	defer db.Close()
//	conn, err := db.Connect()
//	defer conn.Close()
//	result, err := conn.Query("MATCH (p:Person) RETURN p.name, p.age")
//	defer result.Close()
//	rows, err := result.Rows() // [][]any
//	stmt, err := conn.Prepare("MATCH (p:Person) WHERE p.age > $min RETURN p.name")
//	defer stmt.Close()
//	adults, err := conn.Execute(stmt, creekdb.Params{"min": 30})
//	sets, err := conn.ExecuteBatch(stmt, []creekdb.Params{{"min": 30}, {"min": 40}}) // leading column "q"
//
// Failures are *Error values with the database's message. See toGo in value.go for the Go types of
// values. Close results and statements before their connection; closing a database closes the
// connections still open on it. A Connection must not be used by two goroutines at once; different
// connections of one database may run concurrently.
package creekdb

/*
#cgo CFLAGS: -I/opt/creekdb/include
#cgo LDFLAGS: -L/opt/creekdb/lib -lcreekdb -Wl,-rpath,/opt/creekdb/lib
#include <stdlib.h>
#include "creekdb/creekdb_c.h"
*/
import "C"

import (
	"errors"
	"runtime"
	"strings"
	"sync"
	"unsafe"
)

// Error is a failure reported by the database.
type Error struct {
	Message string
}

func (e *Error) Error() string {
	return e.Message
}

// Params are the values of a statement's $name parameters; the name may start with '$'.
type Params map[string]any

// Config holds settings of creekdb_system_config; zero means the library's default.
type Config struct {
	GPUMemoryLimit  uint64
	HostMemoryLimit uint64
	ReadOnly        bool
	GPUDevice       int32
}

var (
	errClosed = errors.New("creekdb: the handle is closed")
	errNUL    = &Error{"a string containing NUL cannot be passed to the database"}
)

// call runs a C API call and reads its error. creekdb_get_last_error is per OS thread and a goroutine
// can change threads between two cgo calls, so the goroutine stays on its thread for both.
func call(f func() C.creekdb_state) error {
	runtime.LockOSThread()
	defer runtime.UnlockOSThread()
	if f() != C.CREEKDB_SUCCESS {
		return lastError()
	}
	return nil
}

func lastError() error {
	return &Error{C.GoString(C.creekdb_get_last_error())}
}

// cString copies text for C; free it with C.free.
func cString(text string) (*C.char, error) {
	if strings.IndexByte(text, 0) >= 0 {
		return nil, errNUL
	}
	return C.CString(text), nil
}

// takeString copies a string the library allocated and releases it.
func takeString(text *C.char) string {
	defer C.creekdb_free(unsafe.Pointer(text))
	return C.GoString(text)
}

// Version returns the version of the library.
func Version() string {
	return C.GoString(C.creekdb_get_version())
}

// Database is a database directory, or an in-memory database for ":memory:".
type Database struct {
	handle      *C.creekdb_database
	mutex       sync.Mutex
	connections map[*Connection]struct{}
}

// Open opens or creates a database.
func Open(path string, config Config) (*Database, error) {
	text, err := cString(path)
	if err != nil {
		return nil, err
	}
	defer C.free(unsafe.Pointer(text))
	c := C.creekdb_default_system_config()
	c.gpu_memory_limit = C.uint64_t(config.GPUMemoryLimit)
	c.host_memory_limit = C.uint64_t(config.HostMemoryLimit)
	c.read_only = C.bool(config.ReadOnly)
	c.gpu_device = C.int32_t(config.GPUDevice)
	var handle *C.creekdb_database
	var message *C.char
	if C.creekdb_database_open(text, &c, &handle, &message) != C.CREEKDB_SUCCESS {
		return nil, &Error{takeString(message)}
	}
	return &Database{handle: handle, connections: map[*Connection]struct{}{}}, nil
}

// Close closes the connections still open on the database, then the database.
func (d *Database) Close() {
	if d.handle == nil {
		return
	}
	d.mutex.Lock()
	open := make([]*Connection, 0, len(d.connections))
	for connection := range d.connections {
		open = append(open, connection)
	}
	d.mutex.Unlock()
	for _, connection := range open {
		connection.Close()
	}
	C.creekdb_database_close(d.handle)
	d.handle = nil
}

// Connection is one session.
type Connection struct {
	handle   *C.creekdb_connection
	database *Database
	// A-9: Interrupt comes from any goroutine and must not meet Close; both hold it.
	handleLock sync.Mutex
}

// Connect opens a connection.
func (d *Database) Connect() (*Connection, error) {
	if d.handle == nil {
		return nil, errClosed
	}
	var handle *C.creekdb_connection
	if err := call(func() C.creekdb_state { return C.creekdb_connection_open(d.handle, &handle) }); err != nil {
		return nil, err
	}
	connection := &Connection{handle: handle, database: d}
	d.mutex.Lock()
	d.connections[connection] = struct{}{}
	d.mutex.Unlock()
	return connection, nil
}

// Close closes the connection and rolls back an open transaction.
func (c *Connection) Close() {
	c.handleLock.Lock()
	handle := c.handle
	c.handle = nil
	if handle != nil {
		C.creekdb_connection_close(handle)
	}
	c.handleLock.Unlock()
	if handle == nil {
		return
	}
	c.database.mutex.Lock()
	delete(c.database.connections, c)
	c.database.mutex.Unlock()
}

// finish wraps the outcome of a query call, which runs on a locked thread with its caller. A failed
// call may still hand out a result, which is only good for saying what went wrong.
func finish(state C.creekdb_state, result *C.creekdb_query_result) (*QueryResult, error) {
	if state != C.CREEKDB_SUCCESS {
		err := lastError()
		C.creekdb_query_result_destroy(result)
		return nil, err
	}
	return &QueryResult{handle: result}, nil
}

// Query runs one or more ';'-separated statements.
func (c *Connection) Query(text string) (*QueryResult, error) {
	if c.handle == nil {
		return nil, errClosed
	}
	query, err := cString(text)
	if err != nil {
		return nil, err
	}
	defer C.free(unsafe.Pointer(query))
	runtime.LockOSThread()
	defer runtime.UnlockOSThread()
	var result *C.creekdb_query_result
	state := C.creekdb_connection_query(c.handle, query, &result)
	return finish(state, result)
}

// Prepare prepares a statement with $name parameters.
func (c *Connection) Prepare(text string) (*PreparedStatement, error) {
	if c.handle == nil {
		return nil, errClosed
	}
	query, err := cString(text)
	if err != nil {
		return nil, err
	}
	defer C.free(unsafe.Pointer(query))
	runtime.LockOSThread()
	defer runtime.UnlockOSThread()
	var statement *C.creekdb_prepared_statement
	if C.creekdb_connection_prepare(c.handle, query, &statement) != C.CREEKDB_SUCCESS {
		err := lastError()
		C.creekdb_prepared_statement_destroy(statement)
		return nil, err
	}
	return &PreparedStatement{statement}, nil
}

// Execute binds the parameters, if any, and runs the statement.
func (c *Connection) Execute(statement *PreparedStatement, parameters Params) (*QueryResult, error) {
	if c.handle == nil || statement.handle == nil {
		return nil, errClosed
	}
	if err := statement.BindAll(parameters); err != nil {
		return nil, err
	}
	runtime.LockOSThread()
	defer runtime.UnlockOSThread()
	var result *C.creekdb_query_result
	state := C.creekdb_connection_execute(c.handle, statement.handle, &result)
	return finish(state, result)
}

// ExecuteBatch runs the statement once for all the sets given here and those already added with
// AddBatch: one execution, one snapshot. The result has a leading INT64 column "q", the index of each
// row's set. The batch is empty afterwards.
func (c *Connection) ExecuteBatch(statement *PreparedStatement, sets []Params) (*QueryResult, error) {
	if c.handle == nil || statement.handle == nil {
		return nil, errClosed
	}
	for _, set := range sets {
		if err := statement.AddBatch(set); err != nil {
			C.creekdb_prepared_statement_clear_batch(statement.handle) // a bad set does not stay for the next call
			return nil, err
		}
	}
	runtime.LockOSThread()
	defer runtime.UnlockOSThread()
	var result *C.creekdb_query_result
	state := C.creekdb_connection_execute_batch(c.handle, statement.handle, &result)
	out, err := finish(state, result)
	C.creekdb_prepared_statement_clear_batch(statement.handle)
	return out, err
}

// SetQueryTimeout sets the time limit of queries on this connection; 0 means none.
func (c *Connection) SetQueryTimeout(milliseconds uint64) {
	C.creekdb_connection_set_query_timeout(c.handle, C.uint64_t(milliseconds))
}

// Interrupt cancels the running query. It may be called from any goroutine; on a closed connection
// it does nothing.
func (c *Connection) Interrupt() {
	c.handleLock.Lock()
	defer c.handleLock.Unlock()
	if c.handle != nil {
		C.creekdb_connection_interrupt(c.handle)
	}
}

// PreparedStatement is a prepared query.
type PreparedStatement struct {
	handle *C.creekdb_prepared_statement
}

// Close releases the statement.
func (s *PreparedStatement) Close() {
	C.creekdb_prepared_statement_destroy(s.handle)
	s.handle = nil
}

// Bind sets one parameter. See fromGo in value.go for the Go types accepted.
func (s *PreparedStatement) Bind(name string, value any) error {
	if s.handle == nil {
		return errClosed
	}
	text, err := cString(name)
	if err != nil {
		return err
	}
	defer C.free(unsafe.Pointer(text))
	runtime.LockOSThread()
	defer runtime.UnlockOSThread()
	v, err := fromGo(value)
	if err != nil {
		return err
	}
	defer C.creekdb_value_destroy(v)
	if C.creekdb_prepared_statement_bind_value(s.handle, text, v) != C.CREEKDB_SUCCESS {
		return lastError()
	}
	return nil
}

// BindAll sets the given parameters.
func (s *PreparedStatement) BindAll(parameters Params) error {
	for name, value := range parameters {
		if err := s.Bind(name, value); err != nil {
			return err
		}
	}
	return nil
}

// ClearBindings forgets the parameter values.
func (s *PreparedStatement) ClearBindings() {
	C.creekdb_prepared_statement_clear_bindings(s.handle)
}

// AddBatch binds the parameters, if any, and moves the bindings into the batch.
func (s *PreparedStatement) AddBatch(parameters Params) error {
	if s.handle == nil {
		return errClosed
	}
	if err := s.BindAll(parameters); err != nil {
		return err
	}
	return call(func() C.creekdb_state { return C.creekdb_prepared_statement_add_batch(s.handle) })
}

// BatchSize returns the number of sets in the batch.
func (s *PreparedStatement) BatchSize() uint64 {
	return uint64(C.creekdb_prepared_statement_get_batch_size(s.handle))
}

// ClearBatch empties the batch.
func (s *PreparedStatement) ClearBatch() {
	C.creekdb_prepared_statement_clear_batch(s.handle)
}

// QueryResult is the outcome of a statement.
type QueryResult struct {
	handle *C.creekdb_query_result
	row    int64 // the cursor of Next: -1 before the first row
	moved  bool
}

// Close releases the result.
func (r *QueryResult) Close() {
	C.creekdb_query_result_destroy(r.handle)
	r.handle = nil
}

// NumRows returns the number of rows.
func (r *QueryResult) NumRows() uint64 {
	return uint64(C.creekdb_query_result_get_num_rows(r.handle))
}

// NumColumns returns the number of columns.
func (r *QueryResult) NumColumns() uint64 {
	return uint64(C.creekdb_query_result_get_num_columns(r.handle))
}

// ColumnNames returns the names of the columns.
func (r *QueryResult) ColumnNames() ([]string, error) {
	count := r.NumColumns()
	names := make([]string, count)
	for i := uint64(0); i < count; i++ {
		var name *C.char
		err := call(func() C.creekdb_state {
			return C.creekdb_query_result_get_column_name(r.handle, C.uint64_t(i), &name)
		})
		if err != nil {
			return nil, err
		}
		names[i] = takeString(name)
	}
	return names, nil
}

// ColumnTypes returns the types of the columns as text, such as "INT64" or "STRING[]".
func (r *QueryResult) ColumnTypes() ([]string, error) {
	count := r.NumColumns()
	types := make([]string, count)
	for i := uint64(0); i < count; i++ {
		var t *C.creekdb_logical_type
		err := call(func() C.creekdb_state {
			return C.creekdb_query_result_get_column_type(r.handle, C.uint64_t(i), &t)
		})
		if err != nil {
			return nil, err
		}
		types[i] = takeString(C.creekdb_logical_type_to_string(t))
		C.creekdb_logical_type_destroy(t)
	}
	return types, nil
}

// Value returns one cell.
func (r *QueryResult) Value(row, column uint64) (any, error) {
	runtime.LockOSThread()
	defer runtime.UnlockOSThread()
	var v *C.creekdb_value
	if C.creekdb_query_result_get_value(r.handle, C.uint64_t(row), C.uint64_t(column), &v) != C.CREEKDB_SUCCESS {
		return nil, lastError()
	}
	defer C.creekdb_value_destroy(v)
	return toGo(v)
}

// Rows returns all rows.
func (r *QueryResult) Rows() ([][]any, error) {
	rows := r.NumRows()
	columns := r.NumColumns()
	out := make([][]any, rows)
	for row := uint64(0); row < rows; row++ {
		out[row] = make([]any, columns)
		for column := uint64(0); column < columns; column++ {
			value, err := r.Value(row, column)
			if err != nil {
				return nil, err
			}
			out[row][column] = value
		}
	}
	return out, nil
}

// Next moves a cursor to the first row, then on; false after the last. Read the row with Row.
func (r *QueryResult) Next() bool {
	if !r.moved {
		r.moved = true
		r.row = -1
	}
	if uint64(r.row+1) >= r.NumRows() {
		r.row = int64(r.NumRows())
		return false
	}
	r.row++
	return true
}

// Row returns the row under the cursor.
func (r *QueryResult) Row() ([]any, error) {
	if !r.moved || r.row < 0 || uint64(r.row) >= r.NumRows() {
		return nil, &Error{"the result is not on a row: call Next"}
	}
	columns := r.NumColumns()
	row := make([]any, columns)
	for column := uint64(0); column < columns; column++ {
		value, err := r.Value(uint64(r.row), column)
		if err != nil {
			return nil, err
		}
		row[column] = value
	}
	return row, nil
}

// CompileTimeMs returns the time spent compiling the statement.
func (r *QueryResult) CompileTimeMs() float64 {
	return float64(C.creekdb_query_result_get_compile_time_ms(r.handle))
}

// ExecutionTimeMs returns the time spent executing the statement.
func (r *QueryResult) ExecutionTimeMs() float64 {
	return float64(C.creekdb_query_result_get_execution_time_ms(r.handle))
}

// NextResult returns the result of the next statement of a multi-statement query, or nil.
func (r *QueryResult) NextResult() (*QueryResult, error) {
	if !bool(C.creekdb_query_result_has_next_query_result(r.handle)) {
		return nil, nil
	}
	var next *C.creekdb_query_result
	err := call(func() C.creekdb_state { return C.creekdb_query_result_get_next_query_result(r.handle, &next) })
	if err != nil {
		return nil, err
	}
	return &QueryResult{handle: next}, nil
}

// String returns the rows separated by newlines, columns by '|'.
func (r *QueryResult) String() string {
	if r.handle == nil {
		return "[closed QueryResult]"
	}
	runtime.LockOSThread()
	defer runtime.UnlockOSThread()
	text := C.creekdb_query_result_to_string(r.handle)
	if text == nil {
		return lastError().Error()
	}
	return takeString(text)
}
