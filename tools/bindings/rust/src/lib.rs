//! Rust binding of creekdb over its C API. Needs libcreekdb.so at build time (`CREEKDB_LIB_DIR`) and at
//! run time.
//!
//! ```no_run
//! use creekdb::{Config, Connection, Database, Value};
//! # fn main() -> creekdb::Result<()> {
//! let db = Database::open("/path/to/db", Config { gpu_memory_limit: 1 << 30, ..Config::default() })?;
//! let conn = Connection::new(&db)?;
//! for row in &conn.query("MATCH (p:Person) RETURN p.name, p.age")?.rows()? {
//!     println!("{:?}", row);
//! }
//! let mut s = conn.prepare("MATCH (p:Person) WHERE p.age > $min RETURN p.name")?;
//! s.bind("min", 30_i64)?;
//! let adults = conn.execute(&mut s)?;
//! s.add_batch(&[("min", Value::from(30_i64))])?;
//! s.add_batch(&[("min", Value::from(40_i64))])?;
//! let per_set = conn.execute_batch(&mut s)?; // leading column "q"
//! # Ok(()) }
//! ```
//!
//! Lifetimes enforce what the C API asks for: a connection cannot outlive its database nor a result
//! its connection. `Database` may be shared between threads; a `Connection` may move to another
//! thread but not be used by two at once (`Send`, not `Sync`), and so may a result or statement.
#![deny(unsafe_op_in_unsafe_fn)]

pub mod ffi;

use std::collections::BTreeMap;
use std::ffi::{CStr, CString};
use std::fmt;
use std::marker::PhantomData;
use std::os::raw::{c_char, c_void};
use std::ptr;

/// A failure reported by the database.
#[derive(Debug, Clone, PartialEq, Eq)]
pub struct Error {
    pub message: String,
}

impl fmt::Display for Error {
    fn fmt(&self, f: &mut fmt::Formatter<'_>) -> fmt::Result {
        f.write_str(&self.message)
    }
}

impl std::error::Error for Error {}

pub type Result<T> = std::result::Result<T, Error>;

fn error(message: impl Into<String>) -> Error {
    Error { message: message.into() }
}

fn last_error() -> Error {
    // SAFETY: returns a NUL-terminated string the library owns, valid until the next call here.
    error(unsafe { CStr::from_ptr(ffi::creekdb_get_last_error()) }.to_string_lossy())
}

fn check(state: i32) -> Result<()> {
    if state == ffi::CREEKDB_SUCCESS {
        Ok(())
    } else {
        Err(last_error())
    }
}

fn c_string(text: &str) -> Result<CString> {
    CString::new(text).map_err(|_| error("a string containing NUL cannot be passed to the database"))
}

/// Takes a string the library allocated. NULL is the last error.
fn take_string(text: *mut c_char) -> Result<String> {
    if text.is_null() {
        return Err(last_error());
    }
    // SAFETY: a non-NULL NUL-terminated allocation handed to us, released once here.
    unsafe {
        let out = CStr::from_ptr(text).to_string_lossy().into_owned();
        ffi::creekdb_free(text as *mut c_void);
        Ok(out)
    }
}

/// The library version.
pub fn version() -> String {
    // SAFETY: a static NUL-terminated string.
    unsafe { CStr::from_ptr(ffi::creekdb_get_version()) }.to_string_lossy().into_owned()
}

/// Settings of `creekdb_system_config`; zero means the library's default.
#[derive(Debug, Clone, Default)]
pub struct Config {
    pub gpu_memory_limit: u64,
    pub host_memory_limit: u64,
    pub read_only: bool,
    pub gpu_device: i32,
}

/// A database directory, or an in-memory database for `":memory:"`.
pub struct Database {
    handle: *mut ffi::creekdb_database,
}

// SAFETY: the C API lets different connections of one database run concurrently.
unsafe impl Send for Database {}
unsafe impl Sync for Database {}

impl Database {
    pub fn open(path: &str, config: Config) -> Result<Database> {
        let path = c_string(path)?;
        let mut handle = ptr::null_mut();
        let mut message = ptr::null_mut();
        // SAFETY: the pointers are valid for the call; the config comes from the library's default.
        let state = unsafe {
            let mut c = ffi::creekdb_default_system_config();
            c.gpu_memory_limit = config.gpu_memory_limit;
            c.host_memory_limit = config.host_memory_limit;
            c.read_only = config.read_only;
            c.gpu_device = config.gpu_device;
            ffi::creekdb_database_open(path.as_ptr(), &c, &mut handle, &mut message)
        };
        if state != ffi::CREEKDB_SUCCESS {
            return Err(take_string(message).map_or_else(|e| e, error));
        }
        Ok(Database { handle })
    }
}

impl Drop for Database {
    fn drop(&mut self) {
        // SAFETY: owned handle; the lifetimes make sure no connection is left.
        unsafe { ffi::creekdb_database_close(self.handle) }
    }
}

/// One session.
pub struct Connection<'db> {
    handle: *mut ffi::creekdb_connection,
    _database: PhantomData<&'db Database>,
}

// SAFETY: not tied to a thread, used by one at a time (no Sync).
unsafe impl Send for Connection<'_> {}

impl<'db> Connection<'db> {
    pub fn new(database: &'db Database) -> Result<Connection<'db>> {
        let mut handle = ptr::null_mut();
        // SAFETY: database.handle is live for 'db.
        check(unsafe { ffi::creekdb_connection_open(database.handle, &mut handle) })?;
        Ok(Connection { handle, _database: PhantomData })
    }

    /// Runs one or more ';'-separated statements.
    pub fn query(&self, text: &str) -> Result<QueryResult<'_>> {
        let text = c_string(text)?;
        let mut result = ptr::null_mut();
        // SAFETY: valid handle and string for the call.
        let state = unsafe { ffi::creekdb_connection_query(self.handle, text.as_ptr(), &mut result) };
        self.finish(state, result)
    }

    fn finish(&self, state: i32, result: *mut ffi::creekdb_query_result) -> Result<QueryResult<'_>> {
        if state != ffi::CREEKDB_SUCCESS {
            let failure = last_error();
            // SAFETY: a failed call may still hand out a result, which is only good for this.
            unsafe { ffi::creekdb_query_result_destroy(result) };
            return Err(failure);
        }
        Ok(QueryResult { handle: result, _connection: PhantomData })
    }

    pub fn prepare(&self, text: &str) -> Result<PreparedStatement<'_>> {
        let text = c_string(text)?;
        let mut handle = ptr::null_mut();
        // SAFETY: valid handle and string for the call.
        let state = unsafe { ffi::creekdb_connection_prepare(self.handle, text.as_ptr(), &mut handle) };
        if state != ffi::CREEKDB_SUCCESS {
            let failure = last_error();
            // SAFETY: as for results, a failed prepare may hand out a statement.
            unsafe { ffi::creekdb_prepared_statement_destroy(handle) };
            return Err(failure);
        }
        Ok(PreparedStatement { handle, _connection: PhantomData })
    }

    /// Runs a statement with its current bindings.
    pub fn execute(&self, statement: &mut PreparedStatement<'_>) -> Result<QueryResult<'_>> {
        let mut result = ptr::null_mut();
        // SAFETY: valid handles for the call.
        let state = unsafe { ffi::creekdb_connection_execute(self.handle, statement.handle, &mut result) };
        self.finish(state, result)
    }

    /// Runs a statement once for all parameter sets added with `add_batch`: one execution, one
    /// snapshot. The result has a leading INT64 column "q", the index of each row's set. The batch is
    /// empty afterwards.
    pub fn execute_batch(&self, statement: &mut PreparedStatement<'_>) -> Result<QueryResult<'_>> {
        let mut result = ptr::null_mut();
        // SAFETY: valid handles for the call.
        let state = unsafe { ffi::creekdb_connection_execute_batch(self.handle, statement.handle, &mut result) };
        let failure = if state != ffi::CREEKDB_SUCCESS { Some(last_error()) } else { None };
        statement.clear_batch();
        match failure {
            Some(failure) => {
                // SAFETY: see finish().
                unsafe { ffi::creekdb_query_result_destroy(result) };
                Err(failure)
            }
            None => self.finish(state, result),
        }
    }

    pub fn set_query_timeout(&self, timeout_ms: u64) {
        // SAFETY: valid handle.
        unsafe { ffi::creekdb_connection_set_query_timeout(self.handle, timeout_ms) }
    }

    /// Cancels the running query. Callable from another thread with `interrupt_handle`.
    pub fn interrupt(&self) {
        // SAFETY: valid handle.
        unsafe { ffi::creekdb_connection_interrupt(self.handle) }
    }

    /// A handle for `interrupt` from another thread while this one runs a query.
    pub fn interrupt_handle(&self) -> InterruptHandle<'_> {
        InterruptHandle { handle: self.handle, _connection: PhantomData }
    }
}

impl Drop for Connection<'_> {
    fn drop(&mut self) {
        // SAFETY: owned handle; the lifetimes make sure no statement or result is left.
        unsafe { ffi::creekdb_connection_close(self.handle) }
    }
}

/// See `Connection::interrupt_handle`.
#[derive(Clone, Copy)]
pub struct InterruptHandle<'c> {
    handle: *mut ffi::creekdb_connection,
    _connection: PhantomData<&'c ()>,
}

// SAFETY: creekdb_connection_interrupt may be called from any thread.
unsafe impl Send for InterruptHandle<'_> {}
unsafe impl Sync for InterruptHandle<'_> {}

impl InterruptHandle<'_> {
    pub fn interrupt(&self) {
        // SAFETY: valid for the lifetime of the borrow; callable from any thread.
        unsafe { ffi::creekdb_connection_interrupt(self.handle) }
    }
}

/// A prepared query. Parameters (`$name`) are bound by name, with or without '$'.
pub struct PreparedStatement<'c> {
    handle: *mut ffi::creekdb_prepared_statement,
    _connection: PhantomData<&'c ()>,
}

// SAFETY: as for Connection.
unsafe impl Send for PreparedStatement<'_> {}

impl PreparedStatement<'_> {
    pub fn bind(&mut self, name: &str, value: impl Into<Value>) -> Result<&mut Self> {
        let name = c_string(name)?;
        let value = OwnedValue::from_value(&value.into())?;
        // SAFETY: valid handles and string; the library copies the value.
        check(unsafe { ffi::creekdb_prepared_statement_bind_value(self.handle, name.as_ptr(), value.0) })?;
        Ok(self)
    }

    pub fn clear_bindings(&mut self) -> &mut Self {
        // SAFETY: valid handle.
        unsafe { ffi::creekdb_prepared_statement_clear_bindings(self.handle) };
        self
    }

    /// Binds these parameters and moves the bindings into the batch.
    pub fn add_batch(&mut self, parameters: &[(&str, Value)]) -> Result<&mut Self> {
        for (name, value) in parameters {
            self.bind(name, value.clone())?;
        }
        // SAFETY: valid handle.
        check(unsafe { ffi::creekdb_prepared_statement_add_batch(self.handle) })?;
        Ok(self)
    }

    pub fn batch_size(&self) -> u64 {
        // SAFETY: valid handle.
        unsafe { ffi::creekdb_prepared_statement_get_batch_size(self.handle) }
    }

    pub fn clear_batch(&mut self) -> &mut Self {
        // SAFETY: valid handle.
        unsafe { ffi::creekdb_prepared_statement_clear_batch(self.handle) };
        self
    }
}

impl Drop for PreparedStatement<'_> {
    fn drop(&mut self) {
        // SAFETY: owned handle.
        unsafe { ffi::creekdb_prepared_statement_destroy(self.handle) }
    }
}

/// The outcome of a statement.
pub struct QueryResult<'c> {
    handle: *mut ffi::creekdb_query_result,
    _connection: PhantomData<&'c ()>,
}

// SAFETY: as for Connection.
unsafe impl Send for QueryResult<'_> {}

impl<'c> QueryResult<'c> {
    pub fn num_rows(&self) -> u64 {
        // SAFETY: valid handle.
        unsafe { ffi::creekdb_query_result_get_num_rows(self.handle) }
    }

    pub fn num_columns(&self) -> u64 {
        // SAFETY: valid handle.
        unsafe { ffi::creekdb_query_result_get_num_columns(self.handle) }
    }

    pub fn column_names(&self) -> Result<Vec<String>> {
        (0..self.num_columns())
            .map(|column| {
                let mut name = ptr::null_mut();
                // SAFETY: valid handle; column in range.
                check(unsafe { ffi::creekdb_query_result_get_column_name(self.handle, column, &mut name) })?;
                take_string(name)
            })
            .collect()
    }

    /// The types of the columns as text, e.g. "INT64" or "STRING[]".
    pub fn column_types(&self) -> Result<Vec<String>> {
        (0..self.num_columns())
            .map(|column| {
                let mut ty = ptr::null_mut();
                // SAFETY: valid handle; the type is released after printing.
                unsafe {
                    check(ffi::creekdb_query_result_get_column_type(self.handle, column, &mut ty))?;
                    let text = take_string(ffi::creekdb_logical_type_to_string(ty));
                    ffi::creekdb_logical_type_destroy(ty);
                    text
                }
            })
            .collect()
    }

    /// One cell.
    pub fn value(&self, row: u64, column: u64) -> Result<Value> {
        let mut value = ptr::null_mut();
        // SAFETY: valid handle; on success `value` is ours to destroy.
        check(unsafe { ffi::creekdb_query_result_get_value(self.handle, row, column, &mut value) })?;
        OwnedValue(value).to_value()
    }

    /// All rows.
    pub fn rows(&self) -> Result<Vec<Vec<Value>>> {
        let columns = self.num_columns();
        (0..self.num_rows())
            .map(|row| (0..columns).map(|column| self.value(row, column)).collect())
            .collect()
    }

    /// Row by row, without keeping them all.
    pub fn iter(&self) -> impl Iterator<Item = Result<Vec<Value>>> + '_ {
        let columns = self.num_columns();
        (0..self.num_rows()).map(move |row| (0..columns).map(|column| self.value(row, column)).collect())
    }

    pub fn compile_time_ms(&self) -> f64 {
        // SAFETY: valid handle.
        unsafe { ffi::creekdb_query_result_get_compile_time_ms(self.handle) }
    }

    pub fn execution_time_ms(&self) -> f64 {
        // SAFETY: valid handle.
        unsafe { ffi::creekdb_query_result_get_execution_time_ms(self.handle) }
    }

    /// The result of the next statement of a multi-statement query, if any.
    pub fn next_result(&self) -> Result<Option<QueryResult<'c>>> {
        // SAFETY: valid handle.
        if !unsafe { ffi::creekdb_query_result_has_next_query_result(self.handle) } {
            return Ok(None);
        }
        let mut next = ptr::null_mut();
        // SAFETY: valid handle; the new result is independent of this one.
        check(unsafe { ffi::creekdb_query_result_get_next_query_result(self.handle, &mut next) })?;
        Ok(Some(QueryResult { handle: next, _connection: PhantomData }))
    }
}

impl fmt::Display for QueryResult<'_> {
    fn fmt(&self, f: &mut fmt::Formatter<'_>) -> fmt::Result {
        // SAFETY: valid handle.
        let text = take_string(unsafe { ffi::creekdb_query_result_to_string(self.handle) });
        f.write_str(&text.map_err(|_| fmt::Error)?)
    }
}

impl Drop for QueryResult<'_> {
    fn drop(&mut self) {
        // SAFETY: owned handle.
        unsafe { ffi::creekdb_query_result_destroy(self.handle) }
    }
}

/// A database value. Reading gives the variant of the column's type. As a parameter, `Struct` and
/// `List` keep their order; `Map` and `Decimal`, `Uuid`, `Json` cannot be built by the C API and go in
/// as their text or as a list of entries.
#[derive(Debug, Clone, PartialEq)]
pub enum Value {
    Null,
    Bool(bool),
    Int8(i8),
    Int16(i16),
    Int32(i32),
    Int64(i64),
    UInt8(u8),
    UInt16(u16),
    UInt32(u32),
    UInt64(u64),
    Int128(i128),
    UInt128(u128),
    Float(f32),
    Double(f64),
    /// Exact text, e.g. "-12.50".
    Decimal(String),
    String(String),
    Json(String),
    /// Canonical text.
    Uuid(String),
    Blob(Vec<u8>),
    /// Days since 1970-01-01.
    Date(i32),
    /// Microseconds since the epoch, UTC.
    Timestamp(i64),
    TimestampSec(i64),
    TimestampMs(i64),
    TimestampNs(i64),
    TimestampTz(i64),
    Interval { months: i32, days: i32, micros: i64 },
    /// [start, end) in microseconds; end is `i64::MAX` when unbounded.
    Period { start: i64, end: i64 },
    InternalId { table_id: u64, offset: u64 },
    List(Vec<Value>),
    Array(Vec<Value>),
    /// Entries in order.
    Map(Vec<(Value, Value)>),
    Struct(Vec<(String, Value)>),
    /// Fields `_ID`, `_LABEL`, then the properties.
    Node(Vec<(String, Value)>),
    /// Fields `_SRC`, `_DST`, `_ID`, `_LABEL`, then the properties.
    Rel(Vec<(String, Value)>),
    /// Fields `_NODES`, `_RELS`.
    Path(Vec<(String, Value)>),
    Union { tag: String, value: Box<Value> },
}

impl Value {
    pub fn as_i64(&self) -> Option<i64> {
        match *self {
            Value::Int8(v) => Some(v.into()),
            Value::Int16(v) => Some(v.into()),
            Value::Int32(v) => Some(v.into()),
            Value::Int64(v) => Some(v),
            Value::UInt8(v) => Some(v.into()),
            Value::UInt16(v) => Some(v.into()),
            Value::UInt32(v) => Some(v.into()),
            _ => None,
        }
    }

    pub fn as_str(&self) -> Option<&str> {
        match self {
            Value::String(s) | Value::Decimal(s) | Value::Json(s) | Value::Uuid(s) => Some(s),
            _ => None,
        }
    }

    /// A field of a STRUCT, NODE, REL or PATH.
    pub fn field(&self, name: &str) -> Option<&Value> {
        match self {
            Value::Struct(f) | Value::Node(f) | Value::Rel(f) | Value::Path(f) => {
                f.iter().find(|(n, _)| n == name).map(|(_, v)| v)
            }
            _ => None,
        }
    }
}

macro_rules! value_from {
    ($($t:ty => $variant:ident),* $(,)?) => {
        $(impl From<$t> for Value {
            fn from(v: $t) -> Value {
                Value::$variant(v.into())
            }
        })*
    };
}

value_from!(
    bool => Bool, i8 => Int8, i16 => Int16, i32 => Int32, i64 => Int64, u8 => UInt8, u16 => UInt16,
    u32 => UInt32, u64 => UInt64, i128 => Int128, u128 => UInt128, f32 => Float, f64 => Double,
    &str => String, String => String, Vec<u8> => Blob, &[u8] => Blob,
);

impl<T: Into<Value>> From<Option<T>> for Value {
    fn from(v: Option<T>) -> Value {
        v.map_or(Value::Null, Into::into)
    }
}

impl From<BTreeMap<String, Value>> for Value {
    fn from(fields: BTreeMap<String, Value>) -> Value {
        Value::Struct(fields.into_iter().collect())
    }
}

/// A `creekdb_value` we own.
struct OwnedValue(*mut ffi::creekdb_value);

impl Drop for OwnedValue {
    fn drop(&mut self) {
        // SAFETY: owned handle (destroying NULL is a no-op).
        unsafe { ffi::creekdb_value_destroy(self.0) }
    }
}

fn split_i128(v: i128) -> ffi::creekdb_int128 {
    ffi::creekdb_int128 { low: v as u64, high: (v >> 64) as i64 }
}

fn split_u128(v: u128) -> ffi::creekdb_uint128 {
    ffi::creekdb_uint128 { low: v as u64, high: (v >> 64) as u64 }
}

impl OwnedValue {
    fn checked(value: *mut ffi::creekdb_value) -> Result<OwnedValue> {
        if value.is_null() {
            return Err(last_error());
        }
        Ok(OwnedValue(value))
    }

    fn list(values: &[Value]) -> Result<OwnedValue> {
        let owned = values.iter().map(OwnedValue::from_value).collect::<Result<Vec<_>>>()?;
        let pointers: Vec<*const ffi::creekdb_value> = owned.iter().map(|v| v.0 as *const _).collect();
        // SAFETY: `pointers` holds `count` live values, which the library copies.
        OwnedValue::checked(unsafe { ffi::creekdb_value_create_list(pointers.as_ptr(), pointers.len() as u64) })
    }

    fn fields(fields: &[(String, Value)]) -> Result<OwnedValue> {
        let names = fields.iter().map(|(n, _)| c_string(n)).collect::<Result<Vec<_>>>()?;
        let owned = fields.iter().map(|(_, v)| OwnedValue::from_value(v)).collect::<Result<Vec<_>>>()?;
        let name_pointers: Vec<*const c_char> = names.iter().map(|n| n.as_ptr()).collect();
        let pointers: Vec<*const ffi::creekdb_value> = owned.iter().map(|v| v.0 as *const _).collect();
        // SAFETY: two arrays of `count` live items, which the library copies.
        OwnedValue::checked(unsafe {
            ffi::creekdb_value_create_struct(name_pointers.as_ptr(), pointers.as_ptr(), pointers.len() as u64)
        })
    }

    fn from_value(value: &Value) -> Result<OwnedValue> {
        // SAFETY: the create functions take plain values, or strings and buffers valid for the call.
        OwnedValue::checked(unsafe {
            match value {
                Value::Null => ffi::creekdb_value_create_null(),
                Value::Bool(v) => ffi::creekdb_value_create_bool(*v),
                Value::Int8(v) => ffi::creekdb_value_create_int8(*v),
                Value::Int16(v) => ffi::creekdb_value_create_int16(*v),
                Value::Int32(v) => ffi::creekdb_value_create_int32(*v),
                Value::Int64(v) => ffi::creekdb_value_create_int64(*v),
                Value::UInt8(v) => ffi::creekdb_value_create_uint8(*v),
                Value::UInt16(v) => ffi::creekdb_value_create_uint16(*v),
                Value::UInt32(v) => ffi::creekdb_value_create_uint32(*v),
                Value::UInt64(v) => ffi::creekdb_value_create_uint64(*v),
                Value::Int128(v) => ffi::creekdb_value_create_int128(split_i128(*v)),
                Value::UInt128(v) => ffi::creekdb_value_create_uint128(split_u128(*v)),
                Value::Float(v) => ffi::creekdb_value_create_float(*v),
                Value::Double(v) => ffi::creekdb_value_create_double(*v),
                Value::String(s) | Value::Decimal(s) | Value::Json(s) | Value::Uuid(s) => {
                    ffi::creekdb_value_create_string(c_string(s)?.as_ptr())
                }
                Value::Blob(b) => ffi::creekdb_value_create_blob(b.as_ptr(), b.len() as u64),
                Value::Date(v) => ffi::creekdb_value_create_date(*v),
                Value::Timestamp(v) => ffi::creekdb_value_create_timestamp(*v),
                Value::TimestampSec(v) => ffi::creekdb_value_create_timestamp_sec(*v),
                Value::TimestampMs(v) => ffi::creekdb_value_create_timestamp_ms(*v),
                Value::TimestampNs(v) => ffi::creekdb_value_create_timestamp_ns(*v),
                Value::TimestampTz(v) => ffi::creekdb_value_create_timestamp_tz(*v),
                Value::Interval { months, days, micros } => {
                    ffi::creekdb_value_create_interval(ffi::creekdb_interval { months: *months, days: *days, micros: *micros })
                }
                Value::List(values) | Value::Array(values) => return OwnedValue::list(values),
                Value::Map(entries) => {
                    let as_structs: Vec<Value> = entries
                        .iter()
                        .map(|(k, v)| Value::Struct(vec![("key".to_string(), k.clone()), ("value".to_string(), v.clone())]))
                        .collect();
                    return OwnedValue::list(&as_structs);
                }
                Value::Struct(fields) => return OwnedValue::fields(fields),
                Value::Period { .. } | Value::InternalId { .. } | Value::Node(_) | Value::Rel(_) | Value::Path(_) | Value::Union { .. } => {
                    return Err(error("this kind of value cannot be a parameter"));
                }
            }
        })
    }

    fn string_out(&self, call: unsafe extern "C" fn(*const ffi::creekdb_value, *mut *mut c_char) -> i32) -> Result<String> {
        let mut text = ptr::null_mut();
        // SAFETY: self.0 is live; on success the string is ours.
        check(unsafe { call(self.0, &mut text) })?;
        take_string(text)
    }

    fn fixed<T: Default>(&self, call: unsafe extern "C" fn(*const ffi::creekdb_value, *mut T) -> i32) -> Result<T> {
        let mut out = T::default();
        // SAFETY: self.0 is live and `out` is valid for writes.
        check(unsafe { call(self.0, &mut out) })?;
        Ok(out)
    }

    fn child(&self, index: u64) -> Result<OwnedValue> {
        let mut child = ptr::null_mut();
        // SAFETY: self.0 is live; on success the child copy is ours.
        check(unsafe { ffi::creekdb_value_get_child(self.0, index, &mut child) })?;
        Ok(OwnedValue(child))
    }

    fn children(&self) -> Result<Vec<Value>> {
        // SAFETY: self.0 is live.
        let count = unsafe { ffi::creekdb_value_get_child_count(self.0) };
        (0..count).map(|i| self.child(i)?.to_value()).collect()
    }

    fn named_children(&self) -> Result<Vec<(String, Value)>> {
        // SAFETY: self.0 is live.
        let count = unsafe { ffi::creekdb_value_get_child_count(self.0) };
        (0..count)
            .map(|i| {
                let mut name = ptr::null_mut();
                // SAFETY: as above; on success the name is ours.
                check(unsafe { ffi::creekdb_value_get_field_name(self.0, i, &mut name) })?;
                Ok((take_string(name)?, self.child(i)?.to_value()?))
            })
            .collect()
    }

    fn to_value(&self) -> Result<Value> {
        // SAFETY: self.0 is live throughout.
        if unsafe { ffi::creekdb_value_is_null(self.0) } {
            return Ok(Value::Null);
        }
        let id = unsafe { ffi::creekdb_value_get_type_id(self.0) };
        Ok(match id {
            0 => Value::Null,
            1 => Value::Bool(self.fixed(ffi::creekdb_value_get_bool)?),
            2..=5 | 6..=8 => {
                let v = self.fixed(ffi::creekdb_value_get_int64)?;
                let out_of_range = || error(format!("{v} does not fit the column's type"));
                match id {
                    2 => Value::Int8(v.try_into().map_err(|_| out_of_range())?),
                    3 => Value::Int16(v.try_into().map_err(|_| out_of_range())?),
                    4 => Value::Int32(v.try_into().map_err(|_| out_of_range())?),
                    5 => Value::Int64(v),
                    6 => Value::UInt8(v.try_into().map_err(|_| out_of_range())?),
                    7 => Value::UInt16(v.try_into().map_err(|_| out_of_range())?),
                    _ => Value::UInt32(v.try_into().map_err(|_| out_of_range())?),
                }
            }
            9 => Value::UInt64(self.fixed(ffi::creekdb_value_get_uint64)?),
            10 => Value::Float(self.fixed(ffi::creekdb_value_get_float)?),
            11 => Value::Double(self.fixed(ffi::creekdb_value_get_double)?),
            12 => Value::Decimal(self.string_out(ffi::creekdb_value_get_decimal_string)?),
            13 => Value::String(self.string_out(ffi::creekdb_value_get_string)?),
            14 => {
                let mut data = ptr::null_mut();
                let mut size = 0;
                // SAFETY: on success a buffer of `size` bytes that is ours to release.
                unsafe {
                    check(ffi::creekdb_value_get_blob(self.0, &mut data, &mut size))?;
                    let bytes = std::slice::from_raw_parts(data, size as usize).to_vec();
                    ffi::creekdb_free(data as *mut c_void);
                    Value::Blob(bytes)
                }
            }
            15 => Value::Uuid(self.string_out(ffi::creekdb_value_get_string)?),
            16 => Value::Date(self.fixed(ffi::creekdb_value_get_date)?),
            17 => Value::Timestamp(self.fixed(ffi::creekdb_value_get_timestamp)?),
            18 => {
                let v = self.fixed(ffi::creekdb_value_get_interval)?;
                Value::Interval { months: v.months, days: v.days, micros: v.micros }
            }
            19 => Value::List(self.children()?),
            20 => Value::Array(self.children()?),
            21 => Value::Struct(self.named_children()?),
            22 => {
                let mut entries = Vec::new();
                for entry in self.children()? {
                    let (key, value) = match (entry.field("key"), entry.field("value")) {
                        (Some(k), Some(v)) => (k.clone(), v.clone()),
                        _ => return Err(error("a MAP entry without key and value")),
                    };
                    entries.push((key, value));
                }
                Value::Map(entries)
            }
            23 => {
                let (mut start, mut end) = (0, 0);
                // SAFETY: both outputs are valid for writes.
                check(unsafe { ffi::creekdb_value_get_period(self.0, &mut start, &mut end) })?;
                Value::Period { start, end }
            }
            24 => {
                let v = self.fixed(ffi::creekdb_value_get_internal_id)?;
                Value::InternalId { table_id: v.table_id, offset: v.offset }
            }
            25 => Value::Node(self.named_children()?),
            26 => Value::Rel(self.named_children()?),
            27 => Value::Path(self.named_children()?),
            28 => {
                let v = self.fixed(ffi::creekdb_value_get_int128)?;
                Value::Int128((i128::from(v.high) << 64) | i128::from(v.low))
            }
            29 => {
                let v = self.fixed(ffi::creekdb_value_get_uint128)?;
                Value::UInt128((u128::from(v.high) << 64) | u128::from(v.low))
            }
            30 => {
                let tag = self.string_out(ffi::creekdb_value_get_union_member_name)?;
                let mut member = ptr::null_mut();
                // SAFETY: on success the member copy is ours.
                check(unsafe { ffi::creekdb_value_get_union_value(self.0, &mut member) })?;
                Value::Union { tag, value: Box::new(OwnedValue(member).to_value()?) }
            }
            31 => Value::TimestampSec(self.fixed(ffi::creekdb_value_get_timestamp_sec)?),
            32 => Value::TimestampMs(self.fixed(ffi::creekdb_value_get_timestamp_ms)?),
            33 => Value::TimestampNs(self.fixed(ffi::creekdb_value_get_timestamp_ns)?),
            34 => Value::TimestampTz(self.fixed(ffi::creekdb_value_get_timestamp_tz)?),
            35 => Value::Json(self.string_out(ffi::creekdb_value_get_string)?),
            _ => return Err(error(format!("unknown value type {id}"))),
        })
    }
}

/// The text of a value the way the database prints it.
pub fn format_value(value: &Value) -> Result<String> {
    let owned = OwnedValue::from_value(value)?;
    // SAFETY: owned.0 is live.
    take_string(unsafe { ffi::creekdb_value_to_string(owned.0) })
}
