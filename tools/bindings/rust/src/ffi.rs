//! Declarations of the part of include/creekdb/creekdb_c.h that the binding uses, written by hand so that
//! building needs no libclang. The struct layouts must match the header; `system_config_size` in the
//! driver test checks the one that can drift.
#![allow(non_camel_case_types)]

use std::os::raw::{c_char, c_void};

pub const CREEKDB_SUCCESS: i32 = 0;

#[repr(C)]
pub struct creekdb_database {
    _private: [u8; 0],
}
#[repr(C)]
pub struct creekdb_connection {
    _private: [u8; 0],
}
#[repr(C)]
pub struct creekdb_prepared_statement {
    _private: [u8; 0],
}
#[repr(C)]
pub struct creekdb_query_result {
    _private: [u8; 0],
}
#[repr(C)]
pub struct creekdb_flat_tuple {
    _private: [u8; 0],
}
#[repr(C)]
pub struct creekdb_value {
    _private: [u8; 0],
}
#[repr(C)]
pub struct creekdb_logical_type {
    _private: [u8; 0],
}

#[repr(C)]
#[derive(Clone, Copy)]
pub struct creekdb_system_config {
    pub struct_size: u32,
    pub gpu_memory_limit: u64,
    pub host_memory_limit: u64,
    pub read_only: bool,
    pub gpu_device: i32,
    pub gpu_direct_storage: bool,
    pub gpu_cache_limit: u64,
    pub segment_size_log2: u32,
    pub max_num_threads: u64,
    pub enable_compression: bool,
    pub max_db_size: u64,
    pub auto_checkpoint: bool,
    pub checkpoint_threshold: u64,
    pub force_checkpoint_on_close: bool,
    pub throw_on_wal_replay_failure: bool,
    pub enable_checksums: bool,
    pub thread_qos: u32,
}

#[repr(C)]
#[derive(Clone, Copy, Default)]
pub struct creekdb_interval {
    pub months: i32,
    pub days: i32,
    pub micros: i64,
}

#[repr(C)]
#[derive(Clone, Copy, Default)]
pub struct creekdb_int128 {
    pub low: u64,
    pub high: i64,
}

#[repr(C)]
#[derive(Clone, Copy, Default)]
pub struct creekdb_uint128 {
    pub low: u64,
    pub high: u64,
}

#[repr(C)]
#[derive(Clone, Copy, Default)]
pub struct creekdb_internal_id {
    pub table_id: u64,
    pub offset: u64,
}

extern "C" {
    pub fn creekdb_get_version() -> *const c_char;
    pub fn creekdb_get_last_error() -> *const c_char;
    pub fn creekdb_free(pointer: *mut c_void);

    pub fn creekdb_default_system_config() -> creekdb_system_config;
    pub fn creekdb_database_open(
        path: *const c_char,
        config: *const creekdb_system_config,
        out_database: *mut *mut creekdb_database,
        out_error: *mut *mut c_char,
    ) -> i32;
    pub fn creekdb_database_close(database: *mut creekdb_database);

    pub fn creekdb_connection_open(database: *mut creekdb_database, out: *mut *mut creekdb_connection) -> i32;
    pub fn creekdb_connection_close(connection: *mut creekdb_connection);
    pub fn creekdb_connection_query(
        connection: *mut creekdb_connection,
        query: *const c_char,
        out: *mut *mut creekdb_query_result,
    ) -> i32;
    pub fn creekdb_connection_set_query_timeout(connection: *mut creekdb_connection, timeout_ms: u64);
    pub fn creekdb_connection_interrupt(connection: *mut creekdb_connection);
    pub fn creekdb_connection_prepare(
        connection: *mut creekdb_connection,
        query: *const c_char,
        out: *mut *mut creekdb_prepared_statement,
    ) -> i32;
    pub fn creekdb_connection_execute(
        connection: *mut creekdb_connection,
        statement: *mut creekdb_prepared_statement,
        out: *mut *mut creekdb_query_result,
    ) -> i32;
    pub fn creekdb_connection_execute_batch(
        connection: *mut creekdb_connection,
        statement: *mut creekdb_prepared_statement,
        out: *mut *mut creekdb_query_result,
    ) -> i32;

    pub fn creekdb_prepared_statement_destroy(statement: *mut creekdb_prepared_statement);
    pub fn creekdb_prepared_statement_bind_value(
        statement: *mut creekdb_prepared_statement,
        name: *const c_char,
        value: *const creekdb_value,
    ) -> i32;
    pub fn creekdb_prepared_statement_clear_bindings(statement: *mut creekdb_prepared_statement);
    pub fn creekdb_prepared_statement_add_batch(statement: *mut creekdb_prepared_statement) -> i32;
    pub fn creekdb_prepared_statement_get_batch_size(statement: *const creekdb_prepared_statement) -> u64;
    pub fn creekdb_prepared_statement_clear_batch(statement: *mut creekdb_prepared_statement);

    pub fn creekdb_query_result_get_num_columns(result: *const creekdb_query_result) -> u64;
    pub fn creekdb_query_result_get_num_rows(result: *const creekdb_query_result) -> u64;
    pub fn creekdb_query_result_get_column_name(
        result: *const creekdb_query_result,
        column: u64,
        out: *mut *mut c_char,
    ) -> i32;
    pub fn creekdb_query_result_get_column_type(
        result: *const creekdb_query_result,
        column: u64,
        out: *mut *mut creekdb_logical_type,
    ) -> i32;
    pub fn creekdb_query_result_get_value(
        result: *const creekdb_query_result,
        row: u64,
        column: u64,
        out: *mut *mut creekdb_value,
    ) -> i32;
    pub fn creekdb_query_result_get_compile_time_ms(result: *const creekdb_query_result) -> f64;
    pub fn creekdb_query_result_get_execution_time_ms(result: *const creekdb_query_result) -> f64;
    pub fn creekdb_query_result_to_string(result: *const creekdb_query_result) -> *mut c_char;
    pub fn creekdb_query_result_has_next_query_result(result: *const creekdb_query_result) -> bool;
    pub fn creekdb_query_result_get_next_query_result(
        result: *const creekdb_query_result,
        out: *mut *mut creekdb_query_result,
    ) -> i32;
    pub fn creekdb_query_result_destroy(result: *mut creekdb_query_result);

    pub fn creekdb_value_is_null(value: *const creekdb_value) -> bool;
    pub fn creekdb_value_get_type_id(value: *const creekdb_value) -> i32;
    pub fn creekdb_value_get_bool(value: *const creekdb_value, out: *mut bool) -> i32;
    pub fn creekdb_value_get_int64(value: *const creekdb_value, out: *mut i64) -> i32;
    pub fn creekdb_value_get_uint64(value: *const creekdb_value, out: *mut u64) -> i32;
    pub fn creekdb_value_get_int128(value: *const creekdb_value, out: *mut creekdb_int128) -> i32;
    pub fn creekdb_value_get_uint128(value: *const creekdb_value, out: *mut creekdb_uint128) -> i32;
    pub fn creekdb_value_get_float(value: *const creekdb_value, out: *mut f32) -> i32;
    pub fn creekdb_value_get_double(value: *const creekdb_value, out: *mut f64) -> i32;
    pub fn creekdb_value_get_decimal_string(value: *const creekdb_value, out: *mut *mut c_char) -> i32;
    pub fn creekdb_value_get_string(value: *const creekdb_value, out: *mut *mut c_char) -> i32;
    pub fn creekdb_value_get_blob(value: *const creekdb_value, out: *mut *mut u8, size: *mut u64) -> i32;
    pub fn creekdb_value_get_date(value: *const creekdb_value, out: *mut i32) -> i32;
    pub fn creekdb_value_get_timestamp(value: *const creekdb_value, out: *mut i64) -> i32;
    pub fn creekdb_value_get_timestamp_sec(value: *const creekdb_value, out: *mut i64) -> i32;
    pub fn creekdb_value_get_timestamp_ms(value: *const creekdb_value, out: *mut i64) -> i32;
    pub fn creekdb_value_get_timestamp_ns(value: *const creekdb_value, out: *mut i64) -> i32;
    pub fn creekdb_value_get_timestamp_tz(value: *const creekdb_value, out: *mut i64) -> i32;
    pub fn creekdb_value_get_interval(value: *const creekdb_value, out: *mut creekdb_interval) -> i32;
    pub fn creekdb_value_get_period(value: *const creekdb_value, start: *mut i64, end: *mut i64) -> i32;
    pub fn creekdb_value_get_internal_id(value: *const creekdb_value, out: *mut creekdb_internal_id) -> i32;
    pub fn creekdb_value_get_union_member_name(value: *const creekdb_value, out: *mut *mut c_char) -> i32;
    pub fn creekdb_value_get_union_value(value: *const creekdb_value, out: *mut *mut creekdb_value) -> i32;
    pub fn creekdb_value_get_child_count(value: *const creekdb_value) -> u64;
    pub fn creekdb_value_get_child(value: *const creekdb_value, index: u64, out: *mut *mut creekdb_value) -> i32;
    pub fn creekdb_value_get_field_name(value: *const creekdb_value, index: u64, out: *mut *mut c_char) -> i32;
    pub fn creekdb_value_to_string(value: *const creekdb_value) -> *mut c_char;
    pub fn creekdb_value_destroy(value: *mut creekdb_value);

    pub fn creekdb_value_create_null() -> *mut creekdb_value;
    pub fn creekdb_value_create_bool(v: bool) -> *mut creekdb_value;
    pub fn creekdb_value_create_int8(v: i8) -> *mut creekdb_value;
    pub fn creekdb_value_create_int16(v: i16) -> *mut creekdb_value;
    pub fn creekdb_value_create_int32(v: i32) -> *mut creekdb_value;
    pub fn creekdb_value_create_int64(v: i64) -> *mut creekdb_value;
    pub fn creekdb_value_create_uint8(v: u8) -> *mut creekdb_value;
    pub fn creekdb_value_create_uint16(v: u16) -> *mut creekdb_value;
    pub fn creekdb_value_create_uint32(v: u32) -> *mut creekdb_value;
    pub fn creekdb_value_create_uint64(v: u64) -> *mut creekdb_value;
    pub fn creekdb_value_create_float(v: f32) -> *mut creekdb_value;
    pub fn creekdb_value_create_double(v: f64) -> *mut creekdb_value;
    pub fn creekdb_value_create_string(v: *const c_char) -> *mut creekdb_value;
    pub fn creekdb_value_create_blob(data: *const u8, size: u64) -> *mut creekdb_value;
    pub fn creekdb_value_create_date(days: i32) -> *mut creekdb_value;
    pub fn creekdb_value_create_timestamp(micros: i64) -> *mut creekdb_value;
    pub fn creekdb_value_create_int128(v: creekdb_int128) -> *mut creekdb_value;
    pub fn creekdb_value_create_uint128(v: creekdb_uint128) -> *mut creekdb_value;
    pub fn creekdb_value_create_timestamp_sec(v: i64) -> *mut creekdb_value;
    pub fn creekdb_value_create_timestamp_ms(v: i64) -> *mut creekdb_value;
    pub fn creekdb_value_create_timestamp_ns(v: i64) -> *mut creekdb_value;
    pub fn creekdb_value_create_timestamp_tz(v: i64) -> *mut creekdb_value;
    pub fn creekdb_value_create_interval(v: creekdb_interval) -> *mut creekdb_value;
    pub fn creekdb_value_create_list(elements: *const *const creekdb_value, count: u64) -> *mut creekdb_value;
    pub fn creekdb_value_create_struct(
        names: *const *const c_char,
        values: *const *const creekdb_value,
        count: u64,
    ) -> *mut creekdb_value;

    pub fn creekdb_logical_type_to_string(ty: *const creekdb_logical_type) -> *mut c_char;
    pub fn creekdb_logical_type_destroy(ty: *mut creekdb_logical_type);
}
