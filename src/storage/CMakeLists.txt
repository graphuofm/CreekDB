target_sources(creekdb PRIVATE
    buffer_manager.cpp
    column_util.cpp
    compression.cu
    copy.cpp
    csv_tokenizer.cu
    db_header.cpp
    delta_merge.cpp
    delta_store.cpp
    file_reader.cpp
    file_writer.cpp
    host_pack.cpp
    host_pool.cpp
    temp_files.cpp
    page_file.cpp
    index_kernels.cu
    inplace_write.cu
    npy_reader.cpp
    memory_governor.cpp
    row_versions.cu
    secondary_index.cu
    storage_manager.cpp
    table_ops.cpp
    temporal_codec.cu
    temporal_functions.cpp
    temporal_tcsr_merge.cu
    temporal_timezone.cu
    text_parse.cu
    string_match.cu
    transfer.cpp
    transaction.cpp
    transaction_extra.cpp
    transaction_index.cpp
    transaction_temporal.cpp
    transaction_versions.cpp
    value_column.cpp
    wal.cpp)

# D-26: CREEKDB_STORAGE_CRASH_AT kills the process at a named point of a commit; for the crash tests only.
option(CREEKDB_CRASH_INJECTION "Honor CREEKDB_STORAGE_CRASH_AT (crash tests); off in packaged builds" ON)
if(CREEKDB_CRASH_INJECTION AND NOT CREEKDB_PACKAGE_ONLY)
    set_source_files_properties(storage_manager.cpp TARGET_DIRECTORY creekdb PROPERTIES COMPILE_DEFINITIONS CREEKDB_CRASH_INJECTION)
endif()
