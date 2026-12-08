set(CREEKDB_TEMPORAL_SOURCES
    plan.cpp
    queries.cpp
    tcsr.cu
    frontier.cu
    table_functions.cu
    paths.cu
    period_functions.cu
    path_functions.cu
    history.cu
    window_aggregate.cu
    snapshots.cu
    snapshot_series.cu
    analytics.cu
    time_stats.cu
    temporal_diff.cu
    interval_join.cu
    system_time.cu
    fused_reach.cu
    series_merge.cu
    dlpack_export.cu
    valid_time.cu
    learning.cu
    temporal_paths.cu
    projection.cu
    temporal_calls.cu
    temporal_extend.cu
    valid_extend.cu
    period_aggregates.cu
    sequenced.cu
    shortcuts.cu)
target_sources(creekdb PRIVATE ${CREEKDB_TEMPORAL_SOURCES})
# GCC 13 reports false -Wmaybe-uninitialized for std::variant plan nodes built from initializer
# lists.
set_source_files_properties(${CREEKDB_TEMPORAL_SOURCES} PROPERTIES COMPILE_OPTIONS
    "$<$<COMPILE_LANGUAGE:CXX>:-Wno-maybe-uninitialized>;$<$<COMPILE_LANGUAGE:CUDA>:-Xcompiler=-Wno-maybe-uninitialized>")
