target_sources(creekdb PRIVATE
    async_runner.cpp
    batch_scheduler.cpp
    connection_impl.cpp
    connection_pool.cpp
    constraint_check.cpp
    cpu_write.cpp
    database_impl.cpp
    export_database.cpp
    host_threads.cpp
    plan_cache.cpp
    query_log.cpp
    query_result_impl.cpp
    restricted.cpp
    settings.cpp
    temporal_stream.cpp
    workload_replay.cpp)
find_package(kvikio REQUIRED)
target_link_libraries(creekdb PUBLIC $<BUILD_INTERFACE:kvikio::kvikio>)
