target_sources(creekdb PRIVATE
    bind_ddl.cpp
    bind_index.cpp
    bind_expression.cpp
    bind_window.cpp
    bind_subquery.cpp
    binder.cpp
    file_functions.cpp
    temporal_binder.cpp
    temporal_ddl.cpp)
