# creekdb_test(<name> <sources...>)
creekdb_test(expression_test
    aggregate_test.cpp
    arithmetic_test.cpp
    cast_test.cpp
    datetime_test.cpp
    decimal_test.cpp
    graph_test.cpp
    hash_test.cpp
    list_test.cpp
    nested_test.cpp
    string_test.cpp
    evaluator_test.cpp
    value_conversion_test.cpp)
# End to end through creekdb::Connection.
creekdb_test(expression_e2e_test e2e_test.cpp fusion_test.cpp udf_test.cpp)
