creekdb_test(parser_test lexer_test.cpp expression_test.cpp query_test.cpp write_test.cpp statement_test.cpp temporal_test.cpp robustness_test.cpp)
creekdb_test(parser_corpus_test corpus_test.cpp)
target_compile_definitions(parser_corpus_test PRIVATE CREEKDB_SOURCE_DIR="${PROJECT_SOURCE_DIR}")
creekdb_use_ref_corpus(parser_corpus_test)
