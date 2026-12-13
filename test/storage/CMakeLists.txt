# creekdb_test(<name> <sources...>)
creekdb_test(storage_test buffer_manager_test.cpp catalog_test.cpp table_test.cpp transaction_test.cpp text_parse_test.cpp string_match_test.cpp copy_test.cpp valid_time_test.cpp compression_test.cpp page_file_test.cpp durability_test.cpp storage_fuzz_test.cpp busy_gpu.cu)
creekdb_test(storage_e2e_test e2e_test.cpp e2e_rows_test.cpp durability_e2e_test.cpp e2e_delete_test.cpp e2e_topology_test.cpp)
creekdb_test(tstorage_e2e_test tstorage_e2e_test.cpp)
target_link_libraries(tstorage_e2e_test PRIVATE creekdb_check_engine) # TD-13: the reference shell
# LadybugDB's datasets and the reference shell (test/support/ref_corpus.h).
foreach(t storage_test storage_e2e_test tstorage_e2e_test)
    creekdb_use_ref_corpus(${t})
endforeach()
