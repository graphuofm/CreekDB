# Independent checks of atomicity, consistency, isolation and durability. They use the public API only, so they
# link libcreekdb and nothing of src/. Each program takes a seed and a size; the ctest entries below are short runs,
# test/acid/README.md has the long ones (many seeds, kill -9 loops).
foreach(program acid_check acid_concurrent acid_refint)
    add_executable(${program} ${program}.cpp)
    target_link_libraries(${program} PRIVATE creekdb)
endforeach()

function(acid_test name)
    add_test(NAME Acid.${name} COMMAND ${ARGN})
    set_tests_properties(Acid.${name} PROPERTIES TIMEOUT 300)
endfunction()
acid_test(ModelBothPaths acid_check --dir TEMP --seed 1 --units 250 --indexes)
acid_test(ModelGpuPath acid_check --dir TEMP --seed 2 --units 200 --indexes --cpu-threshold 0)
acid_test(ModelSmallSegments acid_check --dir TEMP --seed 3 --units 200 --indexes --segment-log2 6 --checkpoint-bytes 4096
    --reopen-every 20)
acid_test(ConcurrentTransfers acid_concurrent --dir TEMP --threads 6 --readers 2 --seconds 4)
acid_test(ConcurrentNodesAndEdges acid_refint --dir TEMP --threads 8 --seconds 4)
