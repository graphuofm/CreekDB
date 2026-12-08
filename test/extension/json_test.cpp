// The json extension (guide/09 XT-40, XT-41) through creekdb::Connection. Expected texts are the
// reference implementation's output.
#include <gtest/gtest.h>

#include <filesystem>
#include <fstream>
#include <iterator>
#include <string>
#include <unistd.h>
#include <vector>

#include "extension/json/json_file.h"
#include "creekdb/creekdb.h"
#include "processor/table_function.h"

namespace creekdb {
namespace {

class JsonTest : public ::testing::Test {
protected:
    static void SetUpTestSuite() {
        SystemConfig config;
        config.gpuMemoryLimit = uint64_t{1} << 30;
        database_ = new Database("", config);
        connection_ = new Connection(database_);
    }
    static void TearDownTestSuite() {
        delete connection_;
        delete database_;
    }

    static std::vector<std::vector<std::string>> rows(const std::string& query) {
        auto r = connection_->query(query);
        EXPECT_TRUE(r->isSuccess()) << query << ": " << r->getErrorMessage();
        std::vector<std::vector<std::string>> out;
        for (uint64_t i = 0; r->isSuccess() && i < r->getNumRows(); ++i) {
            std::vector<std::string> row;
            for (uint64_t c = 0; c < r->getNumColumns(); ++c) {
                const Value v = r->getValue(i, c);
                row.push_back(v.isNull() ? "NULL" : v.toString());
            }
            out.push_back(row);
        }
        return out;
    }
    // The single value of `RETURN <expression>`; "NULL" for NULL.
    static std::string one(const std::string& expression) {
        auto r = connection_->query("RETURN " + expression + " AS r");
        if (!r->isSuccess()) {
            return "ERROR " + r->getErrorMessage();
        }
        const Value v = r->getValue(0, 0);
        return v.isNull() ? "NULL" : v.toString();
    }
    static std::vector<std::string> column(const std::string& query) {
        auto r = connection_->query(query);
        EXPECT_TRUE(r->isSuccess()) << query << ": " << r->getErrorMessage();
        std::vector<std::string> out;
        for (uint64_t i = 0; r->isSuccess() && i < r->getNumRows(); ++i) {
            const Value v = r->getValue(i, 0);
            out.push_back(v.isNull() ? "NULL" : v.toString());
        }
        return out;
    }

    static Database* database_;
    static Connection* connection_;
};

Database* JsonTest::database_ = nullptr;
Connection* JsonTest::connection_ = nullptr;

TEST_F(JsonTest, ToJsonScalars) {
    EXPECT_EQ(one("to_json(1)"), "1");
    EXPECT_EQ(one("to_json(-42)"), "-42");
    EXPECT_EQ(one("to_json(CAST(255 AS UINT8))"), "255");
    EXPECT_EQ(one("to_json(9223372036854775807)"), "9223372036854775807");
    EXPECT_EQ(one("to_json(true)"), "true");
    EXPECT_EQ(one("to_json('a\"b')"), "\"a\\\"b\"");
    EXPECT_EQ(one("to_json('é')"), "\"é\"");
    EXPECT_EQ(one("to_json(NULL)"), "NULL");
    EXPECT_EQ(one("to_json(date('2020-01-01'))"), "\"2020-01-01\"");
    EXPECT_EQ(one("to_json(timestamp('2020-01-01 10:00:00.5'))"), "\"2020-01-01 10:00:00.5\"");
    EXPECT_EQ(one("to_json(CAST('3.50' AS DECIMAL(5, 2)))"), "\"3.50\"");
    EXPECT_EQ(one("json_quote('x')"), "\"x\"");
    EXPECT_EQ(one("cast_to_json(3.5)"), "3.5");
}

TEST_F(JsonTest, DoubleFormat) {
    EXPECT_EQ(one("to_json(1.0)"), "1.0");
    EXPECT_EQ(one("to_json(1e20)"), "100000000000000000000.0");
    EXPECT_EQ(one("to_json(1e21)"), "1e21");
    EXPECT_EQ(one("to_json(1.234e21)"), "1.234e21");
    EXPECT_EQ(one("to_json(1e-5)"), "0.00001");
    EXPECT_EQ(one("to_json(1e-6)"), "0.000001");
    EXPECT_EQ(one("to_json(1e-7)"), "1e-7");
    EXPECT_EQ(one("to_json(-1.5e-10)"), "-1.5e-10");
    EXPECT_EQ(one("to_json(1.5e300)"), "1.5e300");
    EXPECT_EQ(one("to_json(123.456)"), "123.456");
    EXPECT_EQ(one("to_json(-0.0)"), "-0.0");
    EXPECT_EQ(one("to_json(1.2345678e10)"), "12345678000.0");
    EXPECT_EQ(one("to_json(123456789012345678901.0)"), "123456789012345680000.0");
    EXPECT_EQ(one("to_json(CAST(0.1 AS FLOAT))"), "0.10000000149011612");
}

TEST_F(JsonTest, ToJsonNested) {
    EXPECT_EQ(one("to_json([1, 2])"), "[1,2]");
    EXPECT_EQ(one("to_json(['a', NULL])"), "[\"a\",null]");
    EXPECT_EQ(one("to_json([[1], [], [2, 3]])"), "[[1],[],[2,3]]");
    EXPECT_EQ(one("to_json({a: 1, b: 'x'})"), "{\"a\":1,\"b\":\"x\"}");
    // A struct literal with an untyped NULL field fails in the engine itself (RETURN {c: NULL}).
    EXPECT_EQ(one("to_json({a: [1, 2], b: {c: CAST(NULL AS INT64)}})"), "{\"a\":[1,2],\"b\":{\"c\":null}}");
    EXPECT_EQ(one("array_to_json([1, 2.5])"), "[1.0,2.5]");
    EXPECT_EQ(one("row_to_json({a: 1})"), "{\"a\":1}");
    EXPECT_EQ(one("json_array(1, 'a', [2])"), "[1,\"a\",[2]]");
    EXPECT_EQ(one("json_array()"), "[]");
    EXPECT_EQ(one("json_array(NULL, true)"), "[null,true]");
    EXPECT_EQ(one("json_object('a', 1, 'b', [1])"), "{\"a\":1,\"b\":[1]}");
    EXPECT_EQ(one("json_object('a', NULL)"), "{\"a\":null}");
    EXPECT_NE(one("json_object('a')").find("key, value pairs"), std::string::npos);
}

TEST_F(JsonTest, NormalizeAndValidate) {
    EXPECT_EQ(one("json('  [1, 2 ]')"), "[1,2]");
    EXPECT_EQ(one("json('{\"a\": [1, 2]}')"), "{\"a\":[1,2]}");
    EXPECT_EQ(one("json('[true,false,null]')"), "[true,false,null]");
    EXPECT_EQ(one("json('[1e2, 10000000000000000000000, -0, 1.0E-7, 18446744073709551615, -9223372036854775808, "
                  "18446744073709551616]')"),
              "[100.0,1e22,0,1e-7,18446744073709551615,-9223372036854775808,18446744073709552000.0]");
    // Escapes are decoded and written again.
    EXPECT_EQ(one("json('[\"\\u00e9\\\\/\\\\\\\\\"]')"), "[\"é/\\\\\"]");
    EXPECT_NE(one("json('{bad')").find("malformed JSON"), std::string::npos);
    EXPECT_EQ(one("json_valid('{\"a\":1}')"), "true");
    EXPECT_EQ(one("json_valid('{a:1}')"), "false");
    EXPECT_EQ(one("json_valid('[1')"), "false");
    EXPECT_EQ(one("json_valid('[1] x')"), "false");
    EXPECT_EQ(one("json_valid(NULL)"), "NULL");
}

TEST_F(JsonTest, Extract) {
    EXPECT_EQ(one("json_extract('{\"a\": {\"b\": 1}}', 'a/b')"), "1");
    EXPECT_EQ(one("json_extract('{\"a\": [1, {\"b\": 2}]}', 'a/1/b')"), "2");
    EXPECT_EQ(one("json_extract('{\"a\": \"s\"}', '$.a')"), "\"s\"");
    EXPECT_EQ(one("json_extract('{\"a\": [1,2]}', '$.a')"), "[1,2]");
    EXPECT_EQ(one("json_extract('{\"a\": 1.50}', '$.a')"), "1.5");
    EXPECT_EQ(one("json_extract('{\"a\": 1}', '$')"), "{\"a\":1}");
    EXPECT_EQ(one("json_extract('{\"a\": 1}', '$.z')"), "NULL");
    EXPECT_EQ(one("json_extract('[1,2]', 1)"), "2");
    // Beyond the reference (which returns NULL here): array subscripts in $-paths.
    EXPECT_EQ(one("json_extract('{\"a\": {\"b\": [10, 20]}}', '$.a.b[1]')"), "20");
    EXPECT_EQ(one("json_extract('{\"a b\": 3}', '$[\"a b\"]')"), "3");
    EXPECT_NE(one("json_extract('{\"a\": 1}', '$..')").find("Invalid JSON path"), std::string::npos);
}

TEST_F(JsonTest, ArrayLengthKeysType) {
    EXPECT_EQ(one("json_array_length('[1,2,3]')"), "3");
    EXPECT_EQ(one("json_array_length('{}')"), "0");
    EXPECT_EQ(one("json_array_length('5')"), "0");
    EXPECT_EQ(one("json_array_length('[]')"), "0");
    EXPECT_EQ(one("json_array_length('{\"a\": [1, [2, 3], {}]}', '$.a')"), "3");
    EXPECT_NE(one("json_array_length('[1')").find("malformed JSON"), std::string::npos);
    EXPECT_EQ(one("json_keys('{\"a\": 1, \"b\": {\"c\": 2}}')"), "[a, b]");
    EXPECT_EQ(one("json_keys('[1]')"), "[]");
    // Cypher's own escapes first turn \\ into \, then JSON decodes \u0041 and \n.
    EXPECT_EQ(one("json_keys('{\"\\\\u0041\\\\n\": 1}')"), "[A\n]");
    EXPECT_EQ(one("json_type('[1]')"), "ARRAY");
    EXPECT_EQ(one("json_type('{\"a\": 1}', '$.a')"), "UBIGINT");
    EXPECT_EQ(one("json_type('-1')"), "BIGINT");
    EXPECT_EQ(one("json_type('1.5')"), "DOUBLE");
    EXPECT_EQ(one("json_type('\"s\"')"), "VARCHAR");
    EXPECT_EQ(one("json_type('null')"), "NULL");
    EXPECT_EQ(one("json_type('true')"), "BOOLEAN");
}

// Host functions (recorded in the issue ledger).
TEST_F(JsonTest, ContainsStructureMergePatch) {
    EXPECT_EQ(one("json_contains('{\"a\": 1, \"b\": [2]}', '{\"a\": 1}')"), "true");
    EXPECT_EQ(one("json_contains('[1,2,3]', '2')"), "true");
    EXPECT_EQ(one("json_contains('[1,2]', '5')"), "false");
    EXPECT_EQ(one("json_contains('{\"a\": {\"b\": 1}}', '1')"), "true");
    EXPECT_EQ(one("json_contains('\"abc\"', '\"b\"')"), "false");
    EXPECT_EQ(one("json_contains('[1, [2, 3]]', '[3]')"), "true");
    EXPECT_EQ(one("json_contains('{\"a\": 1}', '\"a\"')"), "false");
    EXPECT_EQ(one("json_structure('{\"a\": [1, 2], \"b\": \"x\"}')"), "STRUCT(a UINT8[], b STRING)");
    EXPECT_EQ(one("json_structure('[{\"a\": 1}, {\"a\": 2.5, \"b\": null}]')"), "STRUCT(a DOUBLE, b ANY)[]");
    EXPECT_EQ(one("json_structure('[1, -1]')"), "INT16[]");
    EXPECT_EQ(one("json_structure('-5000000000')"), "INT64");
    EXPECT_EQ(one("json_structure('[true, 1]')"), "STRING[]");
    EXPECT_EQ(one("json_structure('{}')"), "STRUCT()");
    EXPECT_EQ(one("json_merge_patch('{\"a\": 1, \"b\": 2}', '{\"b\": null, \"c\": 3}')"), "{\"a\":1,\"c\":3}");
    EXPECT_EQ(one("json_merge_patch('{\"a\": {\"b\": 1, \"c\": 2}}', '{\"a\": {\"c\": null, \"d\": 3}}')"),
              "{\"a\":{\"b\":1,\"d\":3}}");
    EXPECT_EQ(one("json_merge_patch('[1]', '{\"a\":1}')"), "{\"a\":1}");
}

// Expected values below are the reference implementation's, from its shell, including the corners
// where a plausible implementation differs: the key order of a merge, duplicate names, integers
// against reals. JSON_CONTAINS, JSON_STRUCTURE and JSON_MERGE_PATCH run on the GPU over node tapes.
TEST_F(JsonTest, MergePatchFollowsTheReference) {
    const auto merge = [](const std::string& target, const std::string& patch) {
        return one("json_merge_patch('" + target + "', '" + patch + "')");
    };
    // Members the patch does not mention come first, then the patch's in its order.
    EXPECT_EQ(merge(R"({"a":1,"b":2,"c":3})", R"({"a":9})"), R"({"b":2,"c":3,"a":9})");
    EXPECT_EQ(merge(R"({"a":1,"b":2})", R"({"b":{"x":1},"z":0,"a":null})"), R"({"b":{"x":1},"z":0})");
    EXPECT_EQ(merge(R"({"a":{"p":1,"q":2},"b":2})", R"({"a":{"p":9}})"), R"({"b":2,"a":{"q":2,"p":9}})");
    // Nulls inside a new object go, nulls inside an array stay; a non-object patch replaces.
    EXPECT_EQ(merge("{}", R"({"a":{"b":null,"c":[null]}})"), R"({"a":{"c":[null]}})");
    EXPECT_EQ(merge(R"({"a":1})", R"([{"b":null}])"), R"([{"b":null}])");
    // Duplicate names: the target's first member of a name merges, the patch's all count.
    EXPECT_EQ(merge(R"({"a":1,"a":2,"b":3})", R"({"c":1})"), R"({"a":1,"a":2,"b":3,"c":1})");
    EXPECT_EQ(merge(R"({"a":{"x":1},"a":{"y":2},"b":3})", R"({"a":{"z":1}})"), R"({"b":3,"a":{"x":1,"z":1}})");
    EXPECT_EQ(merge(R"({"a":{"x":1}})", R"({"a":{"y":1},"a":{"z":2}})"), R"({"a":{"x":1,"y":1},"a":{"x":1,"z":2}})");
    EXPECT_EQ(merge(R"({"a":1})", R"({"a":null,"a":2})"), R"({"a":2})");
    EXPECT_EQ(merge(R"({"a":1})", R"({"a":2,"a":null})"), R"({"a":2})");
    // White space and number formats normalize as everywhere else.
    EXPECT_EQ(merge(R"( { "a" : [ 1 , { "b" : null } ] } )", R"({ "c" : 1.50 })"), R"({"a":[1,{"b":null}],"c":1.5})");
}

TEST_F(JsonTest, StructureFollowsTheReference) {
    const auto structure = [](const std::string& doc) { return one("json_structure('" + doc + "')"); };
    EXPECT_EQ(structure("-0"), "INT8");
    EXPECT_EQ(structure("[-0,1]"), "INT16[]");
    EXPECT_EQ(structure("[18446744073709551615,-1]"), "INT128[]");
    EXPECT_EQ(structure("[1,2.5]"), "DOUBLE[]");
    EXPECT_EQ(structure("[]"), "ANY[]");
    EXPECT_EQ(structure("[null]"), "ANY[]");
    EXPECT_EQ(structure(R"([{"a":1},[1]])"), "STRING[]");
    EXPECT_EQ(structure(R"([[{"x":1}],[{"y":"s"}],[]])"), "STRUCT(x UINT8, y STRING)[][]");
    // Duplicate names stay apart within an object; later objects unify with what is there.
    EXPECT_EQ(structure(R"({"a":1,"a":"x"})"), "STRUCT(a UINT8, a STRING)");
    EXPECT_EQ(structure(R"([{"a":1,"a":"x"},{"a":2.5}])"), "STRUCT(a DOUBLE, a STRING)[]");
    EXPECT_EQ(structure(R"([{"a":2.5},{"a":1,"a":"x"}])"), "STRUCT(a DOUBLE)[]");
    EXPECT_EQ(structure(R"([{"b":1},{"a":1,"a":"x"}])"), "STRUCT(b UINT8, a UINT8, a STRING)[]");
    EXPECT_EQ(structure(R"([{"a":true,"a":1},{"a":"s"}])"), "STRUCT(a STRING, a STRING)[]");
    EXPECT_EQ(structure(R"([[{"a":1,"a":"x"}],[{"a":2.5}]])"), "STRUCT(a DOUBLE, a STRING)[][]");
}

TEST_F(JsonTest, ContainsFollowsTheReference) {
    const auto contains = [](const std::string& h, const std::string& n) {
        return one("json_contains('" + h + "', '" + n + "')");
    };
    // Integers never equal reals; integers compare by value, -0 included.
    EXPECT_EQ(contains("1", "1.0"), "false");
    EXPECT_EQ(contains("100", "1e2"), "false");
    EXPECT_EQ(contains("-0", "0"), "true");
    EXPECT_EQ(contains("[1.50]", "1.5"), "true");
    EXPECT_EQ(contains("[1e2]", "100.0"), "true");
    // The root needle is searched at any depth; what is inside it matches direct children only.
    EXPECT_EQ(contains(R"({"a":{"b":1}})", R"({"b":1})"), "true");
    EXPECT_EQ(contains("[[1]]", "[1]"), "true");
    EXPECT_EQ(contains(R"([{"a":[1,2]}])", R"([{"a":2}])"), "false");
    EXPECT_EQ(contains("[1]", "{}"), "false");
    EXPECT_EQ(contains("[1,2]", "[]"), "true");
    EXPECT_EQ(contains(R"({"a":1})", "{}"), "true");
    // Objects match on the first member of a name; strict equality walks duplicates in turn.
    EXPECT_EQ(contains(R"({"a":1,"a":2})", R"({"a":2})"), "false");
    EXPECT_EQ(contains(R"({"a":{"b":1},"a":{"c":2}})", R"({"a":{"c":2}})"), "false");
    EXPECT_EQ(contains(R"({"a":1})", R"({"a":1,"a":1})"), "true");
    EXPECT_EQ(contains(R"({"a":1,"a":2})", R"({"a":1,"a":2})"), "true");
    EXPECT_EQ(contains(R"({"a":1,"a":1})", R"({"a":1,"a":2})"), "false");
    EXPECT_EQ(contains(R"({"a":1,"b":2})", R"({"b":2,"a":1})"), "true");
    // Escapes decode before names and strings compare.
    EXPECT_EQ(contains(R"({"\\u0041":1})", R"({"A":1})"), "true");
    EXPECT_EQ(contains(R"("\\u00e9")", R"("é")"), "true");
}

// Review C5: the scratch of JSON_CONTAINS is bounded. Many rows of medium tables run in batches
// (here about 4 GiB of pair tables in all, far above the test's 1 GiB of device memory); one row
// past the per-row limit is an error that says why.
TEST_F(JsonTest, ContainsScratchIsBounded) {
    EXPECT_EQ(rows(R"(UNWIND range(1, 8000) AS i
                      WITH CAST(range(1, 2000) AS STRING) AS hay, CAST(range(1990, 2000) AS STRING) AS needle, i
                      RETURN json_contains(hay, needle), count(*))"),
              (std::vector<std::vector<std::string>>{{"true", "8000"}}));
    EXPECT_EQ(rows(R"(UNWIND range(1, 1500) AS i
                      WITH CAST(range(1, i) AS STRING) AS hay, CAST(range(1, 1500 - i) AS STRING) AS needle
                      WHERE json_contains(hay, needle) RETURN count(*))"),
              (std::vector<std::vector<std::string>>{{"751"}}));
    auto r = connection_->query(R"(WITH CAST(range(1, 100000) AS STRING) AS hay, CAST(range(1, 20000) AS STRING) AS needle
                                   RETURN json_contains(hay, needle))");
    ASSERT_FALSE(r->isSuccess());
    EXPECT_NE(r->getErrorMessage().find("JSON_CONTAINS: row 0"), std::string::npos) << r->getErrorMessage();
    EXPECT_NE(r->getErrorMessage().find("MiB of scratch memory"), std::string::npos) << r->getErrorMessage();
}

TEST_F(JsonTest, TreeFunctionsOverColumns) {
    // NULL in either argument is NULL, and a document next to a NULL is not even looked at.
    EXPECT_EQ(rows(R"(UNWIND [['{"a":1}','{"a":1}'],[NULL,'1'],['1',NULL],[NULL,'{']] AS x
                      RETURN json_contains(x[1],x[2]), json_merge_patch(x[1],x[2]), json_structure(x[1]))"),
              (std::vector<std::vector<std::string>>{{"true", R"({"a":1})", "STRUCT(a UINT8)"},
                                                     {"NULL", "NULL", "NULL"},
                                                     {"NULL", "NULL", "UINT8"},
                                                     {"NULL", "NULL", "NULL"}}));
    // A constant on either side, over rows that differ.
    EXPECT_EQ(rows(R"(UNWIND ['{"a":1}','[1]','2','{"b":[1]}'] AS x
                      RETURN json_contains(x,'1'), json_merge_patch(x,'{"z":1}'), json_merge_patch('{"z":1}',x))"),
              (std::vector<std::vector<std::string>>{{"true", R"({"a":1,"z":1})", R"({"z":1,"a":1})"},
                                                     {"true", R"({"z":1})", "[1]"},
                                                     {"false", R"({"z":1})", "2"},
                                                     {"true", R"({"b":[1],"z":1})", R"({"z":1,"b":[1]})"}}));
    // The row of a malformed document.
    for (const std::string& query : {std::string("UNWIND ['1','2','{'] AS x RETURN json_structure(x)"),
                                     std::string("UNWIND ['1','2','{'] AS x RETURN json_contains('1',x)"),
                                     std::string("UNWIND ['1','2','{'] AS x RETURN json_merge_patch(x,'1')")}) {
        auto r = connection_->query(query);
        ASSERT_FALSE(r->isSuccess()) << query;
        EXPECT_NE(r->getErrorMessage().find("malformed JSON in row 2"), std::string::npos) << r->getErrorMessage();
    }
    // Many documents of different shapes at once.
    const std::string docs = R"(UNWIND range(0, 4999) AS i
        WITH i, concat('{"k":', CAST(i AS STRING), ',"v":[1,2,{"w":', CAST(i % 7 AS STRING), '}]}') AS doc )";
    EXPECT_EQ(rows(docs + R"(WHERE json_contains(doc, '{"w":3}') RETURN count(*))"),
              (std::vector<std::vector<std::string>>{{"714"}}));
    EXPECT_EQ(rows(docs + R"(RETURN json_structure(doc) AS s, count(*) ORDER BY s)"),
              (std::vector<std::vector<std::string>>{{"STRUCT(k UINT16, v STRING[])", "4744"},
                                                     {"STRUCT(k UINT8, v STRING[])", "256"}}));
    EXPECT_EQ(rows(docs + R"(WHERE json_merge_patch(doc, '{"k":null,"z":[1]}') =
                             concat('{"v":[1,2,{"w":', CAST(i % 7 AS STRING), '}],"z":[1]}') RETURN count(*))"),
              (std::vector<std::vector<std::string>>{{"5000"}}));
}

TEST_F(JsonTest, ColumnsOfManyRows) {
    std::string list = "[";
    for (int i = 0; i < 2000; ++i) {
        list += (i ? "," : "") + std::string("'{\"id\": ") + std::to_string(i) + ", \"tags\": [" +
                std::to_string(i % 7) + ", \"t\"], \"w\": " + std::to_string(i) + ".50}'";
    }
    list += ", 'not json']";
    const auto lengths = column("UNWIND " + list + " AS b WITH b WHERE json_valid(b) "
                                "RETURN json_array_length(json_extract(b, '$.tags')) AS n");
    ASSERT_EQ(lengths.size(), 2000u);
    for (const auto& n : lengths) {
        EXPECT_EQ(n, "2");
    }
    const auto weights = column("UNWIND " + list + " AS b WITH b WHERE json_valid(b) RETURN json_extract(b, 'w') AS w");
    ASSERT_EQ(weights.size(), 2000u);
    EXPECT_EQ(weights[0], "0.5");
    EXPECT_EQ(weights[1999], "1999.5");
    const auto valid = column("UNWIND " + list + " AS b RETURN json_valid(b) AS v");
    EXPECT_EQ(valid.back(), "false");
    const auto keys = column("UNWIND " + list + " AS b WITH b WHERE json_valid(b) RETURN json_keys(b) AS k");
    EXPECT_EQ(keys[17], "[id, tags, w]");
    const auto back = column("UNWIND " + list + " AS b WITH b WHERE json_valid(b) "
                             "RETURN to_json({doc: json_extract(b, 'id'), tags: json_keys(b)}) AS j");
    // json_extract gives a JSON value, which is not quoted again (as the reference).
    EXPECT_EQ(back[3], "{\"doc\":3,\"tags\":[\"id\",\"tags\",\"w\"]}");
}


// XT-42: JSON files. Expected types are the reference implementation's (LOAD FROM a .json file
// there; here CALL JSON_SCAN until LOAD FROM / COPY dispatch .json files to it).
class JsonFileTest : public JsonTest {
protected:
    void SetUp() override {
        dir_ = std::filesystem::temp_directory_path() / ("creekdb_json_file_test_" + std::to_string(getpid()));
        std::filesystem::create_directories(dir_);
    }
    void TearDown() override { std::filesystem::remove_all(dir_); }
    std::string write(const std::string& name, const std::string& text) {
        const auto path = (dir_ / name).string();
        std::ofstream(path, std::ios::binary) << text;
        return path;
    }
    static std::string slurp(const std::string& path) {
        std::ifstream in(path, std::ios::binary);
        return std::string((std::istreambuf_iterator<char>(in)), std::istreambuf_iterator<char>());
    }
    std::filesystem::path dir_;
};

TEST_F(JsonFileTest, ScanArrayOfObjects) {
    const auto path = write("in.json", R"([{"a": 1, "b": "x", "c": [1,2], "d": {"e": 1.5}, "f": true},
                                           {"a": 2, "b": null, "g": 3}])");
    EXPECT_EQ(rows("CALL JSON_SCAN('" + path + "') RETURN *"),
              (std::vector<std::vector<std::string>>{{"1", "x", "[1, 2]", "{e: 1.5}", "true", "NULL"},
                                                     {"2", "NULL", "NULL", "NULL", "NULL", "3"}}));
    EXPECT_EQ(rows("CALL JSON_SCAN('" + path + "') RETURN typeof(a), typeof(b), typeof(c), typeof(d), typeof(f), "
                   "typeof(g) LIMIT 1"),
              (std::vector<std::vector<std::string>>{
                  {"UINT8", "STRING", "UINT8[]", "STRUCT(e DOUBLE)", "BOOL", "UINT8"}}));
}

TEST_F(JsonFileTest, ScanJsonLinesAndIntegerWidths) {
    std::string text;
    for (int i = 0; i < 3000; ++i) {
        text += "{\"id\": " + std::to_string(i * 1000) + ", \"s\": -" + std::to_string(i % 3) +
                ", \"name\": \"n" + std::to_string(i) + "\\u00e9\", \"big\": " +
                (i == 7 ? "-5000000000" : "1") + "}\n";
    }
    const auto path = write("in.jsonl", text);
    EXPECT_EQ(rows("CALL READ_JSON('" + path + "') RETURN typeof(id), typeof(s), typeof(name), typeof(big) LIMIT 1"),
              (std::vector<std::vector<std::string>>{{"UINT32", "INT16", "STRING", "INT64"}})); // 0 and -2: INT16
    EXPECT_EQ(rows("CALL READ_JSON('" + path + "') WITH * WHERE id = 7000 RETURN id, s, name, big"),
              (std::vector<std::vector<std::string>>{{"7000", "-1", "n7\u00e9", "-5000000000"}}));
    EXPECT_EQ(rows("CALL READ_JSON('" + path + "') RETURN count(*), sum(id), min(s)"),
              (std::vector<std::vector<std::string>>{{"3000", "4498500000", "-2"}}));
}

TEST_F(JsonFileTest, ScanErrors) {
    const auto bad = write("bad.json", "[{\"a\": 1}, {\"a\": ");
    auto r = connection_->query("CALL JSON_SCAN('" + bad + "') RETURN *");
    EXPECT_FALSE(r->isSuccess());
    EXPECT_NE(r->getErrorMessage().find("Error reading JSON file"), std::string::npos) << r->getErrorMessage();
    const auto scalar = write("scalar.json", "42");
    r = connection_->query("CALL JSON_SCAN('" + scalar + "') RETURN *");
    EXPECT_FALSE(r->isSuccess());
    r = connection_->query("CALL JSON_SCAN('" + (dir_ / "missing.json").string() + "') RETURN *");
    EXPECT_FALSE(r->isSuccess());
}

TEST_F(JsonFileTest, ScanWithSchema) {
    const auto path = write("in.json", R"([{"Name": "a", "v": 1}, {"v": 300, "w": "5"}])");
    json::JsonSchema schema{{"v", "name", "w", "missing"},
                            {LogicalType(TypeID::INT64), LogicalType(TypeID::STRING), LogicalType(TypeID::INT32),
                             LogicalType(TypeID::DOUBLE)}};
    Chunk chunk = json::readJsonFile(path, &schema);
    ASSERT_EQ(chunk.numColumns(), 4);
    EXPECT_EQ(chunk.numRows(), 2);
    EXPECT_EQ(chunk.types[0], LogicalType(TypeID::INT64));
    EXPECT_EQ(chunk.table->get_column(0).type().id(), cudf::type_id::INT64);
    EXPECT_EQ(chunk.table->get_column(2).type().id(), cudf::type_id::INT32);
    EXPECT_EQ(chunk.table->get_column(1).null_count(), 1);
    EXPECT_EQ(chunk.table->get_column(3).null_count(), 2);
}

// LOAD FROM, COPY FROM and COPY TO with .json files through Cypher; the output is byte for byte what
// the reference writes for these rows.
TEST_F(JsonFileTest, CopyAndLoadThroughCypher) {
    const auto array = write("in.json", R"([{"id":1,"name":"Ann","score":1.5,"tags":["a","b"]},)"
                                        R"({"id":2,"name":"Bob \"B\"","score":null,"tags":[]}])");
    const auto lines = write("in.jsonl", "{\"id\":3,\"name\":\"Cy\",\"score\":2,\"tags\":[\"c\"]}\n");
    const auto out = (dir_ / "out.json").string();
    ASSERT_TRUE(connection_->query("CREATE NODE TABLE JsonP(id INT64 PRIMARY KEY, name STRING, score DOUBLE, "
                                   "tags STRING[])")->isSuccess());
    for (const auto& q : {"COPY JsonP FROM '" + array + "'", "COPY JsonP FROM '" + lines + "'"}) {
        auto r = connection_->query(q);
        ASSERT_TRUE(r->isSuccess()) << q << ": " << r->getErrorMessage();
    }
    EXPECT_EQ(rows("MATCH (p:JsonP) RETURN p.id, p.name, p.score, p.tags ORDER BY p.id"),
              (std::vector<std::vector<std::string>>{{"1", "Ann", "1.5", "[a, b]"},
                                                     {"2", "Bob \"B\"", "NULL", "[]"},
                                                     {"3", "Cy", "2.0", "[c]"}}));
    EXPECT_EQ(rows("LOAD FROM '" + array + "' RETURN name, score ORDER BY name"),
              (std::vector<std::vector<std::string>>{{"Ann", "1.5"}, {"Bob \"B\"", "NULL"}}));
    auto copied = connection_->query("COPY (MATCH (p:JsonP) WHERE p.id < 3 RETURN p.id, p.name, p.score, p.tags "
                                     "ORDER BY p.id) TO '" + out + "'");
    ASSERT_TRUE(copied->isSuccess()) << copied->getErrorMessage();
    EXPECT_EQ(slurp(out), "[\n"
                          "{\"p.id\":1,\"p.name\":\"Ann\",\"p.score\":1.5,\"p.tags\":[\"a\",\"b\"]},\n"
                          "{\"p.id\":2,\"p.name\":\"Bob \\\"B\\\"\",\"p.score\":null,\"p.tags\":[]}\n"
                          "]\n");
    // What was written reads back.
    EXPECT_EQ(rows("LOAD FROM '" + out + "' RETURN `p.name` ORDER BY `p.name`"),
              (std::vector<std::vector<std::string>>{{"Ann"}, {"Bob \"B\""}}));
}

TEST_F(JsonFileTest, WriteRowsAsTheReferenceDoes) {
    // COPY (UNWIND [1,2] AS x RETURN x, 'a' + CAST(x AS STRING) AS s, [x, x] AS l, {k: x} AS st) TO
    // 'out.json' in the reference.
    processor::Schema schema;
    schema.add("x", LogicalType(TypeID::INT64));
    schema.add("s", LogicalType(TypeID::STRING));
    schema.add("l", LogicalType::list(LogicalType(TypeID::INT64)));
    schema.add("st", LogicalType::structOf({StructField("k", LogicalType(TypeID::INT64))}));
    std::vector<std::vector<Value>> values;
    for (int64_t x : {1, 2}) {
        values.push_back({Value(x), Value("a" + std::to_string(x)),
                          Value::nested(schema.types[2], {Value(x), Value(x)}),
                          Value::nested(schema.types[3], {Value(x)})});
    }
    Chunk chunk = processor::chunkFromRows(schema, values);
    chunk.names = schema.names;
    chunk.types = schema.types;
    const auto path = (dir_ / "out.json").string();
    EXPECT_EQ(json::writeJsonFile(path, chunk), 2u);
    EXPECT_EQ(slurp(path), "[\n{\"x\":1,\"s\":\"a1\",\"l\":[1,1],\"st\":{\"k\":1}},\n"
                           "{\"x\":2,\"s\":\"a2\",\"l\":[2,2],\"st\":{\"k\":2}}\n]\n");

    // NULLs are null; an empty result is an empty array.
    processor::Schema nullable;
    nullable.add("n", LogicalType(TypeID::INT64));
    nullable.add("d", LogicalType(TypeID::DOUBLE));
    Chunk nulls = processor::chunkFromRows(nullable, {{Value::null(LogicalType(TypeID::INT64)), Value(1.5)}});
    nulls.names = nullable.names;
    nulls.types = nullable.types;
    json::writeJsonFile(path, nulls);
    EXPECT_EQ(slurp(path), "[\n{\"n\":null,\"d\":1.5}\n]\n");
    {
        json::JsonFileWriter writer(path, nullable.names, nullable.types);
        EXPECT_EQ(writer.close(), 0u);
    }
    EXPECT_EQ(slurp(path), "[\n]\n");

    // Round trip through JSON_SCAN, written in two chunks.
    {
        json::JsonFileWriter writer(path, chunk.names, chunk.types);
        writer.write(chunk);
        writer.write(chunk);
        EXPECT_EQ(writer.close(), 4u);
    }
    EXPECT_EQ(rows("CALL JSON_SCAN('" + path + "') RETURN x, s, l, st.k"),
              (std::vector<std::vector<std::string>>{
                  {"1", "a1", "[1, 1]", "1"}, {"2", "a2", "[2, 2]", "2"}, {"1", "a1", "[1, 1]", "1"}, {"2", "a2", "[2, 2]", "2"}}));
}

} // namespace
} // namespace creekdb
