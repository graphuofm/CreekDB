// FN-UDF: user-defined functions through creekdb::Connection.

#include <gtest/gtest.h>
#include <unistd.h>

#include <cstdlib>
#include <filesystem>
#include <fstream>
#include <memory>
#include <sstream>
#include <string>
#include <vector>

#include "expression/fusion.h"
#include "creekdb/creekdb.h"

using namespace creekdb;

namespace {

class UdfE2E : public ::testing::Test {
protected:
    void SetUp() override {
        SystemConfig config;
        config.gpuMemoryLimit = uint64_t{1} << 30;
        db = std::make_unique<Database>(":memory:", config);
        conn = std::make_unique<Connection>(db.get());
    }
    std::string q(const std::string& text) {
        auto r = conn->query(text);
        EXPECT_TRUE(r->isSuccess()) << text << "\n" << r->getErrorMessage();
        return r->isSuccess() ? r->toString() : "<error>";
    }
    std::string err(const std::string& text) {
        auto r = conn->query(text);
        EXPECT_FALSE(r->isSuccess()) << text;
        return r->getErrorMessage();
    }

    std::unique_ptr<Database> db;
    std::unique_ptr<Connection> conn;
};

int64_t plainFunction(int64_t a) {
    return a * 10;
}

TEST_F(UdfE2E, ScalarTypesInferred) {
    conn->createScalarFunction("plus", [](int64_t a, int64_t b) { return a + b; });
    conn->createScalarFunction("times_ten", plainFunction);
    conn->createScalarFunction("shout", [](std::string s) { return s + "!"; });
    conn->createScalarFunction("half", [](double x) { return x / 2; });
    conn->createScalarFunction("positive", [](int32_t x) { return x > 0; });
    EXPECT_EQ(q("RETURN plus(1, 2)"), "3");
    EXPECT_EQ(q("UNWIND [1, 2, NULL, 4] AS x RETURN plus(x, 10)"), "11\n12\n\n14");
    EXPECT_EQ(q("UNWIND [1, 2] AS x RETURN times_ten(x) + 1"), "11\n21");
    EXPECT_EQ(q("UNWIND ['a', NULL, 'bc'] AS s RETURN shout(s)"), "a!\n\nbc!");
    EXPECT_EQ(q("UNWIND [1.0, 3.0] AS x RETURN half(x)"), "0.5\n1.5");
    EXPECT_EQ(q("UNWIND [1, -1] AS x RETURN positive(CAST(x AS INT32))"), "true\nfalse");
    EXPECT_EQ(q("RETURN typeof(plus(1, 2)), typeof(shout('a')), typeof(half(1.0))"), "INT64|STRING|DOUBLE");
    // Arguments convert implicitly as for a built-in function.
    EXPECT_EQ(q("UNWIND [CAST(5 AS INT8)] AS x RETURN plus(x, x)"), "10");
    EXPECT_NE(err("RETURN plus(1)").find("PLUS"), std::string::npos);
}

TEST_F(UdfE2E, DeclaredTypesAndBoxedValues) {
    conn->createScalarFunction("next_day", {TypeID::DATE}, TypeID::DATE, [](int32_t d) { return d + 1; });
    EXPECT_EQ(q("RETURN next_day(date('2020-02-28')), next_day(date('2020-02-29'))"), "2020-02-29|2020-03-01");
    conn->createScalarFunction("first_or_zero", {LogicalType::list(TypeID::INT64)}, TypeID::INT64,
        [](const std::vector<Value>& args) {
            const auto& items = args[0].children();
            return items.empty() ? Value(int64_t{0}) : items[0];
        });
    EXPECT_EQ(q("UNWIND [[3, 4], [], NULL] AS l RETURN first_or_zero(l)"), "3\n0\n");
    // A number converts to the declared result type.
    conn->createScalarFunction("as_double", {TypeID::INT64}, TypeID::DOUBLE,
        [](const std::vector<Value>& args) { return Value(args[0].get<int64_t>()); });
    EXPECT_EQ(q("UNWIND [1, 2] AS x RETURN as_double(x)"), "1.0\n2.0");
    conn->createScalarFunction("too_big", {TypeID::INT64}, TypeID::INT8,
        [](const std::vector<Value>& args) { return args[0]; });
    EXPECT_NE(err("UNWIND [1000] AS x RETURN too_big(x)").find("INT8"), std::string::npos);
}

TEST_F(UdfE2E, Vectorized) {
    conn->createVectorizedFunction("add_all", {TypeID::INT64, TypeID::DOUBLE}, TypeID::DOUBLE,
        [](const std::vector<UdfVector>& args, UdfVector& out) {
            const auto* a = args[0].data<int64_t>();
            const auto* b = args[1].data<double>();
            auto* r = out.data<double>();
            for (uint64_t i = 0; i < out.size(); i++) {
                r[i] = static_cast<double>(a[i]) + b[i];
            }
        });
    // The NULL flags are applied by the engine.
    EXPECT_EQ(q("UNWIND [1, NULL, 3] AS x RETURN add_all(x, 0.5)"), "1.5\n\n3.5");
    conn->createVectorizedFunction("lengths", {TypeID::STRING}, TypeID::STRING,
        [](const std::vector<UdfVector>& args, UdfVector& out) {
            for (uint64_t i = 0; i < out.size(); i++) {
                if (!args[0].isNull(i)) {
                    out.setString(i, std::to_string(args[0].getString(i).size()));
                }
            }
        });
    EXPECT_EQ(q("UNWIND ['abc', NULL, ''] AS s RETURN lengths(s)"), "3\n\n0");
}

TEST_F(UdfE2E, NullHandlingAndFolding) {
    UdfOptions onNull;
    onNull.callOnNull = true;
    conn->createScalarFunction("null_is_zero", {TypeID::INT64}, TypeID::INT64,
        [](const std::vector<Value>& args) { return args[0].isNull() ? Value(int64_t{0}) : args[0]; }, onNull);
    EXPECT_EQ(q("UNWIND [5, NULL] AS x RETURN null_is_zero(x)"), "5\n0");
    EXPECT_EQ(q("RETURN null_is_zero(NULL)"), "0");

    static int calls = 0;
    calls = 0;
    conn->createScalarFunction("counted", [](int64_t x) {
        calls++;
        return x;
    });
    EXPECT_EQ(q("UNWIND [1, 2, 3] AS x RETURN counted(7)"), "7\n7\n7");
    EXPECT_EQ(calls, 3); // Not deterministic by default: once per row.
    calls = 0;
    UdfOptions pure;
    pure.deterministic = true;
    conn->createScalarFunction("counted_once", [](int64_t x) {
        calls++;
        return x;
    }, pure);
    EXPECT_EQ(q("UNWIND [1, 2, 3] AS x RETURN counted_once(7)"), "7\n7\n7");
    EXPECT_EQ(calls, 1);
}

TEST_F(UdfE2E, ErrorsAndNames) {
    conn->createScalarFunction("fails", [](int64_t x) -> int64_t { throw std::runtime_error("boom " + std::to_string(x)); });
    EXPECT_NE(err("UNWIND [7] AS x RETURN fails(x)").find("boom 7"), std::string::npos);
    EXPECT_THROW(conn->createScalarFunction("fails", [](int64_t x) { return x; }), BinderException);
    EXPECT_THROW(conn->createScalarFunction("upper", [](int64_t x) { return x; }), BinderException);
    EXPECT_THROW(conn->createScalarFunction("sum", [](int64_t x) { return x; }), BinderException);
    EXPECT_NE(q("CALL SHOW_FUNCTIONS() WHERE name = 'FAILS' RETURN name").find("FAILS"), std::string::npos);
    conn->dropFunction("fails");
    EXPECT_NE(err("RETURN fails(1)").find("does not exist"), std::string::npos);
    EXPECT_THROW(conn->dropFunction("fails"), BinderException);
    EXPECT_THROW(conn->dropFunction("upper"), BinderException);
    // The name is free again.
    conn->createScalarFunction("fails", [](int64_t x) { return x + 1; });
    EXPECT_EQ(q("RETURN fails(1)"), "2");
}

TEST_F(UdfE2E, BelongToOneDatabase) {
    conn->createScalarFunction("mine", [](int64_t x) { return x + 1; });
    Connection second(db.get());
    auto shared = second.query("RETURN mine(1)");
    ASSERT_TRUE(shared->isSuccess()) << shared->getErrorMessage();
    EXPECT_EQ(shared->toString(), "2");

    SystemConfig config;
    config.gpuMemoryLimit = uint64_t{1} << 30;
    {
        Database other(":memory:", config);
        Connection c(&other);
        auto missing = c.query("RETURN mine(1)");
        EXPECT_FALSE(missing->isSuccess());
        c.createScalarFunction("mine", [](int64_t x) { return x + 100; });
        EXPECT_EQ(c.query("RETURN mine(1)")->toString(), "101");
    }
    EXPECT_EQ(q("RETURN mine(1)"), "2");
    // A statement prepared before the drop still runs.
    auto prepared = conn->prepare("UNWIND [1] AS x RETURN mine(x)");
    ASSERT_TRUE(prepared->isSuccess()) << prepared->getErrorMessage();
    conn->dropFunction("mine");
    EXPECT_FALSE(conn->query("RETURN mine(1)")->isSuccess());
}

// KERN-O15: a function replaced (dropped and created again) while a statement that calls it runs. The statement
// gives its plan back to the cache after the replacement cleared it; the next run must call the new function,
// not the old one the returned plan was bound to.
TEST_F(UdfE2E, FunctionReplacedDuringExecutionIsNotReusedFromThePlanCache) {
    UdfOptions pure;
    pure.deterministic = true; // cacheable, and not folded: the argument is a column
    conn->createScalarFunction("o15_value", [](int64_t) { return int64_t{1}; }, pure);
    Database* database = db.get();
    static bool replaced;
    replaced = false;
    conn->createScalarFunction(
        "o15_trigger",
        [database](int64_t x) {
            if (!replaced) {
                replaced = true;
                Connection other(database);
                other.dropFunction("o15_value");
                other.createScalarFunction("o15_value", [](int64_t) { return int64_t{2}; }, UdfOptions{false, true});
            }
            return x;
        },
        pure);
    const std::string text = "UNWIND [5] AS x RETURN o15_trigger(x) AS t, o15_value(x) AS v";
    auto first = conn->query(text);
    ASSERT_TRUE(first->isSuccess()) << first->getErrorMessage();
    ASSERT_TRUE(replaced);
    EXPECT_EQ(q(text), "5|2"); // the new function
    EXPECT_EQ(q("UNWIND [5] AS x RETURN o15_value(x)"), "2");
}

TEST_F(UdfE2E, HostFunctionsAreRecordedAsCpuFallback) {
    namespace fs = std::filesystem;
    const auto path = fs::temp_directory_path() / ("creekdb_udf_ledger_" + std::to_string(getpid()) + ".jsonl");
    setenv("CREEKDB_ISSUE_LEDGER", path.c_str(), 1);
    conn->createScalarFunction("host_fn", [](int64_t x) { return x; });
    EXPECT_EQ(q("UNWIND [1, 2] AS x RETURN host_fn(x)"), "1\n2");
    unsetenv("CREEKDB_ISSUE_LEDGER");
    std::ifstream in(path);
    std::stringstream text;
    text << in.rdbuf();
    EXPECT_NE(text.str().find("cpu_fallback"), std::string::npos);
    EXPECT_NE(text.str().find("HOST_FN"), std::string::npos);
    fs::remove(path);
}

TEST_F(UdfE2E, CudaFunctions) {
    conn->createCudaFunction("cube", {TypeID::INT64}, TypeID::INT64,
        "__device__ int64_t cube(int64_t x) { return x * x * x; }");
    const auto launches = fusion::stats().launches;
    EXPECT_EQ(q("UNWIND [1, 2, NULL, -3] AS x RETURN cube(x)"), "1\n8\n\n-27");
    EXPECT_GT(fusion::stats().launches, launches);
    EXPECT_EQ(q("RETURN cube(2)"), "8"); // constant arguments: folded
    // Other types; helper functions in the source; a differently named entry point.
    conn->createCudaFunction("mix", {TypeID::DOUBLE, TypeID::INT32, TypeID::BOOL}, TypeID::DOUBLE,
        "__device__ double helper(double a) { return sqrt(a); }\n"
        "__device__ double entry_point(double a, int b, bool c) { return c ? helper(a) * b : -1.0; }",
        "entry_point");
    EXPECT_EQ(q("UNWIND [4.0, 9.0] AS x RETURN mix(x, CAST(2 AS INT32), x > 5.0)"), "-1.0\n6.0");
    conn->createCudaFunction("in_range", {TypeID::TIMESTAMP}, TypeID::BOOL,
        "__device__ bool in_range(long long t) { return t >= 0; }");
    EXPECT_EQ(q("RETURN in_range(timestamp('1970-01-01')), in_range(timestamp('1969-12-31'))"), "true|false");
    // Errors in user code surface when it is created.
    try {
        conn->createCudaFunction("broken", {TypeID::INT64}, TypeID::INT64,
            "__device__ int64_t broken(int64_t x) { return y; }");
        FAIL();
    } catch (const BinderException& e) {
        EXPECT_NE(std::string(e.what()).find("y"), std::string::npos);
    }
    EXPECT_FALSE(conn->query("RETURN broken(1)")->isSuccess());
    EXPECT_THROW(conn->createCudaFunction("strings", {TypeID::STRING}, TypeID::INT64, "__device__ int64_t strings(int x);"),
        BinderException);
}

TEST_F(UdfE2E, CudaFunctionsFuseWithTheirExpression) {
    conn->createCudaFunction("twice", {TypeID::INT64}, TypeID::INT64,
        "__device__ int64_t twice(int64_t x) { return x * 2; }");
    conn->createCudaFunction("thrice", {TypeID::INT64}, TypeID::INT64,
        "__device__ int64_t thrice(int64_t x) { return x * 3; }");
    const std::string text = "UNWIND [1, NULL, 5] AS x RETURN twice(x + 1) + thrice(x) * 2";
    q("CALL gpu_jit=false");
    const auto unfused = q(text);
    EXPECT_EQ(unfused, "10\n\n42");
    q("CALL gpu_jit=true");
    q("CALL gpu_jit_threshold=0");
    const auto before = fusion::stats();
    EXPECT_EQ(q(text), unfused);
    const auto after = fusion::stats();
    // One launch: both calls and the arithmetic are in one kernel.
    EXPECT_EQ(after.launches - before.launches, 1u);
    EXPECT_EQ(after.operators - before.operators, 5u);
}

} // namespace
