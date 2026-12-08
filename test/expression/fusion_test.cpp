// EE-12: fused expression kernels give the results and errors of node-by-node evaluation, through
// creekdb::Connection. Each query runs with gpu_jit off, then with every shape compiled at first use.

#include <gtest/gtest.h>

#include <algorithm>
#include <bit>
#include <chrono>
#include <cmath>
#include <cstdio>
#include <cstring>
#include <memory>
#include <random>
#include <string>
#include <utility>
#include <vector>

#include <cudf/copying.hpp>
#include <cudf/filling.hpp>
#include <cudf/scalar/scalar.hpp>
#include <cudf/table/table_view.hpp>
#include <rmm/device_buffer.hpp>

#include "common/gpu.h"
#include "expression/cast.h"
#include "expression/evaluator.h"
#include "expression/expr.h"
#include "expression/fusion.h"
#include "creekdb/creekdb.h"

using namespace creekdb;

namespace {

class FusionE2E : public ::testing::Test {
protected:
    void SetUp() override {
        SystemConfig config;
        config.gpuMemoryLimit = uint64_t{1} << 30;
        db = std::make_unique<Database>(":memory:", config);
        conn = std::make_unique<Connection>(db.get());
        ok("CREATE NODE TABLE T(id INT64, a INT64, b INT32, c DOUBLE, d UINT8, s STRING, f BOOL, "
           "t TIMESTAMP, PRIMARY KEY(id))");
        ok("CREATE (:T {id: 0, a: 1, b: 2, c: 1.5, d: 200, s: 'x', f: true, t: timestamp('2020-01-01')})");
        ok("CREATE (:T {id: 1, a: -7, b: 3, c: 0.1, d: 10, s: 'yy', f: false, t: timestamp('2021-06-15 12:00:00')})");
        ok("CREATE (:T {id: 2, c: 0.2, s: 'zzz'})");
        ok("CREATE (:T {id: 3, a: 9007199254740993, b: 100000, d: 255, f: true})");
        ok("CREATE (:T {id: 4, a: 0, b: 0, c: -2.5, d: 0, s: '', f: false, t: timestamp('1999-12-31')})");
    }

    void ok(const std::string& text) {
        auto r = conn->query(text);
        ASSERT_TRUE(r->isSuccess()) << text << "\n" << r->getErrorMessage();
    }

    void setFusion(bool on) {
        ok(on ? "CALL gpu_jit=true" : "CALL gpu_jit=false");
        ok("CALL gpu_jit_threshold=0");
    }

    // Text of the result, or of the error.
    std::string run(const std::string& text) {
        auto r = conn->query(text);
        return r->isSuccess() ? r->toString() : "ERROR: " + r->getErrorMessage();
    }

    // `expression` over all rows, fused and unfused: returns the unfused text.
    std::string same(const std::string& expression, bool mustFuse = true) {
        const auto text = "MATCH (x:T) RETURN x.id, " + expression + " ORDER BY x.id";
        setFusion(false);
        const auto plain = run(text);
        setFusion(true);
        const auto before = fusion::stats().launches;
        const auto fused = run(text);
        EXPECT_EQ(plain, fused) << expression;
        if (mustFuse) {
            EXPECT_GT(fusion::stats().launches, before) << expression << " did not fuse";
        }
        EXPECT_EQ(fusion::stats().compileFailures, 0u) << fusion::stats().lastError;
        return plain;
    }

    std::unique_ptr<Database> db;
    std::unique_ptr<Connection> conn;
};

TEST_F(FusionE2E, Arithmetic) {
    EXPECT_EQ(same("(x.a + 1) * 2 - x.b"),
        "0|2\n1|-15\n2|\n3|18014398509381988\n4|2");
    same("x.a / (x.b + 1) % 7");
    same("-x.a + abs(x.b) * sign(x.a)");
    same("x.c * x.c + x.c / 3.0 - x.a");
    same("(x.c % 0.7) * 2.0 + 1.0");
    same("floor(x.c * 3.0) + ceil(x.c / 3.0)");
    same("(x.a & 255) | (x.b << 2) >> 1");
    same("bitwise_xor(x.a, x.b) + 1");
    same("sqrt(abs(x.c) + 1.0) + sin(x.c) * cos(x.c) + ln(abs(x.c) + 1.0)");
    same("log(abs(x.c) + 1.0) + log2(abs(x.c) + 1.0) + cbrt(x.c) + degrees(x.c) + radians(x.c)");
    same("even(x.c * 3.0) + cot(x.c + 1.0) + atan(x.c) + acos(x.c / 5.0) + asin(x.c / 5.0) + tan(x.c)");
    same("gamma(abs(x.c) + 1.0) + lgamma(abs(x.c) + 1.0) + (x.c + 1.0) ^ 2.0 + atan2(x.c, 2.0) + round(x.c * 3.0, 1)");
    same("CAST(x.d AS INT8) + 1", true);
    same("(x.d + 1) % 7");
}

TEST_F(FusionE2E, ComparisonsLogicAndNulls) {
    EXPECT_EQ(same("x.a + 1 > x.b AND x.c < 1.0"), "0|false\n1|false\n2|\n3|\n4|true");
    same("x.a > 0 OR x.b > 2");
    same("(x.a > 0) XOR (x.b > 2)");
    same("NOT (x.a > 0 AND x.b < 5)");
    same("x.a IS NULL OR x.c IS NOT NULL");
    same("(x.a + 1) IS NULL");
    same("x.s IS NULL AND x.a > 0");
    same("x.s = 'x' OR x.a + 1 > 0");
    same("x.f AND x.a > 0");
    same("x.t > timestamp('2020-06-01') AND x.a < 5");
    same("equals(x.a + 1, 2) AND less_than(x.b, 3)");
}

TEST_F(FusionE2E, CaseCoalesceCasts) {
    EXPECT_EQ(same("CASE WHEN x.a > 0 THEN x.a * 2 WHEN x.b = 0 THEN 100 END"),
        "0|2\n1|\n2|\n3|18014398509481986\n4|100");
    same("CASE WHEN x.a > 0 THEN x.c + 1.0 ELSE x.c - 1.0 END * 2.0");
    same("CASE x.b + 1 WHEN 3 THEN 'three' ELSE 'other' END", false);
    same("coalesce(x.a + 1, x.b * 2, 7) + 1");
    same("ifnull(x.c * 2.0, 0.5) + 1.0");
    same("nullif(x.a + 1, 2) * 2");
    same("CAST(x.a AS DOUBLE) * 0.5 + x.c");
    same("CAST(x.c * 3.0 AS INT32) + x.b");
    same("CAST(x.b AS INT64) * 2 + x.a");
    same("CAST(x.a > 0 AS INT32) + x.b");
    same("CAST(x.d * 1 AS FLOAT) + CAST(x.c AS FLOAT)");
    same("CAST(x.f AS INT8) + 1");
}

TEST_F(FusionE2E, LeavesRunOnTheNormalEvaluator) {
    same("size(x.s) + x.a * 2");
    same("upper(x.s) = 'YY' AND x.a < 0");
    same("list_contains([1, 2, 3], x.b + 1) OR x.a * 2 > 3");
    same("size(concat(x.s, 'ab')) * 2 + x.b");
    // Fused subtrees inside a function the kernel cannot run.
    same("list_transform([x.a, x.a + 1], e -> e * 2 + 1)");
    same("list_filter([x.a, x.a + 1], e -> e * 2 + 1 > 3)");
    same("concat(CAST((x.a + 1) * 2 AS STRING), 'x')");
}

TEST_F(FusionE2E, ConstantsAreKernelArguments) {
    setFusion(true);
    const auto first = run("MATCH (x:T) WHERE x.id = 0 RETURN (x.a + 1) * 2 + 5");
    const auto compiled = fusion::stats().compilations;
    EXPECT_EQ(first, "9");
    // Other literals: the same kernel.
    EXPECT_EQ(run("MATCH (x:T) WHERE x.id = 0 RETURN (x.a + 2) * 3 + 6"), "15");
    EXPECT_EQ(fusion::stats().compilations, compiled);
    auto p = conn->prepare("MATCH (x:T) WHERE x.id = 0 RETURN (x.a + $u) * $v + 5");
    ASSERT_TRUE(p->isSuccess()) << p->getErrorMessage();
    auto r = conn->execute(p.get(), {{"u", Value(int64_t{2})}, {"v", Value(int64_t{10})}});
    ASSERT_TRUE(r->isSuccess()) << r->getErrorMessage();
    EXPECT_EQ(r->toString(), "35");
    EXPECT_EQ(fusion::stats().compilations, compiled);
}

TEST_F(FusionE2E, ErrorsAreThoseOfTheUnfusedPath) {
    const std::vector<std::string> failing = {
        "(x.a + 9223372036854775807) * 2",          // overflow on the first valid row
        "x.a * x.a + 1",                            // 2^53 squared
        "(x.b * 100000) * 100000 + x.a",            // INT64 is wide enough; INT32 multiply below
        "x.a / x.b + 1",                            // division by zero on row 4
        "x.a % x.b + 1",                            // modulo by zero
        "CAST(x.a AS INT32) + 1",                   // cast overflow
        "CAST(x.c * 1000000000000.0 AS INT32) + 1",
        "(x.a / 0) + error('later')",               // the first error in evaluation order wins
        "CASE WHEN x.b <> 0 THEN x.a / x.b ELSE 0 END + 1",  // branches run on all rows
        "abs(x.a - 9223372036854775807 - 1) + 1",
    };
    for (const auto& e : failing) {
        const auto plain = same(e, false);
        (void)plain;
    }
    EXPECT_NE(same("x.a / x.b + 1", false).find("ERROR"), std::string::npos);
    EXPECT_NE(same("CAST(x.a AS INT32) + 1", false).find("ERROR"), std::string::npos);
    EXPECT_GT(fusion::stats().errorReruns, 0u);
    // A NULL row never fails.
    EXPECT_EQ(same("(x.b + 1) * 2", true).find("ERROR"), std::string::npos);
}

TEST_F(FusionE2E, HotThreshold) {
    ok("CALL gpu_jit=true");
    ok("CALL gpu_jit_threshold=15");
    const auto launches = fusion::stats().launches;
    // 5 rows x 2 extra operators per query: fused from the second query on.
    const auto text = std::string("MATCH (x:T) RETURN (x.a + 100) * 3 + x.id ORDER BY x.id");
    const auto first = run(text);
    EXPECT_EQ(fusion::stats().launches, launches);
    const auto second = run(text);
    EXPECT_EQ(first, second);
    EXPECT_GT(fusion::stats().launches, launches);
}

TEST_F(FusionE2E, FilterAndWholeTable) {
    ok("CALL gpu_jit=true");
    ok("CALL gpu_jit_threshold=0");
    EXPECT_EQ(run("MATCH (x:T) WHERE x.a * 2 + 1 > 0 AND x.b + 1 > 0 RETURN x.id ORDER BY x.id"), "0\n3\n4");
    EXPECT_EQ(run("MATCH (x:T) RETURN sum(x.a * 2 + x.b - 1)"), run("MATCH (x:T) RETURN sum(x.a * 2 + x.b - 1)"));
}

// Operators in a kernel must not change in the last bit against the kernels nvcc built.
TEST_F(FusionE2E, FloatingPointIsBitIdentical) {
    constexpr size_t N = 300'000;
    std::mt19937_64 rng(99);
    std::uniform_real_distribution<double> unit(-1.0, 1.0);
    std::uniform_real_distribution<double> exponent(-30.0, 30.0);
    std::vector<double> xs(N), ys(N);
    for (size_t i = 0; i < N; i++) {
        const double sign = rng() & 1 ? 1.0 : -1.0;
        switch (i % 4) {
        case 0: xs[i] = unit(rng); break;
        case 1: xs[i] = sign * std::pow(10.0, exponent(rng)); break;
        case 2: xs[i] = static_cast<double>(static_cast<int64_t>(rng() % 2000) - 1000) / 8; break;
        default: {
            const uint64_t bits = rng();
            std::memcpy(&xs[i], &bits, 8);
        }
        }
        ys[i] = i % 2 ? unit(rng) * 40 : std::pow(10.0, exponent(rng) / 3);
    }
    const auto upload = [](const std::vector<double>& v) {
        rmm::device_buffer data(v.data(), v.size() * sizeof(double), gpu::stream(), gpu::memoryResource());
        gpu::stream().sync();
        return std::make_unique<cudf::column>(cudf::data_type{cudf::type_id::FLOAT64},
            static_cast<cudf::size_type>(v.size()), std::move(data), rmm::device_buffer{}, 0);
    };
    auto xc = upload(xs);
    auto yc = upload(ys);
    cudf::table_view table({xc->view(), yc->view()});
    auto x = expr::column(0, TypeID::DOUBLE, "x");
    auto y = expr::column(1, TypeID::DOUBLE, "y");
    const auto bitsOf = [](const cudf::column& c) {
        std::vector<uint64_t> out(static_cast<size_t>(c.size()));
        GG_CUDA_CHECK(cudaMemcpyAsync(out.data(), c.view().data<uint64_t>(), out.size() * 8, cudaMemcpyDeviceToHost,
            gpu::stream().get()));
        gpu::stream().sync();
        return out;
    };
    std::vector<std::pair<std::string, ExprPtr>> cases;
    for (const char* name : {"SQRT", "DEGREES", "RADIANS", "EVEN", "CEIL", "FLOOR", "ABS"}) {
        cases.emplace_back(name, expr::function(name, {x}));
    }
    for (const char* name : {"%", "/", "*", "+", "-"}) {
        cases.emplace_back(name, expr::function(name, {x, y}));
    }
    cases.emplace_back("x*y+x", expr::function("+", {expr::function("*", {x, y}), x}));
    cases.emplace_back("x*y-y", expr::function("-", {expr::function("*", {x, y}), y}));
    cases.emplace_back("(x+y)*x", expr::function("*", {expr::function("+", {x, y}), x}));
    // FLOAT through the same operators; a cast rounds like every other operator.
    const auto fx = expr::cast(x, TypeID::FLOAT);
    const auto fy = expr::cast(y, TypeID::FLOAT);
    for (const char* name : {"%", "/", "*", "+", "-"}) {
        cases.emplace_back(std::string("FLOAT ") + name,
            expr::cast(expr::function(name, {fx, fy}), TypeID::DOUBLE));
    }
    cases.emplace_back("FLOAT x*y+x", expr::cast(expr::function("+", {expr::function("*", {fx, fy}), fx}), TypeID::DOUBLE));
    for (const char* name : {"CEIL", "FLOOR", "ABS"}) {
        cases.emplace_back(std::string("FLOAT ") + name, expr::cast(expr::function(name, {fx}), TypeID::DOUBLE));
    }
    for (const auto& [name, e] : cases) {
        // NEGATE only flips the sign: it makes a second operator without rounding anything.
        auto root = expr::function("NEGATE", {e});
        EvalContext plain;
        auto expected = evaluate(*root, table, static_cast<cudf::size_type>(N), plain);
        EvalContext fused;
        fused.jitThreshold = 0;
        const auto launches = fusion::stats().launches;
        auto actual = evaluate(*root, table, static_cast<cudf::size_type>(N), fused);
        EXPECT_GT(fusion::stats().launches, launches) << name;
        const auto a = bitsOf(*expected);
        const auto b = bitsOf(*actual);
        size_t different = 0;
        size_t first = N;
        for (size_t i = 0; i < N; i++) {
            const bool bothNan = std::isnan(std::bit_cast<double>(a[i])) && std::isnan(std::bit_cast<double>(b[i]));
            if (a[i] != b[i] && !bothNan) {
                different++;
                first = std::min(first, i);
            }
        }
        EXPECT_EQ(different, 0u) << name << ": first at row " << first << ", x=" << (first < N ? xs[first] : 0.0)
                                 << " y=" << (first < N ? ys[first] : 0.0);
    }
    EXPECT_EQ(fusion::stats().compileFailures, 0u) << fusion::stats().lastError;
}

// Not a check: prints the speedup of fusion (guide/03 EE-12 asks to record it).
//   expression_e2e_test --gtest_also_run_disabled_tests --gtest_filter='*DISABLED_Speedup'
TEST_F(FusionE2E, DISABLED_Speedup) {
    const cudf::size_type n = 10'000'000;
    cudf::numeric_scalar<int64_t> init(1, true, gpu::stream(), gpu::memoryResource());
    cudf::numeric_scalar<int64_t> step(1, true, gpu::stream(), gpu::memoryResource());
    auto xs = cudf::sequence(n, init, step, gpu::stream(), gpu::memoryResource());
    auto ys = castColumn(xs->view(), TypeID::INT64, TypeID::DOUBLE);
    cudf::table_view table({xs->view(), ys->view()});
    auto x = expr::column(0, TypeID::INT64, "x");
    auto y = expr::column(1, TypeID::DOUBLE, "y");
    const auto i = [](int64_t v) { return expr::literal(Value(v)); };
    const auto d = [](double v) { return expr::literal(Value(v)); };
    const auto f = [](const char* name, ExprPtr a, ExprPtr b) { return expr::function(name, {a, b}); };
    const std::vector<std::pair<std::string, ExprPtr>> expressions = {
        {"(x + 1) * 2 - x % 7 > 5", expr::comparison(CmpOp::GT,
                                        f("-", f("*", f("+", x, i(1)), i(2)), f("%", x, i(7))), i(5))},
        {"y * y + y / 3 - sqrt(y) * 2",
            f("-", f("+", f("*", y, y), f("/", y, d(3))), f("*", expr::function("SQRT", {y}), d(2)))},
        {"CASE WHEN x % 2 = 0 AND x > 3 OR x < 100 THEN x + 1 ELSE x - 1 END",
            expr::caseWhen({{expr::orOf(expr::andOf(expr::comparison(CmpOp::EQ, f("%", x, i(2)), i(0)),
                                            expr::comparison(CmpOp::GT, x, i(3))),
                                 expr::comparison(CmpOp::LT, x, i(100))),
                               f("+", x, i(1))}},
                f("-", x, i(1)))},
    };
    for (const auto& [text, e] : expressions) {
        double times[2];
        for (int mode = 0; mode < 2; mode++) {
            EvalContext ctx;
            ctx.jitThreshold = mode ? 0 : -1;
            double best = 1e30;
            for (int run = 0; run < 7; run++) {
                gpu::stream().sync();
                const auto start = std::chrono::steady_clock::now();
                auto column = evaluate(*e, table, n, ctx);
                gpu::stream().sync();
                best = std::min(best,
                    std::chrono::duration<double, std::milli>(std::chrono::steady_clock::now() - start).count());
            }
            times[mode] = best;
        }
        printf("%-70s unfused %7.2f ms  fused %7.2f ms  speedup %.2fx\n", text.c_str(), times[0], times[1],
            times[0] / times[1]);
    }
    const auto s = fusion::stats();
    printf("%llu compilations, %.1f ms each\n", static_cast<unsigned long long>(s.compilations),
        s.compileMs / static_cast<double>(s.compilations));
    // What looking for fusable subtrees costs when nothing is hot yet: small chunks, gpu_jit on.
    auto slice = cudf::slice(table, {0, 4096}, gpu::stream())[0];
    for (const auto& [text, e] : expressions) {
        double times[2];
        for (int mode = 0; mode < 2; mode++) {
            EvalContext ctx;
            ctx.jitThreshold = mode ? int64_t{1} << 60 : -1;
            double best = 1e30;
            for (int run = 0; run < 5; run++) {
                gpu::stream().sync();
                const auto start = std::chrono::steady_clock::now();
                for (int i = 0; i < 200; i++) {
                    auto column = evaluate(*e, slice, 4096, ctx);
                }
                gpu::stream().sync();
                best = std::min(best,
                    std::chrono::duration<double, std::micro>(std::chrono::steady_clock::now() - start).count() / 200);
            }
            times[mode] = best;
        }
        printf("%-70s not looking %7.1f us  looking %7.1f us per chunk\n", text.c_str(), times[0], times[1]);
    }
}

} // namespace
