#pragma once

// EE-12: expression fusion. A maximal subtree of fixed-width operators (arithmetic with overflow
// checks, comparisons, logic, CASE, numeric casts, exact math such as SQRT, CUDA UDFs) is compiled by
// NVRTC into one kernel, so intermediate results never reach device memory. Everything else in the
// tree (strings, lists, volatile functions, inexact math such as SIN...) stays a leaf: the normal
// evaluator computes it and the kernel reads its column.
//
// Kernels are cached by their generated source, which depends on the shape of the subtree and on
// which inputs are columns, constants or nullable, never on constant values (those are kernel
// arguments). Compiling costs about 65 ms, so a shape is compiled only once it has processed
// `threshold` row-operators (settings gpu_jit, gpu_jit_threshold); until then the evaluator runs
// node by node.
//
// Fused and unfused results are equal by construction of the error path: a kernel only raises a
// flag. When the flag is up the subtree runs again node by node on the same leaf columns, which
// either throws the exact error of the unfused path or (when the error sat behind a NULL constant
// the kernel could not see) returns the unfused result.

#include <cstdint>
#include <memory>
#include <optional>
#include <string>
#include <vector>

#include <cudf/column/column.hpp>

#include "expression/expr.h"
#include "expression/function_registry.h"

namespace creekdb {

struct EvalContext;
struct EvalInput;

namespace fusion {

struct Stats {
    uint64_t compilations = 0;     // NVRTC runs
    uint64_t compileFailures = 0;  // generated source NVRTC rejected (a bug; fell back to unfused)
    uint64_t launches = 0;         // fused kernel launches
    uint64_t operators = 0;        // operators those kernels evaluated (one launch: the subtree's)
    uint64_t errorReruns = 0;      // kernels whose error flag sent the subtree back node by node
    double compileMs = 0;
    std::string lastError;         // NVRTC log of the last failure
};
Stats stats();
void resetStats();

// Default of the gpu_jit_threshold setting: row-operators before a shape is compiled.
// Measured (RTX A5000, sm_86): a kernel saves about 0.03 ns per row-operator and costs 65 ms to
// compile, so this is where compiling starts to pay off.
constexpr int64_t DEFAULT_THRESHOLD = int64_t{1} << 31;

// Evaluates `e` with one fused kernel if it is the root of a fusable subtree of at least two
// operators that is hot enough. Empty means: evaluate it the normal way. Called by evalNode.
std::optional<Operand> tryEvaluate(const Expr& e, const EvalInput& input, EvalContext& ctx);

// A function whose body is CUDA source (FN-UDF). The entry function takes and returns the physical
// C++ types of the parameter and result types.
struct CudaFunctionBody {
    std::string source;
    std::string entry;
};

// Runs one call of a CUDA function on evaluated arguments: its ScalarFunction::exec.
std::unique_ptr<cudf::column> evaluateCudaCall(std::vector<Operand>& args, const ExecContext& ec);
// Compiles the function on its own so that errors in user code surface when it is created. Throws
// BinderException with the compiler's log.
void checkCudaFunction(const CudaFunctionBody& body, const std::vector<LogicalType>& params,
    const LogicalType& result);
// Types a CUDA function can take and return, and their C++ spelling (nullptr if not supported).
const char* cudaTypeName(const LogicalType& type);

} // namespace fusion
} // namespace creekdb
