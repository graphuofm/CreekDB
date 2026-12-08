#pragma once

// Scalar and aggregate functions by name. Built-in functions are registered the first time
// FunctionRegistry::instance() is called; other modules add theirs with addScalar / addAggregate
// (e.g. from a static initializer, see CREEKDB_REGISTER_FUNCTIONS) before the first query binds.
//
// Overload resolution: every overload whose arity fits is scored by the cost of implicitly casting
// each argument to the parameter type (exact = 0, NULL argument = 0, numeric widening by distance,
// integer -> floating point, DATE -> TIMESTAMP; a parameter of TypeID::ANY costs 100, so any typed
// overload that fits wins over it); the cheapest wins, ties go to the overload registered first.
// Overloads registered under a name and under the function that name aliases compete together. A parameter of a nested TypeID (LIST, STRUCT, MAP...) or ANY only
// constrains the TypeID; the overload's bind function then decides the exact argument and result
// types.

#include <atomic>
#include <cstdint>
#include <functional>
#include <memory>
#include <mutex>
#include <string>
#include <string_view>
#include <unordered_map>
#include <vector>

#include <cudf/column/column.hpp>
#include <cudf/column/column_view.hpp>
#include <cudf/scalar/scalar.hpp>

#include "expression/expr.h"
#include "creekdb/types.h"
#include "creekdb/value.h"

namespace creekdb {

struct EvalContext;
struct EvalInput;
namespace fusion {
struct CudaFunctionBody;
}

// One argument of a function call at evaluation time: either a column with one row per input row,
// or a constant (a host Value, uploaded to the device on demand). Functions with constant arguments
// only are evaluated once on a single row and broadcast at the end.
class Operand {
public:
    Operand() = default;
    static Operand constant(Value v, LogicalType type);
    static Operand owned(std::unique_ptr<cudf::column> column, LogicalType type);
    static Operand borrowed(cudf::column_view view, LogicalType type);

    const LogicalType& type() const { return type_; }
    bool isConstant() const { return isConstant_; }
    // A column view into data the operand does not own (the input chunk).
    bool isBorrowed() const { return !isConstant_ && !owned_; }
    // Constant operands only.
    const Value& value() const { return value_; }
    bool isNullConstant() const { return isConstant_ && value_.isNull(); }
    const cudf::scalar& scalar() const;
    // Column operands only.
    cudf::column_view view() const { return view_; }
    // The column; a constant is broadcast to `numRows` rows (cached).
    cudf::column_view materialize(cudf::size_type numRows) const;
    // An owned column of `numRows` rows (copies borrowed views, broadcasts constants).
    std::unique_ptr<cudf::column> release(cudf::size_type numRows);

private:
    LogicalType type_;
    bool isConstant_ = false;
    Value value_;
    std::unique_ptr<cudf::column> owned_;
    cudf::column_view view_;
    mutable std::shared_ptr<cudf::scalar> scalar_;
    mutable std::shared_ptr<cudf::column> broadcast_;
};

struct ExecContext {
    cudf::size_type numRows; // rows of the result (1 when all arguments are constant)
    const Expr& call;        // the FUNCTION node: call.type is the result type
    EvalContext& eval;
    const EvalInput& input;  // the rows being evaluated (for functions with lambda arguments)

    const LogicalType& resultType() const { return call.type; }
    const LogicalType& argType(size_t i) const { return call.children[i]->type; }
    template<typename T>
    const T& bindData() const {
        return static_cast<const T&>(*call.bindData);
    }
};

using ScalarExecFn =
    std::function<std::unique_ptr<cudf::column>(std::vector<Operand>& args, const ExecContext&)>;

struct BindResult {
    std::vector<LogicalType> argTypes; // what each argument is cast to
    LogicalType resultType;
    std::shared_ptr<const FunctionBindData> bindData;
};
// Given the arguments (already bound, with their own types) returns the exact argument and result
// types. May inspect constant arguments. Throws BinderException.
using ScalarBindFn = std::function<BindResult(const std::vector<ExprPtr>& args)>;

enum FunctionFlags : uint32_t {
    FN_DEFAULT = 0,
    // The function sees NULL arguments itself (COALESCE, IS NULL-like functions, list functions on
    // NULL elements...). Without it any NULL argument makes the result NULL: the evaluator skips the
    // call for constant NULL arguments and ANDs the argument null masks into the result.
    FN_SPECIAL_NULLS = 1u << 0,
    FN_MAY_THROW = 1u << 1, // may raise a runtime error
    FN_TAKES_LAMBDA = 1u << 3, // one argument is a lambda; every other function rejects lambdas
    FN_VOLATILE = 1u << 2,  // not a pure function of its arguments: never constant-folded
    // A constant first argument (a list) is evaluated once and may arrive as a column of one row, also
    // when the call runs on many rows: copied to each row a long list would not fit in a column.
    FN_ONE_CONSTANT_LIST = 1u << 4,
    // Reaches outside the statement: the network or files, process-wide state, or the database
    // (CREATE_EMBEDDING, NEXTVAL, SETSEED). Restricted connections refuse it (main/restricted.h).
    FN_SIDE_EFFECTS = 1u << 5,
};

struct ScalarFunction {
    std::string name;            // canonical name (upper case)
    std::vector<TypeID> params;  // TypeID::ANY matches any argument
    bool varArgs = false;        // the last parameter repeats (zero or more times)
    TypeID result = TypeID::ANY; // fixed result for primitive results; else set `bind`
    ScalarBindFn bind;           // optional
    ScalarExecFn exec;
    uint32_t flags = FN_DEFAULT;
    // A CUDA user function: fused kernels inline this source instead of calling exec.
    std::shared_ptr<const fusion::CudaFunctionBody> cuda;
    // A user function: visible only inside a FunctionScope of this database. nullptr = built-in.
    const void* scope = nullptr;
};

class AggregateImpl;

struct AggregateFunction {
    std::string name;           // canonical name (upper case)
    std::vector<TypeID> params; // COUNT(*): none
    TypeID result = TypeID::ANY;
    // optional: argument types -> result type
    std::function<LogicalType(const std::vector<LogicalType>&)> bindResult;
    std::shared_ptr<const AggregateImpl> impl; // see expression/aggregate.h
};

class FunctionRegistry {
public:
    // The process-wide registry, with the built-in functions.
    static FunctionRegistry& instance();

    // Adds an overload (same name = more overloads). Names are case-insensitive.
    void addScalar(ScalarFunction fn);
    void addAggregate(AggregateFunction fn);
    // `alias` resolves to every overload of `target`.
    void addAlias(std::string_view alias, std::string_view target);
    // FN-UDF. Throws BinderException when the name is taken by a built-in function or by a user
    // function of the same database.
    void addUserFunction(const void* scope, ScalarFunction fn);
    // Dropped functions stay allocated until the database closes: bound statements may hold them.
    bool dropUserFunction(const void* scope, std::string_view name);
    // The database is closing.
    void dropUserFunctions(const void* scope);
    // KERN-O15: changes whenever a user function is added or dropped (any database). Plans bound before
    // a change may hold the old function: the plan cache compares this.
    uint64_t userFunctionGeneration() const { return userGeneration_.load(std::memory_order_acquire); }

    bool hasScalar(std::string_view name) const;
    bool hasAggregate(std::string_view name) const;
    // Some visible overload of the scalar `name` has FN_SIDE_EFFECTS or is a user function (restricted
    // connections refuse both: a user function's code may do anything).
    bool hasSideEffects(std::string_view name) const;
    // Canonical name for a name or alias ("" if unknown).
    std::string canonicalName(std::string_view name) const;
    std::vector<std::string> scalarNames() const;   // canonical names and aliases
    std::vector<std::string> aggregateNames() const;

    // Overload resolution. Returns the chosen function and the bind result; throws BinderException.
    struct ScalarMatch {
        const ScalarFunction* function;
        BindResult bind;
    };
    ScalarMatch resolveScalar(std::string_view name, const std::vector<ExprPtr>& args) const;
    struct AggregateMatch {
        const AggregateFunction* function;
        std::vector<LogicalType> argTypes;
        LogicalType resultType;
    };
    AggregateMatch resolveAggregate(std::string_view name,
        const std::vector<LogicalType>& argTypes) const;

    FunctionRegistry(const FunctionRegistry&) = delete;
    FunctionRegistry& operator=(const FunctionRegistry&) = delete;

private:
    FunctionRegistry() = default;
    std::string resolveAlias(std::string_view name) const;

    mutable std::mutex mutex_;
    std::atomic<uint64_t> userGeneration_{0};
    // Overloads are heap-allocated so pointers held by bound expressions stay valid.
    std::unordered_map<std::string, std::vector<std::unique_ptr<ScalarFunction>>> scalars_;
    std::unordered_map<std::string, std::vector<std::unique_ptr<AggregateFunction>>> aggregates_;
    std::unordered_map<std::string, std::string> aliases_;
    std::vector<std::unique_ptr<ScalarFunction>> droppedUserFunctions_;
};

// Which database's user functions are visible to binding on this thread. Connection sets it around
// every statement.
class FunctionScope {
public:
    // The database whose user functions this thread sees (nullptr outside a scope): for worker threads (ARCH-H3).
    static const void* current();
    explicit FunctionScope(const void* database);
    ~FunctionScope();
    FunctionScope(const FunctionScope&) = delete;
    FunctionScope& operator=(const FunctionScope&) = delete;

private:
    const void* previous_;
};

// Call-site numbers of RANDOM() / GEN_RANDOM_UUID() (part of their counter-RNG key): numbered
// from 0 in binding order within a statement, so that the same statement with the same seed
// gives the same values. The binder calls beginStatementCallSites() before each statement.
void beginStatementCallSites();
int64_t nextCallSite();

// Cost of implicitly casting `from` to `to` for overload resolution; -1 if not allowed.
int implicitCastCost(const LogicalType& from, TypeID to);

std::string upperCase(std::string_view s);

} // namespace creekdb

// Registers functions from a module's own source file when the library loads:
//   CREEKDB_REGISTER_FUNCTIONS(temporalFunctions) { registry.addScalar(...); }
#define CREEKDB_REGISTER_FUNCTIONS(NAME)                                                              \
    static void NAME(::creekdb::FunctionRegistry& registry);                                          \
    [[maybe_unused]] static const bool NAME##Registered = [] {                                     \
        NAME(::creekdb::FunctionRegistry::instance());                                                \
        return true;                                                                               \
    }();                                                                                           \
    static void NAME(::creekdb::FunctionRegistry& registry)
