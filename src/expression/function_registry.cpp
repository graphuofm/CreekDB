#include "expression/function_registry.h"

#include <algorithm>
#include <cctype>

#include <cudf/column/column_factories.hpp>

#include "common/gpu.h"
#include "expression/functions/builtin.h"
#include "expression/value_conversion.h"
#include "creekdb/exception.h"

namespace creekdb {

std::string upperCase(std::string_view s) {
    std::string out(s);
    for (auto& c : out) {
        c = static_cast<char>(std::toupper(static_cast<unsigned char>(c)));
    }
    return out;
}

// ---------------------------------------------------------------------------------------------
// Operand

Operand Operand::constant(Value v, LogicalType type) {
    Operand o;
    o.type_ = std::move(type);
    o.isConstant_ = true;
    o.value_ = std::move(v);
    return o;
}

Operand Operand::owned(std::unique_ptr<cudf::column> column, LogicalType type) {
    Operand o;
    o.type_ = std::move(type);
    o.view_ = column->view();
    o.owned_ = std::move(column);
    return o;
}

Operand Operand::borrowed(cudf::column_view view, LogicalType type) {
    Operand o;
    o.type_ = std::move(type);
    o.view_ = view;
    return o;
}

const cudf::scalar& Operand::scalar() const {
    if (!isConstant_) {
        throw InternalException("Operand::scalar() of a column");
    }
    if (!scalar_) {
        scalar_ = toScalar(value_, type_);
    }
    return *scalar_;
}

cudf::column_view Operand::materialize(cudf::size_type numRows) const {
    if (!isConstant_) {
        return view_;
    }
    if (!broadcast_ || broadcast_->size() != numRows) {
        broadcast_ = makeConstantColumn(value_, type_, numRows);
    }
    return broadcast_->view();
}

std::unique_ptr<cudf::column> Operand::release(cudf::size_type numRows) {
    if (isConstant_) {
        if (broadcast_ && broadcast_->size() == numRows && broadcast_.use_count() == 1) {
            auto c = std::make_unique<cudf::column>(std::move(*broadcast_));
            broadcast_.reset();
            return c;
        }
        return makeConstantColumn(value_, type_, numRows);
    }
    if (owned_) {
        view_ = {};
        return std::move(owned_);
    }
    return std::make_unique<cudf::column>(view_, gpu::stream(), gpu::memoryResource());
}

// ---------------------------------------------------------------------------------------------
// Implicit casts

static int numericRank(TypeID id) {
    switch (id) {
    case TypeID::INT8: return 0;
    case TypeID::INT16: return 1;
    case TypeID::INT32: return 2;
    case TypeID::INT64: return 3;
    case TypeID::UINT8: return 0;
    case TypeID::UINT16: return 1;
    case TypeID::UINT32: return 2;
    case TypeID::UINT64: return 3;
    case TypeID::INT128: return 4;
    case TypeID::UINT128: return 4;
    default: return -1;
    }
}

static bool isSigned(TypeID id) {
    return id == TypeID::INT8 || id == TypeID::INT16 || id == TypeID::INT32 || id == TypeID::INT64 ||
           id == TypeID::INT128;
}

static bool isUnsigned(TypeID id) {
    return id == TypeID::UINT8 || id == TypeID::UINT16 || id == TypeID::UINT32 ||
           id == TypeID::UINT64 || id == TypeID::UINT128;
}

int implicitCastCost(const LogicalType& fromType, TypeID to) {
    const auto from = fromType.id();
    if (from == to || to == TypeID::ANY || from == TypeID::ANY) {
        return 0;
    }
    if (isSigned(from) && isSigned(to)) {
        const int d = numericRank(to) - numericRank(from);
        return d > 0 ? d : -1;
    }
    if (isUnsigned(from) && isUnsigned(to)) {
        const int d = numericRank(to) - numericRank(from);
        return d > 0 ? d : -1;
    }
    if (isUnsigned(from) && isSigned(to)) {
        const int d = numericRank(to) - numericRank(from);
        return d > 0 ? d + 1 : -1;
    }
    if ((isSigned(from) || isUnsigned(from)) && to == TypeID::FLOAT) {
        return 10;
    }
    if ((isSigned(from) || isUnsigned(from)) && to == TypeID::DOUBLE) {
        return 11;
    }
    if (from == TypeID::FLOAT && to == TypeID::DOUBLE) {
        return 1;
    }
    if (from == TypeID::DECIMAL && (to == TypeID::DOUBLE || to == TypeID::FLOAT)) {
        return to == TypeID::DOUBLE ? 12 : 13;
    }
    if ((isSigned(from) || isUnsigned(from)) && to == TypeID::DECIMAL) {
        return 12;
    }
    if (from == TypeID::DATE && to == TypeID::TIMESTAMP) {
        return 20;
    }
    // A JSON document is its text. Text and any other value convert to JSON where one is expected
    // (`SET n.json = 5`); text is validated.
    if (from == TypeID::JSON && to == TypeID::STRING) {
        return 1;
    }
    if (to == TypeID::JSON && from != TypeID::INTERNAL_ID) {
        return from == TypeID::STRING ? 5 : 201;
    }
    // Timestamps of other units and with time zone take part as TIMESTAMP.
    if ((from == TypeID::TIMESTAMP_SEC || from == TypeID::TIMESTAMP_MS || from == TypeID::TIMESTAMP_NS ||
            from == TypeID::TIMESTAMP_TZ) &&
        to == TypeID::TIMESTAMP) {
        return 5;
    }
    // Any scalar value is accepted where a STRING parameter is expected (as text), as in the
    // reference: UPPER(123), LEFT(12345, 2), MD5(1). The highest cost: only when nothing else fits.
    if (to == TypeID::STRING && !fromType.isNested() && from != TypeID::INTERNAL_ID) {
        return 200;
    }
    if ((from == TypeID::LIST && to == TypeID::ARRAY) ||
        (from == TypeID::ARRAY && to == TypeID::LIST)) {
        return 10;
    }
    return -1;
}

namespace {
thread_local int64_t callSiteCounter = 0;
}

void beginStatementCallSites() {
    callSiteCounter = 0;
}

int64_t nextCallSite() {
    return callSiteCounter++;
}

// ---------------------------------------------------------------------------------------------
// Registry

FunctionRegistry& FunctionRegistry::instance() {
    static FunctionRegistry* registry = [] {
        auto* r = new FunctionRegistry();
        registerBuiltinFunctions(*r);
        return r;
    }();
    return *registry;
}

namespace {
thread_local const void* currentFunctionScope = nullptr;

bool isVisible(const ScalarFunction& f) {
    return f.scope == nullptr || f.scope == currentFunctionScope;
}
} // namespace

const void* FunctionScope::current() {
    return currentFunctionScope;
}

FunctionScope::FunctionScope(const void* database) : previous_(currentFunctionScope) {
    currentFunctionScope = database;
}

FunctionScope::~FunctionScope() {
    currentFunctionScope = previous_;
}

void FunctionRegistry::addUserFunction(const void* scope, ScalarFunction fn) {
    std::lock_guard lock(mutex_);
    fn.name = upperCase(fn.name);
    fn.scope = scope;
    const auto target = resolveAlias(fn.name);
    if (aggregates_.count(target)) {
        throw BinderException("Function " + fn.name + " already exists.");
    }
    auto it = scalars_.find(target);
    if (it != scalars_.end()) {
        for (const auto& existing : it->second) {
            if (existing->scope == nullptr || existing->scope == scope) {
                throw BinderException("Function " + fn.name + " already exists.");
            }
        }
    }
    auto name = fn.name;
    scalars_[name].push_back(std::make_unique<ScalarFunction>(std::move(fn)));
    userGeneration_.fetch_add(1, std::memory_order_acq_rel);
}

bool FunctionRegistry::dropUserFunction(const void* scope, std::string_view name) {
    std::lock_guard lock(mutex_);
    auto it = scalars_.find(upperCase(name));
    if (it == scalars_.end()) {
        return false;
    }
    auto& overloads = it->second;
    bool found = false;
    for (size_t i = overloads.size(); i-- > 0;) {
        if (overloads[i]->scope == scope && scope != nullptr) {
            droppedUserFunctions_.push_back(std::move(overloads[i]));
            overloads.erase(overloads.begin() + static_cast<std::ptrdiff_t>(i));
            found = true;
        }
    }
    if (overloads.empty()) {
        scalars_.erase(it);
    }
    if (found) {
        userGeneration_.fetch_add(1, std::memory_order_acq_rel);
    }
    return found;
}

void FunctionRegistry::dropUserFunctions(const void* scope) {
    std::lock_guard lock(mutex_);
    for (auto it = scalars_.begin(); it != scalars_.end();) {
        auto& overloads = it->second;
        std::erase_if(overloads, [&](const auto& f) { return f->scope == scope; });
        it = overloads.empty() ? scalars_.erase(it) : std::next(it);
    }
    std::erase_if(droppedUserFunctions_, [&](const auto& f) { return f->scope == scope; });
    userGeneration_.fetch_add(1, std::memory_order_acq_rel);
}

void FunctionRegistry::addScalar(ScalarFunction fn) {
    std::lock_guard lock(mutex_);
    fn.name = upperCase(fn.name);
    auto name = fn.name;
    scalars_[name].push_back(std::make_unique<ScalarFunction>(std::move(fn)));
}

void FunctionRegistry::addAggregate(AggregateFunction fn) {
    std::lock_guard lock(mutex_);
    fn.name = upperCase(fn.name);
    auto name = fn.name;
    aggregates_[name].push_back(std::make_unique<AggregateFunction>(std::move(fn)));
}

void FunctionRegistry::addAlias(std::string_view alias, std::string_view target) {
    std::lock_guard lock(mutex_);
    aliases_[upperCase(alias)] = upperCase(target);
}

std::string FunctionRegistry::resolveAlias(std::string_view name) const {
    auto upper = upperCase(name);
    auto it = aliases_.find(upper);
    return it == aliases_.end() ? upper : it->second;
}

bool FunctionRegistry::hasScalar(std::string_view name) const {
    std::lock_guard lock(mutex_);
    for (const auto& key : {resolveAlias(name), upperCase(name)}) {
        auto it = scalars_.find(key);
        if (it != scalars_.end() &&
            std::any_of(it->second.begin(), it->second.end(), [](const auto& f) { return isVisible(*f); })) {
            return true;
        }
    }
    return false;
}

bool FunctionRegistry::hasSideEffects(std::string_view name) const {
    std::lock_guard lock(mutex_);
    for (const auto& key : {resolveAlias(name), upperCase(name)}) {
        auto it = scalars_.find(key);
        if (it != scalars_.end() && std::any_of(it->second.begin(), it->second.end(), [](const auto& f) {
                return isVisible(*f) && (f->scope != nullptr || (f->flags & FN_SIDE_EFFECTS) != 0);
            })) {
            return true;
        }
    }
    return false;
}

bool FunctionRegistry::hasAggregate(std::string_view name) const {
    std::lock_guard lock(mutex_);
    auto upper = resolveAlias(name);
    return aggregates_.count(upper) > 0 || (upper == "COUNT" && aggregates_.count("COUNT_STAR"));
}

std::string FunctionRegistry::canonicalName(std::string_view name) const {
    std::lock_guard lock(mutex_);
    auto upper = resolveAlias(name);
    return scalars_.count(upper) || aggregates_.count(upper) ? upper : "";
}

std::vector<std::string> FunctionRegistry::scalarNames() const {
    std::lock_guard lock(mutex_);
    std::vector<std::string> names;
    for (const auto& [name, overloads] : scalars_) {
        if (std::any_of(overloads.begin(), overloads.end(), [](const auto& f) { return isVisible(*f); })) {
            names.push_back(name);
        }
    }
    for (const auto& [alias, target] : aliases_) {
        if (scalars_.count(target)) {
            names.push_back(alias);
        }
    }
    std::sort(names.begin(), names.end());
    return names;
}

std::vector<std::string> FunctionRegistry::aggregateNames() const {
    std::lock_guard lock(mutex_);
    std::vector<std::string> names;
    for (const auto& [name, _] : aggregates_) {
        names.push_back(name);
    }
    for (const auto& [alias, target] : aliases_) {
        if (aggregates_.count(target)) {
            names.push_back(alias);
        }
    }
    std::sort(names.begin(), names.end());
    return names;
}

// TypeIDs that LogicalType can be constructed from directly.
static bool isPrimitiveTypeID(TypeID id) {
    switch (id) {
    case TypeID::DECIMAL:
    case TypeID::LIST:
    case TypeID::ARRAY:
    case TypeID::STRUCT:
    case TypeID::MAP:
    case TypeID::NODE:
    case TypeID::REL:
    case TypeID::PATH:
    case TypeID::UNION: return false;
    default: return true;
    }
}

static std::string typeIdName(TypeID id) {
    switch (id) {
    case TypeID::DECIMAL: return "DECIMAL";
    case TypeID::LIST: return "LIST";
    case TypeID::ARRAY: return "ARRAY";
    case TypeID::STRUCT: return "STRUCT";
    case TypeID::MAP: return "MAP";
    case TypeID::NODE: return "NODE";
    case TypeID::REL: return "REL";
    case TypeID::PATH: return "PATH";
    case TypeID::UNION: return "UNION";
    default: return LogicalType(id).toString();
    }
}

static std::string signatureText(const std::string& name, const std::vector<TypeID>& params,
    bool varArgs) {
    std::string s = name + "(";
    for (size_t i = 0; i < params.size(); i++) {
        s += (i ? ", " : "") + typeIdName(params[i]);
    }
    return s + (varArgs ? "...)" : ")");
}

constexpr int ANY_PARAMETER_COST = 100;

// Cost of passing arguments of `argTypes` to parameters `params`; -1 if they do not fit.
static int matchCost(const std::vector<TypeID>& params, bool varArgs,
    const std::vector<LogicalType>& argTypes) {
    if (varArgs ? argTypes.size() + 1 < params.size() : argTypes.size() != params.size()) {
        return -1;
    }
    int total = 0;
    for (size_t i = 0; i < argTypes.size(); i++) {
        const auto p = params[std::min(i, params.size() - 1)];
        const auto& a = argTypes[i];
        int c;
        if (p == TypeID::ANY) {
            // A typed parameter that fits (exactly or by an implicit cast) beats an ANY one.
            c = a.id() == TypeID::ANY ? 0 : ANY_PARAMETER_COST;
        } else if (a.id() == TypeID::ANY) {
            c = 0;
        } else if (p == a.id()) {
            c = 0;
        } else {
            c = implicitCastCost(a, p);
        }
        if (c < 0) {
            return -1;
        }
        total += c;
    }
    return total;
}

static std::vector<LogicalType> argTypesOf(const std::vector<ExprPtr>& args) {
    std::vector<LogicalType> types;
    for (const auto& a : args) {
        types.push_back(a->type);
    }
    return types;
}

static std::string argListText(const std::vector<LogicalType>& types) {
    std::string s;
    for (size_t i = 0; i < types.size(); i++) {
        s += (i ? ", " : "") + types[i].toString();
    }
    return s;
}

FunctionRegistry::ScalarMatch FunctionRegistry::resolveScalar(std::string_view name,
    const std::vector<ExprPtr>& args) const {
    const ScalarFunction* best = nullptr;
    std::vector<const ScalarFunction*> candidates;
    {
        // Overloads registered under the name itself and under the function it aliases.
        std::lock_guard lock(mutex_);
        const auto upper = upperCase(name);
        const auto target = resolveAlias(name);
        for (const auto& key : {upper, target}) {
            auto it = scalars_.find(key);
            if (it == scalars_.end() || (key == target && target == upper && !candidates.empty())) {
                continue;
            }
            for (const auto& f : it->second) {
                if (isVisible(*f)) {
                    candidates.push_back(f.get());
                }
            }
        }
        if (candidates.empty()) {
            throw BinderException("Function " + upper + " does not exist.");
        }
    }
    const auto argTypes = argTypesOf(args);
    int bestCost = -1;
    for (const auto* f : candidates) {
        const int c = matchCost(f->params, f->varArgs, argTypes);
        if (c >= 0 && (bestCost < 0 || c < bestCost)) {
            bestCost = c;
            best = f;
        }
    }
    if (!best) {
        std::string supported;
        for (const auto* f : candidates) {
            supported += "\n    " + signatureText(f->name, f->params, f->varArgs);
        }
        throw BinderException("Cannot match a built-in function for given function " +
                              upperCase(name) + "(" + argListText(argTypes) +
                              "). Supported inputs are" + supported);
    }
    ScalarMatch match{best, {}};
    if (best->bind) {
        match.bind = best->bind(args);
    } else {
        for (size_t i = 0; i < args.size(); i++) {
            const auto p = best->params[std::min(i, best->params.size() - 1)];
            if (p == TypeID::ANY || args[i]->type.isNested() || p == args[i]->type.id() ||
                !isPrimitiveTypeID(p)) {
                match.bind.argTypes.push_back(args[i]->type);
            } else {
                match.bind.argTypes.push_back(LogicalType(p));
            }
        }
        match.bind.resultType = best->result;
    }
    if (match.bind.argTypes.size() != args.size()) {
        throw InternalException("bind of " + best->name + " returned the wrong number of types");
    }
    return match;
}

FunctionRegistry::AggregateMatch FunctionRegistry::resolveAggregate(std::string_view name,
    const std::vector<LogicalType>& argTypes) const {
    std::vector<const AggregateFunction*> candidates;
    {
        std::lock_guard lock(mutex_);
        auto it = aggregates_.find(resolveAlias(name));
        if (it == aggregates_.end()) {
            throw BinderException("Function " + upperCase(name) + " does not exist.");
        }
        for (const auto& f : it->second) {
            candidates.push_back(f.get());
        }
    }
    const AggregateFunction* best = nullptr;
    int bestCost = -1;
    for (const auto* f : candidates) {
        const int c = matchCost(f->params, false, argTypes);
        if (c >= 0 && (bestCost < 0 || c < bestCost)) {
            bestCost = c;
            best = f;
        }
    }
    if (!best) {
        throw BinderException("Cannot match a built-in function for given function " +
                              upperCase(name) + "(" + argListText(argTypes) + ").");
    }
    AggregateMatch match{best, {}, {}};
    for (size_t i = 0; i < argTypes.size(); i++) {
        const auto p = best->params[i];
        match.argTypes.push_back(
            p == TypeID::ANY || argTypes[i].isNested() || p == argTypes[i].id() ||
                    !isPrimitiveTypeID(p)
                ? argTypes[i]
                : LogicalType(p));
    }
    match.resultType = best->bindResult ? best->bindResult(match.argTypes) : best->result;
    return match;
}

} // namespace creekdb
