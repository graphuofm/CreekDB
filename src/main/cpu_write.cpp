// CW-01: the CPU write path's planner and executor (see cpu_write.h).
#include "main/cpu_write.h"

#include <algorithm>
#include <cmath>
#include <limits>
#include <map>
#include <set>
#include <unordered_map>

#include "common/log.h"
#include "expression/detail/type_dispatch.h"
#include "expression/function_registry.h"
#include "creekdb/exception.h"
#include "parser/parser.h"
#include "storage/host_pack.h"
#include "storage/internal_id.h"
#include "storage/storage_manager.h"
#include "storage/table_data.h"

namespace creekdb::main {

using catalog::property_id_t;
using catalog::table_id_t;
using storage::RowImage;
using storage::RowPtr;

namespace {

constexpr property_id_t ID_PROPERTY = storage::ID_COLUMN;

struct NotEligible {
    std::string why;
};

[[noreturn]] void refuse(const std::string& why) {
    throw NotEligible{why};
}

bool isInteger(TypeID id) {
    switch (id) {
#define GG_CASE(ID, T) case TypeID::ID:
        GG_FOR_EACH_INTEGER(GG_CASE)
#undef GG_CASE
        return true;
    default: return false;
    }
}

bool isFloat(TypeID id) {
    return id == TypeID::FLOAT || id == TypeID::DOUBLE;
}

bool isNumber(TypeID id) {
    return isInteger(id) || isFloat(id);
}

// Types a comparison on the CPU orders like the GPU does.
bool comparable(TypeID id) {
    return isNumber(id) || id == TypeID::BOOL || id == TypeID::STRING || id == TypeID::DATE || id == TypeID::TIMESTAMP;
}

std::string lowerName(std::string s) {
    std::transform(s.begin(), s.end(), s.begin(), [](unsigned char c) { return std::tolower(c); });
    return s;
}

std::string quoted(const std::string& name) {
    std::string out = "`";
    for (char c : name) {
        out += c == '`' ? std::string("``") : std::string(1, c);
    }
    return out + "`";
}

std::string valuesText(const std::vector<Value>& values) {
    if (values.size() == 1) {
        return values[0].toString();
    }
    std::string out = "(";
    for (size_t i = 0; i < values.size(); i++) {
        out += (i ? ", " : "") + values[i].toString();
    }
    return out + ")";
}

std::string columnsText(const catalog::TableEntry& entry, const std::vector<property_id_t>& columns) {
    std::string out;
    for (size_t i = 0; i < columns.size(); i++) {
        out += (i ? ", " : "") + entry.findProperty(columns[i])->name;
    }
    return entry.name + "(" + out + ")";
}

// ---------------------------------------------------------------- values

// A number as the C type of its logical type.
template<typename T>
T numberOf(const Value& v) {
    return v.get<T>();
}

template<typename T>
Value numberValue(const LogicalType& type, T x) {
    return Value::fixed(type, x);
}

// CAST between numbers as cast.cu does: integers checked against the target range, floats converted.
Value castNumber(const Value& v, const LogicalType& to) {
    const auto from = v.type();
    return dispatchNumeric(from.id(), [&]<typename F>() -> Value {
        if constexpr (std::is_void_v<F> || std::is_same_v<F, bool>) {
            throw InternalException("CPU write: cast from " + from.toString());
        } else {
            const F x = v.get<F>();
            return dispatchNumeric(to.id(), [&]<typename T>() -> Value {
                if constexpr (std::is_void_v<T> || std::is_same_v<T, bool>) {
                    throw InternalException("CPU write: cast to " + to.toString());
                } else if constexpr (std::is_floating_point_v<T>) {
                    return Value::fixed(to, static_cast<T>(x));
                } else if constexpr (std::is_floating_point_v<F>) {
                    throw InternalException("CPU write: cast from " + from.toString() + " to " + to.toString());
                } else {
                    bool fits;
                    if constexpr (std::is_signed_v<F> == std::is_signed_v<T>) {
                        fits = x >= std::numeric_limits<T>::min() && x <= std::numeric_limits<T>::max();
                    } else if constexpr (std::is_signed_v<F>) {
                        fits = x >= 0 && static_cast<std::make_unsigned_t<F>>(x) <= std::numeric_limits<T>::max();
                    } else {
                        fits = x <= static_cast<std::make_unsigned_t<T>>(std::numeric_limits<T>::max());
                    }
                    if (!fits) {
                        throw OverflowException("Value " + v.toString() + " is not within " + to.toString() + " range");
                    }
                    return Value::fixed(to, static_cast<T>(x));
                }
            });
        }
    });
}

bool castSupported(const LogicalType& from, const LogicalType& to) {
    if (from == to || from.id() == TypeID::ANY) {
        return true;
    }
    if (isInteger(from.id()) && isNumber(to.id())) {
        return true;
    }
    return from.id() == TypeID::FLOAT && to.id() == TypeID::DOUBLE;
}

enum ArithOp { ADD, SUB, MUL, DIV, MOD };

const char* arithSymbol(ArithOp op) {
    static const char* s[] = {"+", "-", "*", "/", "%"};
    return s[op];
}

// arithmetic.cu's semantics: integers checked for overflow in a wider type, division by zero an error;
// floats follow IEEE.
Value arithmetic(ArithOp op, const Value& a, const Value& b, const LogicalType& type) {
    return dispatchNumeric(type.id(), [&]<typename T>() -> Value {
        if constexpr (std::is_void_v<T> || std::is_same_v<T, bool>) {
            throw InternalException("CPU write: arithmetic on " + type.toString());
        } else {
            const T x = a.get<T>(), y = b.get<T>();
            if constexpr (std::is_floating_point_v<T>) {
                T r{};
                switch (op) {
                case ADD: r = x + y; break;
                case SUB: r = x - y; break;
                case MUL: r = x * y; break;
                case DIV: r = x / y; break;
                case MOD: r = static_cast<T>(std::fmod(static_cast<double>(x), static_cast<double>(y))); break;
                }
                return Value::fixed(type, r);
            } else {
                using Wide = std::conditional_t<std::is_signed_v<T>, __int128, unsigned __int128>;
                Wide r = 0;
                bool overflow = false;
                switch (op) {
                case ADD: r = static_cast<Wide>(x) + static_cast<Wide>(y); break;
                case SUB:
                    if constexpr (std::is_unsigned_v<T>) {
                        overflow = x < y;
                    }
                    r = static_cast<Wide>(x) - static_cast<Wide>(y);
                    break;
                case MUL: r = static_cast<Wide>(x) * static_cast<Wide>(y); break;
                case DIV:
                    if (y == 0) {
                        throw RuntimeException("Divide by zero.");
                    }
                    r = static_cast<Wide>(x) / static_cast<Wide>(y);
                    break;
                case MOD:
                    if (y == 0) {
                        throw RuntimeException("Modulo by zero.");
                    }
                    if constexpr (std::is_signed_v<T>) {
                        overflow = x == std::numeric_limits<T>::min() && y == -1;
                    }
                    if (!overflow) {
                        r = static_cast<Wide>(x) % static_cast<Wide>(y);
                    }
                    break;
                }
                if (overflow || r < static_cast<Wide>(std::numeric_limits<T>::min()) ||
                    r > static_cast<Wide>(std::numeric_limits<T>::max())) {
                    throw OverflowException("Value " + a.toString() + " " + arithSymbol(op) + " " + b.toString() +
                                            " is not within " + type.toString() + " range.");
                }
                return Value::fixed(type, static_cast<T>(r));
            }
        }
    });
}

Value negate(const Value& a, const LogicalType& type) {
    return dispatchNumeric(type.id(), [&]<typename T>() -> Value {
        if constexpr (std::is_void_v<T> || std::is_same_v<T, bool> || std::is_unsigned_v<T>) {
            throw InternalException("CPU write: negation of " + type.toString());
        } else {
            const T x = a.get<T>();
            if constexpr (std::is_integral_v<T>) {
                if (x == std::numeric_limits<T>::min()) {
                    throw OverflowException("Value " + a.toString() + " cannot be negated within " + type.toString() +
                                            " range.");
                }
            }
            return Value::fixed(type, static_cast<T>(-x));
        }
    });
}

// -1, 0, 1; nullopt when unordered (NaN).
std::optional<int> compare(const Value& a, const Value& b) {
    const auto id = a.type().id();
    if (id == TypeID::STRING) {
        const int c = a.str().compare(b.str());
        return c < 0 ? -1 : c > 0 ? 1 : 0;
    }
    if (id == TypeID::BOOL) {
        const int x = a.get<uint8_t>() != 0, y = b.get<uint8_t>() != 0;
        return x < y ? -1 : x > y ? 1 : 0;
    }
    if (id == TypeID::DATE) {
        const auto x = a.get<int32_t>(), y = b.get<int32_t>();
        return x < y ? -1 : x > y ? 1 : 0;
    }
    if (id == TypeID::TIMESTAMP) {
        const auto x = a.get<int64_t>(), y = b.get<int64_t>();
        return x < y ? -1 : x > y ? 1 : 0;
    }
    return dispatchNumeric(id, [&]<typename T>() -> std::optional<int> {
        if constexpr (std::is_void_v<T>) {
            throw InternalException("CPU write: comparison of " + a.type().toString());
        } else {
            const T x = a.get<T>(), y = b.get<T>();
            if (x < y) {
                return -1;
            }
            if (y < x) {
                return 1;
            }
            if (x == y) {
                return 0;
            }
            return std::nullopt;
        }
    });
}

// A value of a key type from a constant of a comparable type; nullopt when no key can equal it.
std::optional<Value> exactKey(const Value& v, const LogicalType& keyType) {
    if (v.isNull()) {
        return std::nullopt;
    }
    if (v.type() == keyType) {
        return v;
    }
    if (isInteger(v.type().id()) && isInteger(keyType.id())) {
        try {
            return castNumber(v, keyType);
        } catch (const OverflowException&) {
            return std::nullopt;
        }
    }
    throw InternalException("CPU write: key of type " + v.type().toString() + " for " + keyType.toString());
}

using Tri = std::optional<bool>;

Tri truth(const Value& v) {
    if (v.isNull()) {
        return std::nullopt;
    }
    return v.get<uint8_t>() != 0;
}

Value boolValue(Tri t) {
    return t ? Value(*t) : Value::null(TypeID::BOOL);
}

std::optional<ArithOp> arithOf(const std::string& name) {
    if (name == "+") {
        return ADD;
    }
    if (name == "-") {
        return SUB;
    }
    if (name == "*") {
        return MUL;
    }
    if (name == "/") {
        return DIV;
    }
    if (name == "%") {
        return MOD;
    }
    return std::nullopt;
}

// Whether the evaluator below handles `e`; `known` says which column names resolve.
bool supported(const Expr& e, const std::function<bool(const std::string&)>& known, std::string& why) {
    for (const auto& c : e.children) {
        if (!supported(*c, known, why)) {
            return false;
        }
    }
    switch (e.kind) {
    case ExprKind::LITERAL:
    case ExprKind::PARAMETER: return true;
    case ExprKind::COLUMN:
        if (!known(e.name)) {
            why = "column " + e.name;
            return false;
        }
        return true;
    case ExprKind::CAST:
        if (!castSupported(e.children[0]->type, e.type)) {
            why = "cast from " + e.children[0]->type.toString() + " to " + e.type.toString();
            return false;
        }
        return true;
    case ExprKind::AND:
    case ExprKind::OR:
    case ExprKind::XOR:
    case ExprKind::NOT:
    case ExprKind::IS_NULL:
    case ExprKind::IS_NOT_NULL: return true;
    case ExprKind::COMPARISON:
        if (!comparable(e.children[0]->type.id()) || e.children[0]->type != e.children[1]->type) {
            why = "comparison of " + e.children[0]->type.toString();
            return false;
        }
        return true;
    case ExprKind::FUNCTION: {
        const auto& name = e.function ? e.function->name : std::string();
        if (arithOf(name) && e.children.size() == 2 && isNumber(e.type.id()) && e.children[0]->type == e.type &&
            e.children[1]->type == e.type) {
            return true;
        }
        if (name == "NEGATE" && e.children.size() == 1 && e.children[0]->type == e.type &&
            (isFloat(e.type.id()) || (isInteger(e.type.id()) && e.type.id() != TypeID::UINT8 &&
                                         e.type.id() != TypeID::UINT16 && e.type.id() != TypeID::UINT32 &&
                                         e.type.id() != TypeID::UINT64))) {
            return true;
        }
        why = "function " + name;
        return false;
    }
    default: why = "expression " + e.toString(); return false;
    }
}

using Resolve = std::function<Value(const Expr& column)>;

Value evaluate(const Expr& e, const Parameters& parameters, const Resolve& resolve) {
    switch (e.kind) {
    case ExprKind::LITERAL: return e.value.isNull() ? Value::null(e.type) : e.value;
    case ExprKind::PARAMETER: {
        auto it = parameters.find(e.name);
        if (it == parameters.end()) {
            throw BinderException("Parameter " + e.name + " not found.");
        }
        if (it->second.isNull()) {
            return Value::null(e.type);
        }
        if (it->second.type() != e.type) {
            return castNumber(it->second, e.type);
        }
        return it->second;
    }
    case ExprKind::COLUMN: return resolve(e);
    case ExprKind::CAST: {
        auto v = evaluate(*e.children[0], parameters, resolve);
        if (v.isNull()) {
            return Value::null(e.type);
        }
        return v.type() == e.type ? v : castNumber(v, e.type);
    }
    case ExprKind::AND: {
        const Tri a = truth(evaluate(*e.children[0], parameters, resolve));
        if (a && !*a) {
            return Value(false);
        }
        const Tri b = truth(evaluate(*e.children[1], parameters, resolve));
        if (b && !*b) {
            return Value(false);
        }
        return a && b ? Value(true) : Value::null(TypeID::BOOL);
    }
    case ExprKind::OR: {
        const Tri a = truth(evaluate(*e.children[0], parameters, resolve));
        if (a && *a) {
            return Value(true);
        }
        const Tri b = truth(evaluate(*e.children[1], parameters, resolve));
        if (b && *b) {
            return Value(true);
        }
        return a && b ? Value(false) : Value::null(TypeID::BOOL);
    }
    case ExprKind::XOR: {
        const Tri a = truth(evaluate(*e.children[0], parameters, resolve));
        const Tri b = truth(evaluate(*e.children[1], parameters, resolve));
        return a && b ? Value(*a != *b) : Value::null(TypeID::BOOL);
    }
    case ExprKind::NOT: {
        const Tri a = truth(evaluate(*e.children[0], parameters, resolve));
        return a ? Value(!*a) : Value::null(TypeID::BOOL);
    }
    case ExprKind::IS_NULL: return Value(evaluate(*e.children[0], parameters, resolve).isNull());
    case ExprKind::IS_NOT_NULL: return Value(!evaluate(*e.children[0], parameters, resolve).isNull());
    case ExprKind::COMPARISON: {
        auto a = evaluate(*e.children[0], parameters, resolve);
        auto b = evaluate(*e.children[1], parameters, resolve);
        if (a.isNull() || b.isNull()) {
            return Value::null(TypeID::BOOL);
        }
        const auto c = compare(a, b);
        if (!c) {
            return Value(e.cmp == CmpOp::NE); // NaN: unordered, unequal
        }
        switch (e.cmp) {
        case CmpOp::EQ: return Value(*c == 0);
        case CmpOp::NE: return Value(*c != 0);
        case CmpOp::LT: return Value(*c < 0);
        case CmpOp::LE: return Value(*c <= 0);
        case CmpOp::GT: return Value(*c > 0);
        case CmpOp::GE: return Value(*c >= 0);
        }
        return Value::null(TypeID::BOOL);
    }
    case ExprKind::FUNCTION: {
        std::vector<Value> args;
        for (const auto& c : e.children) {
            args.push_back(evaluate(*c, parameters, resolve));
            if (args.back().isNull()) {
                return Value::null(e.type);
            }
        }
        if (auto op = arithOf(e.function->name)) {
            return arithmetic(*op, args[0], args[1], e.type);
        }
        return negate(args[0], e.type);
    }
    default: throw InternalException("CPU write: unsupported expression " + e.toString());
    }
}

// The sequence filling a property by default (SERIAL, DEFAULT nextval('s')), as Transaction::defaultSequence.
std::optional<catalog::sequence_id_t> defaultSequence(const catalog::Catalog& catalog, const catalog::TableEntry& entry,
    const catalog::PropertyDefinition& property) {
    if (property.serial) {
        return catalog.serialSequence(entry.id, property.id);
    }
    std::string lower;
    for (auto c : property.defaultExpression) {
        if (!std::isspace(static_cast<unsigned char>(c))) {
            lower += static_cast<char>(std::tolower(static_cast<unsigned char>(c)));
        }
    }
    if (lower.rfind("nextval(", 0) != 0 || lower.size() < 12 || lower.back() != ')') {
        return std::nullopt;
    }
    auto inner = lower.substr(8, lower.size() - 9);
    if (inner.size() < 2 || (inner.front() != '\'' && inner.front() != '"') || inner.back() != inner.front()) {
        return std::nullopt;
    }
    auto seq = catalog.findSequence(inner.substr(1, inner.size() - 2));
    if (!seq) {
        refuse("missing sequence");
    }
    return seq->id;
}

} // namespace

// ---------------------------------------------------------------- the plan

struct CpuWritePlan {
    struct Var {
        std::string id;
        table_id_t table = catalog::INVALID_TABLE_ID;
        std::shared_ptr<binder::NodeVariable> node;
    };
    struct Column {
        size_t var;
        property_id_t property; // ID_PROPERTY: the internal ID
    };
    struct Match {
        size_t var;
        ExprPtr key;
    };
    struct Check {
        catalog::ConstraintDefinition constraint;
        ExprPtr condition; // CHECK: over "_row.<property>"
    };
    std::vector<Var> vars;
    std::unordered_map<std::string, Column> columns;
    std::vector<Match> matches;
    std::vector<ExprPtr> filters;
    std::vector<binder::BoundUpdate> updates;
    std::vector<binder::ProjectionItem> returns;
    std::map<table_id_t, std::vector<storage::StoredColumn>> layouts;
    std::map<table_id_t, std::vector<Check>> constraints;
    size_t touched = 0;

    size_t varOf(const std::shared_ptr<binder::NodeVariable>& node) const {
        for (size_t i = 0; i < vars.size(); i++) {
            if (vars[i].id == node->id) {
                return i;
            }
        }
        throw InternalException("CPU write: unknown variable " + node->id);
    }
    size_t at(table_id_t table, property_id_t property) const {
        const auto& layout = layouts.at(table);
        for (size_t i = 0; i < layout.size(); i++) {
            if (layout[i].id == property) {
                return i;
            }
        }
        throw InternalException("CPU write: property " + std::to_string(property) + " is not stored");
    }
};

namespace {

using storage::StoredColumn;

class Planner {
public:
    Planner(const catalog::Catalog& catalog, const binder::BindOptions& options) : catalog_(catalog), options_(options) {}

    std::shared_ptr<CpuWritePlan> plan(const binder::BoundStatement& bound) {
        if (bound.type != binder::StatementType::QUERY || bound.readOnly || bound.asOfSystemTime) {
            refuse("not a write query");
        }
        const auto& q = static_cast<const binder::BoundQuery&>(bound);
        if (q.singles.size() != 1 || !q.subqueries.empty() || !q.ctes.empty() || !q.paths.empty() ||
            q.callBatchRows > 0 || q.singles[0].parts.size() != 1) {
            refuse("shape (union, subquery, WITH, path or CALL IN TRANSACTIONS)");
        }
        const auto& part = q.singles[0].parts[0];
        for (const auto& reading : part.reading) {
            const auto* match = std::get_if<binder::BoundMatch>(&reading);
            if (!match) {
                refuse("a reading clause other than MATCH");
            }
            planMatch(*match);
        }
        for (const auto& v : plan_->vars) {
            bool keyed = false;
            for (const auto& m : plan_->matches) {
                keyed |= plan_->vars[m.var].id == v.id;
            }
            if (!keyed) {
                refuse("node " + v.id + " is not found by its primary key");
            }
        }
        plan_->touched = plan_->matches.size();
        bool deleted = false;
        for (const auto& u : part.updates) {
            if (deleted) {
                refuse("an update after DELETE");
            }
            deleted = planUpdate(u);
            plan_->updates.push_back(u);
        }
        const auto& projection = part.projection;
        if (!projection.items.empty()) {
            if (deleted) {
                refuse("RETURN after DELETE");
            }
            if (!projection.isReturn || projection.distinct || projection.aggregating || projection.windowed ||
                !projection.orderBy.empty() || projection.skip || projection.limit || !projection.where.empty() ||
                projection.sequenced) {
                refuse("RETURN with DISTINCT, aggregation, ORDER BY, SKIP or LIMIT");
            }
            for (const auto& item : projection.items) {
                if (item.node || item.rel || !item.expr) {
                    refuse("RETURN of a whole node or rel");
                }
                need(*item.expr, true);
                plan_->returns.push_back(item);
            }
        }
        return plan_;
    }

    size_t touched() const { return plan_->touched; }

private:
    const catalog::Catalog& catalog_;
    const binder::BindOptions& options_;
    std::shared_ptr<CpuWritePlan> plan_ = std::make_shared<CpuWritePlan>();

    // The expression is one the evaluator handles over bound variables; `ids`: internal IDs may be read
    // (only after commit, when new nodes have their offsets).
    void need(const Expr& e, bool ids) {
        std::string why;
        auto known = [&](const std::string& name) {
            auto it = plan_->columns.find(name);
            return it != plan_->columns.end() && (ids || it->second.property != ID_PROPERTY);
        };
        if (!supported(e, known, why)) {
            refuse(why);
        }
    }

    bool constant(const Expr& e) {
        bool c = true;
        std::function<void(const Expr&)> walk = [&](const Expr& x) {
            c &= x.kind != ExprKind::COLUMN;
            for (const auto& ch : x.children) {
                walk(*ch);
            }
        };
        walk(e);
        return c;
    }

    void table(table_id_t id) {
        if (plan_->layouts.count(id)) {
            return;
        }
        const auto& entry = storage::entryOf(catalog_, id);
        if (entry.temporal.isTemporal() || entry.temporal.withoutOverlaps) {
            refuse("temporal table " + entry.name);
        }
        if (entry.isNode() && (entry.hasCompositeKey() || entry.primaryKey == catalog::INVALID_PROPERTY_ID)) {
            refuse("composite key of " + entry.name);
        }
        if (entry.isRel()) {
            if (entry.srcMultiplicity != catalog::Multiplicity::MANY ||
                entry.dstMultiplicity != catalog::Multiplicity::MANY) {
                refuse("rel multiplicity of " + entry.name);
            }
        }
        auto layout = storage::storedColumns(catalog_, id);
        for (const auto& c : layout) {
            if (!storage::hostPackable(c.type)) {
                refuse("column type " + c.type.toString() + " of " + entry.name);
            }
        }
        for (const auto& p : entry.properties) {
            if (p.defaultExpression.empty() || p.serial) {
                if (p.serial && p.type.id() != TypeID::INT64) {
                    refuse("SERIAL type");
                }
                continue;
            }
            if (defaultSequence(catalog_, entry, p)) {
                if (p.type.id() != TypeID::INT64) {
                    refuse("DEFAULT nextval of type " + p.type.toString());
                }
                continue;
            }
            if (p.defaultValue.isNull() ? lowerName(p.defaultExpression) != "null" : p.defaultValue.type() != p.type) {
                refuse("DEFAULT " + p.defaultExpression);
            }
        }
        plan_->layouts[id] = layout;
        auto& checks = plan_->constraints[id];
        for (const auto* c : catalog_.constraints()) {
            if (c->table != entry.id) {
                continue;
            }
            if (entry.isRel()) {
                refuse("constraint on rel table " + entry.name);
            }
            CpuWritePlan::Check check{*c, nullptr};
            if (c->kind == catalog::ConstraintKind::CHECK) {
                const std::string variable = c->variable.empty() ? "_" : c->variable;
                auto statements = parser::parse("CREATE CONSTRAINT c FOR (" + quoted(variable) + ":" + quoted(entry.name) +
                                                ") REQUIRE CHECK (" + c->expression + ")");
                const auto& statement = statements.at(0)->as<parser::CreateIndexStatement>();
                binder::Binder binder(catalog_, options_);
                std::vector<property_id_t> read;
                check.condition = binder.bindRowCondition(entry, c->variable, *statement.check, *statements[0], &read);
                std::string why;
                const std::string prefix = std::string(binder::Binder::ROW_PREFIX) + ".";
                auto known = [&](const std::string& name) {
                    return name.rfind(prefix, 0) == 0 && entry.findProperty(name.substr(prefix.size()));
                };
                if (!supported(*check.condition, known, why)) {
                    refuse("CHECK " + c->name + ": " + why);
                }
            }
            checks.push_back(std::move(check));
        }
    }

    size_t bindVar(const std::shared_ptr<binder::NodeVariable>& node) {
        for (size_t i = 0; i < plan_->vars.size(); i++) {
            if (plan_->vars[i].id == node->id) {
                return i;
            }
        }
        if (node->tables.size() != 1 || node->whole || node->label) {
            refuse("node " + node->id + " of several tables, or used whole");
        }
        const auto t = node->tables[0];
        if (!catalog_.findTable(t) || !catalog_.findTable(t)->isNode()) {
            refuse("node table");
        }
        table(t);
        plan_->vars.push_back({node->id, t, node});
        const size_t v = plan_->vars.size() - 1;
        plan_->columns[node->idColumn()] = {v, ID_PROPERTY};
        for (const auto& p : node->properties) {
            if (p.mixedTypes || p.perTable.size() != 1 || p.perTable[0] == catalog::INVALID_PROPERTY_ID) {
                refuse("property " + p.name);
            }
            plan_->columns[p.column] = {v, p.perTable[0]};
        }
        return v;
    }

    bool isKeyColumn(const Expr& e, size_t var) {
        const Expr* x = &e;
        if (x->kind == ExprKind::CAST && isInteger(x->type.id()) && isInteger(x->children[0]->type.id())) {
            x = x->children[0].get();
        }
        if (x->kind != ExprKind::COLUMN) {
            return false;
        }
        auto it = plan_->columns.find(x->name);
        if (it == plan_->columns.end() || it->second.var != var) {
            return false;
        }
        const auto& entry = catalog_.getTable(plan_->vars[var].table);
        return it->second.property == entry.primaryKey;
    }

    void planMatch(const binder::BoundMatch& m) {
        if (m.optional || m.systemRange || !m.graph.rels.empty()) {
            refuse("OPTIONAL MATCH, FOR SYSTEM TIME or a rel pattern");
        }
        std::vector<size_t> vars;
        for (const auto& n : m.graph.nodes) {
            vars.push_back(bindVar(n));
        }
        for (const auto& p : m.predicates) {
            bool key = false;
            if (p->kind == ExprKind::COMPARISON && p->cmp == CmpOp::EQ) {
                for (auto v : vars) {
                    bool keyed = false;
                    for (const auto& k : plan_->matches) {
                        keyed |= k.var == v;
                    }
                    if (keyed) {
                        continue;
                    }
                    for (int side = 0; side < 2 && !key; side++) {
                        const auto& col = *p->children[side];
                        const auto& other = p->children[1 - side];
                        if (isKeyColumn(col, v) && constant(*other)) {
                            need(*other, false);
                            const auto keyType = catalog_.getTable(plan_->vars[v].table).primaryKeyProperty().type;
                            if (other->type != keyType && !(isInteger(other->type.id()) && isInteger(keyType.id()))) {
                                refuse("key comparison of " + other->type.toString());
                            }
                            plan_->matches.push_back({v, other});
                            key = true;
                        }
                    }
                    if (key) {
                        break;
                    }
                }
            }
            if (!key) {
                need(*p, false);
                plan_->filters.push_back(p);
            }
        }
    }

    void planSet(const binder::BoundSet& set) {
        if (set.portion) {
            refuse("FOR PORTION OF");
        }
        for (const auto& item : set.items) {
            if (!item.node || item.rel) {
                refuse("SET of a rel property");
            }
            const auto v = plan_->varOf(item.node);
            if (item.perTable.size() != 1 || item.perTable[0] == catalog::INVALID_PROPERTY_ID) {
                refuse("SET of a property the table lacks");
            }
            need(*item.value, false);
            if (item.value->type != catalog_.getTable(plan_->vars[v].table).findProperty(item.perTable[0])->type &&
                item.value->type.id() != TypeID::ANY) {
                refuse("SET value of type " + item.value->type.toString());
            }
            plan_->columns[item.column] = {v, item.perTable[0]};
        }
    }

    void planCreateNode(const binder::BoundCreateNode& n) {
        for (const auto& [pid, e] : n.properties) {
            need(*e, false);
        }
        if (plan_->vars[bindVar(n.var)].table != n.table) {
            refuse("CREATE table");
        }
        plan_->touched++;
    }

    // True for DELETE (it must come last).
    bool planUpdate(const binder::BoundUpdate& u) {
        if (const auto* c = std::get_if<binder::BoundCreate>(&u)) {
            for (const auto& n : c->nodes) {
                planCreateNode(n);
            }
            for (const auto& r : c->rels) {
                if (r.connections.size() != 1 || !r.src || !r.dst) {
                    refuse("CREATE of a rel over several FROM-TO pairs");
                }
                table(r.connections[0]);
                plan_->varOf(r.src);
                plan_->varOf(r.dst);
                for (const auto& [pid, e] : r.properties) {
                    need(*e, false);
                }
                plan_->touched++;
            }
            return false;
        }
        if (const auto* s = std::get_if<binder::BoundSet>(&u)) {
            planSet(*s);
            return false;
        }
        if (const auto* d = std::get_if<binder::BoundDelete>(&u)) {
            if (!d->rels.empty() || d->portion) {
                refuse("DELETE of rels or FOR PORTION OF");
            }
            for (const auto& n : d->nodes) {
                const auto v = plan_->varOf(n);
                if (!catalog_.relTablesReferencing(plan_->vars[v].table).empty()) {
                    refuse("DELETE of nodes a rel table references");
                }
            }
            return true;
        }
        if (const auto* m = std::get_if<binder::BoundMerge>(&u)) {
            if (m->rel || m->pattern || !m->node.var) {
                refuse("MERGE of a pattern or rel");
            }
            const auto& entry = catalog_.getTable(m->node.table);
            if (m->node.properties.size() != 1 || m->node.properties[0].first != entry.primaryKey) {
                refuse("MERGE on properties other than the primary key");
            }
            planCreateNode(m->node);
            planSet(m->onCreate);
            planSet(m->onMatch);
            return false;
        }
        refuse("FOREACH");
    }
};

// ---------------------------------------------------------------- execution

class Executor {
public:
    Executor(const CpuWritePlan& plan, storage::CpuTransaction& txn, const Parameters& parameters)
        : plan_(plan), txn_(txn), parameters_(parameters), catalog_(txn.catalog()), slots_(plan.vars.size()) {}

    std::unique_ptr<QueryResultImpl> run() {
        const bool row = matchAll();
        if (row) {
            for (const auto& u : plan_.updates) {
                apply(u);
            }
        }
        // RETURN before the commit (review 3, A-W1): a statement whose RETURN fails (division by zero, an
        // overflow, a cast out of range) writes nothing, as on the GPU path, where the projection runs inside
        // the statement and the constraints (I4) are checked after it. Nothing that can fail comes after the
        // commit: only the internal IDs of new nodes are read again, once their offsets are final.
        std::vector<std::vector<Value>> columns(plan_.returns.size());
        if (row) {
            for (size_t i = 0; i < plan_.returns.size(); i++) {
                columns[i].push_back(eval(*plan_.returns[i].expr));
            }
            checkConstraints();
        }
        txn_.commit();
        auto result = std::make_unique<QueryResultImpl>();
        if (plan_.returns.empty()) {
            return result;
        }
        for (size_t i = 0; i < plan_.returns.size(); i++) {
            const auto& item = plan_.returns[i];
            result->names.push_back(item.alias);
            result->types.push_back(item.expr->type);
            if (row && readsInternalId(*item.expr)) {
                columns[i][0] = eval(*item.expr);
            }
        }
        result->setHostColumns(std::move(columns));
        return result;
    }

private:
    struct Slot {
        bool bound = false;
        table_id_t table = catalog::INVALID_TABLE_ID;
        uint64_t offset = 0;
    };
    struct Touch {
        bool inserted = false;
        std::set<property_id_t> columns;
    };

    const CpuWritePlan& plan_;
    storage::CpuTransaction& txn_;
    const Parameters& parameters_;
    const catalog::Catalog& catalog_;
    std::vector<Slot> slots_;
    std::map<std::pair<table_id_t, uint64_t>, RowPtr> rows_; // current values of the rows the statement holds
    std::map<table_id_t, std::map<uint64_t, Touch>> touched_;

    Value columnValue(const Expr& column) {
        auto it = plan_.columns.find(column.name);
        if (it == plan_.columns.end()) {
            throw InternalException("CPU write: column " + column.name);
        }
        const auto& slot = slots_[it->second.var];
        if (!slot.bound) {
            return Value::null(column.type);
        }
        if (it->second.property == ID_PROPERTY) {
            return Value::fixed(LogicalType(TypeID::INTERNAL_ID),
                storage::makeInternalId(slot.table, txn_.active() ? slot.offset : txn_.finalOffset(slot.table, slot.offset)));
        }
        const auto& row = rows_.at({slot.table, slot.offset});
        return (*row)[plan_.at(slot.table, it->second.property)];
    }

    Value eval(const Expr& e) {
        return evaluate(e, parameters_, [&](const Expr& c) { return columnValue(c); });
    }

    // The expression reads the internal ID of a node (provisional for a new node until the commit).
    bool readsInternalId(const Expr& e) const {
        if (e.kind == ExprKind::COLUMN) {
            auto it = plan_.columns.find(e.name);
            return it != plan_.columns.end() && it->second.property == ID_PROPERTY;
        }
        for (const auto& c : e.children) {
            if (readsInternalId(*c)) {
                return true;
            }
        }
        return false;
    }

    // Every MATCH node by its key, then the other conditions; false: no row (nothing is written).
    bool matchAll() {
        std::map<table_id_t, std::vector<size_t>> byTable;
        for (const auto& m : plan_.matches) {
            const auto& var = plan_.vars[m.var];
            const auto keyType = catalog_.getTable(var.table).primaryKeyProperty().type;
            auto key = exactKey(eval(*m.key), keyType);
            if (!key) {
                return false;
            }
            auto offset = txn_.lookupKey(var.table, *key);
            if (!offset) {
                return false;
            }
            slots_[m.var] = {true, var.table, *offset};
            byTable[var.table].push_back(m.var);
        }
        for (const auto& [table, vars] : byTable) {
            std::vector<uint64_t> offsets;
            for (auto v : vars) {
                offsets.push_back(slots_[v].offset);
            }
            auto rows = txn_.readRows(table, offsets);
            for (size_t i = 0; i < vars.size(); i++) {
                if (!rows[i]) {
                    return false;
                }
                rows_[{table, offsets[i]}] = rows[i];
            }
        }
        for (const auto& f : plan_.filters) {
            auto t = truth(eval(*f));
            if (!t || !*t) {
                return false;
            }
        }
        return true;
    }

    RowImage defaults(table_id_t table) {
        const auto& layout = plan_.layouts.at(table);
        const auto& entry = storage::entryOf(catalog_, table);
        RowImage row;
        row.reserve(layout.size());
        for (const auto& c : layout) {
            const auto* p = entry.findProperty(c.id);
            row.push_back(p && !p->defaultValue.isNull() ? p->defaultValue : Value::null(c.type));
        }
        return row;
    }

    // Sequence defaults of the properties not given.
    void drawSequences(table_id_t table, RowImage& row, const std::set<property_id_t>& given) {
        const auto& entry = storage::entryOf(catalog_, table);
        for (const auto& p : entry.properties) {
            if (given.count(p.id)) {
                continue;
            }
            if (auto seq = defaultSequence(catalog_, entry, p)) {
                const auto* def = catalog_.findSequence(*seq);
                std::vector<int64_t> values;
                const auto first = txn_.manager().sequenceNext(*seq, *def, 1, values);
                row[plan_.at(table, p.id)] = Value(values.empty() ? first : values[0]);
                txn_.noteSequence(*seq);
            }
        }
    }

    Value conform(Value v, const LogicalType& type) {
        if (v.isNull()) {
            return Value::null(type);
        }
        if (v.type() != type) {
            return castNumber(v, type);
        }
        return v;
    }

    void createNode(const binder::BoundCreateNode& n) {
        const auto table = n.table;
        const auto& entry = catalog_.getTable(table);
        auto row = defaults(table);
        std::set<property_id_t> given;
        for (const auto& [pid, e] : n.properties) {
            row[plan_.at(table, pid)] = conform(eval(*e), entry.findProperty(pid)->type);
            given.insert(pid);
        }
        drawSequences(table, row, given);
        const auto& key = row[plan_.at(table, entry.primaryKey)];
        if (key.isNull()) {
            throw RuntimeException("Found NULL, which violates the non-null constraint of the primary key column.");
        }
        if (txn_.lookupKey(table, key)) {
            throw RuntimeException("Found duplicated primary key value " + key.toString() +
                                   ", which violates the uniqueness constraint of the primary key column.");
        }
        auto ptr = std::make_shared<RowImage>(row);
        const auto offset = txn_.insert(table, std::move(row));
        const auto v = plan_.varOf(n.var);
        slots_[v] = {true, table, offset};
        rows_[{table, offset}] = std::move(ptr);
        touched_[table][offset].inserted = true;
    }

    void createRel(const binder::BoundCreateRel& r) {
        const auto conn = r.connections[0];
        const auto& entry = storage::entryOf(catalog_, conn);
        const auto& src = slots_[plan_.varOf(r.src)];
        const auto& dst = slots_[plan_.varOf(r.dst)];
        const auto* pair = entry.findConnection(conn);
        if (!src.bound || !dst.bound || src.table != pair->src || dst.table != pair->dst) {
            throw RuntimeException("Cannot insert a rel with a NULL endpoint into " + entry.name + ".");
        }
        auto row = defaults(conn);
        row[0] = Value::fixed(LogicalType(TypeID::INTERNAL_ID), storage::makeInternalId(src.table, src.offset));
        row[1] = Value::fixed(LogicalType(TypeID::INTERNAL_ID), storage::makeInternalId(dst.table, dst.offset));
        std::set<property_id_t> given;
        for (const auto& [pid, e] : r.properties) {
            row[plan_.at(conn, pid)] = conform(eval(*e), entry.findProperty(pid)->type);
            given.insert(pid);
        }
        drawSequences(conn, row, given);
        txn_.insert(conn, std::move(row));
    }

    void set(const binder::BoundSet& s) {
        // In order (S30): an item reads what the items before it wrote, so SET a.x = a.x + 1, a.x = a.x * 2 does
        // both, and SET a.x = a.y, a.y = a.x leaves both with the old a.y.
        for (size_t i = 0; i < s.items.size(); i++) {
            const auto& item = s.items[i];
            const auto& slot = slots_[plan_.varOf(item.node)];
            if (!slot.bound) {
                continue;
            }
            const Value value = eval(*item.value);
            const auto& entry = catalog_.getTable(slot.table);
            const auto pid = item.perTable[0];
            const auto* def = entry.findProperty(pid);
            if (entry.isPrimaryKeyColumn(pid)) {
                throw RuntimeException("Cannot set property " + def->name + " in table " + entry.name +
                                       " because it is used as primary key.");
            }
            auto& current = rows_.at({slot.table, slot.offset});
            auto row = std::make_shared<RowImage>(*current);
            (*row)[plan_.at(slot.table, pid)] = conform(value, def->type);
            txn_.update(slot.table, slot.offset, *row);
            current = row;
            touched_[slot.table][slot.offset].columns.insert(pid);
        }
    }

    void apply(const binder::BoundUpdate& u) {
        if (const auto* c = std::get_if<binder::BoundCreate>(&u)) {
            for (const auto& n : c->nodes) {
                createNode(n);
            }
            for (const auto& r : c->rels) {
                createRel(r);
            }
        } else if (const auto* s = std::get_if<binder::BoundSet>(&u)) {
            set(*s);
        } else if (const auto* d = std::get_if<binder::BoundDelete>(&u)) {
            for (const auto& n : d->nodes) {
                auto& slot = slots_[plan_.varOf(n)];
                if (!slot.bound) {
                    continue;
                }
                txn_.remove(slot.table, slot.offset);
                touched_[slot.table].erase(slot.offset);
                slot.bound = false;
            }
        } else if (const auto* m = std::get_if<binder::BoundMerge>(&u)) {
            const auto table = m->node.table;
            const auto keyType = catalog_.getTable(table).primaryKeyProperty().type;
            const auto key = conform(eval(*m->node.properties[0].second), keyType);
            std::optional<uint64_t> offset;
            if (!key.isNull()) {
                offset = txn_.lookupKey(table, key);
            }
            if (offset) {
                const auto v = plan_.varOf(m->node.var);
                slots_[v] = {true, table, *offset};
                if (!rows_.count({table, *offset})) {
                    auto rows = txn_.readRows(table, {*offset});
                    rows_[{table, *offset}] = rows[0];
                }
                set(m->onMatch);
            } else {
                createNode(m->node);
                set(m->onCreate);
            }
        }
    }

    // I4: the rows the statement inserted, or set a constraint's column of, at its end.
    void checkConstraints() {
        for (const auto& [table, rows] : touched_) {
            auto checks = plan_.constraints.find(table);
            if (checks == plan_.constraints.end() || checks->second.empty()) {
                continue;
            }
            const auto& entry = storage::entryOf(catalog_, table);
            for (const auto& check : checks->second) {
                const auto& c = check.constraint;
                for (const auto& [offset, touch] : rows) {
                    bool watched = touch.inserted;
                    for (auto p : c.properties) {
                        watched |= touch.columns.count(p) > 0;
                    }
                    if (!watched) {
                        continue;
                    }
                    const auto& row = *rows_.at({table, offset});
                    switch (c.kind) {
                    case catalog::ConstraintKind::NOT_NULL:
                        if (row[plan_.at(table, c.properties.at(0))].isNull()) {
                            throw RuntimeException("Found NULL in " + entry.name + "." +
                                                   entry.findProperty(c.properties.at(0))->name +
                                                   ", which violates the NOT NULL constraint " + c.name + ".");
                        }
                        break;
                    case catalog::ConstraintKind::UNIQUE: {
                        std::vector<Value> values;
                        bool null = false;
                        for (auto p : c.properties) {
                            values.push_back(row[plan_.at(table, p)]);
                            null |= values.back().isNull();
                        }
                        if (!null && txn_.lookupUnique(table, c, values, offset)) {
                            throw RuntimeException("Found duplicated value " + valuesText(values) + " of " +
                                                   columnsText(entry, c.properties) +
                                                   ", which violates the uniqueness constraint " + c.name + ".");
                        }
                        break;
                    }
                    case catalog::ConstraintKind::CHECK: {
                        const std::string prefix = std::string(binder::Binder::ROW_PREFIX) + ".";
                        auto value = evaluate(*check.condition, parameters_, [&](const Expr& column) {
                            const auto* p = entry.findProperty(column.name.substr(prefix.size()));
                            return row[plan_.at(table, p->id)];
                        });
                        auto t = truth(value);
                        if (t && !*t) {
                            throw RuntimeException("A row of " + entry.name + " violates the CHECK constraint " + c.name +
                                                   ": " + c.expression + ".");
                        }
                        break;
                    }
                    }
                }
            }
        }
    }
};

} // namespace

std::shared_ptr<const CpuWritePlan> planCpuWrite(const binder::BoundStatement& bound, const catalog::Catalog& catalog,
    const binder::BindOptions& options, int64_t threshold) {
    if (threshold <= 0) {
        return nullptr;
    }
    try {
        Planner planner(catalog, options);
        auto plan = planner.plan(bound);
        if (static_cast<int64_t>(plan->touched) >= threshold) {
            CREEKDB_LOG(Debug, "cpuwrite", "GPU path: " + std::to_string(plan->touched) + " rows, threshold " +
                                            std::to_string(threshold));
            return nullptr;
        }
        return plan;
    } catch (const NotEligible& e) {
        CREEKDB_LOG(Debug, "cpuwrite", "GPU path: " + e.why);
        return nullptr;
    }
}

std::unique_ptr<QueryResultImpl> runCpuWrite(const CpuWritePlan& plan, storage::CpuTransaction& txn,
    const Parameters& parameters) {
    Executor executor(plan, txn, parameters);
    return executor.run();
}

} // namespace creekdb::main
