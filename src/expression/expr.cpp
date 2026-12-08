#include "expression/expr.h"

#include <algorithm>
#include <set>

#include "expression/function_registry.h"
#include "creekdb/exception.h"

namespace creekdb {

const char* cmpOpSymbol(CmpOp op) {
    switch (op) {
    case CmpOp::EQ: return "=";
    case CmpOp::NE: return "<>";
    case CmpOp::LT: return "<";
    case CmpOp::LE: return "<=";
    case CmpOp::GT: return ">";
    case CmpOp::GE: return ">=";
    }
    return "?";
}

// ---------------------------------------------------------------------------------------------
// Printing

static bool isOperatorName(const std::string& name) {
    static const std::set<std::string> ops{"+", "-", "*", "/", "%", "^", "&", "|", "<<", ">>"};
    return ops.count(name) > 0;
}

static std::string literalText(const Value& v) {
    if (v.isNull()) {
        return "NULL";
    }
    switch (v.type().id()) {
    case TypeID::STRING: return "'" + v.str() + "'";
    default: return v.toString();
    }
}

std::string Expr::toString() const {
    auto child = [&](size_t i) { return children[i]->toString(); };
    switch (kind) {
    case ExprKind::LITERAL: return literalText(value);
    case ExprKind::COLUMN: return name.empty() ? "#" + std::to_string(index) : name;
    case ExprKind::PARAMETER: return "$" + name;
    case ExprKind::LAMBDA_VAR: return name.empty() ? "_v" + std::to_string(index) : name;
    case ExprKind::FUNCTION: {
        const auto& fname = function->name;
        if (isOperatorName(fname) && children.size() == 2) {
            return "(" + child(0) + " " + fname + " " + child(1) + ")";
        }
        if (fname == "NEGATE" && children.size() == 1) {
            return "-" + child(0);
        }
        if (fname == "FACTORIAL" && children.size() == 1) {
            return child(0) + "!";
        }
        std::string s = fname + "(";
        for (size_t i = 0; i < children.size(); i++) {
            s += (i ? ", " : "") + child(i);
        }
        return s + ")";
    }
    case ExprKind::CAST: return "CAST(" + child(0) + " AS " + type.toString() + ")";
    case ExprKind::CASE: {
        std::string s = "CASE";
        for (size_t i = 0; i + 1 < children.size(); i += 2) {
            s += " WHEN " + child(i) + " THEN " + child(i + 1);
        }
        return s + " ELSE " + children.back()->toString() + " END";
    }
    case ExprKind::AND: return "(" + child(0) + " AND " + child(1) + ")";
    case ExprKind::OR: return "(" + child(0) + " OR " + child(1) + ")";
    case ExprKind::XOR: return "(" + child(0) + " XOR " + child(1) + ")";
    case ExprKind::NOT: return "NOT " + child(0);
    case ExprKind::COMPARISON: return "(" + child(0) + " " + cmpOpSymbol(cmp) + " " + child(1) + ")";
    case ExprKind::IS_NULL: return child(0) + " IS NULL";
    case ExprKind::IS_NOT_NULL: return child(0) + " IS NOT NULL";
    case ExprKind::LIST: {
        std::string s = "[";
        for (size_t i = 0; i < children.size(); i++) {
            s += (i ? ", " : "") + child(i);
        }
        return s + "]";
    }
    case ExprKind::STRUCT: {
        std::string s = "{";
        for (size_t i = 0; i < children.size(); i++) {
            s += (i ? ", " : "") + type.fields()[i].name + ": " + child(i);
        }
        return s + "}";
    }
    case ExprKind::FIELD: {
        const auto& parent = children[0]->type;
        std::string fieldName;
        if (parent.id() == TypeID::STRUCT || parent.id() == TypeID::NODE ||
            parent.id() == TypeID::REL || parent.id() == TypeID::PATH) {
            fieldName = parent.fields()[index].name;
        } else {
            fieldName = "#" + std::to_string(index);
        }
        return child(0) + "." + fieldName;
    }
    case ExprKind::LAMBDA: {
        std::string s;
        for (size_t i = 0; i < lambdaVars.size(); i++) {
            s += (i ? ", " : "") + std::string("_v") + std::to_string(lambdaVars[i]);
        }
        return (lambdaVars.size() == 1 ? s : "(" + s + ")") + " -> " + child(0);
    }
    case ExprKind::AGGREGATE: {
        std::string s = aggregate->name + "(" + (distinct ? "DISTINCT " : "");
        if (children.empty() && aggregate->name == "COUNT_STAR") {
            return "COUNT(*)";
        }
        for (size_t i = 0; i < children.size(); i++) {
            s += (i ? ", " : "") + child(i);
        }
        return s + ")";
    }
    case ExprKind::SUBQUERY: return "subquery#" + std::to_string(index);
    case ExprKind::WINDOW: {
        const auto& w = *window;
        std::string s = (w.func == WindowFunc::AGGREGATE && aggregate && aggregate->name == "COUNT_STAR" ? "COUNT" : w.name) + "(";
        if (w.func == WindowFunc::AGGREGATE && aggregate && aggregate->name == "COUNT_STAR") {
            s += "*";
        }
        size_t next = 0;
        for (uint32_t i = 0; i < w.numArgs; i++, next++) {
            s += (i ? ", " : "") + child(next);
        }
        s += ") OVER (";
        if (w.numPartition > 0) {
            s += "PARTITION BY ";
            for (uint32_t i = 0; i < w.numPartition; i++, next++) {
                s += (i ? ", " : "") + child(next);
            }
        }
        if (w.numOrder > 0) {
            s += std::string(w.numPartition > 0 ? " " : "") + "ORDER BY ";
            for (uint32_t i = 0; i < w.numOrder; i++, next++) {
                s += (i ? ", " : "") + child(next) + (w.ascending[i] ? "" : " DESC");
                if (!w.nullsLargest[i]) {
                    s += w.ascending[i] ? " NULLS FIRST" : " NULLS LAST";
                }
            }
        }
        if (w.hasRangeKey) {
            next++;
        }
        auto bound = [&](FrameBoundKind k, bool hasOffset) -> std::string {
            switch (k) {
            case FrameBoundKind::UNBOUNDED_PRECEDING: return "UNBOUNDED PRECEDING";
            case FrameBoundKind::UNBOUNDED_FOLLOWING: return "UNBOUNDED FOLLOWING";
            case FrameBoundKind::CURRENT_ROW: return "CURRENT ROW";
            default: break;
            }
            return (hasOffset ? child(next++) : std::string("?")) +
                   (k == FrameBoundKind::PRECEDING ? " PRECEDING" : " FOLLOWING");
        };
        s += std::string(w.numPartition + w.numOrder > 0 ? " " : "") + (w.groupsFrame ? "GROUPS" : w.rangeFrame ? "RANGE" : "ROWS") + " BETWEEN ";
        s += bound(w.start, w.hasStartOffset);
        s += " AND ";
        s += bound(w.end, w.hasEndOffset);
        return s + ")";
    }
    }
    return "?";
}

static void freeLambdaVars(const Expr& e, std::set<uint32_t>& bound, bool& hasFree) {
    if (e.kind == ExprKind::LAMBDA_VAR && !bound.count(e.index)) {
        hasFree = true;
    }
    if (e.kind == ExprKind::LAMBDA) {
        auto inner = bound;
        inner.insert(e.lambdaVars.begin(), e.lambdaVars.end());
        freeLambdaVars(*e.children[0], inner, hasFree);
        return;
    }
    for (const auto& c : e.children) {
        freeLambdaVars(*c, bound, hasFree);
    }
}

static bool constantNodes(const Expr& e) {
    switch (e.kind) {
    case ExprKind::COLUMN:
    case ExprKind::PARAMETER:
    case ExprKind::AGGREGATE:
    case ExprKind::WINDOW:
    case ExprKind::SUBQUERY: return false;
    case ExprKind::FUNCTION:
        if (e.function->flags & FN_VOLATILE) {
            return false;
        }
        break;
    default: break;
    }
    return std::all_of(e.children.begin(), e.children.end(),
        [](const ExprPtr& c) { return constantNodes(*c); });
}

bool Expr::isConstant() const {
    if (kind == ExprKind::LAMBDA) {
        return false;
    }
    if (!constantNodes(*this)) {
        return false;
    }
    std::set<uint32_t> bound;
    bool hasFree = false;
    freeLambdaVars(*this, bound, hasFree);
    return !hasFree;
}

bool Expr::mayThrow() const {
    if (kind == ExprKind::FUNCTION && (function->flags & FN_MAY_THROW)) {
        return true;
    }
    if (kind == ExprKind::CAST || kind == ExprKind::WINDOW) {
        return true;
    }
    return std::any_of(children.begin(), children.end(),
        [](const ExprPtr& c) { return c->mayThrow(); });
}

void visit(const ExprPtr& e, const std::function<void(const ExprPtr&)>& f) {
    f(e);
    for (const auto& c : e->children) {
        visit(c, f);
    }
}

ExprPtr rewrite(const ExprPtr& e, const std::function<ExprPtr(const ExprPtr&)>& f) {
    std::vector<ExprPtr> children;
    bool changed = false;
    for (const auto& c : e->children) {
        children.push_back(rewrite(c, f));
        changed |= children.back() != c;
    }
    if (!changed) {
        return f(e);
    }
    auto copy = std::make_shared<Expr>(*e);
    copy->children = std::move(children);
    return f(copy);
}

// ---------------------------------------------------------------------------------------------
// Type rules

static bool isStructLike(TypeID id) {
    return id == TypeID::STRUCT || id == TypeID::NODE || id == TypeID::REL || id == TypeID::PATH;
}

static const std::vector<TypeID>& numericTypes() {
    static const std::vector<TypeID> types{TypeID::INT8, TypeID::INT16, TypeID::INT32,
        TypeID::INT64, TypeID::INT128, TypeID::UINT8, TypeID::UINT16, TypeID::UINT32,
        TypeID::UINT64, TypeID::UINT128, TypeID::FLOAT, TypeID::DOUBLE};
    return types;
}

static bool isTimestampId(TypeID id) {
    return id == TypeID::TIMESTAMP || id == TypeID::TIMESTAMP_SEC || id == TypeID::TIMESTAMP_MS ||
           id == TypeID::TIMESTAMP_NS || id == TypeID::TIMESTAMP_TZ;
}

LogicalType commonType(const LogicalType& a, const LogicalType& b) {
    if (a == b) {
        return a;
    }
    if (a.id() == TypeID::ANY) {
        return b;
    }
    if (b.id() == TypeID::ANY) {
        return a;
    }
    auto fail = [&]() -> LogicalType {
        throw BinderException("Cannot find a common type for " + a.toString() + " and " +
                              b.toString() + ".");
    };
    if ((a.id() == TypeID::JSON && b.id() == TypeID::STRING) ||
        (a.id() == TypeID::STRING && b.id() == TypeID::JSON)) {
        return LogicalType(TypeID::STRING); // not every text is a JSON document
    }
    if (a.isNumeric() && b.isNumeric()) {
        if (a.id() == TypeID::DECIMAL || b.id() == TypeID::DECIMAL) {
            const auto& other = a.id() == TypeID::DECIMAL ? b : a;
            if (other.id() == TypeID::FLOAT || other.id() == TypeID::DOUBLE) {
                return LogicalType(TypeID::DOUBLE);
            }
            // Integers take part as DECIMAL(digits, 0).
            auto asDecimal = [](const LogicalType& t) {
                if (t.id() == TypeID::DECIMAL) {
                    return t;
                }
                static const std::pair<TypeID, uint8_t> digits[] = {{TypeID::INT8, 3},
                    {TypeID::UINT8, 3}, {TypeID::INT16, 5}, {TypeID::UINT16, 5},
                    {TypeID::INT32, 10}, {TypeID::UINT32, 10}, {TypeID::INT64, 19},
                    {TypeID::UINT64, 20}, {TypeID::INT128, 38}, {TypeID::UINT128, 38}};
                for (const auto& [id, d] : digits) {
                    if (t.id() == id) {
                        return LogicalType::decimal(d, 0);
                    }
                }
                return LogicalType::decimal(38, 0);
            };
            const auto da = asDecimal(a);
            const auto db = asDecimal(b);
            const int scale = std::max(da.scale(), db.scale());
            const int intDigits = std::max(da.precision() - da.scale(), db.precision() - db.scale());
            const int precision = std::min(38, intDigits + scale);
            return LogicalType::decimal(static_cast<uint8_t>(precision),
                static_cast<uint8_t>(std::min(scale, precision)));
        }
        int best = -1;
        TypeID bestId = TypeID::ANY;
        for (auto t : numericTypes()) {
            const int ca = implicitCastCost(a, t);
            const int cb = implicitCastCost(b, t);
            if (ca < 0 || cb < 0) {
                continue;
            }
            if (best < 0 || ca + cb < best) {
                best = ca + cb;
                bestId = t;
            }
        }
        if (best < 0) {
            fail();
        }
        return LogicalType(bestId);
    }
    // DATE and timestamps of any unit meet at TIMESTAMP (microseconds).
    if ((isTimestampId(a.id()) || a.id() == TypeID::DATE) &&
        (isTimestampId(b.id()) || b.id() == TypeID::DATE)) {
        return LogicalType(TypeID::TIMESTAMP);
    }
    const bool aList = a.id() == TypeID::LIST || a.id() == TypeID::ARRAY;
    const bool bList = b.id() == TypeID::LIST || b.id() == TypeID::ARRAY;
    if (aList && bList) {
        auto child = commonType(a.childType(), b.childType());
        if (a.id() == TypeID::ARRAY && b.id() == TypeID::ARRAY && a.arraySize() == b.arraySize()) {
            return LogicalType::array(child, a.arraySize());
        }
        return LogicalType::list(child);
    }
    if (a.id() == TypeID::MAP && b.id() == TypeID::MAP) {
        const auto& ea = a.childType().fields();
        const auto& eb = b.childType().fields();
        return LogicalType::map(commonType(*ea[0].type, *eb[0].type),
            commonType(*ea[1].type, *eb[1].type));
    }
    if (a.id() == TypeID::STRUCT && b.id() == TypeID::STRUCT &&
        a.fields().size() == b.fields().size()) {
        std::vector<StructField> fields;
        for (size_t i = 0; i < a.fields().size(); i++) {
            if (upperCase(a.fields()[i].name) != upperCase(b.fields()[i].name)) {
                fail();
            }
            fields.emplace_back(a.fields()[i].name,
                commonType(*a.fields()[i].type, *b.fields()[i].type));
        }
        return LogicalType::structOf(std::move(fields));
    }
    return fail();
}

bool castRenamesFields(const LogicalType& from, const LogicalType& to) {
    if (from.id() != TypeID::STRUCT || to.id() != TypeID::STRUCT || from.fields().size() != to.fields().size()) {
        return false;
    }
    for (size_t i = 0; i < from.fields().size(); i++) {
        if (upperCase(from.fields()[i].name) != upperCase(to.fields()[i].name)) {
            return true;
        }
    }
    return false;
}

static bool structCastable(const LogicalType& from, const LogicalType& to,
    bool (*castable)(const LogicalType&, const LogicalType&)) {
    if (from.fields().size() != to.fields().size()) {
        return false;
    }
    for (size_t i = 0; i < from.fields().size(); i++) {
        if (!castable(*from.fields()[i].type, *to.fields()[i].type)) {
            return false;
        }
    }
    return true;
}

bool implicitlyCastable(const LogicalType& from, const LogicalType& to) {
    if (from == to || from.id() == TypeID::ANY || to.id() == TypeID::ANY) {
        return true;
    }
    const bool fromList = from.id() == TypeID::LIST || from.id() == TypeID::ARRAY;
    const bool toList = to.id() == TypeID::LIST || to.id() == TypeID::ARRAY;
    if (fromList && toList) {
        if (to.id() == TypeID::ARRAY && from.id() == TypeID::ARRAY &&
            from.arraySize() != to.arraySize()) {
            return false;
        }
        return implicitlyCastable(from.childType(), to.childType());
    }
    if (from.id() == TypeID::MAP && to.id() == TypeID::MAP) {
        return implicitlyCastable(from.childType(), to.childType());
    }
    if (from.id() == TypeID::STRUCT && to.id() == TypeID::STRUCT) {
        return structCastable(from, to, implicitlyCastable);
    }
    if (from.id() == TypeID::UNION && to.id() == TypeID::UNION) {
        // Every member of `from` is a member of `to` (by name) of a compatible type.
        for (const auto& m : from.fields()) {
            bool found = false;
            for (const auto& n : to.fields()) {
                found |= upperCase(m.name) == upperCase(n.name) && implicitlyCastable(*m.type, *n.type);
            }
            if (!found) {
                return false;
            }
        }
        return true;
    }
    if (to.id() == TypeID::DECIMAL) {
        return from.isInteger() || from.id() == TypeID::DECIMAL;
    }
    if (to.isNested()) {
        return false;
    }
    return implicitCastCost(from, to.id()) >= 0;
}

bool explicitlyCastable(const LogicalType& from, const LogicalType& to) {
    if (implicitlyCastable(from, to)) {
        return true;
    }
    const auto f = from.id();
    const auto t = to.id();
    if (t == TypeID::STRING) {
        return true; // everything prints
    }
    if (f == TypeID::JSON) {
        return explicitlyCastable(LogicalType(TypeID::STRING), to); // through its text
    }
    if (from.isNumeric() && to.isNumeric()) {
        return true;
    }
    if (f == TypeID::STRING) {
        return t != TypeID::NODE && t != TypeID::REL && t != TypeID::PATH &&
               t != TypeID::INTERNAL_ID;
    }
    if (f == TypeID::BOOL && to.isNumeric()) {
        return true;
    }
    if ((isTimestampId(f) || f == TypeID::DATE) && (isTimestampId(t) || t == TypeID::DATE)) {
        return true;
    }
    if (f == TypeID::UNION && t == TypeID::UNION) {
        // Every member of `from` is a member of `to` (by name) it can be cast to.
        for (const auto& m : from.fields()) {
            bool found = false;
            for (const auto& n : to.fields()) {
                // (A BOOL member does not turn into a number here, as in the reference.)
                found |= upperCase(m.name) == upperCase(n.name) && explicitlyCastable(*m.type, *n.type) &&
                         !(m.type->id() == TypeID::BOOL && n.type->isNumeric());
            }
            if (!found) {
                return false;
            }
        }
        return true;
    }
    if (t == TypeID::UNION) {
        for (const auto& m : to.fields()) {
            if (implicitlyCastable(from, *m.type)) {
                return true;
            }
        }
    }
    if (f == TypeID::STRING && t == TypeID::UNION) {
        return true; // the first member the text parses as
    }
    if ((f == TypeID::BLOB && t == TypeID::STRING) || (f == TypeID::UUID && t == TypeID::STRING)) {
        return true;
    }
    if (f == TypeID::INTERNAL_ID && t == TypeID::INT64) {
        return true;
    }
    const bool fromList = f == TypeID::LIST || f == TypeID::ARRAY;
    const bool toList = t == TypeID::LIST || t == TypeID::ARRAY;
    if (f == TypeID::ARRAY && t == TypeID::ARRAY && from.arraySize() != to.arraySize()) {
        return false;
    }
    if (fromList && toList) {
        return explicitlyCastable(from.childType(), to.childType());
    }
    if (f == TypeID::MAP && t == TypeID::MAP) {
        return explicitlyCastable(from.childType(), to.childType());
    }
    if (f == TypeID::STRUCT && t == TypeID::STRUCT) {
        return structCastable(from, to, explicitlyCastable);
    }
    return false;
}

// ---------------------------------------------------------------------------------------------
// Factories

namespace expr {

static std::shared_ptr<Expr> node(ExprKind kind, LogicalType type,
    std::vector<ExprPtr> children = {}) {
    auto e = std::make_shared<Expr>();
    e->kind = kind;
    e->type = std::move(type);
    e->children = std::move(children);
    return e;
}

static void expectBool(const ExprPtr& e, const char* what) {
    if (e->type.id() != TypeID::BOOL && e->type.id() != TypeID::ANY) {
        throw BinderException(std::string(what) + " expects BOOL, got " + e->type.toString() +
                              " (" + e->toString() + ").");
    }
}

ExprPtr literal(Value v) {
    auto t = v.type();
    auto e = node(ExprKind::LITERAL, std::move(t));
    e->value = std::move(v);
    return e;
}

ExprPtr nullLiteral() {
    return literal(Value());
}

ExprPtr column(uint32_t index, LogicalType type, std::string name) {
    auto e = node(ExprKind::COLUMN, std::move(type));
    e->index = index;
    e->name = std::move(name);
    return e;
}

ExprPtr parameter(std::string name, LogicalType type) {
    auto e = node(ExprKind::PARAMETER, std::move(type));
    e->name = std::move(name);
    return e;
}

ExprPtr lambdaVar(uint32_t id, LogicalType type, std::string name) {
    auto e = node(ExprKind::LAMBDA_VAR, std::move(type));
    e->index = id;
    e->name = std::move(name);
    return e;
}

ExprPtr function(std::string_view name, std::vector<ExprPtr> args) {
    auto match = FunctionRegistry::instance().resolveScalar(name, args);
    for (size_t i = 0; i < args.size(); i++) {
        if (args[i]->kind != ExprKind::LAMBDA) {
            args[i] = castIfNeeded(args[i], match.bind.argTypes[i]);
        } else if (!(match.function->flags & FN_TAKES_LAMBDA)) {
            throw BinderException("Function " + match.function->name + " does not take a lambda.");
        }
    }
    auto e = node(ExprKind::FUNCTION, match.bind.resultType, std::move(args));
    e->function = match.function;
    e->bindData = match.bind.bindData;
    return e;
}

ExprPtr cast(ExprPtr child, LogicalType target) {
    if (child->type == target) {
        return child;
    }
    if (castRenamesFields(child->type, target) || !explicitlyCastable(child->type, target)) {
        throw BinderException("Cannot cast " + child->type.toString() + " to " +
                              target.toString() + ".");
    }
    if (child->kind == ExprKind::LITERAL && child->value.isNull()) {
        return literal(Value::null(target));
    }
    return node(ExprKind::CAST, std::move(target), {std::move(child)});
}

ExprPtr castIfNeeded(ExprPtr child, const LogicalType& target) {
    if (child->type == target || target.id() == TypeID::ANY) {
        return child;
    }
    if (child->kind == ExprKind::LITERAL && child->value.isNull()) {
        return literal(Value::null(target));
    }
    if (!explicitlyCastable(child->type, target)) {
        throw BinderException("Expression " + child->toString() + " has data type " +
                              child->type.toString() + " but expected " + target.toString() +
                              ". Implicit cast is not supported.");
    }
    return node(ExprKind::CAST, target, {std::move(child)});
}

ExprPtr caseWhen(std::vector<std::pair<ExprPtr, ExprPtr>> whens, ExprPtr elseExpr) {
    if (whens.empty()) {
        throw BinderException("CASE needs at least one WHEN.");
    }
    if (!elseExpr) {
        elseExpr = nullLiteral();
    }
    LogicalType type;
    for (const auto& [w, t] : whens) {
        if (type.id() == TypeID::ANY) {
            type = t->type;
        }
    }
    if (type.id() == TypeID::ANY) {
        type = elseExpr->type;
    }
    if (type.id() == TypeID::JSON) {
        // Next to a text branch the result is text: not every text is a document.
        bool text = elseExpr->type.id() == TypeID::STRING;
        for (const auto& [w, t] : whens) {
            text |= t->type.id() == TypeID::STRING;
        }
        if (text) {
            type = LogicalType(TypeID::STRING);
        }
    }
    std::vector<ExprPtr> children;
    for (auto& [w, t] : whens) {
        expectBool(w, "CASE WHEN");
        children.push_back(castIfNeeded(w, TypeID::BOOL));
        children.push_back(castIfNeeded(t, type));
    }
    children.push_back(castIfNeeded(elseExpr, type));
    return node(ExprKind::CASE, type, std::move(children));
}

ExprPtr simpleCase(ExprPtr operand, std::vector<std::pair<ExprPtr, ExprPtr>> whens,
    ExprPtr elseExpr) {
    for (auto& [w, t] : whens) {
        w = comparison(CmpOp::EQ, operand, w);
    }
    return caseWhen(std::move(whens), std::move(elseExpr));
}

static ExprPtr logical(ExprKind kind, ExprPtr lhs, ExprPtr rhs, const char* what) {
    expectBool(lhs, what);
    expectBool(rhs, what);
    return node(kind, TypeID::BOOL,
        {castIfNeeded(std::move(lhs), TypeID::BOOL), castIfNeeded(std::move(rhs), TypeID::BOOL)});
}

ExprPtr andOf(ExprPtr lhs, ExprPtr rhs) {
    return logical(ExprKind::AND, std::move(lhs), std::move(rhs), "AND");
}
ExprPtr orOf(ExprPtr lhs, ExprPtr rhs) {
    return logical(ExprKind::OR, std::move(lhs), std::move(rhs), "OR");
}
ExprPtr xorOf(ExprPtr lhs, ExprPtr rhs) {
    return logical(ExprKind::XOR, std::move(lhs), std::move(rhs), "XOR");
}
ExprPtr notOf(ExprPtr child) {
    expectBool(child, "NOT");
    return node(ExprKind::NOT, TypeID::BOOL, {castIfNeeded(std::move(child), TypeID::BOOL)});
}

// A STRING compared with another type is parsed as that type (as in the reference), also inside
// lists: [1, 2] = ['1', '2'].
static LogicalType comparisonType(const LogicalType& a, const LogicalType& b) {
    if (a.id() == TypeID::STRING && b.id() != TypeID::STRING && b.id() != TypeID::ANY &&
        explicitlyCastable(a, b)) {
        return b;
    }
    if (b.id() == TypeID::STRING && a.id() != TypeID::STRING && a.id() != TypeID::ANY &&
        explicitlyCastable(b, a)) {
        return a;
    }
    if (a.id() == TypeID::LIST && b.id() == TypeID::LIST) {
        return LogicalType::list(comparisonType(a.childType(), b.childType()));
    }
    return commonType(a, b);
}

ExprPtr comparison(CmpOp op, ExprPtr lhs, ExprPtr rhs) {
    LogicalType type = comparisonType(lhs->type, rhs->type);
    auto e = node(ExprKind::COMPARISON, TypeID::BOOL,
        {castIfNeeded(std::move(lhs), type), castIfNeeded(std::move(rhs), type)});
    e->cmp = op;
    return e;
}

ExprPtr isNull(ExprPtr child) {
    return node(ExprKind::IS_NULL, TypeID::BOOL, {std::move(child)});
}

ExprPtr isNotNull(ExprPtr child) {
    return node(ExprKind::IS_NOT_NULL, TypeID::BOOL, {std::move(child)});
}

ExprPtr in(ExprPtr value, ExprPtr list) {
    return function("LIST_CONTAINS", {std::move(list), std::move(value)});
}

ExprPtr list(std::vector<ExprPtr> elements) {
    LogicalType child;
    for (const auto& e : elements) {
        child = commonType(child, e->type);
    }
    // [] (or a list of NULLs) keeps element type ANY until something coerces it.
    for (auto& e : elements) {
        e = castIfNeeded(e, child);
    }
    return node(ExprKind::LIST, LogicalType::list(child), std::move(elements));
}

ExprPtr structOf(std::vector<std::string> names, std::vector<ExprPtr> values) {
    if (names.size() != values.size()) {
        throw InternalException("structOf: names and values differ in size");
    }
    std::vector<StructField> fields;
    for (size_t i = 0; i < names.size(); i++) {
        for (size_t j = 0; j < i; j++) {
            // Only the same spelling repeats a field: {name: 1, Name: 2} has two (openCypher, the reference).
            if (names[i] == names[j]) {
                throw BinderException("Found duplicate field " + names[i] + " in STRUCT.");
            }
        }
        fields.emplace_back(names[i], values[i]->type);
    }
    return node(ExprKind::STRUCT, LogicalType::structOf(std::move(fields)), std::move(values));
}

ExprPtr subscript(ExprPtr container, ExprPtr index) {
    if (container->type.id() == TypeID::MAP) {
        return function("MAP_EXTRACT", {std::move(container), std::move(index)});
    }
    return function("LIST_EXTRACT", {std::move(container), std::move(index)});
}

ExprPtr slice(ExprPtr container, ExprPtr from, ExprPtr to) {
    if (!from) {
        from = literal(Value(int64_t{1}));
    }
    if (!to) {
        to = literal(Value(int64_t{-1}));
    }
    return function("LIST_SLICE", {std::move(container), std::move(from), std::move(to)});
}

ExprPtr field(ExprPtr child, std::string_view name) {
    const auto id = child->type.id();
    if (!isStructLike(id)) {
        throw BinderException("Cannot access field " + std::string(name) + " of " +
                              child->type.toString() + ".");
    }
    // The field of that spelling, else the first that differs only in case (D17).
    const auto& fields = child->type.fields();
    for (uint32_t i = 0; i < fields.size(); i++) {
        if (fields[i].name == name) {
            return fieldAt(std::move(child), i);
        }
    }
    const auto upper = upperCase(name);
    for (uint32_t i = 0; i < fields.size(); i++) {
        if (upperCase(fields[i].name) == upper) {
            return fieldAt(std::move(child), i);
        }
    }
    throw BinderException("Invalid struct field name: " + std::string(name) + ".");
}

ExprPtr fieldAt(ExprPtr child, uint32_t index) {
    LogicalType type;
    if (isStructLike(child->type.id())) {
        type = *child->type.fields().at(index).type;
    } else if (child->type.id() == TypeID::INTERVAL || child->type.id() == TypeID::PERIOD) {
        static const LogicalType interval[] = {TypeID::INT32, TypeID::INT32, TypeID::INT64};
        type = child->type.id() == TypeID::INTERVAL ? interval[index] : TypeID::TIMESTAMP;
    } else {
        throw BinderException("Cannot access a field of " + child->type.toString() + ".");
    }
    auto e = node(ExprKind::FIELD, std::move(type), {std::move(child)});
    e->index = index;
    return e;
}

ExprPtr lambda(std::vector<uint32_t> varIds, ExprPtr body) {
    auto type = body->type;
    auto e = node(ExprKind::LAMBDA, std::move(type), {std::move(body)});
    e->lambdaVars = std::move(varIds);
    return e;
}

ExprPtr quantifier(Quantifier q, ExprPtr list, uint32_t varId, ExprPtr predicate) {
    static const char* names[] = {"ALL", "ANY", "NONE", "SINGLE"};
    return function(names[static_cast<int>(q)],
        {std::move(list), lambda({varId}, std::move(predicate))});
}

ExprPtr unionValue(std::string name, ExprPtr value) {
    if (value->type.id() == TypeID::ANY) {
        value = castIfNeeded(value, TypeID::INT64);
    }
    auto call = function("UNION_VALUE", {value});
    auto e = std::make_shared<Expr>(*call);
    std::vector<StructField> members;
    members.emplace_back(std::move(name), value->type);
    e->type = LogicalType::unionOf(std::move(members));
    return e;
}

ExprPtr aggregate(std::string_view name, std::vector<ExprPtr> args, bool distinct) {
    std::vector<LogicalType> types;
    for (const auto& a : args) {
        types.push_back(a->type);
    }
    auto upper = upperCase(name);
    if (upper == "COUNT" && args.empty()) {
        upper = "COUNT_STAR";
    }
    auto match = FunctionRegistry::instance().resolveAggregate(upper, types);
    for (size_t i = 0; i < args.size(); i++) {
        args[i] = castIfNeeded(args[i], match.argTypes[i]);
    }
    auto e = node(ExprKind::AGGREGATE, match.resultType, std::move(args));
    e->aggregate = match.function;
    e->distinct = distinct;
    return e;
}

ExprPtr subquery(uint32_t id, LogicalType type) {
    auto e = node(ExprKind::SUBQUERY, std::move(type));
    e->index = id;
    return e;
}

ExprPtr window(std::shared_ptr<const WindowDef> def, const AggregateFunction* aggregate, LogicalType type,
    std::vector<ExprPtr> children) {
    auto e = node(ExprKind::WINDOW, std::move(type), std::move(children));
    e->window = std::move(def);
    e->aggregate = aggregate;
    return e;
}

} // namespace expr
} // namespace creekdb
