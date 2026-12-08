#include "parser/printer.h"

#include <cctype>

#include "creekdb/exception.h"
#include "parser/lexer.h"
#include "parser/parser.h"

namespace creekdb::parser {

// Out-of-line members of AST nodes that own incomplete types.
PatternComprehensionExpr::PatternComprehensionExpr() : Expr(KIND) {}
PatternComprehensionExpr::~PatternComprehensionExpr() = default;
SubqueryExpr::SubqueryExpr() : Expr(KIND) {}
SubqueryExpr::~SubqueryExpr() = default;
SubqueryCallClause::SubqueryCallClause() : Clause(KIND) {}
SubqueryCallClause::~SubqueryCallClause() = default;
DataSource::DataSource() = default;
DataSource::~DataSource() = default;
DataSource::DataSource(DataSource&&) noexcept = default;
DataSource& DataSource::operator=(DataSource&&) noexcept = default;

namespace {

std::string upper(std::string s) {
    for (char& c : s) {
        c = static_cast<char>(std::toupper(static_cast<unsigned char>(c)));
    }
    return s;
}

std::string quoteString(const std::string& s) {
    std::string out = "'";
    for (char c : s) {
        if (c == '\\' || c == '\'') {
            out += '\\';
        }
        out += c;
    }
    return out + "'";
}

std::string join(const std::vector<std::string>& parts, const char* sep) {
    std::string out;
    for (size_t i = 0; i < parts.size(); ++i) {
        if (i > 0) {
            out += sep;
        }
        out += parts[i];
    }
    return out;
}

std::string binaryOpText(BinaryOp op) {
    switch (op) {
    case BinaryOp::OR: return "OR";
    case BinaryOp::XOR: return "XOR";
    case BinaryOp::AND: return "AND";
    case BinaryOp::EQ: return "=";
    case BinaryOp::NE: return "<>";
    case BinaryOp::LT: return "<";
    case BinaryOp::LE: return "<=";
    case BinaryOp::GT: return ">";
    case BinaryOp::GE: return ">=";
    case BinaryOp::BIT_OR: return "|";
    case BinaryOp::BIT_AND: return "&";
    case BinaryOp::SHIFT_LEFT: return "<<";
    case BinaryOp::SHIFT_RIGHT: return ">>";
    case BinaryOp::ADD: return "+";
    case BinaryOp::SUBTRACT: return "-";
    case BinaryOp::MULTIPLY: return "*";
    case BinaryOp::DIVIDE: return "/";
    case BinaryOp::MODULO: return "%";
    case BinaryOp::POWER: return "^";
    case BinaryOp::STARTS_WITH: return "STARTS WITH";
    case BinaryOp::ENDS_WITH: return "ENDS WITH";
    case BinaryOp::CONTAINS: return "CONTAINS";
    case BinaryOp::REGEX_MATCH: return "=~";
    case BinaryOp::IN: return "IN";
    case BinaryOp::OVERLAPS: return "OVERLAPS";
    case BinaryOp::PRECEDES: return "PRECEDES";
    case BinaryOp::SUCCEEDS: return "SUCCEEDS";
    case BinaryOp::IMMEDIATELY_PRECEDES: return "IMMEDIATELY PRECEDES";
    case BinaryOp::IMMEDIATELY_SUCCEEDS: return "IMMEDIATELY SUCCEEDS";
    case BinaryOp::EQUALS: return "EQUALS";
    }
    return "?";
}

std::string exprList(const std::vector<ExprPtr>& list) {
    std::vector<std::string> parts;
    for (const ExprPtr& e : list) {
        parts.push_back(toString(*e));
    }
    return join(parts, ", ");
}

std::string mapEntries(const std::vector<MapEntry>& entries) {
    std::vector<std::string> parts;
    for (const MapEntry& e : entries) {
        parts.push_back(quoteName(e.key) + ": " + toString(*e.value));
    }
    return "{" + join(parts, ", ") + "}";
}

bool isPlainWord(const std::string& name);

// Option names may be any word, reserved or not.
std::string optionName(const std::string& name) {
    return isPlainWord(name) ? name : quoteName(name);
}

std::string optionList(const std::vector<Option>& options) {
    std::vector<std::string> parts;
    for (const Option& o : options) {
        parts.push_back(optionName(o.name) + " = " + toString(*o.value));
    }
    return "(" + join(parts, ", ") + ")";
}

std::string matchBody(const MatchClause& m);

std::string temporalQualifier(const TemporalQualifier& q) {
    const std::string systemTime = q.aeongSyntax ? "FOR TT" : "FOR SYSTEM TIME";
    switch (q.kind) {
    case TemporalQualifierKind::AT_VALID_TIME: return "AT VALID TIME " + toString(*q.first);
    case TemporalQualifierKind::DURING_VALID_TIME: return "DURING VALID TIME " + toString(*q.first);
    case TemporalQualifierKind::THROUGHOUT_VALID_TIME:
        return "THROUGHOUT VALID TIME " + toString(*q.first);
    case TemporalQualifierKind::ALL_VERSIONS: return "FOR ALL VERSIONS";
    case TemporalQualifierKind::AS_OF_SYSTEM_TIME:
        return (q.aeongSyntax ? "FOR TT AS OF " : "AS OF SYSTEM TIME ") + toString(*q.first);
    case TemporalQualifierKind::SYSTEM_TIME_FROM_TO:
        return systemTime + " FROM " + toString(*q.first) + " TO " + toString(*q.second);
    case TemporalQualifierKind::SYSTEM_TIME_BETWEEN:
        return systemTime + " BETWEEN " + toString(*q.first) + " AND " + toString(*q.second);
    }
    return "?";
}

std::string temporalQualifiers(const std::vector<TemporalQualifier>& qs) {
    std::vector<std::string> parts;
    for (const TemporalQualifier& q : qs) {
        parts.push_back(temporalQualifier(q));
    }
    return join(parts, " ");
}

std::string labelList(const std::vector<std::string>& labels, const char* sep) {
    if (labels.empty()) {
        return "";
    }
    std::vector<std::string> parts;
    for (const std::string& l : labels) {
        parts.push_back(quoteName(l));
    }
    return ":" + join(parts, sep);
}

std::string labelExprText(const LabelExpr& e) {
    switch (e.kind) {
    case LabelExpr::Kind::NAME: return quoteName(e.name);
    case LabelExpr::Kind::WILDCARD: return "%";
    case LabelExpr::Kind::NOT: return "!" + labelExprText(*e.children[0]);
    case LabelExpr::Kind::AND:
    case LabelExpr::Kind::OR: {
        std::vector<std::string> parts;
        for (const auto& c : e.children) {
            parts.push_back(labelExprText(*c));
        }
        return "(" + join(parts, e.kind == LabelExpr::Kind::AND ? "&" : "|") + ")";
    }
    }
    return "";
}

std::string nodePattern(const NodePattern& n) {
    std::string out = "(" + (n.variable.empty() ? "" : quoteName(n.variable)) + labelList(n.labels, ":");
    if (n.labelExpr) {
        out += ":" + labelExprText(*n.labelExpr);
    }
    if (!n.properties.empty()) {
        out += " " + mapEntries(n.properties);
    }
    return out + ")";
}

std::string temporalPath(const TemporalPathSpec& t) {
    std::string out = "TEMPORAL";
    switch (t.mode) {
    case TemporalPathMode::REACH: break;
    case TemporalPathMode::EARLIEST: out += " EARLIEST"; break;
    case TemporalPathMode::LATEST: out += " LATEST"; break;
    case TemporalPathMode::FASTEST: out += " FASTEST"; break;
    case TemporalPathMode::SHORTEST: out += " SHORTEST"; break;
    case TemporalPathMode::WSHORTEST: out += " WSHORTEST(" + quoteName(t.weightProperty) + ")"; break;
    case TemporalPathMode::INTERVAL:
        out += " INTERVAL";
        if (t.duration) {
            out += " DURATION " + toString(*t.duration);
        }
        break;
    }
    const std::pair<const char*, const ExprPtr*> parts[] = {
        {"FROM", &t.from}, {"BY", &t.by}, {"DEADLINE", &t.deadline}, {"WAIT", &t.wait},
        {"WITHIN", &t.within}};
    for (const auto& [name, e] : parts) {
        if (*e) {
            out += std::string(" ") + name + " " + toString(**e);
        }
    }
    if (t.nonStrict) {
        out += " NONSTRICT";
    }
    return out;
}

std::string recursiveSpec(const RecursiveSpec& r) {
    std::string out = "*";
    switch (r.kind) {
    case RecursiveKind::VARIABLE_LENGTH: break;
    case RecursiveKind::SHORTEST: out += " SHORTEST"; break;
    case RecursiveKind::ALL_SHORTEST: out += " ALL SHORTEST"; break;
    case RecursiveKind::WEIGHTED_SHORTEST: out += " WSHORTEST(" + quoteName(r.weightProperty) + ")"; break;
    case RecursiveKind::ALL_WEIGHTED_SHORTEST:
        out += " ALL WSHORTEST(" + quoteName(r.weightProperty) + ")";
        break;
    }
    switch (r.semantic) {
    case PathSemantic::DEFAULT: break;
    case PathSemantic::WALK: out += " WALK"; break;
    case PathSemantic::TRAIL: out += " TRAIL"; break;
    case PathSemantic::ACYCLIC: out += " ACYCLIC"; break;
    }
    if (r.temporal) {
        out += " " + temporalPath(*r.temporal);
    }
    if (r.lowerBound || r.upperBound) {
        out += " " + (r.lowerBound ? std::to_string(*r.lowerBound) : std::string()) + ".." +
               (r.upperBound ? std::to_string(*r.upperBound) : std::string());
    }
    if (!r.relVariable.empty()) {
        out += " (" + quoteName(r.relVariable) + ", " + quoteName(r.nodeVariable) + " |";
        if (r.where) {
            out += " WHERE " + toString(*r.where);
            if (r.hasProjection) {
                out += " |";
            }
        }
        if (r.hasProjection) {
            out += " {" + exprList(r.relProjection) + "}, {" + exprList(r.nodeProjection) + "}";
        }
        out += ")";
    }
    return out;
}

std::string relPattern(const RelPattern& r) {
    if (r.quantified) {
        const auto& spec = *r.recursive;
        std::string quantifier = "{" + (spec.lowerBound ? std::to_string(*spec.lowerBound) : std::string());
        if (spec.upperBound != spec.lowerBound) {
            quantifier += "," + (spec.upperBound ? std::to_string(*spec.upperBound) : std::string());
        }
        return "(" + toString(*r.quantified->pattern) + (r.quantified->where ? " WHERE " + toString(*r.quantified->where) : std::string()) +
               ")" + quantifier + "}";
    }
    std::string inner = (r.variable.empty() ? "" : quoteName(r.variable)) + labelList(r.types, "|");
    if (r.typeExpr) {
        inner += ":" + labelExprText(*r.typeExpr);
    }
    if (r.recursive) {
        inner += recursiveSpec(*r.recursive);
    }
    if (!r.properties.empty()) {
        inner += " " + mapEntries(r.properties);
    }
    const std::string body = inner.empty() ? "--" : "-[" + inner + "]-";
    switch (r.direction) {
    case RelDirection::RIGHT: return body + ">";
    case RelDirection::LEFT: return "<" + body;
    case RelDirection::BOTH: return body;
    }
    return body;
}

std::string patternList(const std::vector<PatternElement>& patterns) {
    std::vector<std::string> parts;
    for (const PatternElement& p : patterns) {
        parts.push_back(toString(p));
    }
    return join(parts, ", ");
}

std::string joinHint(const JoinHint& h) {
    if (h.isLeaf()) {
        return quoteName(h.variable);
    }
    std::vector<std::string> parts;
    for (const auto& c : h.children) {
        parts.push_back(joinHint(*c));
    }
    return "(" + join(parts, h.multiJoin ? " MULTI_JOIN " : " JOIN ") + ")";
}

std::string matchBody(const MatchClause& m) {
    std::string out = patternList(m.patterns);
    if (!m.temporal.empty()) {
        out += " " + temporalQualifiers(m.temporal);
    }
    if (m.where) {
        out += " WHERE " + toString(*m.where);
    }
    if (m.hint) {
        out += " HINT " + joinHint(*m.hint);
    }
    return out;
}

std::string typeName(const TypeName& t) {
    return t.toString();
}

std::string columnDefinition(const ColumnDefinition& c, bool withPrimaryKey = true) {
    std::string out = quoteName(c.name) + " " + typeName(c.type);
    if (c.defaultValue) {
        out += " DEFAULT " + toString(*c.defaultValue);
    }
    if (c.primaryKey && withPrimaryKey) {
        out += " PRIMARY KEY";
    }
    if (c.notNull) {
        out += " NOT NULL";
    }
    if (c.unique) {
        out += " UNIQUE";
    }
    if (c.check) {
        out += " CHECK (" + toString(*c.check) + ")";
    }
    return out;
}

std::string tableConstraint(const TableConstraint& c) {
    if (c.check) {
        return "CHECK (" + toString(*c.check) + ")";
    }
    std::vector<std::string> names;
    for (const auto& n : c.unique) {
        names.push_back(quoteName(n));
    }
    return "UNIQUE (" + join(names, ", ") + ")";
}

std::string dataSource(const DataSource& s) {
    switch (s.kind) {
    case DataSourceKind::FILES: {
        if (s.paths.size() == 1) {
            return quoteString(s.paths[0]);
        }
        std::vector<std::string> parts;
        for (const std::string& p : s.paths) {
            parts.push_back(quoteString(p));
        }
        return "[" + join(parts, ", ") + "]";
    }
    case DataSourceKind::QUERY: return "(" + toString(*s.query) + ")";
    case DataSourceKind::PARAMETER: return "$" + quoteName(s.name);
    case DataSourceKind::VARIABLE: {
        std::string out; // alias.table: quote each part
        size_t start = 0;
        while (true) {
            const size_t dot = s.name.find('.', start);
            out += quoteName(s.name.substr(start, dot == std::string::npos ? dot : dot - start));
            if (dot == std::string::npos) {
                return out;
            }
            out += ".";
            start = dot + 1;
        }
    }
    case DataSourceKind::FUNCTION: return toString(*s.function);
    }
    return "?";
}

std::string setItem(const SetItem& item) {
    switch (item.kind) {
    case SetItemKind::PROPERTY: return toString(*item.target) + " = " + toString(*item.value);
    case SetItemKind::REPLACE_ALL: return quoteName(item.variable) + " = " + toString(*item.value);
    case SetItemKind::MERGE_MAP: return quoteName(item.variable) + " += " + toString(*item.value);
    case SetItemKind::LABELS: return quoteName(item.variable) + labelList(item.labels, ":");
    }
    return "?";
}

std::string setItems(const std::vector<SetItem>& items) {
    std::vector<std::string> parts;
    for (const SetItem& i : items) {
        parts.push_back(setItem(i));
    }
    return join(parts, ", ");
}

std::string portion(const PortionSpec& p) {
    return "FOR PORTION OF VALID TIME FROM " + toString(*p.from) + " TO " + toString(*p.to);
}

static std::string windowBoundText(const WindowBound& b) {
    switch (b.kind) {
    case WindowBoundKind::UNBOUNDED_PRECEDING: return "UNBOUNDED PRECEDING";
    case WindowBoundKind::PRECEDING: return toString(*b.offset) + " PRECEDING";
    case WindowBoundKind::CURRENT_ROW: return "CURRENT ROW";
    case WindowBoundKind::FOLLOWING: return toString(*b.offset) + " FOLLOWING";
    case WindowBoundKind::UNBOUNDED_FOLLOWING: return "UNBOUNDED FOLLOWING";
    }
    return "?";
}

std::string nullsText(NullsOrder nulls) {
    return nulls == NullsOrder::FIRST ? " NULLS FIRST" : nulls == NullsOrder::LAST ? " NULLS LAST" : "";
}

std::string windowBodyText(const WindowSpec* w) {
    std::vector<std::string> parts;
    if (!w->baseName.empty()) {
        parts.push_back(quoteName(w->baseName));
    }
    if (!w->partitionBy.empty()) {
        std::vector<std::string> keys;
        for (const auto& k : w->partitionBy) {
            keys.push_back(toString(*k));
        }
        parts.push_back("PARTITION BY " + join(keys, ", "));
    }
    if (!w->orderBy.empty()) {
        std::vector<std::string> keys;
        for (const auto& k : w->orderBy) {
            keys.push_back(toString(*k.expr) + (k.descending ? " DESC" : "") + nullsText(k.nulls));
        }
        parts.push_back("ORDER BY " + join(keys, ", "));
    }
    if (w->hasFrame) {
        parts.push_back(std::string(w->rangeFrame ? "RANGE" : w->groupsFrame ? "GROUPS" : "ROWS") + " BETWEEN " +
                        windowBoundText(w->start) + " AND " + windowBoundText(w->end));
    }
    return "(" + join(parts, " ") + ")";
}

std::string windowSpecText(const WindowSpec* w) {
    if (!w) {
        return "";
    }
    return " OVER " + (w->bareName ? quoteName(w->baseName) : windowBodyText(w));
}

std::string projectionBody(const ProjectionBody& b) {
    std::vector<std::string> items;
    if (b.star) {
        items.push_back("*");
    }
    for (const ProjectionItem& i : b.items) {
        items.push_back(toString(*i.expr) + (i.alias.empty() ? "" : " AS " + quoteName(i.alias)));
    }
    std::string out = (b.distinct ? "DISTINCT " : "") + join(items, ", ");
    if (!b.windows.empty()) {
        std::vector<std::string> windows;
        for (const NamedWindow& w : b.windows) {
            windows.push_back(quoteName(w.name) + " AS " + windowBodyText(w.spec.get()));
        }
        out += " WINDOW " + join(windows, ", ");
    }
    if (!b.orderBy.empty()) {
        std::vector<std::string> keys;
        for (const SortItem& s : b.orderBy) {
            keys.push_back(toString(*s.expr) + (s.descending ? " DESC" : "") + nullsText(s.nulls));
        }
        out += " ORDER BY " + join(keys, ", ");
    }
    if (b.skip) {
        out += " SKIP " + toString(*b.skip);
    }
    if (b.limit) {
        out += " LIMIT " + toString(*b.limit);
    }
    return out;
}

std::string temporalTable(const TemporalTableSpec& t) {
    std::string out;
    if (!t.eventTimeColumn.empty()) {
        out += ", EVENT TIME (" + quoteName(t.eventTimeColumn) + ")";
    }
    if (!t.validFromColumn.empty()) {
        out += ", VALID TIME (" + quoteName(t.validFromColumn) + ", " +
               quoteName(t.validToColumn) + ")";
    }
    return out;
}

std::string systemVersioning(const TemporalTableSpec& t) {
    if (!t.systemVersioning) {
        return "";
    }
    std::string out = " WITH SYSTEM VERSIONING";
    if (t.historyRetention) {
        out += " HISTORY RETENTION " + toString(*t.historyRetention);
    }
    return out;
}

std::string connection(const RelConnection& c) {
    return "FROM " + quoteName(c.from) + " TO " + quoteName(c.to);
}

} // namespace

namespace {
// True if the lexer reads `name` as a single unquoted word.
bool isPlainWord(const std::string& name) {
    if (name.empty()) {
        return false;
    }
    try {
        const std::vector<Token> tokens = tokenize(name);
        return tokens.size() == 2 && tokens[0].type == TokenType::WORD && tokens[0].text == name;
    } catch (const ParserException&) {
        return false;
    }
}
} // namespace

std::string quoteName(const std::string& name) {
    if (isPlainWord(name) && !isReservedWord(name)) {
        return name;
    }
    std::string out = "`";
    for (char c : name) {
        out += c;
        if (c == '`') {
            out += '`';
        }
    }
    return out + "`";
}

std::string TypeName::toString() const {
    std::vector<std::string> parts;
    switch (kind) {
    case Kind::NAMED: {
        std::string out = upper(name);
        for (int64_t p : params) {
            parts.push_back(std::to_string(p));
        }
        for (const TypeName& c : children) {
            parts.push_back(c.toString());
        }
        if (!parts.empty()) {
            out += "(" + join(parts, ", ") + ")";
        }
        return out;
    }
    case Kind::LIST: return children[0].toString() + "[]";
    case Kind::ARRAY: return children[0].toString() + "[" + std::to_string(arraySize) + "]";
    case Kind::STRUCT:
    case Kind::UNION:
        for (size_t i = 0; i < children.size(); ++i) {
            parts.push_back(quoteName(fieldNames[i]) + " " + children[i].toString());
        }
        return std::string(kind == Kind::STRUCT ? "STRUCT(" : "UNION(") + join(parts, ", ") + ")";
    case Kind::MAP: return "MAP(" + children[0].toString() + ", " + children[1].toString() + ")";
    }
    return "?";
}

std::string toString(const Expr& expr) {
    switch (expr.kind) {
    case ExprKind::LITERAL: {
        const auto& e = expr.as<LiteralExpr>();
        switch (e.literalKind) {
        case LiteralKind::NULL_VALUE: return "NULL";
        case LiteralKind::BOOLEAN: return e.boolValue ? "true" : "false";
        case LiteralKind::INTEGER:
        case LiteralKind::DOUBLE: return e.text;
        case LiteralKind::STRING: return quoteString(e.text);
        }
        return "?";
    }
    case ExprKind::PARAMETER: {
        const std::string& name = expr.as<ParameterExpr>().name;
        bool digits = !name.empty();
        for (char c : name) {
            digits = digits && std::isdigit(static_cast<unsigned char>(c));
        }
        return "$" + (digits || isPlainWord(name) ? name : quoteName(name));
    }
    case ExprKind::VARIABLE: return quoteName(expr.as<VariableExpr>().name);
    case ExprKind::PROPERTY: {
        const auto& e = expr.as<PropertyExpr>();
        return toString(*e.object) + "." + quoteName(e.name);
    }
    case ExprKind::ALL_PROPERTIES: return toString(*expr.as<AllPropertiesExpr>().object) + ".*";
    case ExprKind::LIST: return "[" + exprList(expr.as<ListExpr>().elements) + "]";
    case ExprKind::MAP: return mapEntries(expr.as<MapExpr>().entries);
    case ExprKind::UNARY: {
        const auto& e = expr.as<UnaryExpr>();
        std::string operand = toString(*e.operand);
        if (e.operand->kind == ExprKind::LITERAL && (e.op == UnaryOp::NEGATE || e.op == UnaryOp::PLUS)) {
            operand = "(" + operand + ")"; // -(3) is not the literal -3
        }
        switch (e.op) {
        case UnaryOp::NOT: return "(NOT " + operand + ")";
        case UnaryOp::NEGATE: return "(-" + operand + ")";
        case UnaryOp::PLUS: return "(+" + operand + ")";
        case UnaryOp::FACTORIAL: return "(" + operand + "!)";
        case UnaryOp::IS_NULL: return "(" + operand + " IS NULL)";
        case UnaryOp::IS_NOT_NULL: return "(" + operand + " IS NOT NULL)";
        }
        return "?";
    }
    case ExprKind::BINARY: {
        const auto& e = expr.as<BinaryExpr>();
        return "(" + toString(*e.left) + " " + binaryOpText(e.op) + " " + toString(*e.right) + ")";
    }
    case ExprKind::FUNCTION_CALL: {
        const auto& e = expr.as<FunctionCallExpr>();
        std::string name;
        size_t start = 0;
        while (true) { // quote each part of a dotted name
            const size_t dot = e.name.find('.', start);
            name += quoteName(e.name.substr(start, dot == std::string::npos ? dot : dot - start));
            if (dot == std::string::npos) {
                break;
            }
            name += ".";
            start = dot + 1;
        }
        if (upper(e.name) == "CAST") {
            name = e.name;
        }
        if (e.star) {
            return name + "(*)" + windowSpecText(e.over.get());
        }
        std::vector<std::string> args;
        for (size_t i = 0; i < e.args.size(); ++i) {
            const std::string& argName = i < e.argNames.size() ? e.argNames[i] : std::string();
            args.push_back((argName.empty() ? "" : quoteName(argName) + " := ") + toString(*e.args[i]));
        }
        return name + "(" + (e.distinct ? "DISTINCT " : "") + join(args, ", ") + ")" + windowSpecText(e.over.get());
    }
    case ExprKind::CASE: {
        const auto& e = expr.as<CaseExpr>();
        std::string out = "CASE";
        if (e.subject) {
            out += " " + toString(*e.subject);
        }
        for (const CaseAlternative& a : e.alternatives) {
            out += " WHEN " + toString(*a.when) + " THEN " + toString(*a.then);
        }
        if (e.elseExpr) {
            out += " ELSE " + toString(*e.elseExpr);
        }
        return out + " END";
    }
    case ExprKind::CAST: {
        const auto& e = expr.as<CastExpr>();
        if (e.typedLiteral) {
            return upper(e.type.name) + " " + toString(*e.operand);
        }
        return "CAST(" + toString(*e.operand) + " AS " + e.type.toString() + ")";
    }
    case ExprKind::SUBSCRIPT: {
        const auto& e = expr.as<SubscriptExpr>();
        return toString(*e.object) + "[" + toString(*e.index) + "]";
    }
    case ExprKind::SLICE: {
        const auto& e = expr.as<SliceExpr>();
        return toString(*e.object) + "[" + (e.from ? toString(*e.from) : "") + ":" +
               (e.to ? toString(*e.to) : "") + "]";
    }
    case ExprKind::LIST_COMPREHENSION: {
        const auto& e = expr.as<ListComprehensionExpr>();
        std::string out = "[" + quoteName(e.variable) + " IN " + toString(*e.list);
        if (e.where) {
            out += " WHERE " + toString(*e.where);
        }
        if (e.projection) {
            out += " | " + toString(*e.projection);
        }
        return out + "]";
    }
    case ExprKind::PATTERN_COMPREHENSION: {
        const auto& e = expr.as<PatternComprehensionExpr>();
        std::string out = "[" + toString(*e.pattern);
        if (e.where) {
            out += " WHERE " + toString(*e.where);
        }
        return out + " | " + toString(*e.projection) + "]";
    }
    case ExprKind::QUANTIFIER: {
        const auto& e = expr.as<QuantifierExpr>();
        static const char* names[] = {"ALL", "ANY", "NONE", "SINGLE"};
        return std::string(names[static_cast<int>(e.quantifier)]) + "(" + quoteName(e.variable) +
               " IN " + toString(*e.list) + " WHERE " + toString(*e.where) + ")";
    }
    case ExprKind::SUBQUERY: {
        const auto& e = expr.as<SubqueryExpr>();
        if (e.patternPredicate) {
            return toString(e.match->patterns[0]);
        }
        if (e.query) {
            return std::string(e.subquery == SubqueryKind::VALUE ? "VALUE" : "COLLECT") + " { " +
                   toString(static_cast<const Statement&>(*e.query)) + " }";
        }
        std::string body = matchBody(*e.match);
        if (e.returnDistinct) {
            std::vector<std::string> items;
            for (const auto& item : e.returnItems) {
                items.push_back(toString(*item));
            }
            body += " RETURN DISTINCT " + join(items, ", ");
        }
        return std::string(e.subquery == SubqueryKind::EXISTS ? "EXISTS" : "COUNT") +
               " { MATCH " + body + " }";
    }
    case ExprKind::LAMBDA: {
        const auto& e = expr.as<LambdaExpr>();
        std::vector<std::string> params;
        for (const std::string& p : e.params) {
            params.push_back(quoteName(p));
        }
        const std::string head = params.size() == 1 ? params[0] : "(" + join(params, ", ") + ")";
        return head + " -> " + toString(*e.body);
    }
    }
    return "?";
}

std::string toString(const PatternElement& p) {
    std::string out = p.pathVariable.empty() ? "" : quoteName(p.pathVariable) + " = ";
    out += nodePattern(p.nodes[0]);
    for (size_t i = 0; i < p.rels.size(); ++i) {
        out += relPattern(p.rels[i]) + nodePattern(p.nodes[i + 1]);
    }
    return out;
}

std::string toString(const Clause& clause) {
    switch (clause.kind) {
    case ClauseKind::MATCH: {
        const auto& c = clause.as<MatchClause>();
        return std::string(c.optional ? "OPTIONAL MATCH " : "MATCH ") + matchBody(c);
    }
    case ClauseKind::UNWIND: {
        const auto& c = clause.as<UnwindClause>();
        return "UNWIND " + toString(*c.list) + " AS " + quoteName(c.alias);
    }
    case ClauseKind::CALL: {
        const auto& c = clause.as<CallClause>();
        std::string out = "CALL " + toString(*c.function);
        if (!c.yield.empty()) {
            std::vector<std::string> items;
            for (const YieldItem& y : c.yield) {
                items.push_back(quoteName(y.name) + (y.alias.empty() ? "" : " AS " + quoteName(y.alias)));
            }
            out += " YIELD " + join(items, ", ");
        }
        if (c.where) {
            out += " WHERE " + toString(*c.where);
        }
        return out;
    }
    case ClauseKind::LOAD_FROM: {
        const auto& c = clause.as<LoadFromClause>();
        std::string out = "LOAD";
        if (!c.headers.empty()) {
            std::vector<std::string> cols;
            for (const ColumnDefinition& col : c.headers) {
                cols.push_back(columnDefinition(col));
            }
            out += " WITH HEADERS (" + join(cols, ", ") + ")";
        }
        out += " FROM " + dataSource(c.source);
        if (!c.options.empty()) {
            out += " " + optionList(c.options);
        }
        if (c.where) {
            out += " WHERE " + toString(*c.where);
        }
        return out;
    }
    case ClauseKind::WITH: {
        const auto& c = clause.as<WithClause>();
        return "WITH " + projectionBody(c.body) + (c.where ? " WHERE " + toString(*c.where) : "");
    }
    case ClauseKind::RETURN: return "RETURN " + projectionBody(clause.as<ReturnClause>().body);
    case ClauseKind::CALL_SUBQUERY: {
        const auto& c = clause.as<SubqueryCallClause>();
        std::string out = "CALL ";
        if (c.importAll) {
            out += "(*) ";
        } else if (!c.imports.empty()) {
            std::vector<std::string> names;
            for (const auto& n : c.imports) {
                names.push_back(quoteName(n));
            }
            out += "(" + join(names, ", ") + ") ";
        }
        out += "{ " + toString(*c.body) + " }";
        if (c.inTransactions) {
            out += " IN TRANSACTIONS";
            if (c.batchRows) {
                out += " OF " + toString(*c.batchRows) + " ROWS";
            }
        }
        return out;
    }
    case ClauseKind::FOREACH: {
        const auto& f = clause.as<ForeachClause>();
        std::vector<std::string> inner;
        for (const auto& c : f.clauses) {
            inner.push_back(toString(*c));
        }
        return "FOREACH (" + quoteName(f.variable) + " IN " + toString(*f.list) + " | " + join(inner, " ") + ")";
    }
    case ClauseKind::CREATE: {
        const auto& c = clause.as<CreateClause>();
        std::string out = "CREATE " + patternList(c.patterns);
        if (c.validFrom) {
            out += " VALID FROM " + toString(*c.validFrom);
            if (c.validTo) {
                out += " TO " + toString(*c.validTo);
            }
        }
        return out;
    }
    case ClauseKind::MERGE: {
        const auto& c = clause.as<MergeClause>();
        std::string out = "MERGE " + patternList(c.patterns);
        for (const MergeAction& a : c.actions) {
            out += std::string(a.onCreate ? " ON CREATE SET " : " ON MATCH SET ") + setItems(a.items);
        }
        return out;
    }
    case ClauseKind::SET: {
        const auto& c = clause.as<SetClause>();
        return "SET " + setItems(c.items) + (c.portion ? " " + portion(*c.portion) : "");
    }
    case ClauseKind::DELETE: {
        const auto& c = clause.as<DeleteClause>();
        return std::string(c.detach ? "DETACH DELETE " : "DELETE ") + exprList(c.targets) +
               (c.portion ? " " + portion(*c.portion) : "");
    }
    case ClauseKind::REMOVE: {
        const auto& c = clause.as<RemoveClause>();
        std::vector<std::string> items;
        for (const RemoveItem& i : c.items) {
            items.push_back(i.kind == RemoveItemKind::PROPERTY
                                ? toString(*i.target)
                                : quoteName(i.variable) + labelList(i.labels, ":"));
        }
        return "REMOVE " + join(items, ", ");
    }
    }
    return "?";
}

std::string toString(const SingleQuery& q) {
    std::vector<std::string> parts;
    if (q.sequenced) {
        std::string s = "SEQUENCED";
        if (q.sequenced->uncoalesced) {
            s += " UNCOALESCED";
        }
        if (q.sequenced->during) {
            s += " DURING " + toString(*q.sequenced->during);
        }
        parts.push_back(s);
    }
    if (!q.temporal.empty()) {
        parts.push_back(temporalQualifiers(q.temporal));
    }
    for (const ClausePtr& c : q.clauses) {
        parts.push_back(toString(*c));
    }
    return join(parts, " ");
}

std::string toString(const Statement& statement) {
    switch (statement.kind) {
    case StatementKind::QUERY: {
        const auto& s = statement.as<QueryStatement>();
        std::string out;
        for (size_t i = 0; i < s.ctes.size(); ++i) {
            out += (i ? ", " : "WITH ") + quoteName(s.ctes[i].name) + " AS { " +
                   toString(static_cast<const Statement&>(*s.ctes[i].query)) + " }";
        }
        out += out.empty() ? "" : " ";
        out += toString(s.parts[0]);
        for (size_t i = 1; i < s.parts.size(); ++i) {
            const auto op = s.setOps[i - 1];
            out += std::string(op == SetOperator::UNION ? " UNION" : op == SetOperator::INTERSECT ? " INTERSECT" : " EXCEPT") +
                   (s.unionAll[i - 1] ? " ALL " : " ") + toString(s.parts[i]);
        }
        return out;
    }
    case StatementKind::EXPLAIN: {
        const auto& s = statement.as<ExplainStatement>();
        static const char* names[] = {"EXPLAIN ", "EXPLAIN LOGICAL ", "PROFILE "};
        return names[static_cast<int>(s.explain)] + toString(*s.statement);
    }
    case StatementKind::CREATE_NODE_TABLE: {
        const auto& s = statement.as<CreateNodeTableStatement>();
        std::string out = std::string("CREATE NODE TABLE ") + (s.ifNotExists ? "IF NOT EXISTS " : "") +
                          quoteName(s.tableName);
        if (s.asQuery) {
            return out + " AS " + toString(*s.asQuery);
        }
        std::vector<std::string> elements;
        // Normalised: the primary key is always written as a table element.
        for (const ColumnDefinition& c : s.columns) {
            elements.push_back(columnDefinition(c, false));
        }
        std::vector<std::string> keyNames;
        for (const auto& k : s.compositeKey) {
            keyNames.push_back(quoteName(k));
        }
        elements.push_back("PRIMARY KEY (" + (s.compositeKey.empty() ? quoteName(s.primaryKey) : join(keyNames, ", ")) + ")" +
                           (s.temporal.withoutOverlaps ? " WITHOUT OVERLAPS" : ""));
        for (const auto& c : s.constraints) {
            elements.push_back(tableConstraint(c));
        }
        return out + " (" + join(elements, ", ") + temporalTable(s.temporal) + ")" +
               systemVersioning(s.temporal);
    }
    case StatementKind::CREATE_REL_TABLE: {
        const auto& s = statement.as<CreateRelTableStatement>();
        std::string out = std::string("CREATE REL TABLE ") + (s.group ? "GROUP " : "") +
                          (s.ifNotExists ? "IF NOT EXISTS " : "") + quoteName(s.tableName);
        std::vector<std::string> elements;
        for (const RelConnection& c : s.connections) {
            elements.push_back(connection(c));
        }
        for (const ColumnDefinition& c : s.columns) {
            elements.push_back(columnDefinition(c));
        }
        if (!s.multiplicity.empty()) {
            elements.push_back(s.multiplicity);
        }
        for (const auto& c : s.constraints) {
            elements.push_back(tableConstraint(c));
        }
        out += " (" + join(elements, ", ") + temporalTable(s.temporal) + ")" +
               systemVersioning(s.temporal);
        if (!s.options.empty()) {
            out += " WITH " + optionList(s.options);
        }
        if (s.asQuery) {
            out += " AS " + toString(*s.asQuery);
        }
        return out;
    }
    case StatementKind::CREATE_SEQUENCE: {
        const auto& s = statement.as<CreateSequenceStatement>();
        std::string out = std::string("CREATE SEQUENCE ") + (s.ifNotExists ? "IF NOT EXISTS " : "") +
                          quoteName(s.name);
        if (!s.startWith.empty()) out += " START " + s.startWith;
        if (!s.incrementBy.empty()) out += " INCREMENT " + s.incrementBy;
        if (!s.minValue.empty()) out += " MINVALUE " + s.minValue;
        if (!s.maxValue.empty()) out += " MAXVALUE " + s.maxValue;
        if (s.cycle) out += " CYCLE";
        return out;
    }
    case StatementKind::CREATE_TYPE: {
        const auto& s = statement.as<CreateTypeStatement>();
        return "CREATE TYPE " + quoteName(s.name) + " AS " + s.type.toString();
    }
    case StatementKind::CREATE_MACRO: {
        const auto& s = statement.as<CreateMacroStatement>();
        std::vector<std::string> params;
        for (const MacroParameter& p : s.params) {
            params.push_back(quoteName(p.name) + (p.defaultValue ? " := " + toString(*p.defaultValue) : ""));
        }
        return "CREATE MACRO " + quoteName(s.name) + "(" + join(params, ", ") + ") AS " + toString(*s.body);
    }
    case StatementKind::DROP: {
        const auto& s = statement.as<DropStatement>();
        static const char* kinds[] = {"TABLE", "SEQUENCE", "MACRO", "TYPE", "INDEX", "CONSTRAINT"};
        return std::string("DROP ") + kinds[static_cast<int>(s.dropKind)] +
               (s.ifExists ? " IF EXISTS " : " ") + quoteName(s.name);
    }
    case StatementKind::ALTER_TABLE: {
        const auto& s = statement.as<AlterTableStatement>();
        std::string out = "ALTER TABLE " + quoteName(s.tableName) + " ";
        switch (s.action) {
        case AlterAction::ADD_COLUMN:
            return out + "ADD " + (s.ifNotExists ? "IF NOT EXISTS " : "") + columnDefinition(s.column);
        case AlterAction::DROP_COLUMN:
            return out + "DROP " + (s.ifExists ? "IF EXISTS " : "") + quoteName(s.name);
        case AlterAction::RENAME_TABLE: return out + "RENAME TO " + quoteName(s.newName);
        case AlterAction::RENAME_COLUMN:
            return out + "RENAME " + quoteName(s.name) + " TO " + quoteName(s.newName);
        case AlterAction::ADD_CONNECTION:
            return out + "ADD " + (s.ifNotExists ? "IF NOT EXISTS " : "") + connection(s.connection);
        case AlterAction::DROP_CONNECTION:
            return out + "DROP " + (s.ifExists ? "IF EXISTS " : "") + connection(s.connection);
        case AlterAction::ADD_EVENT_TIME: return out + "ADD EVENT TIME (" + quoteName(s.columns[0]) + ")";
        case AlterAction::DROP_EVENT_TIME: return out + "DROP EVENT TIME";
        case AlterAction::ADD_VALID_TIME:
            return out + "ADD VALID TIME (" + quoteName(s.columns[0]) + ", " + quoteName(s.columns[1]) + ")";
        case AlterAction::DROP_VALID_TIME: return out + "DROP VALID TIME";
        case AlterAction::ADD_SYSTEM_VERSIONING: return out + "ADD SYSTEM VERSIONING";
        case AlterAction::DROP_SYSTEM_VERSIONING: return out + "DROP SYSTEM VERSIONING";
        case AlterAction::SET_HISTORY_RETENTION:
            return out + "SET HISTORY RETENTION " + toString(*s.retention);
        }
        return "?";
    }
    case StatementKind::CREATE_INDEX: {
        const auto& s = statement.as<CreateIndexStatement>();
        std::string out = std::string("CREATE ") + (s.constraint ? "CONSTRAINT " : "INDEX ") +
                          (s.name.empty() ? "" : quoteName(s.name) + " ") + (s.ifNotExists ? "IF NOT EXISTS " : "") + "FOR ";
        const auto v = quoteName(s.variable);
        out += s.rel ? "()-[" + v + ":" + quoteName(s.label) + "]-()" : "(" + v + ":" + quoteName(s.label) + ")";
        std::vector<std::string> props;
        for (const auto& p : s.properties) {
            props.push_back(v + "." + quoteName(p));
        }
        if (!s.constraint) {
            return out + " ON (" + join(props, ", ") + ")";
        }
        switch (s.constraintKind) {
        case ConstraintKind::CHECK: return out + " REQUIRE CHECK (" + toString(*s.check) + ")";
        case ConstraintKind::UNIQUE: return out + " REQUIRE (" + join(props, ", ") + ") IS UNIQUE";
        case ConstraintKind::NOT_NULL: return out + " REQUIRE (" + join(props, ", ") + ") IS NOT NULL";
        }
        return out;
    }
    case StatementKind::COMMENT_ON: {
        const auto& s = statement.as<CommentOnStatement>();
        return "COMMENT ON TABLE " + quoteName(s.tableName) + " IS " + quoteString(s.comment);
    }
    case StatementKind::COPY_FROM: {
        const auto& s = statement.as<CopyFromStatement>();
        std::string out = "COPY " + quoteName(s.tableName);
        if (s.hasColumnList) {
            std::vector<std::string> cols;
            for (const std::string& c : s.columns) {
                cols.push_back(quoteName(c));
            }
            out += " (" + join(cols, ", ") + ")";
        }
        out += " FROM " + dataSource(s.source);
        if (s.byColumn) {
            out += " BY COLUMN";
        }
        if (!s.options.empty()) {
            out += " " + optionList(s.options);
        }
        return out;
    }
    case StatementKind::COPY_TO: {
        const auto& s = statement.as<CopyToStatement>();
        std::string out = "COPY " + (s.query ? "(" + toString(*s.query) + ")" : quoteName(s.tableName)) +
                          " TO " + quoteString(s.path);
        if (!s.options.empty()) {
            out += " " + optionList(s.options);
        }
        return out;
    }
    case StatementKind::TRANSACTION: {
        static const char* names[] = {"BEGIN TRANSACTION", "BEGIN TRANSACTION READ ONLY", "COMMIT",
                                      "ROLLBACK", "CHECKPOINT"};
        return names[static_cast<int>(statement.as<TransactionStatement>().action)];
    }
    case StatementKind::SET_CONFIG: {
        const auto& s = statement.as<SetConfigStatement>();
        return "CALL " + quoteName(s.option) + " = " + toString(*s.value);
    }
    case StatementKind::ATTACH: {
        const auto& s = statement.as<AttachStatement>();
        std::string out = "ATTACH " + quoteString(s.path);
        if (!s.alias.empty()) {
            out += " AS " + quoteName(s.alias);
        }
        if (!s.options.empty()) {
            out += " " + optionList(s.options);
        }
        return out;
    }
    case StatementKind::DETACH: return "DETACH " + quoteName(statement.as<DetachStatement>().name);
    case StatementKind::USE: return "USE " + quoteName(statement.as<UseStatement>().name);
    case StatementKind::EXTENSION: {
        const auto& s = statement.as<ExtensionStatement>();
        switch (s.action) {
        case ExtensionAction::INSTALL:
            return std::string(s.force ? "FORCE INSTALL " : "INSTALL ") + quoteName(s.name) +
                   (s.fromUrl.empty() ? "" : " FROM " + quoteString(s.fromUrl));
        case ExtensionAction::LOAD:
            return "LOAD EXTENSION " + (s.isPath ? quoteString(s.name) : quoteName(s.name));
        case ExtensionAction::UNINSTALL: return "UNINSTALL " + quoteName(s.name);
        case ExtensionAction::UPDATE: return "UPDATE " + quoteName(s.name);
        }
        return "?";
    }
    case StatementKind::EXPORT_DATABASE: {
        const auto& s = statement.as<ExportDatabaseStatement>();
        return "EXPORT DATABASE " + quoteString(s.path) + (s.options.empty() ? "" : " " + optionList(s.options));
    }
    case StatementKind::IMPORT_DATABASE:
        return "IMPORT DATABASE " + quoteString(statement.as<ImportDatabaseStatement>().path);
    }
    return "?";
}

} // namespace creekdb::parser
