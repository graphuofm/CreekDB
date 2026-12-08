#include "cypher_gen.h"

#include <algorithm>

namespace creekdb::tsuite {

const GenTable* GenSchema::find(const std::string& name) const {
    for (const auto& t : tables) {
        if (t.name == name) {
            return &t;
        }
    }
    return nullptr;
}

std::vector<const GenTable*> GenSchema::nodes() const {
    std::vector<const GenTable*> out;
    for (const auto& t : tables) {
        if (!t.isRel) {
            out.push_back(&t);
        }
    }
    return out;
}

std::vector<const GenTable*> GenSchema::rels() const {
    std::vector<const GenTable*> out;
    for (const auto& t : tables) {
        if (t.isRel) {
            out.push_back(&t);
        }
    }
    return out;
}

std::vector<const GenTable*> GenSchema::relsFrom(const std::string& node) const {
    std::vector<const GenTable*> out;
    for (const auto& t : tables) {
        if (!t.isRel) {
            continue;
        }
        for (const auto& [a, b] : t.ends) {
            if (a == node || b == node) {
                out.push_back(&t);
                break;
            }
        }
    }
    return out;
}

std::string QNode::render() const {
    if (dropped) {
        return "";
    }
    std::string out;
    size_t kid = 0;
    for (char c : format) {
        if (c == '\x01') {
            out += kids.at(kid++)->render();
        } else {
            out += c;
        }
    }
    return out;
}

std::string defaultLiteral(GType type) {
    switch (type) {
    case GType::INT:
        return "1";
    case GType::DOUBLE:
        return "1.5";
    case GType::STRING:
        return "'a'";
    case GType::BOOL:
        return "true";
    case GType::DATE:
        return "date('2020-01-01')";
    case GType::TIMESTAMP:
        return "timestamp('2020-01-01 00:00:00')";
    case GType::INTERVAL:
        return "interval('1 day')";
    case GType::LIST_INT:
        return "[1, 2]";
    case GType::LIST_STRING:
        return "['a', 'b']";
    default:
        return "NULL";
    }
}

std::string CypherGenerator::freshVar(const char* prefix) {
    return std::string(prefix) + std::to_string(counter_++);
}

QPtr CypherGenerator::leaf(std::string text, GType type, bool isExpr) {
    auto n = std::make_shared<QNode>();
    n->format = std::move(text);
    n->type = type;
    n->isExpr = isExpr;
    return n;
}

QPtr CypherGenerator::node(std::string format, std::vector<QPtr> kids, GType type, bool isExpr) {
    auto n = std::make_shared<QNode>();
    n->format = std::move(format);
    n->kids = std::move(kids);
    n->type = type;
    n->isExpr = isExpr;
    return n;
}

QPtr CypherGenerator::optionalPart(std::string format, std::vector<QPtr> kids) {
    auto n = node(std::move(format), std::move(kids));
    n->optional = true;
    return n;
}

QPtr CypherGenerator::fn(const std::string& name, std::vector<QPtr> args, GType type) {
    note("fn:" + name);
    std::string f = name + "(";
    for (size_t i = 0; i < args.size(); i++) {
        f += i ? ", \x01" : "\x01";
    }
    return node(f + ")", std::move(args), type, true);
}

QPtr CypherGenerator::op(const std::string& name, QPtr a, QPtr b, GType type) {
    note("op:" + name);
    return node("(\x01 " + name + " \x01)", {std::move(a), std::move(b)}, type, true);
}

GType CypherGenerator::scalarType() {
    static const std::vector<GType> types{GType::INT, GType::INT, GType::INT, GType::DOUBLE, GType::STRING, GType::STRING,
        GType::BOOL, GType::DATE, GType::TIMESTAMP, GType::INTERVAL, GType::LIST_INT, GType::LIST_STRING};
    return pick(types);
}

QPtr CypherGenerator::literal(GType type) {
    switch (type) {
    case GType::INT: {
        static const std::vector<int64_t> v{0, 1, 2, 3, 5, 7, 10, 42, 100, -1, -3, 1000};
        return leaf(std::to_string(pick(v)), type, true);
    }
    case GType::DOUBLE: {
        static const std::vector<std::string> v{"0.5", "1.5", "2.25", "-1.5", "100.125", "3.0"};
        return leaf(pick(v), type, true);
    }
    case GType::STRING: {
        static const std::vector<std::string> v{"'a'", "'b'", "'alpha'", "'x y'", "'Zeta'", "''", "'n1'", "'n12'", "'ab;cd'"};
        return leaf(pick(v), type, true);
    }
    case GType::BOOL:
        return leaf(chance(50) ? "true" : "false", type, true);
    case GType::DATE: {
        static const std::vector<std::string> v{"date('2020-01-01')", "date('2021-06-15')", "date('1999-12-31')", "date('2024-02-29')"};
        return leaf(pick(v), type, true);
    }
    case GType::TIMESTAMP: {
        static const std::vector<std::string> v{"timestamp('2020-01-01 00:00:00')", "timestamp('2021-06-15 12:30:45')", "timestamp('1999-12-31 23:59:59')"};
        return leaf(pick(v), type, true);
    }
    case GType::INTERVAL: {
        static const std::vector<std::string> v{"interval('1 day')", "interval('2 hours')", "interval('3 days 4 hours')", "interval('90 minutes')"};
        return leaf(pick(v), type, true);
    }
    case GType::LIST_INT: {
        static const std::vector<std::string> v{"[1, 2, 3]", "[5]", "[0, 10, 20, 30]", "[3, 1, 2, 3]"};
        return leaf(pick(v), type, true);
    }
    case GType::LIST_STRING: {
        static const std::vector<std::string> v{"['a', 'b']", "['x']", "['c', 'a', 'b', 'a']"};
        return leaf(pick(v), type, true);
    }
    default:
        return leaf("NULL", type, true);
    }
}

std::optional<QPtr> CypherGenerator::columnOf(GType type, const Scope& scope) {
    std::vector<std::string> options;
    for (const auto& v : scope) {
        if (v.type == type) {
            options.push_back(v.name);
        }
        if ((v.type == GType::NODE || v.type == GType::REL) && !v.table.empty()) {
            const auto* t = schema_.find(v.table);
            for (const auto& c : t->columns) {
                if (c.type == type) {
                    options.push_back(v.name + "." + c.name);
                }
            }
        }
    }
    if (options.empty()) {
        return std::nullopt;
    }
    return leaf(pick(options), type, true);
}

// The reference's CASE WHEN <bool column> takes the wrong branch (reference bug R1); CASE WHEN x = true is right.
QPtr CypherGenerator::whenCondition(const Scope& scope, int depth) {
    return node("((\x01) = true)", {expr(GType::BOOL, scope, depth)}, GType::BOOL, true);
}

// The rest of guide/07 §4, by return type: format (one \x01 per argument) and the argument types.
namespace {
struct FnShape {
    const char* name;
    const char* format;
    std::vector<GType> args;
};
using G = GType;
const std::map<GType, std::vector<FnShape>>& functionTable() {
    static const std::map<GType, std::vector<FnShape>> table = {
        {G::INT, {{"bitwise_xor", "bitwise_xor(\x01, 3)", {G::INT}}, {"bitwise_and", "bitwise_and(\x01, 7)", {G::INT}}, {"bitwise_or", "bitwise_or(\x01, 8)", {G::INT}},
                     {"bitshift_left", "bitshift_left(\x01 % 1000, 2)", {G::INT}}, {"bitshift_right", "bitshift_right(\x01, 1)", {G::INT}}, {"negate", "negate(\x01)", {G::INT}},
                     {"factorial", "factorial(abs(\x01) % 6)", {G::INT}}, {"list_element", "list_element(list_concat(\x01, [1, 2]), 1)", {G::LIST_INT}},
                     {"list_any_value", "list_any_value(list_concat([1], \x01))", {G::LIST_INT}}, {"list_unique", "list_unique(\x01)", {G::LIST_INT}},
                     {"list_indexof", "list_indexof(\x01, \x01)", {G::LIST_INT, G::INT}}, {"array_position", "array_position(\x01, \x01)", {G::LIST_INT, G::INT}},
                     {"array_indexof", "array_indexof(\x01, \x01)", {G::LIST_INT, G::INT}}, {"to_int64", "to_int64(\x01)", {G::INT}}, {"to_int32", "to_int32(\x01 % 1000)", {G::INT}},
                     {"to_int16", "to_int16(\x01 % 1000)", {G::INT}}, {"to_int8", "to_int8(\x01 % 100)", {G::INT}}, {"to_uint64", "to_uint64(abs(\x01))", {G::INT}},
                     {"to_uint32", "to_uint32(abs(\x01) % 1000)", {G::INT}}, {"to_uint16", "to_uint16(abs(\x01) % 1000)", {G::INT}}, {"to_uint8", "to_uint8(abs(\x01) % 100)", {G::INT}},
                     {"to_int128", "to_int128(\x01)", {G::INT}}, {"to_uint128", "to_uint128(abs(\x01))", {G::INT}}, {"century", "century(\x01)", {G::TIMESTAMP}},
                     {"to_epoch_ms", "to_epoch_ms(\x01)", {G::TIMESTAMP}}, {"datepart", "datepart('day', \x01)", {G::DATE}}, {"octet_length", "octet_length(encode(\x01))", {G::STRING}},
                     {"hash", "hash(\x01)", {G::INT}}, {"ifnull", "ifnull(\x01, \x01)", {G::INT, G::INT}}, {"constant_or_null", "constant_or_null(\x01, \x01)", {G::INT, G::INT}},
                     {"cardinality", "cardinality(map([1, 2], [\x01, \x01]))", {G::INT, G::INT}}, {"struct_extract", "struct_extract({a: \x01, b: 1}, 'a')", {G::INT}},
                     {"list_extract", "list_extract(list_concat(\x01, [1]), 1)", {G::LIST_INT}}, {"size", "size(string_split(\x01, ';'))", {G::STRING}}}},
        {G::DOUBLE, {{"acos", "acos(sin(\x01))", {G::DOUBLE}}, {"asin", "asin(cos(\x01))", {G::DOUBLE}}, {"tan", "tan(\x01)", {G::DOUBLE}}, {"cot", "cot(abs(\x01) + 1.0)", {G::DOUBLE}},
                        {"log", "log(abs(\x01) + 1.0)", {G::DOUBLE}}, {"log10", "log10(abs(\x01) + 1.0)", {G::DOUBLE}}, {"atan2", "atan2(\x01, \x01)", {G::DOUBLE, G::DOUBLE}}, {"pi", "(pi() + \x01)", {G::DOUBLE}},
                        {"gamma", "gamma(abs(\x01) % 5 + 1)", {G::INT}}, {"lgamma", "lgamma(abs(\x01) % 5 + 1)", {G::INT}}, {"even", "even(\x01)", {G::DOUBLE}}, {"negate", "negate(\x01)", {G::DOUBLE}},
                        {"to_double", "to_double(\x01)", {G::INT}}, {"ceiling", "ceiling(\x01)", {G::DOUBLE}}}},
        {G::STRING, {{"tolower", "tolower(\x01)", {G::STRING}}, {"lcase", "lcase(\x01)", {G::STRING}}, {"toupper", "toupper(\x01)", {G::STRING}}, {"ucase", "ucase(\x01)", {G::STRING}},
                        {"substr", "substr(\x01, 1, 2)", {G::STRING}}, {"array_extract", "array_extract(\x01, 1)", {G::STRING}}, {"string", "string(\x01)", {G::INT}}, {"to_string", "to_string(\x01)", {G::DATE}},
                        {"decode", "decode(encode(\x01))", {G::STRING}}, {"typeof", "typeof(\x01)", {G::INT}}, {"nullif", "nullif(\x01, 'a')", {G::STRING}}, {"ifnull", "ifnull(\x01, 'z')", {G::STRING}}}},
        {G::BOOL, {{"prefix", "prefix(\x01, \x01)", {G::STRING, G::STRING}}, {"suffix", "suffix(\x01, \x01)", {G::STRING, G::STRING}}, {"starts_with", "starts_with(\x01, \x01)", {G::STRING, G::STRING}},
                      {"ends_with", "ends_with(\x01, \x01)", {G::STRING, G::STRING}}, {"contains", "contains(\x01, 'a')", {G::STRING}}, {"list_has", "list_has(\x01, \x01)", {G::LIST_INT, G::INT}},
                      {"array_contains", "array_contains(\x01, \x01)", {G::LIST_INT, G::INT}}, {"array_has", "array_has(\x01, \x01)", {G::LIST_INT, G::INT}}, {"equals", "equals(\x01, \x01)", {G::INT, G::INT}},
                      {"not_equals", "not_equals(\x01, \x01)", {G::INT, G::INT}}, {"greater_than", "greater_than(\x01, \x01)", {G::INT, G::INT}}, {"greater_than_equals", "greater_than_equals(\x01, \x01)", {G::INT, G::INT}},
                      {"less_than", "less_than(\x01, \x01)", {G::INT, G::INT}}, {"less_than_equals", "less_than_equals(\x01, \x01)", {G::INT, G::INT}}}},
        {G::DATE, {{"to_date", "to_date(CAST(\x01 AS STRING))", {G::DATE}}, {"date", "date(CAST(\x01 AS STRING))", {G::DATE}}, {"datetrunc", "datetrunc('month', \x01)", {G::DATE}}}},
        {G::TIMESTAMP, {{"to_timestamp", "to_timestamp(abs(\x01) % 1000000)", {G::INT}}, {"epoch_ms", "epoch_ms(abs(\x01) % 1000000)", {G::INT}}, {"timestamp", "timestamp(CAST(\x01 AS STRING))", {G::TIMESTAMP}}}},
        {G::INTERVAL, {{"to_years", "to_years(abs(\x01) % 5)", {G::INT}}, {"to_months", "to_months(abs(\x01) % 12)", {G::INT}}, {"to_minutes", "to_minutes(abs(\x01) % 60)", {G::INT}},
                          {"to_seconds", "to_seconds(abs(\x01) % 60)", {G::INT}}, {"to_milliseconds", "to_milliseconds(abs(\x01) % 1000)", {G::INT}}, {"to_microseconds", "to_microseconds(abs(\x01) % 1000)", {G::INT}}}},
        {G::LIST_INT, {{"list_cat", "list_cat(\x01, \x01)", {G::LIST_INT, G::LIST_INT}}, {"array_concat", "array_concat(\x01, \x01)", {G::LIST_INT, G::LIST_INT}}, {"array_cat", "array_cat(\x01, \x01)", {G::LIST_INT, G::LIST_INT}},
                          {"array_append", "array_append(\x01, \x01)", {G::LIST_INT, G::INT}}, {"array_prepend", "array_prepend(\x01, \x01)", {G::LIST_INT, G::INT}}, {"array_push_back", "array_push_back(\x01, \x01)", {G::LIST_INT, G::INT}},
                          {"array_push_front", "array_push_front(\x01, \x01)", {G::LIST_INT, G::INT}}, {"list_slice", "list_slice(\x01, 1, 2)", {G::LIST_INT}}, {"range", "range(0, 6, 2)", {}}}},
        {G::LIST_STRING, {{"str_split", "str_split(\x01, ';')", {G::STRING}}, {"string_to_array", "string_to_array(\x01, ';')", {G::STRING}}, {"list_distinct", "list_sort(list_distinct(\x01))", {G::LIST_STRING}}}},
    };
    return table;
}
} // namespace

QPtr CypherGenerator::tableFunction(GType type, const Scope& s, int d) {
    const auto& shapes = functionTable().at(type);
    const auto& shape = shapes[rng_() % shapes.size()];
    note(std::string("fn:") + shape.name);
    std::vector<QPtr> args;
    for (GType a : shape.args) {
        args.push_back(expr(a, s, d));
    }
    return node(shape.format, std::move(args), type, true);
}

QPtr CypherGenerator::expr(GType type, const Scope& scope, int depth) {
    if (depth <= 0 || chance(25)) {
        if (chance(75)) {
            if (auto c = columnOf(type, scope)) {
                return *c;
            }
        }
        return literal(type);
    }
    // Forms that work for any type.
    if (chance(6)) {
        note("exp:CASE");
        return node("CASE WHEN \x01 THEN \x01 ELSE \x01 END", {whenCondition(scope, depth - 1), expr(type, scope, depth - 1), expr(type, scope, depth - 1)}, type, true);
    }
    if (chance(3)) {
        note("exp:simple CASE");
        auto a = expr(GType::INT, scope, depth - 1);
        return node("CASE \x01 WHEN \x01 THEN \x01 ELSE \x01 END", {a, literal(GType::INT), expr(type, scope, depth - 1), expr(type, scope, depth - 1)}, type, true);
    }
    if (chance(4)) {
        return fn("coalesce", {expr(type, scope, depth - 1), expr(type, scope, depth - 1)}, type);
    }
    if (chance(20) && functionTable().count(type)) {
        return tableFunction(type, scope, depth - 1);
    }
    switch (type) {
    case GType::INT:
        return intExpr(scope, depth - 1);
    case GType::DOUBLE:
        return doubleExpr(scope, depth - 1);
    case GType::STRING:
        return stringExpr(scope, depth - 1);
    case GType::BOOL:
        return boolExpr(scope, depth - 1);
    case GType::DATE:
        return dateExpr(scope, depth - 1);
    case GType::TIMESTAMP:
        return timestampExpr(scope, depth - 1);
    case GType::INTERVAL:
        return intervalExpr(scope, depth - 1);
    case GType::LIST_INT:
        return listIntExpr(scope, depth - 1);
    case GType::LIST_STRING:
        return listStringExpr(scope, depth - 1);
    default:
        return literal(type);
    }
}

QPtr CypherGenerator::intExpr(const Scope& s, int d) {
    auto i = [&] { return expr(GType::INT, s, d); };
    switch (uniform(26)) {
    case 0:
    case 1:
        return op("+", i(), i(), GType::INT);
    case 2:
        return op("-", i(), i(), GType::INT);
    case 3:
        return op("*", i(), literal(GType::INT), GType::INT);
    case 4:
        return op("%", i(), leaf(std::to_string(1 + uniform(9)), GType::INT, true), GType::INT);
    case 5:
        return op("/", i(), leaf(std::to_string(1 + uniform(9)), GType::INT, true), GType::INT);
    case 6:
        return fn("abs", {i()}, GType::INT);
    case 7:
        return fn("sign", {i()}, GType::INT);
    case 8:
        return fn("size", {expr(GType::STRING, s, d)}, GType::INT);
    case 9:
        return fn("size", {expr(GType::LIST_INT, s, d)}, GType::INT);
    case 10:
        return node("CAST(\x01 AS INT64)", {expr(GType::DOUBLE, s, d)}, GType::INT, true);
    case 11:
        return fn("date_part", {leaf(chance(50) ? "'year'" : "'month'"), expr(GType::DATE, s, d)}, GType::INT);
    case 12:
        return op("&", i(), literal(GType::INT), GType::INT);
    case 13:
        return op("|", i(), literal(GType::INT), GType::INT);
    case 14:
        return op("<<", i(), leaf(std::to_string(uniform(4)), GType::INT, true), GType::INT);
    case 15:
        return op(">>", i(), leaf(std::to_string(uniform(4)), GType::INT, true), GType::INT);
    case 16:
        return fn("list_sum", {expr(GType::LIST_INT, s, d)}, GType::INT);
    case 17:
        return node("list_concat(\x01, [1, 2, 3])[\x01]", {expr(GType::LIST_INT, s, d), leaf(std::to_string(1 + uniform(3)), GType::INT, true)}, GType::INT, true);
    case 18:
        return fn("nullif", {i(), literal(GType::INT)}, GType::INT);
    case 19:
        return node("-(\x01)", {i()}, GType::INT, true);
    case 20:
        return fn("list_position", {expr(GType::LIST_INT, s, d), i()}, GType::INT);
    case 21:
        return fn("levenshtein", {expr(GType::STRING, s, d), expr(GType::STRING, s, d)}, GType::INT);
    case 22:
        return op("+", i(), i(), GType::INT);
    case 23:
        return op("-", i(), i(), GType::INT);
    case 24:
        return node("CAST(\x01 AS INT64)", {fn("list_product", {expr(GType::LIST_INT, s, d)}, GType::INT)}, GType::INT, true);
    default:
        return fn("abs", {i()}, GType::INT);
    }
}

QPtr CypherGenerator::doubleExpr(const Scope& s, int d) {
    auto x = [&] { return expr(GType::DOUBLE, s, d); };
    switch (uniform(20)) {
    case 0:
        return op("+", x(), x(), GType::DOUBLE);
    case 1:
        return op("-", x(), x(), GType::DOUBLE);
    case 2:
        return op("*", x(), literal(GType::DOUBLE), GType::DOUBLE);
    case 3:
        return op("/", x(), leaf("2.0", GType::DOUBLE, true), GType::DOUBLE);
    case 4:
        return fn("sqrt", {fn("abs", {x()}, GType::DOUBLE)}, GType::DOUBLE);
    case 5:
        return fn("round", {x(), leaf(std::to_string(uniform(3)))}, GType::DOUBLE);
    case 6:
        return fn("floor", {x()}, GType::DOUBLE);
    case 7:
        return fn("ceil", {x()}, GType::DOUBLE);
    case 8:
        return fn("sin", {x()}, GType::DOUBLE);
    case 9:
        return fn("cos", {x()}, GType::DOUBLE);
    case 10:
        return fn("ln", {op("+", fn("abs", {x()}, GType::DOUBLE), leaf("1.0", GType::DOUBLE, true), GType::DOUBLE)}, GType::DOUBLE);
    case 11:
        return fn("log2", {op("+", fn("abs", {x()}, GType::DOUBLE), leaf("1.0", GType::DOUBLE, true), GType::DOUBLE)}, GType::DOUBLE);
    case 12:
        return node("CAST(\x01 AS DOUBLE)", {expr(GType::INT, s, d)}, GType::DOUBLE, true);
    case 13:
        return fn("atan", {x()}, GType::DOUBLE);
    case 14:
        return fn("degrees", {x()}, GType::DOUBLE);
    case 15:
        return fn("radians", {x()}, GType::DOUBLE);
    case 16:
        return fn("abs", {x()}, GType::DOUBLE);
    case 17:
        return fn("pow", {x(), leaf("2", GType::INT, true)}, GType::DOUBLE);
    case 18:
        return op("^", x(), leaf("2", GType::INT, true), GType::DOUBLE);
    default:
        return fn("cbrt", {x()}, GType::DOUBLE);
    }
}

QPtr CypherGenerator::stringExpr(const Scope& s, int d) {
    auto x = [&] { return expr(GType::STRING, s, d); };
    switch (uniform(28)) {
    case 0:
        return fn("upper", {x()}, GType::STRING);
    case 1:
        return fn("lower", {x()}, GType::STRING);
    case 2:
        return fn("trim", {expr(GType::STRING, s, 0)}, GType::STRING);
    case 3:
        return fn("ltrim", {expr(GType::STRING, s, 0)}, GType::STRING);
    case 4:
        return fn("rtrim", {expr(GType::STRING, s, 0)}, GType::STRING);
    case 5:
        return fn("reverse", {x()}, GType::STRING);
    case 6:
        return fn("substring", {x(), leaf(std::to_string(1 + uniform(3))), leaf(std::to_string(1 + uniform(4)))}, GType::STRING);
    case 7:
        return fn("left", {x(), leaf(std::to_string(uniform(4)))}, GType::STRING);
    case 8:
        return fn("right", {x(), leaf(std::to_string(uniform(4)))}, GType::STRING);
    case 9:
        return fn("concat", {x(), x()}, GType::STRING);
    case 10:
        // NULL + s differs from the reference on purpose (D15): both operands are strings here.
        note("op:+");
        return node("(coalesce(\x01, 'q') + coalesce(\x01, 'q'))", {x(), x()}, GType::STRING, true);
    case 11:
        return fn("repeat", {x(), leaf(std::to_string(uniform(3)))}, GType::STRING);
    case 12:
        return fn("lpad", {x(), leaf(std::to_string(1 + uniform(6))), leaf("'*'")}, GType::STRING);
    case 13:
        return fn("rpad", {x(), leaf(std::to_string(1 + uniform(6))), leaf("'*'")}, GType::STRING);
    case 14:
        return fn("initcap", {x()}, GType::STRING);
    case 15:
        return fn("split_part", {x(), leaf("';'"), leaf(std::to_string(1 + uniform(2)))}, GType::STRING);
    case 16:
        return fn("regexp_replace", {x(), leaf("'[aeiou]'"), leaf("'_'")}, GType::STRING);
    case 17:
        return fn("regexp_extract", {literal(GType::STRING), leaf("'[a-z]+'")}, GType::STRING);
    case 18:
        return fn("concat_ws", {leaf("'-'"), x(), x()}, GType::STRING);
    case 19:
        return node("CAST(\x01 AS STRING)", {expr(GType::INT, s, d)}, GType::STRING, true);
    case 20:
        return node("CAST(\x01 AS STRING)", {expr(GType::DATE, s, d)}, GType::STRING, true);
    case 21:
        return node("list_concat(\x01, ['p', 'q'])[\x01]", {expr(GType::LIST_STRING, s, d), leaf(std::to_string(1 + uniform(2)), GType::INT, true)}, GType::STRING, true);
    case 22:
        return fn("md5", {x()}, GType::STRING);
    case 23:
        return fn("sha256", {x()}, GType::STRING);
    case 24:
        return fn("dayname", {expr(GType::DATE, s, d)}, GType::STRING);
    case 25:
        return fn("monthname", {expr(GType::DATE, s, d)}, GType::STRING);
    case 26:
        return fn("list_to_string", {leaf("','"), expr(GType::LIST_STRING, s, d)}, GType::STRING);
    default:
        return node("CAST(\x01 AS STRING)", {expr(GType::TIMESTAMP, s, d)}, GType::STRING, true);
    }
}

QPtr CypherGenerator::boolExpr(const Scope& s, int d) {
    auto b = [&] { return expr(GType::BOOL, s, d); };
    auto compare = [&](GType t) {
        static const std::vector<std::string> ops{"=", "<>", "<", "<=", ">", ">="};
        return op(pick(ops), expr(t, s, d), expr(t, s, d), GType::BOOL);
    };
    switch (uniform(26)) {
    case 0:
    case 1:
    case 2:
        return compare(GType::INT);
    case 3:
        return op(chance(50) ? "<" : ">", expr(GType::DOUBLE, s, d), expr(GType::DOUBLE, s, d), GType::BOOL);
    case 4:
        return compare(GType::STRING);
    case 5:
        return compare(GType::DATE);
    case 6:
        return compare(GType::TIMESTAMP);
    case 7:
        return op("AND", b(), b(), GType::BOOL);
    case 8:
        return op("OR", b(), b(), GType::BOOL);
    case 9:
        return op("XOR", b(), b(), GType::BOOL);
    case 10:
        note("op:NOT");
        return node("(NOT \x01)", {b()}, GType::BOOL, true);
    case 11: {
        note("op:IS NULL");
        const GType t = scalarType();
        return node("(\x01 IS NULL)", {expr(t, s, d)}, GType::BOOL, true);
    }
    case 12: {
        note("op:IS NOT NULL");
        const GType t = scalarType();
        return node("(\x01 IS NOT NULL)", {expr(t, s, d)}, GType::BOOL, true);
    }
    case 13:
        return op("STARTS WITH", expr(GType::STRING, s, d), expr(GType::STRING, s, 0), GType::BOOL);
    case 14:
        return op("ENDS WITH", expr(GType::STRING, s, d), expr(GType::STRING, s, 0), GType::BOOL);
    case 15:
        // CONTAINS '' differs from the reference on purpose (D13): the needle is never empty.
        note("op:CONTAINS");
        return node("(\x01 CONTAINS 'a')", {expr(GType::STRING, s, d)}, GType::BOOL, true);
    case 16:
        note("op:=~");
        return node("(\x01 =~ '.*a.*')", {expr(GType::STRING, s, d)}, GType::BOOL, true);
    case 17:
        note("op:IN");
        return node("(\x01 IN \x01)", {expr(GType::INT, s, d), expr(GType::LIST_INT, s, d)}, GType::BOOL, true);
    case 18:
        return fn("list_contains", {expr(GType::LIST_INT, s, d), expr(GType::INT, s, d)}, GType::BOOL);
    case 19: {
        static const std::vector<std::string> q{"ALL", "ANY", "NONE", "SINGLE"};
        const auto& word = pick(q);
        const auto column = columnOf(GType::LIST_INT, s);
        if (!column) {
            return compare(GType::INT);
        }
        note("exp:" + word);
        const auto var = freshVar("x");
        Scope inner;
        inner.push_back({var, GType::INT, ""});
        return node(word + "(" + var + " IN \x01 WHERE \x01)", {*column, expr(GType::BOOL, inner, d)}, GType::BOOL, true);
    }
    case 20:
        return compare(GType::INT);
    case 21:
        return fn("regexp_full_match", {expr(GType::STRING, s, d), leaf("'[a-z]+'")}, GType::BOOL);
    case 22:
        return fn("regexp_matches", {expr(GType::STRING, s, d), leaf("'[0-9]'")}, GType::BOOL);
    case 23:
        return fn("list_has_all", {expr(GType::LIST_INT, s, d), expr(GType::LIST_INT, s, d)}, GType::BOOL);
    case 24: {
        for (const auto& v : s) {
            if (v.type == GType::PATH) {
                return fn(chance(50) ? "is_trail" : "is_acyclic", {leaf(v.name)}, GType::BOOL);
            }
        }
        return compare(GType::INT);
    }
    default:
        return compare(GType::INT);
    }
}

QPtr CypherGenerator::dateExpr(const Scope& s, int d) {
    auto x = [&] { return expr(GType::DATE, s, d); };
    switch (uniform(7)) {
    case 0:
        return op("+", x(), leaf(std::to_string(1 + uniform(400)), GType::INT, true), GType::DATE);
    case 1:
        return op("-", x(), leaf(std::to_string(1 + uniform(400)), GType::INT, true), GType::DATE);
    case 2:
        return fn("date_trunc", {leaf(chance(50) ? "'month'" : "'year'"), x()}, GType::DATE);
    case 3:
        return fn("last_day", {x()}, GType::DATE);
    case 4:
        return fn("greatest", {x(), x()}, GType::DATE);
    case 5:
        return fn("least", {x(), x()}, GType::DATE);
    default:
        return fn("make_date", {leaf(std::to_string(1990 + uniform(40))), leaf(std::to_string(1 + uniform(12))), leaf(std::to_string(1 + uniform(28)))}, GType::DATE);
    }
}

QPtr CypherGenerator::timestampExpr(const Scope& s, int d) {
    auto x = [&] { return expr(GType::TIMESTAMP, s, d); };
    switch (uniform(4)) {
    case 0:
        return op("+", x(), expr(GType::INTERVAL, s, d), GType::TIMESTAMP);
    case 1:
        return op("-", x(), expr(GType::INTERVAL, s, d), GType::TIMESTAMP);
    case 2:
        return fn("date_trunc", {leaf(chance(50) ? "'day'" : "'hour'"), x()}, GType::TIMESTAMP);
    default:
        return op("+", x(), expr(GType::INTERVAL, s, d), GType::TIMESTAMP);
    }
}

QPtr CypherGenerator::intervalExpr(const Scope& s, int d) {
    switch (uniform(3)) {
    case 0:
        return op("+", expr(GType::INTERVAL, s, d), expr(GType::INTERVAL, s, d), GType::INTERVAL);
    case 1:
        return fn("to_days", {leaf(std::to_string(uniform(30)))}, GType::INTERVAL);
    default:
        return fn("to_hours", {leaf(std::to_string(uniform(30)))}, GType::INTERVAL);
    }
}

QPtr CypherGenerator::listIntExpr(const Scope& s, int d) {
    auto l = [&] { return expr(GType::LIST_INT, s, d); };
    auto i = [&] { return expr(GType::INT, s, d); };
    switch (uniform(15)) {
    case 0:
        return fn("list_append", {l(), i()}, GType::LIST_INT);
    case 1:
        return fn("list_prepend", {l(), i()}, GType::LIST_INT);
    case 2:
        return fn("list_concat", {l(), l()}, GType::LIST_INT);
    case 3:
        return fn("list_sort", {l()}, GType::LIST_INT);
    case 4:
        return fn("list_reverse_sort", {l()}, GType::LIST_INT);
    case 5:
        return fn("list_sort", {fn("list_distinct", {l()}, GType::LIST_INT)}, GType::LIST_INT);
    case 6:
        return fn("list_reverse", {l()}, GType::LIST_INT);
    case 7:
        return fn("range", {leaf(std::to_string(uniform(3))), leaf(std::to_string(uniform(6)))}, GType::LIST_INT);
    case 8:
        note("exp:slice");
        return node("\x01[\x01:\x01]", {l(), leaf(std::to_string(1 + uniform(2)), GType::INT, true), leaf(std::to_string(1 + uniform(4)), GType::INT, true)}, GType::LIST_INT, true);
    case 9: {
        // No LIST_TRANSFORM or LIST_FILTER: the reference gives wrong lists (R15); TsDiffRegression checks ours.
        return fn("list_append", {l(), i()}, GType::LIST_INT);
    }
    case 10:
    case 11:
        return fn("list_prepend", {l(), i()}, GType::LIST_INT);
    case 12:
        return op("+", l(), l(), GType::LIST_INT);
    case 13:
        return fn("array_slice", {l(), leaf("1"), leaf("2")}, GType::LIST_INT);
    default: {
        return fn("list_append", {l(), i()}, GType::LIST_INT);
    }
    }
}

QPtr CypherGenerator::listStringExpr(const Scope& s, int d) {
    auto str = [&] { return expr(GType::STRING, s, d); };
    switch (uniform(5)) {
    case 0:
        return fn("string_split", {str(), leaf("';'")}, GType::LIST_STRING);
    case 1:
        return fn("list_sort", {expr(GType::LIST_STRING, s, d)}, GType::LIST_STRING);
    case 2:
        return fn("list_append", {expr(GType::LIST_STRING, s, d), str()}, GType::LIST_STRING);
    case 3:
        return fn("regexp_extract_all", {str(), leaf("'[a-z]+'")}, GType::LIST_STRING);
    default:
        return fn("regexp_split_to_array", {str(), leaf("' '")}, GType::LIST_STRING);
    }
}

QPtr CypherGenerator::subquery(const Scope& s, bool count) {
    // EXISTS / COUNT { MATCH (v)-[:R]->(:T) [WHERE ...] } anchored on a node of the scope.
    std::vector<Var> anchors;
    for (const auto& v : s) {
        if (v.type == GType::NODE && !v.table.empty() && !schema_.relsFrom(v.table).empty()) {
            anchors.push_back(v);
        }
    }
    if (anchors.empty()) {
        return count ? literal(GType::INT) : literal(GType::BOOL);
    }
    const auto& a = pick(anchors);
    lastAnchor_ = a;
    Scope inner = s;
    std::string toTable;
    std::string relText = "";
    const auto* rel = pick(schema_.relsFrom(a.table));
    bool forward = false;
    for (const auto& [from, to] : rel->ends) {
        if (from == a.table) {
            toTable = to;
            forward = true;
            break;
        }
    }
    if (!forward) {
        for (const auto& [from, to] : rel->ends) {
            if (to == a.table) {
                toTable = from;
                break;
            }
        }
    }
    const auto b = freshVar("n");
    inner.push_back({b, GType::NODE, toTable});
    const std::string pat = "(" + a.name + ")" + (forward ? "-[:" + rel->name + "]->" : "<-[:" + rel->name + "]-") + "(" + b + ":" + toTable + ")";
    note(count ? "clause:COUNT subquery" : "clause:EXISTS subquery");
    Scope own;
    own.push_back({b, GType::NODE, toTable});
    auto where = optionalPart(" WHERE \x01", {expr(GType::BOOL, own, 1)});
    return node(std::string(count ? "COUNT" : "EXISTS") + " { MATCH " + pat + matchToken_ + "\x01 }", {where}, count ? GType::INT : GType::BOOL, true);
}

QPtr CypherGenerator::nodePattern(Scope& scope, const std::string& table, std::string* varOut, bool) {
    // Reuse a variable of the same table sometimes (cycles, joins between pattern parts).
    if (chance(15)) {
        for (const auto& v : scope) {
            if (v.type == GType::NODE && v.table == table && !v.noCarry) {
                *varOut = v.name;
                return leaf("(" + v.name + ")");
            }
        }
    }
    const auto name = freshVar("n");
    *varOut = name;
    scope.push_back({name, GType::NODE, table});
    std::string text = "(" + name + ":" + table;
    if (chance(15)) {
        // A property equality.
        const auto* t = schema_.find(table);
        const auto& c = pick(t->columns);
        if (c.type == GType::INT || c.type == GType::STRING || c.type == GType::BOOL) {
            note("clause:node property map");
            auto lit = literal(c.type);
            return node(text + " {" + c.name + ": \x01})", {lit});
        }
    }
    return leaf(text + ")");
}

QPtr CypherGenerator::relPattern(Scope& scope, const std::string& fromTable, std::string* toTable) {
    auto options = schema_.relsFrom(fromTable);
    const auto* rel = pick(options);
    bool forward = true;
    std::vector<std::string> forwardEnds, backwardEnds;
    for (const auto& [a, b] : rel->ends) {
        if (a == fromTable) {
            forwardEnds.push_back(b);
        }
        if (b == fromTable) {
            backwardEnds.push_back(a);
        }
    }
    if (forwardEnds.empty() || (!backwardEnds.empty() && chance(35))) {
        forward = false;
    }
    *toTable = pick(forward ? forwardEnds : backwardEnds);
    const bool sameEnds = forwardEnds.size() + backwardEnds.size() >= 2 && *toTable == fromTable;
    const bool undirected = sameEnds && chance(15);
    const auto left = forward || undirected ? std::string("-[") : std::string("<-[");
    const auto right = forward && !undirected ? std::string("]->") : std::string("]-");
    const auto var = freshVar("r");
    std::string body;
    switch (sequencedShape_ ? 2 : uniform(10)) {
    case 0: {
        // Variable length; no property access through the variable.
        const int lo = 1 + uniform(2), hi = lo + uniform(3);
        static const std::vector<std::string> shapes{"", "", "TRAIL "};
        const auto& shape = pick(shapes);
        note("clause:var-length " + shape);
        body = var + ":" + rel->name + "* " + shape + std::to_string(lo) + ".." + std::to_string(hi);
        for (const auto& c : rel->columns) {
            if (c.type == GType::INT && chance(30)) {
                note("clause:recursive filter");
                body += " (r, n | WHERE r." + c.name + " > " + std::to_string(uniform(50)) + ")";
                break;
            }
        }
        scope.push_back({var, GType::ANY, ""});
        return leaf(left + body + right);
    }
    case 1: {
        if (*toTable == fromTable) {
            const std::string kind = chance(50) ? "SHORTEST " : "ALL SHORTEST ";
            note("clause:" + kind);
            body = var + ":" + rel->name + "* " + kind + "1.." + std::to_string(2 + uniform(3));
            scope.push_back({var, GType::ANY, ""});
            return leaf(left + body + right);
        }
        [[fallthrough]];
    }
    default:
        scope.push_back({var, GType::REL, rel->name, undirected});
        note("clause:rel");
        return leaf(left + var + ":" + rel->name + right);
    }
}

QPtr CypherGenerator::pattern(Scope& scope, bool) {
    const auto nodes = schema_.nodes();
    std::string table = pick(nodes)->name;
    std::string var;
    const bool named = chance(10);
    std::vector<QPtr> parts;
    // Later patterns join to what is bound, so that the size of the result stays bounded; only now and
    // then is one a cross product.
    std::vector<Var> bound;
    for (const auto& v : scope) {
        if (v.type == GType::NODE && !v.table.empty() && !v.noCarry) {
            bound.push_back(v);
        }
    }
    if (!bound.empty() && (crossProducts_ >= 1 || chance(85))) {
        const auto v = pick(bound);
        table = v.table;
        var = v.name;
        parts.push_back(leaf("(" + v.name + ")"));
    } else {
        if (!bound.empty()) {
            crossProducts_++;
            note("clause:cross product");
        }
        parts.push_back(nodePattern(scope, table, &var));
    }
    const int hops = schema_.relsFrom(table).empty() ? 0 : uniform(4);
    std::string format = "\x01";
    std::string pathVar;
    for (int i = 0; i < hops; i++) {
        if (schema_.relsFrom(table).empty()) {
            break;
        }
        std::string next;
        parts.push_back(relPattern(scope, table, &next));
        parts.push_back(nodePattern(scope, next, &var));
        table = next;
        format += "\x01\x01";
    }
    if (named && parts.size() > 1) {
        pathVar = freshVar("p");
        scope.push_back({pathVar, GType::PATH, ""});
        note("clause:named path");
        format = pathVar + " = " + format;
    }
    return node(format, std::move(parts));
}

QPtr CypherGenerator::matchClause(Scope& scope, bool optional) {
    note(optional ? "clause:OPTIONAL MATCH" : "clause:MATCH");
    std::vector<QPtr> kids;
    const size_t before = scope.size();
    std::string format = optional ? "OPTIONAL MATCH \x01" : "MATCH \x01";
    kids.push_back(pattern(scope, true));
    if (chance(20)) {
        format += ", \x01";
        kids.push_back(pattern(scope, true));
    }
    if (optional) {
        for (size_t i = before; i < scope.size(); i++) {
            scope[i].noCarry = true;
        }
    }
    format += matchToken_ + "\x01";
    if (chance(55)) {
        note("clause:WHERE");
        Scope visible = scope;
        if (optional) {
            visible.assign(scope.begin() + static_cast<long>(before), scope.end());
        }
        auto condition = expr(GType::BOOL, visible, 3);
        if (!optional && chance(15)) {
            condition = node(chance(30) ? "(\x01 AND NOT \x01)" : "(\x01 AND \x01)", {condition, subquery(scope, false)}, GType::BOOL, true);
        }
        kids.push_back(optionalPart(" WHERE \x01", {condition}));
    } else {
        kids.push_back(leaf(""));
    }
    auto n = node(format + " ", std::move(kids));
    n->optional = optional;
    return n;
}

QPtr CypherGenerator::unwindClause(Scope& scope) {
    note("clause:UNWIND");
    const bool strings = chance(25);
    const auto var = freshVar("u");
    auto list = expr(strings ? GType::LIST_STRING : GType::LIST_INT, scope, 2);
    scope.push_back({var, strings ? GType::STRING : GType::INT, ""});
    return node("UNWIND \x01 AS " + var + " ", {list});
}

QPtr CypherGenerator::aggregate(GType want, const Scope& s) {
    const auto& ops = want == GType::INT    ? std::vector<std::string>{"count", "count_distinct", "sum", "min", "max", "count_star"} :
                      want == GType::DOUBLE ? std::vector<std::string>{"sum", "avg", "min", "max"} :
                                              std::vector<std::string>{"min", "max", "count_distinct"};
    const auto& name = pick(ops);
    note("agg:" + name);
    if (name == "count_star") {
        return leaf("count(*)", GType::INT);
    }
    const GType arg = want == GType::INT || want == GType::DOUBLE ? want : want;
    if (name == "count") {
        return node("count(\x01)", {expr(scalarType(), s, 2)}, GType::INT);
    }
    if (name == "count_distinct") {
        return node("count(DISTINCT \x01)", {expr(want == GType::DOUBLE ? GType::INT : want, s, 2)}, GType::INT);
    }
    return node(name + "(\x01)", {expr(arg, s, 2)}, want);
}

QPtr CypherGenerator::withClause(Scope& scope) {
    note("clause:WITH");
    Scope next;
    std::vector<QPtr> items;
    // Carry nodes along, and project a few expressions; sometimes aggregate.
    const bool grouping = chance(40);
    std::string format = "WITH ";
    std::vector<std::string> keys;
    auto add = [&](QPtr item, const std::string& alias) {
        format += (items.empty() ? "\x01" : ", \x01");
        items.push_back(node("\x01 AS " + alias, {std::move(item)}));
        keys.push_back(alias);
    };
    for (const auto& v : scope) {
        if ((v.type == GType::NODE || v.type == GType::REL) && !v.noCarry && chance(55)) {
            format += (items.empty() ? "\x01" : ", \x01");
            items.push_back(leaf(v.name));
            next.push_back(v);
            keys.push_back(v.name);
        }
    }
    if (!grouping && !items.empty() && chance(15)) {
        note("clause:WITH DISTINCT");
        format.insert(5, "DISTINCT ");
    }
    const int scalars = 1 + uniform(3);
    for (int i = 0; i < scalars; i++) {
        const GType t = scalarType();
        const auto alias = freshVar("w");
        add(expr(t, scope, 2), alias);
        next.push_back({alias, t, ""});
    }
    if (grouping) {
        const GType t = chance(70) ? GType::INT : GType::DOUBLE;
        const auto alias = freshVar("w");
        add(aggregate(t, scope), alias);
        next.push_back({alias, t, ""});
    }
    if (chance(25)) {
        // Top-k: a total order on the projected columns gives a defined result.
        std::string order;
        bool orderable = true;
        for (const auto& k : keys) {
            order += (order.empty() ? "" : ", ") + k;
        }
        for (const auto& v : next) {
            orderable &= !(v.type == GType::NODE || v.type == GType::REL || v.type == GType::LIST_INT || v.type == GType::LIST_STRING);
        }
        if (orderable) {
            note("clause:WITH ORDER BY LIMIT");
            format += " ORDER BY " + order + " LIMIT " + std::to_string(1 + uniform(20));
        }
    }
    scope = next;
    if (chance(30)) {
        note("clause:WITH WHERE");
        format += " WHERE \x01";
        items.push_back(expr(GType::BOOL, scope, 2));
    }
    return node(format + " ", std::move(items));
}

QPtr CypherGenerator::singleQuery(bool mustHaveMatch, const std::vector<std::pair<std::string, GType>>* unionShape) {
    Scope scope;
    crossProducts_ = 0;
    std::vector<QPtr> clauses;
    std::string format = queryToken_;
    auto add = [&](QPtr c) {
        format += "\x01";
        clauses.push_back(std::move(c));
    };
    if (mustHaveMatch || chance(90)) {
        add(matchClause(scope, false));
    } else {
        add(unwindClause(scope));
    }
    const int more = uniform(3);
    for (int i = 0; i < more; i++) {
        switch (sequencedShape_ ? uniform(3) : uniform(10)) {
        case 0:
        case 1:
        case 2:
            add(matchClause(scope, false));
            break;
        case 3:
        case 4:
            add(matchClause(scope, true));
            break;
        case 5:
            add(unwindClause(scope));
            break;
        default:
            add(withClause(scope));
            break;
        }
    }
    // RETURN.
    std::vector<QPtr> items;
    std::string ret = "RETURN ";
    std::vector<std::string> aliases;
    const bool distinct = !unionShape && chance(15);
    if (distinct) {
        note("clause:DISTINCT");
        ret += "DISTINCT ";
    }
    const bool grouped = !unionShape && chance(35);
    bool hasListColumn = false; // The reference cannot order by lists.
    if (unionShape) {
        for (size_t i = 0; i < unionShape->size(); i++) {
            ret += (i ? ", \x01" : "\x01");
            auto column = columnOf((*unionShape)[i].second, scope);
            auto value = column ? *column : expr((*unionShape)[i].second, scope, 2);
            for (const auto& earlier : items) {
                if (earlier->render().find(value->render() + " AS") == 0) {
                    value = fn("coalesce", {value, value}, value->type);
                    break;
                }
            }
            items.push_back(node("\x01 AS " + (*unionShape)[i].first, {value}));
        }
    } else {
        const int n = 1 + uniform(4);
        for (int i = 0; i < n; i++) {
            const GType t = scalarType();
            hasListColumn |= t == GType::LIST_INT || t == GType::LIST_STRING;
            const auto alias = "c" + std::to_string(i);
            aliases.push_back(alias);
            ret += (i ? ", \x01" : "\x01");
            lastAnchor_ = Var{};
            items.push_back(node("\x01 AS " + alias, {t == GType::INT && chance(10) ? subquery(scope, true) : expr(t, scope, 3)}));
            if (!lastAnchor_.name.empty()) {
                // COUNT { } in a RETURN that reads nothing else of its node loses the rows that count 0 on the
                // reference (R17): read the node too.
                const auto extra = "k" + std::to_string(i);
                aliases.push_back(extra);
                ret += ", \x01";
                items.push_back(node("\x01 AS " + extra, {leaf(lastAnchor_.name + "." + schema_.find(lastAnchor_.table)->columns[0].name)}));
            }
        }
        if (grouped) {
            const GType t = chance(70) ? GType::INT : GType::DOUBLE;
            const auto alias = "a0";
            aliases.push_back(alias);
            ret += ", \x01";
            items.push_back(node("\x01 AS " + std::string(alias), {aggregate(t, scope)}));
        }
    }
    if (!unionShape && !hasListColumn && !sequencedShape_ && chance(30)) {
        // A total order: all columns.
        note("clause:ORDER BY");
        ret += " ORDER BY ";
        for (size_t i = 0; i < aliases.size(); i++) {
            ret += (i ? ", " : "") + aliases[i] + (chance(30) ? " DESC" : "");
        }
        if (chance(50)) {
            note("clause:SKIP");
            ret += " SKIP " + std::to_string(uniform(10));
        }
        if (chance(70)) {
            note("clause:LIMIT");
            ret += " LIMIT " + std::to_string(1 + uniform(50));
        }
    }
    format += "\x01";
    clauses.push_back(node(ret, std::move(items)));
    return node(format, std::move(clauses));
}

QPtr CypherGenerator::query() {
    if (!sequencedShape_ && chance(6)) {
        // UNION of two queries with one shape.
        note("clause:UNION");
        std::vector<std::pair<std::string, GType>> shape;
        const int n = 1 + uniform(3);
        for (int i = 0; i < n; i++) {
            static const std::vector<GType> types{GType::INT, GType::STRING, GType::DOUBLE};
            shape.emplace_back("c" + std::to_string(i), pick(types));
        }
        auto a = singleQuery(true, &shape);
        auto b = singleQuery(true, &shape);
        return node(chance(50) ? "\x01 UNION \x01" : "\x01 UNION ALL \x01", {a, b});
    }
    return singleQuery(false, nullptr);
}

} // namespace creekdb::tsuite
