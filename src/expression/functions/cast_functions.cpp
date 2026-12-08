// FN-CST: TO_<type> functions and CAST(x, 'type').

#include <cctype>

#include "expression/cast.h"
#include <limits>
#include "common/limits.h"
#include "expression/functions/builtin.h"
#include "creekdb/exception.h"

namespace creekdb {

namespace {

struct TypeParser {
    std::string_view s;
    size_t pos = 0;

    void skipSpace() {
        while (pos < s.size() && std::isspace(static_cast<unsigned char>(s[pos]))) {
            pos++;
        }
    }
    bool eat(char c) {
        skipSpace();
        if (pos < s.size() && s[pos] == c) {
            pos++;
            return true;
        }
        return false;
    }
    std::string word() {
        skipSpace();
        size_t start = pos;
        while (pos < s.size() &&
               (std::isalnum(static_cast<unsigned char>(s[pos])) || s[pos] == '_')) {
            pos++;
        }
        return std::string(s.substr(start, pos - start));
    }
    uint32_t number() {
        skipSpace();
        size_t start = pos;
        while (pos < s.size() && std::isdigit(static_cast<unsigned char>(s[pos]))) {
            pos++;
        }
        if (start == pos) {
            fail();
        }
        // Not std::stoul: it throws std::out_of_range with the text "stoul" (M-18), and on 64-bit
        // values above UINT32_MAX it used to be cut by the cast.
        uint64_t v = 0;
        for (size_t i = start; i < pos; i++) {
            v = v * 10 + static_cast<uint64_t>(s[i] - '0');
            if (v > std::numeric_limits<int32_t>::max()) {
                throw BinderException("Cannot parse type " + std::string(s.substr(0, 200)) +
                                      ": the number at position " + std::to_string(start) + " is out of range.");
            }
        }
        return static_cast<uint32_t>(v);
    }
    // Nesting of the type being parsed: type names come from query text and from file headers
    // (name:TYPE), so the recursion is bounded like the parser's (M-8).
    size_t depth = 0;    // parse() calls on the stack
    size_t childMax = 0; // deepest type parsed inside the current parse() call
    [[noreturn]] void tooDeep() const {
        throw BinderException("Cannot parse type " + std::string(s.substr(0, 200)) +
                                  "...: it is nested more than " + std::to_string(limits::MAX_NESTING_DEPTH) +
                                  " levels deep.");
    }
    [[noreturn]] void fail() const {
        throw BinderException("Cannot parse type " + std::string(s.substr(0, 200)) + (s.size() > 200 ? "..." : "") + ".");
    }

    LogicalType parse() {
        if (++depth > limits::MAX_NESTING_DEPTH) {
            tooDeep();
        }
        const size_t siblings = childMax;
        childMax = 0;
        auto t = parseBase();
        size_t levels = 1 + childMax; // of t, with what it contains
        // Suffixes: [] and [n]. Each one nests the type one level more.
        while (eat('[')) {
            if (++levels > limits::MAX_NESTING_DEPTH) {
                tooDeep();
            }
            if (eat(']')) {
                t = LogicalType::list(t);
            } else {
                auto n = number();
                if (!eat(']')) {
                    fail();
                }
                t = LogicalType::array(t, n);
            }
        }
        if (levels > limits::MAX_NESTING_DEPTH) {
            tooDeep();
        }
        childMax = std::max(siblings, levels);
        --depth;
        return t;
    }

    LogicalType parseBase() {
        auto name = upperCase(word());
        static const std::vector<std::pair<std::string, TypeID>> simple{{"BOOL", TypeID::BOOL},
            {"BOOLEAN", TypeID::BOOL}, {"INT8", TypeID::INT8}, {"INT16", TypeID::INT16},
            {"INT32", TypeID::INT32}, {"INT", TypeID::INT32}, {"INT64", TypeID::INT64},
            {"SERIAL", TypeID::INT64}, {"UINT8", TypeID::UINT8}, {"UINT16", TypeID::UINT16},
            {"UINT32", TypeID::UINT32}, {"UINT64", TypeID::UINT64}, {"FLOAT", TypeID::FLOAT},
            {"FLOAT4", TypeID::FLOAT}, {"REAL", TypeID::FLOAT}, {"DOUBLE", TypeID::DOUBLE},
            {"FLOAT8", TypeID::DOUBLE}, {"STRING", TypeID::STRING}, {"BLOB", TypeID::BLOB},
            {"BYTEA", TypeID::BLOB}, {"UUID", TypeID::UUID}, {"JSON", TypeID::JSON}, {"DATE", TypeID::DATE},
            {"TIMESTAMP", TypeID::TIMESTAMP}, {"INTERVAL", TypeID::INTERVAL},
            {"DURATION", TypeID::INTERVAL}, {"PERIOD", TypeID::PERIOD},
            {"INTERNAL_ID", TypeID::INTERNAL_ID}};
        for (const auto& [n, id] : simple) {
            if (name == n) {
                return LogicalType(id);
            }
        }
        static const std::vector<std::pair<std::string, TypeID>> later{{"INT128", TypeID::INT128},
            {"HUGEINT", TypeID::INT128}, {"UINT128", TypeID::UINT128},
            {"TIMESTAMP_SEC", TypeID::TIMESTAMP_SEC}, {"TIMESTAMP_S", TypeID::TIMESTAMP_SEC},
            {"TIMESTAMP_MS", TypeID::TIMESTAMP_MS}, {"TIMESTAMP_NS", TypeID::TIMESTAMP_NS},
            {"TIMESTAMP_TZ", TypeID::TIMESTAMP_TZ}, {"TIMESTAMPTZ", TypeID::TIMESTAMP_TZ}};
        for (const auto& [n, id] : later) {
            if (name == n) {
                return LogicalType(id);
            }
        }
        if (name == "UNION") {
            if (!eat('(')) {
                fail();
            }
            std::vector<StructField> members;
            do {
                skipSpace();
                const auto wordStart = pos;
                auto memberName = word();
                if (memberName.empty()) {
                    fail();
                }
                for (const auto& m : members) {
                    if (upperCase(m.name) == upperCase(memberName)) {
                        throw BinderException("Duplicate field '" + memberName + "' in UNION definition.");
                    }
                }
                // UNION(INT64, STRING): a member without a name is named after its type.
                skipSpace();
                if (pos < s.size() && (s[pos] == ',' || s[pos] == ')')) {
                    pos = wordStart;
                    members.emplace_back(memberName, parse());
                } else {
                    members.emplace_back(memberName, parse());
                }
            } while (eat(','));
            if (!eat(')')) {
                fail();
            }
            return LogicalType::unionOf(std::move(members));
        }
        if (name == "DECIMAL" || name == "NUMERIC") {
            uint32_t p = 18, sc = 3;
            if (eat('(')) {
                p = number();
                sc = eat(',') ? number() : 0;
                if (!eat(')')) {
                    fail();
                }
            }
            // Checked before the narrowing cast: DECIMAL(257, 0) is not DECIMAL(1, 0).
            if (p < 1 || p > 38 || sc > p) {
                throw BinderException("DECIMAL(" + std::to_string(p) + ", " + std::to_string(sc) +
                                      ") is not a valid decimal type: precision 1 to 38, scale 0 to the precision.");
            }
            return LogicalType::decimal(static_cast<uint8_t>(p), static_cast<uint8_t>(sc));
        }
        if (name == "LIST") {
            if (!eat('(')) {
                fail();
            }
            auto child = parse();
            if (!eat(')')) {
                fail();
            }
            return LogicalType::list(child);
        }
        if (name == "MAP") {
            if (!eat('(')) {
                fail();
            }
            auto key = parse();
            if (!eat(',')) {
                fail();
            }
            auto value = parse();
            if (!eat(')')) {
                fail();
            }
            return LogicalType::map(key, value);
        }
        if (name == "STRUCT") {
            if (!eat('(')) {
                fail();
            }
            std::vector<StructField> fields;
            do {
                auto fieldName = word();
                if (fieldName.empty()) {
                    fail();
                }
                fields.emplace_back(fieldName, parse());
            } while (eat(','));
            if (!eat(')')) {
                fail();
            }
            return LogicalType::structOf(std::move(fields));
        }
        fail();
    }
};

ScalarFunction castFunction(std::string name, LogicalType target, TypeID param = TypeID::ANY) {
    ScalarFunction fn;
    fn.name = std::move(name);
    fn.params = {param};
    fn.flags = FN_MAY_THROW;
    fn.bind = [target, fnName = fn.name](const std::vector<ExprPtr>& args) {
        const auto& from = args[0]->type;
        if (!explicitlyCastable(from, target)) {
            throw BinderException("Function " + fnName + " cannot convert " + from.toString() +
                                  " to " + target.toString() + ".");
        }
        return BindResult{{from}, target, nullptr};
    };
    fn.exec = [](std::vector<Operand>& args, const ExecContext& ec) {
        return castColumn(args[0].materialize(ec.numRows), args[0].type(), ec.resultType());
    };
    return fn;
}

struct CastBindData : FunctionBindData {};

} // namespace

LogicalType parseTypeName(std::string_view text) {
    TypeParser p{text};
    auto t = p.parse();
    p.skipSpace();
    if (p.pos != text.size()) {
        p.fail();
    }
    return t;
}

void registerCastFunctions(FunctionRegistry& r) {
    r.addScalar(castFunction("TO_DATE", TypeID::DATE));
    r.addAlias("DATE", "TO_DATE");
    r.addScalar(castFunction("TIMESTAMP", TypeID::TIMESTAMP));
    r.addScalar(castFunction("TO_INTERVAL", TypeID::INTERVAL));
    r.addAlias("INTERVAL", "TO_INTERVAL");
    r.addAlias("DURATION", "TO_INTERVAL");
    r.addScalar(castFunction("TO_STRING", TypeID::STRING));
    r.addAlias("STRING", "TO_STRING");
    r.addScalar(castFunction("TO_BLOB", TypeID::BLOB));
    r.addAlias("BLOB", "TO_BLOB");
    r.addScalar(castFunction("TO_UUID", TypeID::UUID));
    r.addAlias("UUID", "TO_UUID");
    r.addScalar(castFunction("TO_DOUBLE", TypeID::DOUBLE));
    r.addScalar(castFunction("TO_FLOAT", TypeID::FLOAT));
    r.addScalar(castFunction("TO_SERIAL", TypeID::INT64));
    r.addScalar(castFunction("TO_INT64", TypeID::INT64));
    r.addScalar(castFunction("TO_INT32", TypeID::INT32));
    r.addScalar(castFunction("TO_INT16", TypeID::INT16));
    r.addScalar(castFunction("TO_INT8", TypeID::INT8));
    r.addScalar(castFunction("TO_UINT64", TypeID::UINT64));
    r.addScalar(castFunction("TO_UINT32", TypeID::UINT32));
    r.addScalar(castFunction("TO_UINT16", TypeID::UINT16));
    r.addScalar(castFunction("TO_UINT8", TypeID::UINT8));
    r.addScalar(castFunction("TO_INT128", TypeID::INT128));
    r.addScalar(castFunction("TO_UINT128", TypeID::UINT128));
    r.addScalar(castFunction("TO_BOOL", TypeID::BOOL));

    // CAST(x, 'type name')
    ScalarFunction cast;
    cast.name = "CAST";
    cast.params = {TypeID::ANY, TypeID::STRING};
    cast.flags = FN_MAY_THROW;
    cast.bind = [](const std::vector<ExprPtr>& args) {
        if (args[1]->kind != ExprKind::LITERAL || args[1]->value.isNull()) {
            throw BinderException("The second argument of CAST must be a type name literal.");
        }
        auto target = parseTypeName(args[1]->value.str());
        if (castRenamesFields(args[0]->type, target) || !explicitlyCastable(args[0]->type, target)) {
            throw BinderException("Cannot cast " + args[0]->type.toString() + " to " +
                                  target.toString() + ".");
        }
        return BindResult{{args[0]->type, TypeID::STRING}, target, nullptr};
    };
    cast.exec = [](std::vector<Operand>& args, const ExecContext& ec) {
        return castColumn(args[0].materialize(ec.numRows), args[0].type(), ec.resultType());
    };
    r.addScalar(std::move(cast));
}

} // namespace creekdb
