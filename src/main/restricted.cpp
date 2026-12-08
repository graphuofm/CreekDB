#include "main/restricted.h"

#include <algorithm>
#include <cctype>
#include <memory>
#include <set>
#include <string>
#include <vector>

#include "expression/function_registry.h"
#include "creekdb/exception.h"
#include "parser/ast/clause.h"
#include "parser/lexer.h"
#include "parser/parser.h"
#include "processor/table_function.h"

namespace creekdb::main {

namespace {

std::string upperName(std::string_view s) {
    std::string out(s);
    std::transform(out.begin(), out.end(), out.begin(), [](unsigned char c) { return std::toupper(c); });
    return out;
}

[[noreturn]] void refuse(const std::string& what) {
    throw BinderException("Restricted connection: " + what +
                          " (a restricted connection runs read-only queries over the database only).");
}

const char* kindName(parser::StatementKind kind) {
    using K = parser::StatementKind;
    switch (kind) {
    case K::QUERY: return "a query";
    case K::EXPLAIN: return "EXPLAIN / PROFILE";
    case K::CREATE_NODE_TABLE:
    case K::CREATE_REL_TABLE:
    case K::CREATE_SEQUENCE:
    case K::CREATE_TYPE:
    case K::CREATE_MACRO:
    case K::DROP:
    case K::ALTER_TABLE:
    case K::COMMENT_ON:
    case K::CREATE_INDEX: return "DDL";
    case K::COPY_FROM: return "COPY FROM";
    case K::COPY_TO: return "COPY TO";
    case K::TRANSACTION: return "a transaction statement";
    case K::SET_CONFIG: return "changing a setting";
    case K::ATTACH: return "ATTACH";
    case K::DETACH: return "DETACH";
    case K::USE: return "USE";
    case K::EXTENSION: return "INSTALL / LOAD EXTENSION";
    case K::EXPORT_DATABASE: return "EXPORT DATABASE";
    case K::IMPORT_DATABASE: return "IMPORT DATABASE";
    }
    return "this statement";
}

// Words that start a clause or statement a restricted connection never runs. Refused where the parser
// started a statement or clause (Statement::clauseStarts), so a variable, alias, property, label or map
// key spelled like one (`RETURN x AS use`, `merge(a, b)`) is not; the AST and bound checks still judge
// the statement itself.
const std::vector<std::string>& forbiddenWords() {
    static const std::vector<std::string> words{"CREATE", "MERGE", "SET", "DELETE", "DETACH", "REMOVE",
        "FOREACH", "LOAD", "COPY", "ATTACH", "USE", "INSTALL", "UNINSTALL", "UPDATE", "FORCE", "EXPORT", "IMPORT",
        "DROP", "ALTER", "COMMENT", "CHECKPOINT", "BEGIN", "COMMIT", "ROLLBACK"};
    return words;
}

void checkClauses(const parser::QueryStatement& q) {
    for (const auto& cte : q.ctes) {
        if (cte.query) {
            checkClauses(*cte.query);
        }
    }
    for (const auto& part : q.parts) {
        for (const auto& c : part.clauses) {
            if (c->isUpdating()) {
                refuse("updating clauses (CREATE, MERGE, SET, DELETE, REMOVE, FOREACH) are not allowed");
            }
            if (c->kind == parser::ClauseKind::LOAD_FROM) {
                refuse("LOAD FROM is not allowed");
            }
            if (c->kind == parser::ClauseKind::CALL_SUBQUERY) {
                const auto& call = c->as<parser::SubqueryCallClause>();
                if (call.inTransactions) {
                    refuse("CALL { } IN TRANSACTIONS is not allowed");
                }
                if (call.body) {
                    checkClauses(*call.body);
                }
            }
        }
    }
}

// Every name called like a function in `text`: table functions must be restrictedSafe, scalar
// functions free of side effects, macros are checked through their bodies. `clauseStarts`: byte
// offsets into `text` where the parser started a statement or clause.
void checkCalls(const std::string& text, const std::vector<uint32_t>& clauseStarts,
    const catalog::Catalog& catalog, int depth) {
    if (depth > 16) {
        refuse("macros nest too deeply to be checked");
    }
    const std::set<uint32_t> starts(clauseStarts.begin(), clauseStarts.end());
    const auto tokens = parser::tokenize(text);
    auto& registry = FunctionRegistry::instance();
    for (size_t i = 0; i < tokens.size(); i++) {
        const auto& t = tokens[i];
        if (t.type != parser::TokenType::WORD && t.type != parser::TokenType::QUOTED_NAME) {
            continue;
        }
        const auto name = upperName(t.text);
        if (t.type == parser::TokenType::WORD && starts.count(t.pos.offset) != 0 &&
            std::find(forbiddenWords().begin(), forbiddenWords().end(), name) != forbiddenWords().end()) {
            refuse(name + " is not allowed");
        }
        if (i + 1 >= tokens.size() || tokens[i + 1].type != parser::TokenType::LPAREN) {
            continue;
        }
        // A call. A qualified name (`ns.f(...)`, `` `ns.f`(...) ``) may resolve to something else than
        // its last part: refused.
        const bool afterDot = i > 0 && tokens[i - 1].type == parser::TokenType::DOT;
        if (afterDot || t.text.find('.') != std::string::npos) {
            refuse("qualified function names (" + std::string(afterDot && i >= 2 ? tokens[i - 2].text + "." : "") +
                   t.text + ") are not allowed");
        }
        // Table functions are called after CALL; a name that is only a table function is judged as
        // one wherever it appears.
        const bool afterCall = i > 0 && tokens[i - 1].type == parser::TokenType::WORD &&
                               upperName(tokens[i - 1].text) == "CALL";
        const bool scalarOrAggregate = registry.hasScalar(name) || registry.hasAggregate(name);
        if (const auto* f = processor::findTableFunction(name); f && (afterCall || !scalarOrAggregate)) {
            if (!f->restrictedSafe) {
                refuse("table function " + name + " is not allowed");
            }
            continue;
        }
        if (const auto* macro = catalog.findMacro(t.text)) {
            // A macro body is an expression: checked as `RETURN body, defaults...`.
            std::string body = "RETURN " + macro->body;
            for (const auto& [parameter, expression] : macro->defaultParameters) {
                body += " , " + expression;
            }
            std::vector<std::unique_ptr<parser::Statement>> parsed;
            try {
                parsed = parser::parse(body);
            } catch (const std::exception&) {
                refuse("macro " + t.text + " cannot be checked");
            }
            if (parsed.size() != 1) {
                refuse("macro " + t.text + " cannot be checked");
            }
            auto nested = parsed[0]->clauseStarts;
            nested.erase(std::remove(nested.begin(), nested.end(), 0u), nested.end()); // our RETURN
            checkCalls(parsed[0]->text, nested, catalog, depth + 1);
            continue;
        }
        if (registry.hasSideEffects(name)) {
            refuse("function " + name + " is not allowed (it reaches outside the query or is a user function)");
        }
    }
}

} // namespace

void checkRestrictedStatement(const parser::Statement& statement, const catalog::Catalog& catalog) {
    // EXPLAIN / PROFILE of a query: PROFILE runs it, which is what the query itself would do.
    const parser::Statement* inner = &statement;
    while (inner->kind == parser::StatementKind::EXPLAIN) {
        inner = inner->as<parser::ExplainStatement>().statement.get();
        if (inner == nullptr) {
            refuse("EXPLAIN without a statement is not allowed");
        }
    }
    if (inner->kind != parser::StatementKind::QUERY) {
        refuse(std::string(kindName(inner->kind)) + " is not allowed");
    }
    checkClauses(inner->as<parser::QueryStatement>());
    checkCalls(statement.text, statement.clauseStarts, catalog, 0);
}

bool restrictedBoundAllowed(const binder::BoundStatement& bound) {
    const binder::BoundStatement* s = &bound;
    while (s != nullptr && s->type == binder::StatementType::EXPLAIN) {
        s = static_cast<const binder::BoundExplain*>(s)->statement.get();
    }
    return s != nullptr && s->type == binder::StatementType::QUERY && s->readOnly;
}

} // namespace creekdb::main
