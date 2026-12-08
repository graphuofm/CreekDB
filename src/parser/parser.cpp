#include "parser/parser.h"

#include <algorithm>
#include <iterator>
#include <cctype>
#include <limits>
#include <optional>
#include <unordered_set>
#include <utility>

#include "common/limits.h"
#include "creekdb/exception.h"
#include "parser/lexer.h"

namespace creekdb::parser {

namespace {

bool iequals(std::string_view a, std::string_view b) {
    if (a.size() != b.size()) {
        return false;
    }
    for (size_t i = 0; i < a.size(); ++i) {
        if (std::toupper(static_cast<unsigned char>(a[i])) !=
            std::toupper(static_cast<unsigned char>(b[i]))) {
            return false;
        }
    }
    return true;
}

std::string upper(std::string_view s) {
    std::string out(s);
    for (char& c : out) {
        c = static_cast<char>(std::toupper(static_cast<unsigned char>(c)));
    }
    return out;
}

// Reserved words of the reference implementation (determined by asking it which keywords it
// accepts as names). Keywords not listed here (MATCH, RETURN, COUNT, LIMIT, all temporal
// keywords, ...) are recognised by position and can also be used as names.
constexpr std::string_view RESERVED_WORDS[] = {
    "ACYCLIC", "ALL", "AND", "ANY", "ASC", "ASCENDING", "CASE", "CAST", "COLUMN",
    "COMMIT_SKIP_CHECKPOINT", "CREATE", "DBTYPE", "DEFAULT", "DESC", "DESCENDING", "DISTINCT",
    "ELSE", "END", "ENDS", "EXISTS", "FALSE", "GLOB", "GROUP", "HEADERS", "HINT", "IN", "INSTALL",
    "JOIN", "MACRO", "MULTI_JOIN", "NONE", "NOT", "NULL", "ON", "ONLY", "OPTIONAL", "OR", "ORDER",
    "PRIMARY", "PROFILE", "ROLLBACK_SKIP_CHECKPOINT", "SHORTEST", "SINGLE", "STARTS", "TABLE",
    "THEN", "TRAIL", "TRUE", "UNION", "UNWIND", "WHEN", "WHERE", "WITH", "WSHORTEST", "XOR",
};

// Type names that may prefix a string literal: TIMESTAMP '2026-01-01' (guide/10 TT-01).
constexpr std::string_view TYPED_LITERAL_TYPES[] = {
    "DATE", "TIMESTAMP", "TIMESTAMP_TZ", "TIMESTAMP_NS", "TIMESTAMP_MS", "TIMESTAMP_SEC",
    "INTERVAL", "DURATION",
};

template <size_t N> bool contains(const std::string_view (&words)[N], std::string_view w) {
    return std::any_of(std::begin(words), std::end(words),
                       [&](std::string_view k) { return iequals(k, w); });
}

template <typename T> std::unique_ptr<T> makeNode(SourcePos pos) {
    auto node = std::make_unique<T>();
    node->pos = pos;
    return node;
}

class Parser {
public:
    explicit Parser(std::string_view text) : text_(text), tokens_(tokenize(text)) {}

    std::vector<StatementPtr> parseAll() {
        std::vector<StatementPtr> statements;
        while (true) {
            while (accept(TokenType::SEMICOLON)) {
            }
            if (at(TokenType::END)) {
                return statements;
            }
            clauseStarts_.clear();
            statements.push_back(parseStatement());
            for (const uint32_t offset : clauseStarts_) {
                if (offset >= statements.back()->textOffset) {
                    statements.back()->clauseStarts.push_back(offset - statements.back()->textOffset);
                }
            }
            if (!at(TokenType::END) && !at(TokenType::SEMICOLON)) {
                errorExpected("';' or the end of the statement");
            }
        }
    }

private:
    // ---------------------------------------------------------------- token helpers

    const Token& peek(size_t k = 0) const {
        return tokens_[std::min(pos_ + k, tokens_.size() - 1)];
    }
    bool at(TokenType type, size_t k = 0) const { return peek(k).type == type; }
    bool atWord(std::string_view keyword, size_t k = 0) const {
        const Token& t = peek(k);
        return t.type == TokenType::WORD && iequals(t.text, keyword);
    }
    const Token& next() {
        const Token& t = tokens_[pos_];
        if (pos_ + 1 < tokens_.size()) {
            ++pos_;
        }
        return t;
    }
    void skip(size_t n) {
        for (size_t i = 0; i < n; ++i) {
            next();
        }
    }
    bool accept(TokenType type) {
        if (!at(type)) {
            return false;
        }
        next();
        return true;
    }
    bool acceptWord(std::string_view keyword) {
        if (!atWord(keyword)) {
            return false;
        }
        next();
        return true;
    }
    const Token& expect(TokenType type, const std::string& what) {
        if (!at(type)) {
            errorExpected(what);
        }
        return next();
    }
    void expectWord(std::string_view keyword) {
        if (!atWord(keyword)) {
            errorExpected(upper(keyword));
        }
        next();
    }
    // End offset of the last consumed token.
    uint32_t prevEnd() const { return pos_ == 0 ? 0 : tokens_[pos_ - 1].end; }

    [[noreturn]] void error(SourcePos pos, const std::string& message) const {
        throwSyntaxError(text_, pos, message);
    }
    [[noreturn]] void errorExpected(const std::string& what) const {
        const Token& t = peek();
        std::string found = describeToken(t);
        if (t.type == TokenType::WORD && isReservedWord(t.text)) {
            found = "reserved word '" + t.text + "'";
        }
        error(t.pos, "expected " + what + " but found " + found);
    }

    // Is a name (not a reserved word) at position k?
    bool atName(size_t k = 0) const {
        const Token& t = peek(k);
        return t.type == TokenType::QUOTED_NAME ||
               (t.type == TokenType::WORD && !isReservedWord(t.text));
    }

    std::string parseName(const std::string& what) {
        const Token& t = peek();
        if (t.type == TokenType::QUOTED_NAME) {
            next();
            return t.text;
        }
        if (t.type == TokenType::WORD) {
            if (isReservedWord(t.text)) {
                error(t.pos, "expected " + what + " but found reserved word '" + t.text +
                                 "' (write `" + t.text + "` to use it as a name)");
            }
            next();
            return t.text;
        }
        errorExpected(what);
    }

    // Any word, reserved or not (option names, type names, struct field names).
    std::string parseAnyWord(const std::string& what) {
        if (!at(TokenType::WORD) && !at(TokenType::QUOTED_NAME)) {
            errorExpected(what);
        }
        return next().text;
    }

    std::string parseStringLiteral(const std::string& what) {
        return expect(TokenType::STRING, what).text;
    }

    template <typename T> void finish(T& node) { node.end = prevEnd(); }

    // `IF NOT EXISTS` / `IF EXISTS`
    bool acceptIfNotExists() {
        if (atWord("IF") && atWord("NOT", 1) && atWord("EXISTS", 2)) {
            skip(3);
            return true;
        }
        return false;
    }
    bool acceptIfExists() {
        if (atWord("IF") && atWord("EXISTS", 1)) {
            skip(2);
            return true;
        }
        return false;
    }

    // The alternatives that are tried speculatively.
    enum Speculation : size_t { LIST_COMPREHENSION, PATTERN_COMPREHENSION, PATTERN_PREDICATE, NUM_SPECULATIONS };

    // Speculative parsing: runs f; on a syntax error rewinds and returns null. Failures are
    // remembered per token position: each speculative parse sets its own `|` mode, so its outcome
    // depends only on where it starts, and nested alternatives are not retried (which would be
    // exponential on input such as [x IN [x IN [x IN ...]]]).
    template <typename F> auto tryParse(Speculation kind, F f) -> decltype(f()) {
        const size_t savedPos = pos_;
        if (failedSpeculations_[kind].count(savedPos) != 0) {
            return nullptr;
        }
        const bool savedBar = barIsOperator_;
        const size_t savedDepth = depth_;
        const size_t savedUnits = chainUnits_;
        try {
            return f();
        } catch (const ParserException&) {
            pos_ = savedPos;
            barIsOperator_ = savedBar;
            depth_ = savedDepth;
            chainUnits_ = savedUnits;
            failedSpeculations_[kind].insert(savedPos);
            return nullptr;
        }
    }

    // Bounds the recursion depth so that hostile input gets an error instead of a stack overflow.
    static constexpr size_t MAX_DEPTH = limits::MAX_NESTING_DEPTH;
    class DepthGuard {
    public:
        explicit DepthGuard(Parser& p) : p_(p) {
            if (++p.depth_ > MAX_DEPTH) {
                p.error(p.peek().pos, "the statement is nested too deeply");
            }
        }
        ~DepthGuard() { --p_.depth_; }
        DepthGuard(const DepthGuard&) = delete;
        DepthGuard& operator=(const DepthGuard&) = delete;

    private:
        Parser& p_;
    };

    // `|` is bitwise OR except where it ends an expression: in list comprehensions, recursive
    // relationship filters and pattern comprehensions. Brackets restore it.
    class BarScope {
    public:
        BarScope(Parser& p, bool barIsOperator) : p_(p), saved_(p.barIsOperator_) {
            p.barIsOperator_ = barIsOperator;
        }
        ~BarScope() { p_.barIsOperator_ = saved_; }
        BarScope(const BarScope&) = delete;
        BarScope& operator=(const BarScope&) = delete;

    private:
        Parser& p_;
        bool saved_;
    };

    // ---------------------------------------------------------------- statements

    StatementPtr parseStatement() {
        const size_t start = pos_;
        clauseStarts_.push_back(peek().pos.offset);
        StatementPtr statement = parseStatementBody();
        finishStatement(*statement, start);
        return statement;
    }

    void finishStatement(Statement& statement, size_t startToken) {
        statement.pos = tokens_[startToken].pos;
        statement.textOffset = statement.pos.offset;
        statement.text = std::string(
            text_.substr(statement.textOffset, prevEnd() - statement.textOffset));
    }

    StatementPtr parseStatementBody() {
        DepthGuard depth(*this);
        if (atWord("EXPLAIN") || atWord("PROFILE")) {
            return parseExplain();
        }
        if (atWord("CREATE")) {
            if (atWord("NODE", 1) && atWord("TABLE", 2)) {
                return parseCreateNodeTable();
            }
            if (atWord("REL", 1) && atWord("TABLE", 2)) {
                return parseCreateRelTable();
            }
            if (atWord("SEQUENCE", 1)) {
                return parseCreateSequence();
            }
            if (atWord("TYPE", 1)) {
                return parseCreateType();
            }
            if (atWord("MACRO", 1)) {
                return parseCreateMacro();
            }
            // IX-10, CN-01: `CREATE INDEX name FOR`, `CREATE INDEX FOR`, `CREATE INDEX IF NOT EXISTS FOR`.
            if ((atWord("INDEX", 1) || atWord("CONSTRAINT", 1)) &&
                (atWord("FOR", 2) || atWord("IF", 2) || (atName(2) && (atWord("FOR", 3) || atWord("IF", 3))))) {
                return parseCreateIndex();
            }
            return parseQuery();
        }
        if (atWord("DROP")) {
            return parseDrop();
        }
        if (atWord("ALTER")) {
            return parseAlterTable();
        }
        if (atWord("COMMENT")) {
            return parseCommentOn();
        }
        if (atWord("COPY")) {
            return parseCopy();
        }
        if (atWord("BEGIN") || atWord("COMMIT") || atWord("ROLLBACK") || atWord("CHECKPOINT")) {
            return parseTransaction();
        }
        if (atWord("CALL") && (at(TokenType::WORD, 1) || at(TokenType::QUOTED_NAME, 1)) &&
            at(TokenType::EQ, 2)) {
            return parseSetConfig();
        }
        if (atWord("ATTACH")) {
            return parseAttach();
        }
        if (atWord("DETACH") && !atWord("DELETE", 1)) {
            auto s = makeNode<DetachStatement>(next().pos);
            s->name = parseName("a database name");
            return s;
        }
        if (atWord("USE")) {
            auto s = makeNode<UseStatement>(next().pos);
            s->name = parseName("a database name");
            return s;
        }
        if (atWord("INSTALL") || atWord("FORCE") || atWord("UNINSTALL") || atWord("UPDATE") ||
            (atWord("LOAD") && !atWord("FROM", 1) && !atWord("WITH", 1))) {
            return parseExtension();
        }
        if (atWord("EXPORT")) {
            auto s = makeNode<ExportDatabaseStatement>(next().pos);
            expectWord("DATABASE");
            s->path = parseStringLiteral("a directory path");
            if (at(TokenType::LPAREN)) {
                s->options = parseOptions();
            }
            return s;
        }
        if (atWord("IMPORT")) {
            auto s = makeNode<ImportDatabaseStatement>(next().pos);
            expectWord("DATABASE");
            s->path = parseStringLiteral("a directory path");
            return s;
        }
        return parseQuery();
    }

    StatementPtr parseExplain() {
        auto s = makeNode<ExplainStatement>(peek().pos);
        if (acceptWord("PROFILE")) {
            s->explain = ExplainKind::PROFILE;
        } else {
            expectWord("EXPLAIN");
            s->explain = acceptWord("LOGICAL") ? ExplainKind::LOGICAL : ExplainKind::PHYSICAL;
        }
        if (at(TokenType::END) || at(TokenType::SEMICOLON)) {
            errorExpected("a statement to explain");
        }
        s->statement = parseStatement();
        return s;
    }

    // ---------------------------------------------------------------- queries

    // `name AS {` at this token: a CTE. `WITH x AS y` has no brace after AS, and an alias cannot start
    // with one, so WITH cannot mean anything else here.
    bool atCteName(size_t offset) {
        return (at(TokenType::WORD, offset) || at(TokenType::QUOTED_NAME, offset)) && atWord("AS", offset + 1) &&
               at(TokenType::LBRACE, offset + 2);
    }

    // The query inside the braces of VALUE, COLLECT or a CTE. Only a statement declares CTEs.
    std::unique_ptr<QueryStatement> parseBracedQuery() {
        BarScope bar(*this, true);
        struct Nested {
            int& n;
            explicit Nested(int& n) : n(n) { n++; }
            ~Nested() { n--; }
        } nested(bracedQueries_);
        return parseNestedQuery();
    }

    std::unique_ptr<QueryStatement> parseQuery() {
        auto q = makeNode<QueryStatement>(peek().pos);
        while (atWord("WITH") && atCteName(1)) {
            if (bracedQueries_ > 0) {
                error(peek().pos, "a CTE is declared at the start of a statement, not inside a subquery or a CTE");
            }
            next();
            do {
                CommonTableExpr cte;
                cte.pos = peek().pos;
                cte.name = parseName("a CTE name");
                expectWord("AS");
                expect(TokenType::LBRACE, "'{' to start the query of the CTE");
                cte.query = parseBracedQuery();
                expect(TokenType::RBRACE, "'}' to close the query of the CTE");
                q->ctes.push_back(std::move(cte));
            } while (accept(TokenType::COMMA));
        }
        q->parts.push_back(parseSingleQuery());
        // These words follow a whole query, where no name can be: they stay usable as names.
        while (atWord("UNION") || atWord("INTERSECT") || atWord("EXCEPT")) {
            const auto op = atWord("UNION") ? SetOperator::UNION : atWord("INTERSECT") ? SetOperator::INTERSECT : SetOperator::EXCEPT;
            next();
            q->setOps.push_back(op);
            q->unionAll.push_back(acceptWord("ALL"));
            q->parts.push_back(parseSingleQuery());
        }
        return q;
    }

    // A nested query (COPY ... FROM (query), CREATE TABLE ... AS query) with its own text.
    std::unique_ptr<QueryStatement> parseNestedQuery() {
        const size_t start = pos_;
        auto q = parseQuery();
        finishStatement(*q, start);
        return q;
    }

    SingleQuery parseSingleQuery() {
        SingleQuery sq;
        sq.pos = peek().pos;
        if (atWord("SEQUENCED")) {
            sq.sequenced = parseSequenced();
        }
        parseTemporalQualifiers(sq.temporal);
        // Nested queries count on top of the clauses before them; sibling queries (UNION parts,
        // other subqueries) start again from this query's count.
        const size_t outerUnits = chainUnits_;
        while (ClausePtr clause = parseClause()) {
            chainUnit();
            sq.clauses.push_back(std::move(clause));
        }
        chainUnits_ = outerUnits;
        checkClauseOrder(sq);
        return sq;
    }

    static const char* clauseName(const Clause& c) {
        switch (c.kind) {
        case ClauseKind::MATCH: return c.as<MatchClause>().optional ? "OPTIONAL MATCH" : "MATCH";
        case ClauseKind::UNWIND: return "UNWIND";
        case ClauseKind::CALL: return "CALL";
        case ClauseKind::LOAD_FROM: return "LOAD FROM";
        case ClauseKind::WITH: return "WITH";
        case ClauseKind::RETURN: return "RETURN";
        case ClauseKind::CREATE: return "CREATE";
        case ClauseKind::MERGE: return "MERGE";
        case ClauseKind::SET: return "SET";
        case ClauseKind::DELETE: return "DELETE";
        case ClauseKind::REMOVE: return "REMOVE";
        case ClauseKind::FOREACH: return "FOREACH";
        case ClauseKind::CALL_SUBQUERY: return "CALL";
        }
        return "?";
    }

    void checkClauseOrder(const SingleQuery& sq) {
        if (sq.clauses.empty()) {
            errorExpected("a statement or a clause such as MATCH or RETURN");
        }
        bool afterUpdate = false;
        for (size_t i = 0; i < sq.clauses.size(); ++i) {
            const Clause& c = *sq.clauses[i];
            if (c.kind == ClauseKind::RETURN && i + 1 != sq.clauses.size()) {
                error(c.pos, "RETURN can only be used at the end of the query");
            }
            if (c.isReading() && afterUpdate) {
                error(c.pos, std::string(clauseName(c)) +
                                 " cannot follow an updating clause; put a WITH in between");
            }
            if (c.isUpdating()) {
                afterUpdate = true;
            } else if (c.kind == ClauseKind::WITH) {
                afterUpdate = false;
            }
        }
        const Clause& last = *sq.clauses.back();
        if (last.kind == ClauseKind::MATCH || last.kind == ClauseKind::UNWIND ||
            last.kind == ClauseKind::LOAD_FROM || last.kind == ClauseKind::WITH) {
            errorExpected(std::string("RETURN or another clause after ") + clauseName(last) +
                          " (a query ends with RETURN, an updating clause or CALL)");
        }
    }

    ClausePtr parseClause() {
        const uint32_t offset = peek().pos.offset;
        ClausePtr clause = parseClauseBody();
        if (clause) {
            clauseStarts_.push_back(offset);
        }
        return clause;
    }

    ClausePtr parseClauseBody() {
        if (atWord("MATCH") || (atWord("OPTIONAL") && atWord("MATCH", 1))) {
            return parseMatch();
        }
        if (atWord("UNWIND")) {
            return parseUnwind();
        }
        if (atWord("WITH")) {
            return parseWith();
        }
        if (atWord("RETURN")) {
            return parseReturn();
        }
        if (atWord("CALL")) {
            return parseCall();
        }
        if (atWord("LOAD") && (atWord("FROM", 1) || atWord("WITH", 1))) {
            return parseLoadFrom();
        }
        if (atWord("CREATE")) {
            return parseCreate();
        }
        if (atWord("MERGE")) {
            return parseMerge();
        }
        if (atWord("SET")) {
            return parseSet();
        }
        if (atWord("DELETE") || (atWord("DETACH") && atWord("DELETE", 1))) {
            return parseDelete();
        }
        if (atWord("REMOVE")) {
            return parseRemove();
        }
        if (atWord("FOREACH") && at(TokenType::LPAREN, 1)) {
            return parseForeach();
        }
        return nullptr;
    }

    // FOREACH ( x IN list | clauses ): `|` ends the list, as in a list comprehension.
    ClausePtr parseForeach() {
        DepthGuard depth(*this);
        auto f = makeNode<ForeachClause>(next().pos);
        expect(TokenType::LPAREN, "'('");
        f->variable = parseName("a variable name");
        expectWord("IN");
        {
            BarScope bar(*this, false);
            f->list = parseExpression();
        }
        expect(TokenType::PIPE, "'|' and the clauses of FOREACH");
        BarScope bar(*this, true);
        while (!at(TokenType::RPAREN)) {
            auto clause = parseClause();
            if (!clause) {
                errorExpected("an updating clause or ')'");
            }
            if (!clause->isUpdating()) {
                error(clause->pos, std::string(clauseName(*clause)) + " cannot be used in FOREACH: only updating clauses can");
            }
            f->clauses.push_back(std::move(clause));
        }
        if (f->clauses.empty()) {
            errorExpected("an updating clause");
        }
        next();
        return f;
    }

    ClausePtr parseMatch() {
        auto m = makeNode<MatchClause>(peek().pos);
        m->optional = acceptWord("OPTIONAL");
        expectWord("MATCH");
        parseMatchBody(*m);
        return m;
    }

    void parseMatchBody(MatchClause& m) {
        m.patterns = parsePatternList();
        parseTemporalQualifiers(m.temporal);
        if (acceptWord("WHERE")) {
            m.where = parseExpression();
        }
        parseTemporalQualifiers(m.temporal);
        if (acceptWord("HINT")) {
            m.hint = parseJoinHint();
            parseTemporalQualifiers(m.temporal);
        }
    }

    ClausePtr parseUnwind() {
        auto u = makeNode<UnwindClause>(next().pos);
        u->list = parseExpression();
        expectWord("AS");
        u->alias = parseName("a variable name");
        return u;
    }

    ClausePtr parseWith() {
        auto w = makeNode<WithClause>(next().pos);
        parseProjectionBody(w->body);
        if (acceptWord("WHERE")) {
            w->where = parseExpression();
        }
        return w;
    }

    ClausePtr parseReturn() {
        auto r = makeNode<ReturnClause>(next().pos);
        parseProjectionBody(r->body);
        return r;
    }

    void parseProjectionBody(ProjectionBody& body) {
        body.distinct = acceptWord("DISTINCT");
        bool needItem = true;
        if (accept(TokenType::STAR)) {
            body.star = true;
            needItem = accept(TokenType::COMMA);
        }
        if (needItem) {
            do {
                body.items.push_back(parseProjectionItem());
            } while (accept(TokenType::COMMA));
        }
        // WINDOW only with `name AS (` behind it, so it stays a plain name elsewhere.
        if (atWord("WINDOW") && atName(1) && atWord("AS", 2) && at(TokenType::LPAREN, 3)) {
            next();
            do {
                NamedWindow window;
                window.pos = peek().pos;
                window.name = parseName("a window name");
                expectWord("AS");
                window.spec = parseWindowBody();
                body.windows.push_back(std::move(window));
            } while (accept(TokenType::COMMA));
        }
        if (atWord("ORDER")) {
            next();
            expectWord("BY");
            do {
                SortItem item;
                item.pos = peek().pos;
                item.expr = parseExpression();
                parseSortDirection(item.descending, item.nulls);
                body.orderBy.push_back(std::move(item));
            } while (accept(TokenType::COMMA));
        }
        if (acceptWord("SKIP")) {
            body.skip = parseExpression();
        }
        if (acceptWord("LIMIT")) {
            body.limit = parseExpression();
        }
    }

    // [ASC | ASCENDING | DESC | DESCENDING] [NULLS FIRST | NULLS LAST]. NULLS, FIRST and LAST are words
    // only here: nothing else can follow a sort key with a name.
    void parseSortDirection(bool& descending, NullsOrder& nulls) {
        if (acceptWord("DESC") || acceptWord("DESCENDING")) {
            descending = true;
        } else if (!acceptWord("ASC")) {
            acceptWord("ASCENDING");
        }
        if (atWord("NULLS") && (atWord("FIRST", 1) || atWord("LAST", 1))) {
            nulls = atWord("FIRST", 1) ? NullsOrder::FIRST : NullsOrder::LAST;
            skip(2);
        }
    }

    ProjectionItem parseProjectionItem() {
        ProjectionItem item;
        item.pos = peek().pos;
        item.expr = parseExpression();
        item.text = std::string(text_.substr(item.pos.offset, prevEnd() - item.pos.offset));
        if (acceptWord("AS")) {
            item.alias = parseName("an alias");
        }
        return item;
    }

    // CY-91. A table function starts with its name, so a bracket or a brace after CALL cannot be one.
    ClausePtr parseSubqueryCall() {
        DepthGuard depth(*this);
        auto c = makeNode<SubqueryCallClause>(next().pos);
        if (accept(TokenType::LPAREN)) {
            if (accept(TokenType::STAR)) {
                c->importAll = true;
            } else if (!at(TokenType::RPAREN)) {
                do {
                    c->imports.push_back(parseName("a variable to import"));
                } while (accept(TokenType::COMMA));
            }
            expect(TokenType::RPAREN, "')' after the variables to import");
        }
        expect(TokenType::LBRACE, "'{' to start the subquery");
        c->body = parseBracedQuery();
        expect(TokenType::RBRACE, "'}' to close the subquery");
        if (atWord("IN") && atWord("TRANSACTIONS", 1)) {
            skip(2);
            c->inTransactions = true;
            if (acceptWord("OF")) {
                c->batchRows = parseExpression();
                if (!acceptWord("ROWS")) {
                    expectWord("ROW");
                }
            }
        }
        return c;
    }

    ClausePtr parseCall() {
        if (at(TokenType::LBRACE, 1) || at(TokenType::LPAREN, 1)) {
            return parseSubqueryCall();
        }
        auto c = makeNode<CallClause>(next().pos);
        const SourcePos fpos = peek().pos;
        std::string name = parseFunctionName();
        if (!at(TokenType::LPAREN)) {
            errorExpected("'(' after the function name");
        }
        c->function = parseFunctionCallRest(std::move(name), fpos);
        if (acceptWord("YIELD")) {
            do {
                YieldItem item;
                item.pos = peek().pos;
                item.name = parseName("a column name");
                if (acceptWord("AS")) {
                    item.alias = parseName("an alias");
                }
                c->yield.push_back(std::move(item));
            } while (accept(TokenType::COMMA));
        }
        if (acceptWord("WHERE")) {
            c->where = parseExpression();
        }
        return c;
    }

    ClausePtr parseLoadFrom() {
        auto l = makeNode<LoadFromClause>(next().pos);
        if (acceptWord("WITH")) {
            expectWord("HEADERS");
            expect(TokenType::LPAREN, "'(' to start the column list");
            do {
                ColumnDefinition col;
                col.pos = peek().pos;
                col.name = parseName("a column name");
                col.type = parseType();
                l->headers.push_back(std::move(col));
            } while (accept(TokenType::COMMA));
            expect(TokenType::RPAREN, "')' to close the column list");
        }
        expectWord("FROM");
        l->source = parseDataSource();
        if (at(TokenType::LPAREN)) {
            l->options = parseOptions();
        }
        if (acceptWord("WHERE")) {
            l->where = parseExpression();
        }
        return l;
    }

    DataSource parseDataSource() {
        DataSource source;
        source.pos = peek().pos;
        if (at(TokenType::STRING)) {
            source.paths.push_back(next().text);
        } else if (at(TokenType::LBRACKET) ||
                   (at(TokenType::LPAREN) && at(TokenType::STRING, 1))) {
            const TokenType close = at(TokenType::LBRACKET) ? TokenType::RBRACKET : TokenType::RPAREN;
            next();
            do {
                source.paths.push_back(parseStringLiteral("a file path"));
            } while (accept(TokenType::COMMA));
            expect(close, close == TokenType::RBRACKET ? "']'" : "')'");
        } else if (at(TokenType::LPAREN)) {
            next();
            source.kind = DataSourceKind::QUERY;
            source.query = parseNestedQuery();
            expect(TokenType::RPAREN, "')' to close the subquery");
        } else if (at(TokenType::PARAMETER)) {
            source.kind = DataSourceKind::PARAMETER;
            source.name = next().text;
        } else if (atName()) {
            const SourcePos fpos = peek().pos;
            std::string name = parseFunctionName(); // name or a.b (a table of an attached database)
            if (at(TokenType::LPAREN)) {
                source.kind = DataSourceKind::FUNCTION;
                source.function = parseFunctionCallRest(std::move(name), fpos);
            } else {
                source.kind = DataSourceKind::VARIABLE;
                source.name = std::move(name);
            }
        } else {
            errorExpected("a file path, a list of file paths, a subquery or a parameter");
        }
        return source;
    }

    // (name = value, name value, ...)
    std::vector<Option> parseOptions() {
        std::vector<Option> options;
        expect(TokenType::LPAREN, "'(' to start the options");
        if (accept(TokenType::RPAREN)) {
            return options;
        }
        do {
            Option option;
            option.pos = peek().pos;
            option.name = parseAnyWord("an option name");
            if (at(TokenType::COMMA) || at(TokenType::RPAREN)) {
                // `(header)` means header = true
                auto value = makeNode<LiteralExpr>(option.pos);
                value->literalKind = LiteralKind::BOOLEAN;
                value->boolValue = true;
                value->end = prevEnd();
                option.value = std::move(value);
            } else {
                accept(TokenType::EQ);
                option.value = parseExpression();
            }
            options.push_back(std::move(option));
        } while (accept(TokenType::COMMA));
        expect(TokenType::RPAREN, "')' to close the options");
        return options;
    }

    ClausePtr parseCreate() {
        auto c = makeNode<CreateClause>(next().pos);
        c->patterns = parsePatternList();
        if (atWord("VALID") && atWord("FROM", 1)) {
            skip(2);
            c->validFrom = parseExpression();
            if (acceptWord("TO")) {
                c->validTo = parseExpression();
            }
        }
        return c;
    }

    ClausePtr parseMerge() {
        auto m = makeNode<MergeClause>(next().pos);
        m->patterns = parsePatternList();
        while (atWord("ON") && (atWord("CREATE", 1) || atWord("MATCH", 1))) {
            MergeAction action;
            action.pos = next().pos;
            action.onCreate = atWord("CREATE");
            next();
            expectWord("SET");
            action.items = parseSetItems();
            m->actions.push_back(std::move(action));
        }
        return m;
    }

    ClausePtr parseSet() {
        auto s = makeNode<SetClause>(next().pos);
        s->items = parseSetItems();
        s->portion = parsePortion();
        return s;
    }

    std::vector<SetItem> parseSetItems() {
        std::vector<SetItem> items;
        do {
            SetItem item;
            item.pos = peek().pos;
            if (atName() && (at(TokenType::EQ, 1) || at(TokenType::PLUS_EQ, 1))) {
                item.variable = parseName("a variable");
                item.kind = next().type == TokenType::EQ ? SetItemKind::REPLACE_ALL
                                                         : SetItemKind::MERGE_MAP;
                item.value = parseExpression();
            } else if (atName() && at(TokenType::COLON, 1)) {
                item.kind = SetItemKind::LABELS;
                item.variable = parseName("a variable");
                while (accept(TokenType::COLON)) {
                    item.labels.push_back(parseName("a label"));
                }
            } else {
                item.kind = SetItemKind::PROPERTY;
                {
                    ExprFrame frame(*this);
                    item.target = parsePostfix();
                }
                if (item.target->kind != ExprKind::PROPERTY) {
                    error(item.pos, "expected a property such as n.name to SET");
                }
                expect(TokenType::EQ, "'='");
                item.value = parseExpression();
            }
            items.push_back(std::move(item));
        } while (accept(TokenType::COMMA));
        return items;
    }

    // FOR PORTION OF VALID TIME FROM a TO b
    std::unique_ptr<PortionSpec> parsePortion() {
        if (!(atWord("FOR") && atWord("PORTION", 1))) {
            return nullptr;
        }
        auto p = std::make_unique<PortionSpec>();
        p->pos = peek().pos;
        skip(2);
        expectWord("OF");
        expectWord("VALID");
        expectWord("TIME");
        expectWord("FROM");
        p->from = parseExpression();
        expectWord("TO");
        p->to = parseExpression();
        return p;
    }

    ClausePtr parseDelete() {
        auto d = makeNode<DeleteClause>(peek().pos);
        d->detach = acceptWord("DETACH");
        expectWord("DELETE");
        do {
            d->targets.push_back(parseExpression());
        } while (accept(TokenType::COMMA));
        d->portion = parsePortion();
        return d;
    }

    ClausePtr parseRemove() {
        auto r = makeNode<RemoveClause>(next().pos);
        do {
            RemoveItem item;
            item.pos = peek().pos;
            if (atName() && at(TokenType::COLON, 1)) {
                item.kind = RemoveItemKind::LABELS;
                item.variable = parseName("a variable");
                while (accept(TokenType::COLON)) {
                    item.labels.push_back(parseName("a label"));
                }
            } else {
                {
                    ExprFrame frame(*this);
                    item.target = parsePostfix();
                }
                if (item.target->kind != ExprKind::PROPERTY) {
                    error(item.pos, "expected a property such as n.name to REMOVE");
                }
            }
            r->items.push_back(std::move(item));
        } while (accept(TokenType::COMMA));
        return r;
    }

    // ---------------------------------------------------------------- temporal query syntax

    // SYSTEM TIME or SYSTEM_TIME at position k: returns the number of tokens (0 if absent).
    size_t systemTimeAt(size_t k) const {
        if (atWord("SYSTEM_TIME", k)) {
            return 1;
        }
        if (atWord("SYSTEM", k) && atWord("TIME", k + 1)) {
            return 2;
        }
        return 0;
    }

    void parseTemporalQualifiers(std::vector<TemporalQualifier>& out) {
        while (true) {
            TemporalQualifier q;
            q.pos = peek().pos;
            if ((atWord("AT") || atWord("DURING") || atWord("THROUGHOUT")) && atWord("VALID", 1) &&
                atWord("TIME", 2)) {
                q.kind = atWord("AT")       ? TemporalQualifierKind::AT_VALID_TIME
                         : atWord("DURING") ? TemporalQualifierKind::DURING_VALID_TIME
                                            : TemporalQualifierKind::THROUGHOUT_VALID_TIME;
                skip(3);
                q.first = parseExpression();
            } else if (atWord("AS") && atWord("OF", 1) && systemTimeAt(2) > 0) {
                skip(2 + systemTimeAt(2));
                q.kind = TemporalQualifierKind::AS_OF_SYSTEM_TIME;
                q.first = parseExpression();
            } else if (atWord("FOR") && atWord("ALL", 1) && atWord("VERSIONS", 2)) {
                skip(3);
                q.kind = TemporalQualifierKind::ALL_VERSIONS;
            } else if (atWord("FOR") && atWord("TT", 1)) {
                skip(2);
                q.aeongSyntax = true;
                parseSystemTimeRange(q);
            } else if (atWord("FOR") && systemTimeAt(1) > 0) {
                skip(1 + systemTimeAt(1));
                parseSystemTimeRange(q);
            } else {
                return;
            }
            out.push_back(std::move(q));
        }
    }

    // AS OF t | FROM a TO b | BETWEEN a AND b
    void parseSystemTimeRange(TemporalQualifier& q) {
        if (acceptWord("AS")) {
            expectWord("OF");
            q.kind = TemporalQualifierKind::AS_OF_SYSTEM_TIME;
            q.first = parseExpression();
        } else if (acceptWord("FROM")) {
            q.kind = TemporalQualifierKind::SYSTEM_TIME_FROM_TO;
            q.first = parseExpression();
            expectWord("TO");
            q.second = parseExpression();
        } else if (acceptWord("BETWEEN")) {
            q.kind = TemporalQualifierKind::SYSTEM_TIME_BETWEEN;
            {
                ExprFrame frame(*this);
                q.first = parseComparison();
            }
            expectWord("AND");
            ExprFrame frame(*this);
            q.second = parseComparison();
        } else {
            errorExpected("AS OF, FROM or BETWEEN");
        }
    }

    std::unique_ptr<SequencedSpec> parseSequenced() {
        auto s = std::make_unique<SequencedSpec>();
        s->pos = next().pos;
        s->uncoalesced = acceptWord("UNCOALESCED");
        if (atWord("DURING") && !(atWord("VALID", 1) && atWord("TIME", 2))) {
            next();
            s->during = parseExpression();
        }
        return s;
    }

    // ---------------------------------------------------------------- patterns

    std::vector<PatternElement> parsePatternList() {
        std::vector<PatternElement> patterns;
        do {
            patterns.push_back(parsePatternElement());
        } while (accept(TokenType::COMMA));
        return patterns;
    }

    PatternElement parsePatternElement() {
        PatternElement element;
        element.pos = peek().pos;
        if (atName() && at(TokenType::EQ, 1)) {
            element.pathVariable = parseName("a path variable");
            next();
        }
        // A node pattern never starts with two brackets; a quantified pattern always does. Where it stands
        // without a node beside it there is an anonymous one.
        auto nodeHere = [&] {
            if (atQuantifiedPattern()) {
                NodePattern node;
                node.pos = peek().pos;
                return node;
            }
            return parseNodePattern();
        };
        element.nodes.push_back(nodeHere());
        while (true) {
            if (at(TokenType::MINUS) || (at(TokenType::LT) && at(TokenType::MINUS, 1))) {
                chainUnit();
                element.rels.push_back(parseRelPattern());
                element.nodes.push_back(nodeHere());
            } else if (atQuantifiedPattern()) {
                chainUnit();
                element.rels.push_back(parseQuantifiedPattern());
                if (at(TokenType::LPAREN)) {
                    element.nodes.push_back(nodeHere());
                } else {
                    NodePattern node;
                    node.pos = peek().pos;
                    element.nodes.push_back(std::move(node));
                }
            } else {
                return element;
            }
        }
    }

    bool atQuantifiedPattern() const { return at(TokenType::LPAREN) && at(TokenType::LPAREN, 1); }

    // ( pattern [WHERE e] ) quantifier, with quantifier := {m,n} | {m,} | {,n} | {n} | + | *
    RelPattern parseQuantifiedPattern() {
        DepthGuard depth(*this);
        RelPattern rel;
        rel.pos = peek().pos;
        auto q = std::make_unique<QuantifiedPattern>();
        q->pos = next().pos;
        q->pattern = std::make_shared<PatternElement>(parsePatternElement());
        if (acceptWord("WHERE")) {
            q->where = parseExpression();
        }
        expect(TokenType::RPAREN, "')' to close the quantified path pattern");
        if (!q->pattern->pathVariable.empty() || q->pattern->rels.size() != 1 || q->pattern->rels[0].recursive) {
            error(q->pos, "a quantified path pattern holds one single-hop relationship, as in ((a)-[r:R]->(b)){1,3}");
        }
        rel.direction = q->pattern->rels[0].direction;
        auto spec = std::make_unique<RecursiveSpec>();
        spec->pos = peek().pos;
        if (accept(TokenType::PLUS)) {
            spec->lowerBound = 1;
        } else if (accept(TokenType::STAR)) {
            spec->lowerBound = 0;
        } else if (accept(TokenType::LBRACE)) {
            if (accept(TokenType::COMMA)) {
                spec->lowerBound = 0;
                spec->upperBound = parseHopBound();
            } else {
                spec->lowerBound = parseHopBound();
                if (accept(TokenType::COMMA)) {
                    if (at(TokenType::INTEGER)) {
                        spec->upperBound = parseHopBound();
                    }
                } else {
                    spec->upperBound = spec->lowerBound;
                }
            }
            expect(TokenType::RBRACE, "'}' to close the quantifier");
        } else {
            errorExpected("a quantifier such as {1,3}, + or * after the quantified path pattern");
        }
        rel.recursive = std::move(spec);
        rel.quantified = std::move(q);
        return rel;
    }

    // `:` label expression. `:A:B`, `:A|B` and `:A|:B` are lists of alternatives (`labels`); anything
    // with & ! % or brackets (CY-93) is a tree (`expr`).
    void parseLabels(std::vector<std::string>& labels, std::unique_ptr<LabelExpr>& expr, const char* what) {
        if (!accept(TokenType::COLON)) {
            return;
        }
        auto e = parseLabelOr(what);
        while (accept(TokenType::COLON)) {
            auto right = parseLabelOr(what);
            if (e->kind != LabelExpr::Kind::OR) {
                auto or_ = std::make_unique<LabelExpr>();
                or_->pos = e->pos;
                or_->kind = LabelExpr::Kind::OR;
                or_->children.push_back(std::move(e));
                e = std::move(or_);
            }
            e->children.push_back(std::move(right));
        }
        auto isName = [](const LabelExpr& x) { return x.kind == LabelExpr::Kind::NAME; };
        if (isName(*e)) {
            labels.push_back(e->name);
        } else if (e->kind == LabelExpr::Kind::OR &&
                   std::all_of(e->children.begin(), e->children.end(), [&](const auto& c) { return isName(*c); })) {
            for (const auto& c : e->children) {
                labels.push_back(c->name);
            }
        } else {
            expr = std::move(e);
        }
    }

    std::unique_ptr<LabelExpr> parseLabelOr(const char* what) {
        auto left = parseLabelAnd(what);
        if (!at(TokenType::PIPE)) {
            return left;
        }
        auto e = std::make_unique<LabelExpr>();
        e->pos = left->pos;
        e->kind = LabelExpr::Kind::OR;
        e->children.push_back(std::move(left));
        while (accept(TokenType::PIPE)) {
            accept(TokenType::COLON);
            e->children.push_back(parseLabelAnd(what));
        }
        return e;
    }

    std::unique_ptr<LabelExpr> parseLabelAnd(const char* what) {
        auto left = parseLabelFactor(what);
        if (!at(TokenType::AMP)) {
            return left;
        }
        auto e = std::make_unique<LabelExpr>();
        e->pos = left->pos;
        e->kind = LabelExpr::Kind::AND;
        e->children.push_back(std::move(left));
        while (accept(TokenType::AMP)) {
            e->children.push_back(parseLabelFactor(what));
        }
        return e;
    }

    std::unique_ptr<LabelExpr> parseLabelFactor(const char* what) {
        DepthGuard depth(*this);
        auto e = std::make_unique<LabelExpr>();
        e->pos = peek().pos;
        if (accept(TokenType::BANG)) {
            e->kind = LabelExpr::Kind::NOT;
            e->children.push_back(parseLabelFactor(what));
        } else if (accept(TokenType::PERCENT)) {
            e->kind = LabelExpr::Kind::WILDCARD;
        } else if (accept(TokenType::LPAREN)) {
            e = parseLabelOr(what);
            expect(TokenType::RPAREN, "')' to close the label expression");
        } else {
            e->name = parseName(what);
        }
        return e;
    }

    std::vector<MapEntry> parsePropertyMap() {
        std::vector<MapEntry> entries;
        expect(TokenType::LBRACE, "'{'");
        BarScope bar(*this, true);
        if (!at(TokenType::RBRACE)) {
            do {
                MapEntry entry;
                entry.pos = peek().pos;
                entry.key = at(TokenType::STRING) ? next().text : parseName("a property name");
                expect(TokenType::COLON, "':'");
                entry.value = parseExpression();
                entries.push_back(std::move(entry));
            } while (accept(TokenType::COMMA));
        }
        expect(TokenType::RBRACE, "'}' or ','");
        return entries;
    }

    NodePattern parseNodePattern() {
        NodePattern node;
        node.pos = peek().pos;
        expect(TokenType::LPAREN, "'(' to start a node pattern");
        if (atName()) {
            node.variable = parseName("a variable");
        }
        parseLabels(node.labels, node.labelExpr, "a label");
        if (at(TokenType::LBRACE)) {
            node.properties = parsePropertyMap();
        }
        expect(TokenType::RPAREN, "')' to close the node pattern");
        return node;
    }

    RelPattern parseRelPattern() {
        RelPattern rel;
        rel.pos = peek().pos;
        const bool left = accept(TokenType::LT);
        expect(TokenType::MINUS, "'-'");
        if (accept(TokenType::LBRACKET)) {
            if (atName()) {
                rel.variable = parseName("a variable");
            }
            parseLabels(rel.types, rel.typeExpr, "a relationship type");
            bool sawProperties = false;
            while (true) {
                if (at(TokenType::STAR) && !rel.recursive) {
                    rel.recursive = parseRecursiveSpec();
                } else if (at(TokenType::LBRACE) && !sawProperties) {
                    rel.properties = parsePropertyMap();
                    sawProperties = true;
                } else {
                    break;
                }
            }
            expect(TokenType::RBRACKET, "']' to close the relationship pattern");
        }
        bool right = false;
        if (accept(TokenType::ARROW)) {
            right = true;
        } else {
            expect(TokenType::MINUS, "'-' or '->'");
            right = accept(TokenType::GT);
        }
        if (left && right) {
            error(rel.pos, "a relationship pattern cannot point in both directions; use -[]- to "
                           "match either direction");
        }
        rel.direction = left ? RelDirection::LEFT : right ? RelDirection::RIGHT : RelDirection::BOTH;
        return rel;
    }

    uint64_t parseHopBound() {
        const Token& t = expect(TokenType::INTEGER, "a hop count");
        uint64_t value = 0;
        for (char c : t.text) {
            const uint64_t digit = static_cast<uint64_t>(c - '0');
            if (value > (std::numeric_limits<uint64_t>::max() - digit) / 10) {
                error(t.pos, "hop count is too large");
            }
            value = value * 10 + digit;
        }
        return value;
    }

    std::unique_ptr<RecursiveSpec> parseRecursiveSpec() {
        auto spec = std::make_unique<RecursiveSpec>();
        spec->pos = expect(TokenType::STAR, "'*'").pos;
        bool sawRange = false;
        bool sawKind = false;
        bool sawSemantic = false;
        bool sawComprehension = false;
        auto once = [&](bool& seen, const char* what) {
            if (seen) {
                error(peek().pos, std::string(what) + " is given twice");
            }
            seen = true;
        };
        while (true) {
            if (at(TokenType::INTEGER) || at(TokenType::DOTDOT)) {
                once(sawRange, "the hop range");
                if (at(TokenType::INTEGER)) {
                    spec->lowerBound = parseHopBound();
                    if (accept(TokenType::DOTDOT)) {
                        if (at(TokenType::INTEGER)) {
                            spec->upperBound = parseHopBound();
                        }
                    } else {
                        spec->upperBound = spec->lowerBound;
                    }
                } else {
                    next(); // `*..` alone means no bounds, like `*`
                    if (at(TokenType::INTEGER)) {
                        spec->upperBound = parseHopBound();
                    }
                }
            } else if (atWord("SHORTEST") || atWord("WSHORTEST") ||
                       (atWord("ALL") && (atWord("SHORTEST", 1) || atWord("WSHORTEST", 1)))) {
                once(sawKind, "the shortest-path kind");
                const bool all = acceptWord("ALL");
                if (acceptWord("SHORTEST")) {
                    spec->kind = all ? RecursiveKind::ALL_SHORTEST : RecursiveKind::SHORTEST;
                } else {
                    next();
                    spec->kind = all ? RecursiveKind::ALL_WEIGHTED_SHORTEST
                                     : RecursiveKind::WEIGHTED_SHORTEST;
                    expect(TokenType::LPAREN, "'(' and the weight property");
                    spec->weightProperty = parseName("a weight property");
                    expect(TokenType::RPAREN, "')'");
                }
            } else if (atWord("WALK") || atWord("TRAIL") || atWord("ACYCLIC")) {
                once(sawSemantic, "the path semantic");
                spec->semantic = atWord("WALK")    ? PathSemantic::WALK
                                 : atWord("TRAIL") ? PathSemantic::TRAIL
                                                   : PathSemantic::ACYCLIC;
                next();
            } else if (atWord("TEMPORAL")) {
                if (spec->temporal) {
                    error(peek().pos, "TEMPORAL is given twice");
                }
                spec->temporal = parseTemporalPathHead();
            } else if (spec->temporal && parseTemporalPathPart(*spec->temporal)) {
                // parsed
            } else if (at(TokenType::LPAREN) && !sawComprehension) {
                sawComprehension = true;
                parseRecursiveComprehension(*spec);
            } else {
                return spec;
            }
        }
    }

    // TEMPORAL [EARLIEST | LATEST | FASTEST | SHORTEST | WSHORTEST(prop) | INTERVAL [DURATION d]]
    std::unique_ptr<TemporalPathSpec> parseTemporalPathHead() {
        auto t = std::make_unique<TemporalPathSpec>();
        t->pos = next().pos;
        if (acceptWord("EARLIEST")) {
            t->mode = TemporalPathMode::EARLIEST;
        } else if (acceptWord("LATEST")) {
            t->mode = TemporalPathMode::LATEST;
        } else if (acceptWord("FASTEST")) {
            t->mode = TemporalPathMode::FASTEST;
        } else if (acceptWord("SHORTEST")) {
            t->mode = TemporalPathMode::SHORTEST;
        } else if (acceptWord("WSHORTEST")) {
            t->mode = TemporalPathMode::WSHORTEST;
            expect(TokenType::LPAREN, "'(' and the weight property");
            t->weightProperty = parseName("a weight property");
            expect(TokenType::RPAREN, "')'");
        } else if (atWord("INTERVAL") && !at(TokenType::LPAREN, 1)) {
            next();
            t->mode = TemporalPathMode::INTERVAL;
            if (acceptWord("DURATION")) {
                t->duration = parseExpression();
            }
        }
        return t;
    }

    // FROM t | BY d | DEADLINE d | WAIT w | WITHIN w | NONSTRICT; false if none is here.
    bool parseTemporalPathPart(TemporalPathSpec& t) {
        ExprPtr* slot = nullptr;
        const char* name = nullptr;
        if (atWord("FROM")) {
            slot = &t.from;
            name = "FROM";
        } else if (atWord("BY")) {
            slot = &t.by;
            name = "BY";
        } else if (atWord("DEADLINE")) {
            slot = &t.deadline;
            name = "DEADLINE";
        } else if (atWord("WAIT")) {
            slot = &t.wait;
            name = "WAIT";
        } else if (atWord("WITHIN")) {
            slot = &t.within;
            name = "WITHIN";
        } else if (atWord("NONSTRICT")) {
            if (t.nonStrict) {
                error(peek().pos, "NONSTRICT is given twice");
            }
            next();
            t.nonStrict = true;
            return true;
        } else {
            return false;
        }
        if (*slot) {
            error(peek().pos, std::string(name) + " is given twice");
        }
        next();
        *slot = parseExpression();
        return true;
    }

    // (r, n | WHERE p) | (r, n | WHERE p | {r.a}, {n.b}) | (r, n | {r.a}, {n.b})
    void parseRecursiveComprehension(RecursiveSpec& spec) {
        expect(TokenType::LPAREN, "'('");
        spec.relVariable = parseName("the relationship variable of the recursive filter");
        expect(TokenType::COMMA, "','");
        spec.nodeVariable = parseName("the node variable of the recursive filter");
        expect(TokenType::PIPE, "'|'");
        bool projection = true;
        if (acceptWord("WHERE")) {
            {
                BarScope bar(*this, false);
                spec.where = parseExpression();
            }
            projection = accept(TokenType::PIPE);
        }
        if (projection) {
            spec.hasProjection = true;
            spec.relProjection = parseBracedExpressionList();
            expect(TokenType::COMMA, "',' and the node projection");
            spec.nodeProjection = parseBracedExpressionList();
        }
        expect(TokenType::RPAREN, "')' to close the recursive filter");
    }

    std::vector<ExprPtr> parseBracedExpressionList() {
        std::vector<ExprPtr> list;
        expect(TokenType::LBRACE, "'{'");
        BarScope bar(*this, true);
        if (!at(TokenType::RBRACE)) {
            do {
                list.push_back(parseExpression());
            } while (accept(TokenType::COMMA));
        }
        expect(TokenType::RBRACE, "'}'");
        return list;
    }

    // hint := term ((JOIN | MULTI_JOIN) term)*;  term := '(' hint ')' | variable
    std::unique_ptr<JoinHint> parseJoinHint() {
        auto left = parseJoinHintTerm();
        bool chainIsMulti = false; // left is a MULTI_JOIN node built by this chain
        while (atWord("JOIN") || atWord("MULTI_JOIN")) {
            const SourcePos opPos = peek().pos;
            const bool multi = atWord("MULTI_JOIN");
            next();
            auto right = parseJoinHintTerm();
            if (multi && chainIsMulti) {
                left->children.push_back(std::move(right));
                continue;
            }
            auto node = std::make_unique<JoinHint>();
            node->pos = opPos;
            node->multiJoin = multi;
            node->children.push_back(std::move(left));
            node->children.push_back(std::move(right));
            left = std::move(node);
            chainIsMulti = multi;
        }
        return left;
    }

    std::unique_ptr<JoinHint> parseJoinHintTerm() {
        DepthGuard depth(*this);
        if (accept(TokenType::LPAREN)) {
            auto inner = parseJoinHint();
            expect(TokenType::RPAREN, "')' in the join hint");
            return inner;
        }
        auto leaf = std::make_unique<JoinHint>();
        leaf->pos = peek().pos;
        leaf->variable = parseName("a variable in the join hint");
        return leaf;
    }

    // ---------------------------------------------------------------- types

    TypeName parseType() {
        DepthGuard depth(*this);
        // Levels of the type with what it contains: the [] suffixes below nest without recursion,
        // so the guard alone does not bound them (M-8).
        const size_t siblings = typeChildMax_;
        typeChildMax_ = 0;
        TypeName type;
        type.pos = peek().pos;
        type.name = parseAnyWord("a type name");
        const std::string u = upper(type.name);
        if ((u == "STRUCT" || u == "UNION") && at(TokenType::LPAREN)) {
            type.kind = u == "STRUCT" ? TypeName::Kind::STRUCT : TypeName::Kind::UNION;
            type.name.clear();
            next();
            do {
                type.fieldNames.push_back(parseAnyWord("a field name"));
                type.children.push_back(parseType());
            } while (accept(TokenType::COMMA));
            expect(TokenType::RPAREN, "')' to close the field list");
        } else if (u == "MAP" && at(TokenType::LPAREN)) {
            type.kind = TypeName::Kind::MAP;
            type.name.clear();
            next();
            type.children.push_back(parseType());
            expect(TokenType::COMMA, "',' and the value type");
            type.children.push_back(parseType());
            expect(TokenType::RPAREN, "')'");
        } else if (at(TokenType::LPAREN)) {
            next();
            do {
                if (at(TokenType::INTEGER)) {
                    const Token& t = next();
                    try {
                        type.params.push_back(std::stoll(t.text));
                    } catch (const std::exception&) {
                        error(t.pos, "type parameter is too large");
                    }
                } else {
                    type.children.push_back(parseType());
                }
            } while (accept(TokenType::COMMA));
            expect(TokenType::RPAREN, "')' to close the type parameters");
        }
        size_t levels = 1 + typeChildMax_;
        while (at(TokenType::LBRACKET)) {
            if (++levels > MAX_DEPTH) {
                error(peek().pos, "the type is nested too deeply");
            }
            next();
            TypeName outer;
            outer.pos = type.pos;
            if (at(TokenType::INTEGER)) {
                outer.kind = TypeName::Kind::ARRAY;
                outer.arraySize = parseHopBound();
            } else {
                outer.kind = TypeName::Kind::LIST;
            }
            expect(TokenType::RBRACKET, "']'");
            outer.children.push_back(std::move(type));
            type = std::move(outer);
        }
        if (levels > MAX_DEPTH) {
            error(peek().pos, "the type is nested too deeply");
        }
        typeChildMax_ = std::max(siblings, levels);
        return type;
    }

    // ---------------------------------------------------------------- DDL

    // Column definitions, PRIMARY KEY, EVENT TIME, VALID TIME (both table kinds), and for rel
    // tables FROM ... TO ... and the multiplicity.
    struct TableElements {
        std::vector<ColumnDefinition> columns;
        std::vector<RelConnection> connections;
        std::string multiplicity;
        std::string tablePrimaryKey;
        std::vector<std::string> tableCompositeKey; // PRIMARY KEY (a, b): all of them
        SourcePos tablePrimaryKeyPos;
        TemporalTableSpec temporal;
        std::vector<TableConstraint> constraints;
    };

    TableElements parseTableElements(bool rel) {
        TableElements e;
        expect(TokenType::LPAREN, "'(' to start the table definition");
        do {
            if (at(TokenType::RPAREN)) {
                break; // trailing comma
            }
            if (atWord("PRIMARY") && atWord("KEY", 1)) {
                if (rel) {
                    error(peek().pos, "a relationship table has no primary key");
                }
                if (!e.tablePrimaryKey.empty()) {
                    error(peek().pos, "found multiple primary keys");
                }
                e.tablePrimaryKeyPos = peek().pos;
                skip(2);
                expect(TokenType::LPAREN, "'(' and the primary key column");
                e.tablePrimaryKey = parseName("a column name");
                while (accept(TokenType::COMMA)) {
                    if (e.tableCompositeKey.empty()) {
                        e.tableCompositeKey.push_back(e.tablePrimaryKey);
                    }
                    e.tableCompositeKey.push_back(parseName("a column name"));
                }
                expect(TokenType::RPAREN, "')' or ','");
                if (atWord("WITHOUT") && atWord("OVERLAPS", 1)) {
                    skip(2);
                    e.temporal.withoutOverlaps = true;
                }
            } else if ((atWord("UNIQUE") || atWord("CHECK")) && at(TokenType::LPAREN, 1)) {
                // CN-01, CN-03: UNIQUE (a, b), CHECK (expression).
                TableConstraint c;
                c.pos = peek().pos;
                if (acceptWord("UNIQUE")) {
                    expect(TokenType::LPAREN, "'(' and the unique columns");
                    do {
                        c.unique.push_back(parseName("a column name"));
                    } while (accept(TokenType::COMMA));
                    expect(TokenType::RPAREN, "')' or ','");
                } else {
                    next();
                    expect(TokenType::LPAREN, "'(' and the condition");
                    c.check = parseExpression();
                    expect(TokenType::RPAREN, "')' to close the condition");
                }
                e.constraints.push_back(std::move(c));
            } else if (atWord("EVENT") && atWord("TIME", 1) && at(TokenType::LPAREN, 2)) {
                if (!e.temporal.eventTimeColumn.empty()) {
                    error(peek().pos, "EVENT TIME is given twice");
                }
                skip(3);
                e.temporal.eventTimeColumn = parseName("the event time column");
                expect(TokenType::RPAREN, "')'");
            } else if (atWord("VALID") && atWord("TIME", 1) && at(TokenType::LPAREN, 2)) {
                if (!e.temporal.validFromColumn.empty()) {
                    error(peek().pos, "VALID TIME is given twice");
                }
                skip(3);
                e.temporal.validFromColumn = parseName("the valid-from column");
                expect(TokenType::COMMA, "',' and the valid-to column");
                e.temporal.validToColumn = parseName("the valid-to column");
                expect(TokenType::RPAREN, "')'");
            } else if (rel && atWord("FROM") && atName(1) && atWord("TO", 2)) {
                RelConnection c;
                c.pos = next().pos;
                c.from = parseName("a node table name");
                expectWord("TO");
                c.to = parseName("a node table name");
                e.connections.push_back(std::move(c));
            } else if (rel && at(TokenType::WORD) &&
                       (at(TokenType::COMMA, 1) || at(TokenType::RPAREN, 1))) {
                if (!e.multiplicity.empty()) {
                    error(peek().pos, "the multiplicity is given twice");
                }
                e.multiplicity = upper(next().text);
            } else {
                e.columns.push_back(parseColumnDefinition(!rel));
            }
        } while (accept(TokenType::COMMA));
        expect(TokenType::RPAREN, "')' or ','");
        return e;
    }

    ColumnDefinition parseColumnDefinition(bool allowPrimaryKey) {
        ColumnDefinition c;
        c.pos = peek().pos;
        c.name = parseName("a column name");
        c.type = parseType();
        while (true) {
            if (atWord("DEFAULT")) {
                if (c.defaultValue) {
                    error(peek().pos, "DEFAULT is given twice");
                }
                next();
                c.defaultValue = parseExpression();
            } else if (atWord("PRIMARY") && atWord("KEY", 1)) {
                if (!allowPrimaryKey) {
                    error(peek().pos, "a relationship table has no primary key");
                }
                if (c.primaryKey) {
                    error(peek().pos, "found multiple primary keys");
                }
                skip(2);
                c.primaryKey = true;
            } else if (atWord("NOT") && atWord("NULL", 1)) {
                skip(2);
                c.notNull = true; // CN-02
            } else if (atWord("UNIQUE")) {
                next();
                c.unique = true; // CN-01
            } else if (atWord("CHECK") && at(TokenType::LPAREN, 1)) {
                if (c.check) {
                    error(peek().pos, "CHECK is given twice");
                }
                skip(2);
                c.check = parseExpression(); // CN-03
                expect(TokenType::RPAREN, "')' to close the condition");
            } else {
                return c;
            }
        }
    }

    // ) WITH SYSTEM VERSIONING [HISTORY RETENTION e]
    void parseSystemVersioning(TemporalTableSpec& t) {
        if (atWord("WITH") && atWord("SYSTEM", 1) && atWord("VERSIONING", 2)) {
            skip(3);
            t.systemVersioning = true;
            if (atWord("HISTORY") && atWord("RETENTION", 1)) {
                skip(2);
                t.historyRetention = parseExpression();
            }
        }
    }

    std::unique_ptr<QueryStatement> parseAsQuery() {
        if (accept(TokenType::LPAREN)) {
            auto q = parseNestedQuery();
            expect(TokenType::RPAREN, "')' to close the query");
            return q;
        }
        return parseNestedQuery();
    }

    StatementPtr parseCreateNodeTable() {
        auto s = makeNode<CreateNodeTableStatement>(next().pos);
        skip(2); // NODE TABLE
        s->ifNotExists = acceptIfNotExists();
        const SourcePos namePos = peek().pos;
        s->tableName = parseName("a table name");
        if (acceptWord("AS")) {
            s->asQuery = parseAsQuery();
            return s;
        }
        TableElements e = parseTableElements(false);
        s->columns = std::move(e.columns);
        s->temporal = std::move(e.temporal);
        s->constraints = std::move(e.constraints);
        parseSystemVersioning(s->temporal);
        // Exactly one primary key, inline or as PRIMARY KEY (c) or PRIMARY KEY (a, b).
        for (const ColumnDefinition& c : s->columns) {
            if (!c.primaryKey) {
                continue;
            }
            if (!s->primaryKey.empty() || !e.tableCompositeKey.empty() ||
                (!e.tablePrimaryKey.empty() && e.tablePrimaryKey != c.name)) {
                error(c.pos, "found multiple primary keys");
            }
            s->primaryKey = c.name;
        }
        if (!e.tableCompositeKey.empty()) {
            s->compositeKey = std::move(e.tableCompositeKey);
            return s;
        }
        if (s->primaryKey.empty()) {
            s->primaryKey = e.tablePrimaryKey;
        }
        if (s->primaryKey.empty()) {
            error(namePos, "can not find a primary key: add PRIMARY KEY (column) or write "
                           "`column TYPE PRIMARY KEY`");
        }
        return s;
    }

    StatementPtr parseCreateRelTable() {
        auto s = makeNode<CreateRelTableStatement>(next().pos);
        skip(2); // REL TABLE
        s->group = acceptWord("GROUP");
        s->ifNotExists = acceptIfNotExists();
        s->tableName = parseName("a table name");
        const SourcePos elementsPos = peek().pos;
        TableElements e = parseTableElements(true);
        if (e.connections.empty()) {
            error(elementsPos, "a relationship table needs at least one FROM <node table> TO "
                               "<node table>");
        }
        s->connections = std::move(e.connections);
        s->columns = std::move(e.columns);
        s->constraints = std::move(e.constraints);
        s->multiplicity = std::move(e.multiplicity);
        s->temporal = std::move(e.temporal);
        parseSystemVersioning(s->temporal);
        if (atWord("WITH") && at(TokenType::LPAREN, 1)) {
            next();
            s->options = parseOptions();
        }
        if (acceptWord("AS")) {
            s->asQuery = parseAsQuery();
        }
        return s;
    }

    // [+|-] integer, kept as text
    std::string parseSignedInteger(const std::string& what) {
        std::string sign;
        if (accept(TokenType::MINUS)) {
            sign = "-";
        } else {
            accept(TokenType::PLUS);
        }
        return sign + expect(TokenType::INTEGER, what).text;
    }

    StatementPtr parseCreateSequence() {
        auto s = makeNode<CreateSequenceStatement>(next().pos);
        next(); // SEQUENCE
        s->ifNotExists = acceptIfNotExists();
        s->name = parseName("a sequence name");
        bool sawStart = false, sawIncrement = false, sawMin = false, sawMax = false,
             sawCycle = false;
        auto once = [&](bool& seen, const char* what) {
            if (seen) {
                error(peek().pos, std::string(what) + " is given twice");
            }
            seen = true;
        };
        while (true) {
            if (atWord("START")) {
                once(sawStart, "START");
                next();
                acceptWord("WITH");
                s->startWith = parseSignedInteger("a start value");
            } else if (atWord("INCREMENT")) {
                once(sawIncrement, "INCREMENT");
                next();
                acceptWord("BY");
                s->incrementBy = parseSignedInteger("an increment");
            } else if (atWord("MINVALUE")) {
                once(sawMin, "MINVALUE");
                next();
                s->minValue = parseSignedInteger("a minimum value");
            } else if (atWord("MAXVALUE")) {
                once(sawMax, "MAXVALUE");
                next();
                s->maxValue = parseSignedInteger("a maximum value");
            } else if (atWord("NO") && atWord("MINVALUE", 1)) {
                once(sawMin, "MINVALUE");
                skip(2);
            } else if (atWord("NO") && atWord("MAXVALUE", 1)) {
                once(sawMax, "MAXVALUE");
                skip(2);
            } else if (atWord("NO") && atWord("CYCLE", 1)) {
                once(sawCycle, "CYCLE");
                skip(2);
            } else if (atWord("CYCLE")) {
                once(sawCycle, "CYCLE");
                next();
                s->cycle = true;
            } else {
                return s;
            }
        }
    }

    StatementPtr parseCreateType() {
        auto s = makeNode<CreateTypeStatement>(next().pos);
        next(); // TYPE
        s->name = parseName("a type name");
        expectWord("AS");
        s->type = parseType();
        return s;
    }

    StatementPtr parseCreateMacro() {
        auto s = makeNode<CreateMacroStatement>(next().pos);
        next(); // MACRO
        s->name = parseName("a macro name");
        expect(TokenType::LPAREN, "'(' and the macro parameters");
        if (!at(TokenType::RPAREN)) {
            do {
                MacroParameter p;
                p.pos = peek().pos;
                p.name = parseName("a parameter name");
                if (accept(TokenType::COLON_EQ)) {
                    p.defaultValue = parseExpression();
                }
                s->params.push_back(std::move(p));
            } while (accept(TokenType::COMMA));
        }
        expect(TokenType::RPAREN, "')' or ','");
        expectWord("AS");
        s->body = parseExpression();
        return s;
    }

    // `variable.property` of the pattern's variable.
    std::string parseVariableProperty(const std::string& variable) {
        const SourcePos pos = peek().pos;
        auto v = parseName("the pattern's variable");
        if (v != variable) {
            error(pos, "expected `" + variable + ".<property>`");
        }
        expect(TokenType::DOT, "'.' and a property name");
        return parseAnyWord("a property name");
    }

    // At `(v.p, w.q) IS UNIQUE` / `IS NOT NULL` or `v.p IS ...`: the forms that are not a CHECK expression.
    bool atPropertyListRequirement() const {
        size_t k = 0;
        const bool list = at(TokenType::LPAREN);
        if (list) {
            k = 1;
        }
        while (true) {
            if (!atName(k) || !at(TokenType::DOT, k + 1) || !(at(TokenType::WORD, k + 2) || at(TokenType::QUOTED_NAME, k + 2))) {
                return false;
            }
            k += 3;
            if (list && at(TokenType::COMMA, k)) {
                k++;
                continue;
            }
            break;
        }
        if (list) {
            if (!at(TokenType::RPAREN, k)) {
                return false;
            }
            k++;
        }
        return atWord("IS", k) && (atWord("UNIQUE", k + 1) || (atWord("NOT", k + 1) && atWord("NULL", k + 2)));
    }

    StatementPtr parseCreateIndex() {
        auto s = makeNode<CreateIndexStatement>(next().pos);
        s->constraint = atWord("CONSTRAINT");
        next(); // INDEX / CONSTRAINT
        if (!atWord("FOR") && !(atWord("IF") && atWord("NOT", 1) && atWord("EXISTS", 2))) {
            s->name = parseName(s->constraint ? "a constraint name" : "an index name");
        }
        s->ifNotExists = acceptIfNotExists();
        expectWord("FOR");
        expect(TokenType::LPAREN, "'(' and the pattern");
        if (accept(TokenType::RPAREN)) {
            // ()-[r:Type]-(), ()-[r:Type]->(), ()<-[r:Type]-()
            s->rel = true;
            accept(TokenType::LT);
            expect(TokenType::MINUS, "'-['");
            expect(TokenType::LBRACKET, "'['");
            s->variable = parseName("a variable");
            expect(TokenType::COLON, "':' and a rel table name");
            s->label = parseName("a rel table name");
            expect(TokenType::RBRACKET, "']'");
            if (!accept(TokenType::ARROW)) {
                expect(TokenType::MINUS, "'-' or '->'");
            }
            expect(TokenType::LPAREN, "'()'");
            expect(TokenType::RPAREN, "')'");
        } else {
            s->variable = parseName("a variable");
            expect(TokenType::COLON, "':' and a node table name");
            s->label = parseName("a node table name");
            expect(TokenType::RPAREN, "')'");
        }
        if (!s->constraint) {
            expectWord("ON");
            expect(TokenType::LPAREN, "'(' and the indexed properties");
            do {
                s->properties.push_back(parseVariableProperty(s->variable));
            } while (accept(TokenType::COMMA));
            expect(TokenType::RPAREN, "')' or ','");
            return s;
        }
        expectWord("REQUIRE");
        if (atWord("CHECK") && at(TokenType::LPAREN, 1)) {
            skip(2);
            s->constraintKind = ConstraintKind::CHECK;
            s->check = parseExpression();
            expect(TokenType::RPAREN, "')' to close the condition");
        } else if (atPropertyListRequirement()) {
            if (accept(TokenType::LPAREN)) {
                do {
                    s->properties.push_back(parseVariableProperty(s->variable));
                } while (accept(TokenType::COMMA));
                expect(TokenType::RPAREN, "')' or ','");
            } else {
                s->properties.push_back(parseVariableProperty(s->variable));
            }
            expectWord("IS");
            if (acceptWord("UNIQUE")) {
                s->constraintKind = ConstraintKind::UNIQUE;
            } else {
                skip(2); // NOT NULL
                s->constraintKind = ConstraintKind::NOT_NULL;
            }
        } else {
            s->constraintKind = ConstraintKind::CHECK;
            s->check = parseExpression();
        }
        return s;
    }

    StatementPtr parseDrop() {
        auto s = makeNode<DropStatement>(next().pos);
        if (acceptWord("TABLE")) {
            s->dropKind = DropKind::TABLE;
        } else if (acceptWord("SEQUENCE")) {
            s->dropKind = DropKind::SEQUENCE;
        } else if (acceptWord("MACRO")) {
            s->dropKind = DropKind::MACRO;
        } else if (acceptWord("TYPE")) {
            s->dropKind = DropKind::TYPE;
        } else if (acceptWord("INDEX")) {
            s->dropKind = DropKind::INDEX;
        } else if (acceptWord("CONSTRAINT")) {
            s->dropKind = DropKind::CONSTRAINT;
        } else {
            errorExpected("TABLE, SEQUENCE, MACRO, TYPE, INDEX or CONSTRAINT");
        }
        s->ifExists = acceptIfExists();
        s->name = parseName("a name");
        return s;
    }

    StatementPtr parseAlterTable() {
        auto s = makeNode<AlterTableStatement>(next().pos);
        expectWord("TABLE");
        s->tableName = parseName("a table name");
        if (acceptWord("ADD")) {
            if (atWord("EVENT") && atWord("TIME", 1)) {
                skip(2);
                s->action = AlterAction::ADD_EVENT_TIME;
                expect(TokenType::LPAREN, "'(' and the event time column");
                s->columns.push_back(parseName("a column name"));
                expect(TokenType::RPAREN, "')'");
            } else if (atWord("VALID") && atWord("TIME", 1)) {
                skip(2);
                s->action = AlterAction::ADD_VALID_TIME;
                expect(TokenType::LPAREN, "'(' and the valid time columns");
                s->columns.push_back(parseName("a column name"));
                expect(TokenType::COMMA, "','");
                s->columns.push_back(parseName("a column name"));
                expect(TokenType::RPAREN, "')'");
            } else if (atWord("SYSTEM") && atWord("VERSIONING", 1)) {
                skip(2);
                s->action = AlterAction::ADD_SYSTEM_VERSIONING;
            } else {
                s->ifNotExists = acceptIfNotExists();
                if (atWord("FROM") && atName(1) && atWord("TO", 2)) {
                    s->action = AlterAction::ADD_CONNECTION;
                    s->connection = parseConnection();
                } else {
                    s->action = AlterAction::ADD_COLUMN;
                    s->column = parseColumnDefinition(false);
                }
            }
        } else if (acceptWord("DROP")) {
            if (atWord("EVENT") && atWord("TIME", 1)) {
                skip(2);
                s->action = AlterAction::DROP_EVENT_TIME;
            } else if (atWord("VALID") && atWord("TIME", 1)) {
                skip(2);
                s->action = AlterAction::DROP_VALID_TIME;
            } else if (atWord("SYSTEM") && atWord("VERSIONING", 1)) {
                skip(2);
                s->action = AlterAction::DROP_SYSTEM_VERSIONING;
            } else {
                s->ifExists = acceptIfExists();
                if (atWord("FROM") && atName(1) && atWord("TO", 2)) {
                    s->action = AlterAction::DROP_CONNECTION;
                    s->connection = parseConnection();
                } else {
                    s->action = AlterAction::DROP_COLUMN;
                    s->name = parseName("a column name");
                }
            }
        } else if (acceptWord("RENAME")) {
            if (atWord("TO") && !(atName(1) && atWord("TO", 2))) {
                next();
                s->action = AlterAction::RENAME_TABLE;
                s->newName = parseName("the new table name");
            } else {
                s->action = AlterAction::RENAME_COLUMN;
                s->name = parseName("a column name");
                expectWord("TO");
                s->newName = parseName("the new column name");
            }
        } else if (atWord("SET") && atWord("HISTORY", 1) && atWord("RETENTION", 2)) {
            skip(3);
            s->action = AlterAction::SET_HISTORY_RETENTION;
            s->retention = parseExpression();
        } else {
            errorExpected("ADD, DROP, RENAME or SET HISTORY RETENTION");
        }
        return s;
    }

    RelConnection parseConnection() {
        RelConnection c;
        c.pos = peek().pos;
        expectWord("FROM");
        c.from = parseName("a node table name");
        expectWord("TO");
        c.to = parseName("a node table name");
        return c;
    }

    StatementPtr parseCommentOn() {
        auto s = makeNode<CommentOnStatement>(next().pos);
        expectWord("ON");
        expectWord("TABLE");
        s->tableName = parseName("a table name");
        expectWord("IS");
        s->comment = parseStringLiteral("a comment string");
        return s;
    }

    StatementPtr parseCopy() {
        const SourcePos pos = next().pos;
        if (accept(TokenType::LPAREN)) {
            auto s = makeNode<CopyToStatement>(pos);
            s->query = parseNestedQuery();
            expect(TokenType::RPAREN, "')' to close the query");
            expectWord("TO");
            s->path = parseStringLiteral("a file path");
            if (at(TokenType::LPAREN)) {
                s->options = parseOptions();
            }
            return s;
        }
        std::string table = parseName("a table name or '(' and a query");
        if (acceptWord("TO")) {
            auto s = makeNode<CopyToStatement>(pos);
            s->tableName = std::move(table);
            s->path = parseStringLiteral("a file path");
            if (at(TokenType::LPAREN)) {
                s->options = parseOptions();
            }
            return s;
        }
        auto s = makeNode<CopyFromStatement>(pos);
        s->tableName = std::move(table);
        if (accept(TokenType::LPAREN)) {
            s->hasColumnList = true;
            if (!at(TokenType::RPAREN)) {
                do {
                    s->columns.push_back(parseName("a column name"));
                } while (accept(TokenType::COMMA));
            }
            expect(TokenType::RPAREN, "')' to close the column list");
        }
        expectWord("FROM");
        s->source = parseDataSource();
        bool sawOptions = false;
        while (true) {
            if (atWord("BY") && atWord("COLUMN", 1) && !s->byColumn) {
                skip(2);
                s->byColumn = true;
            } else if (at(TokenType::LPAREN) && !sawOptions) {
                sawOptions = true;
                s->options = parseOptions();
            } else {
                return s;
            }
        }
    }

    StatementPtr parseTransaction() {
        auto s = makeNode<TransactionStatement>(peek().pos);
        if (acceptWord("BEGIN")) {
            expectWord("TRANSACTION");
            s->action = TransactionAction::BEGIN_READ_WRITE;
            if (acceptWord("READ")) {
                expectWord("ONLY");
                s->action = TransactionAction::BEGIN_READ_ONLY;
            }
        } else if (acceptWord("COMMIT")) {
            s->action = TransactionAction::COMMIT;
        } else if (acceptWord("ROLLBACK")) {
            s->action = TransactionAction::ROLLBACK;
        } else {
            expectWord("CHECKPOINT");
            s->action = TransactionAction::CHECKPOINT;
        }
        return s;
    }

    StatementPtr parseSetConfig() {
        auto s = makeNode<SetConfigStatement>(next().pos);
        s->option = next().text;
        expect(TokenType::EQ, "'='");
        s->value = parseExpression();
        return s;
    }

    StatementPtr parseAttach() {
        auto s = makeNode<AttachStatement>(next().pos);
        s->path = parseStringLiteral("a database path");
        if (acceptWord("AS")) {
            s->alias = parseName("a database alias");
        }
        if (at(TokenType::LPAREN)) {
            s->options = parseOptions();
        }
        return s;
    }

    StatementPtr parseExtension() {
        auto s = makeNode<ExtensionStatement>(peek().pos);
        if (acceptWord("FORCE")) {
            s->force = true;
            expectWord("INSTALL");
            s->action = ExtensionAction::INSTALL;
        } else if (acceptWord("INSTALL")) {
            s->action = ExtensionAction::INSTALL;
        } else if (acceptWord("UNINSTALL")) {
            s->action = ExtensionAction::UNINSTALL;
        } else if (acceptWord("UPDATE")) {
            s->action = ExtensionAction::UPDATE;
        } else {
            expectWord("LOAD");
            s->action = ExtensionAction::LOAD;
            acceptWord("EXTENSION");
            if (at(TokenType::STRING)) {
                s->name = next().text;
                s->isPath = true;
                return s;
            }
        }
        s->name = parseName("an extension name");
        if (s->action == ExtensionAction::INSTALL && acceptWord("FROM")) {
            s->fromUrl = parseStringLiteral("a repository URL");
        }
        return s;
    }

    // ---------------------------------------------------------------- expressions

    // Depth of expression trees (M-7). Operator and postfix chains are built in loops, so the
    // recursion guard above does not see them. Every operator and postfix node records how many
    // such nodes are stacked below it (Expr::depth); a frame (one parseExpression call) keeps
    // the largest (`links_`) and the deepest tree parsed by a nested frame (`childDepth_`): the
    // tree of this frame is at most links_ + childDepth_ + 1 deep. Binder, planner and evaluator recurse over this tree and rely on the bound.
    class ExprFrame {
    public:
        explicit ExprFrame(Parser& p) : p_(p), links_(p.links_), childDepth_(p.childDepth_) {
            p.links_ = 0;
            p.childDepth_ = 0;
        }
        ~ExprFrame() {
            const size_t depth = p_.links_ + p_.childDepth_ + 1;
            p_.links_ = links_;
            p_.childDepth_ = std::max(childDepth_, depth);
        }
        ExprFrame(const ExprFrame&) = delete;
        ExprFrame& operator=(const ExprFrame&) = delete;

    private:
        Parser& p_;
        size_t links_;
        size_t childDepth_;
    };
    // The depth of a node on top of operands of depth `below`.
    uint32_t link(uint32_t below) {
        const size_t depth = size_t{below} + 1;
        links_ = std::max(links_, depth);
        if (links_ + childDepth_ + 1 > limits::MAX_EXPRESSION_DEPTH) {
            error(peek().pos, "the expression is nested too deeply");
        }
        return static_cast<uint32_t>(depth);
    }
    // One clause or one relationship hop of the current query (M-7: the operator tree planned for
    // a query is as deep as their number).
    void chainUnit() {
        if (++chainUnits_ > limits::MAX_QUERY_CHAIN) {
            error(peek().pos, "the query has too many clauses and relationship patterns (limit " +
                                  std::to_string(limits::MAX_QUERY_CHAIN) + ")");
        }
    }

    ExprPtr makeBinary(BinaryOp op, ExprPtr left, ExprPtr right) {
        const uint32_t depth = link(std::max(left->depth, right->depth));
        auto e = makeNode<BinaryExpr>(left->pos);
        e->depth = depth;
        e->op = op;
        e->end = right->end;
        e->left = std::move(left);
        e->right = std::move(right);
        return e;
    }

    ExprPtr makeUnary(UnaryOp op, SourcePos pos, ExprPtr operand) {
        const uint32_t depth = link(operand->depth);
        auto e = makeNode<UnaryExpr>(pos);
        e->depth = depth;
        e->op = op;
        e->operand = std::move(operand);
        finish(*e);
        return e;
    }

    ExprPtr parseExpression() {
        DepthGuard depth(*this);
        ExprFrame frame(*this);
        return parseOr();
    }

    ExprPtr parseOr() {
        ExprPtr left = parseXor();
        while (acceptWord("OR")) {
            left = makeBinary(BinaryOp::OR, std::move(left), parseXor());
        }
        return left;
    }

    ExprPtr parseXor() {
        ExprPtr left = parseAnd();
        while (acceptWord("XOR")) {
            left = makeBinary(BinaryOp::XOR, std::move(left), parseAnd());
        }
        return left;
    }

    ExprPtr parseAnd() {
        ExprPtr left = parseNot();
        while (acceptWord("AND")) {
            left = makeBinary(BinaryOp::AND, std::move(left), parseNot());
        }
        return left;
    }

    ExprPtr parseNot() {
        if (atWord("NOT")) {
            DepthGuard depth(*this);
            const SourcePos pos = next().pos;
            ExprPtr operand = parseNot();
            return makeUnary(UnaryOp::NOT, pos, std::move(operand));
        }
        return parseComparison();
    }

    std::optional<BinaryOp> comparisonOp() const {
        switch (peek().type) {
        case TokenType::EQ: return BinaryOp::EQ;
        case TokenType::NE: return BinaryOp::NE;
        case TokenType::LT: return BinaryOp::LT;
        case TokenType::LE: return BinaryOp::LE;
        case TokenType::GT: return BinaryOp::GT;
        case TokenType::GE: return BinaryOp::GE;
        case TokenType::BANG_EQ:
            error(peek().pos, "unknown operator '!=' (use '<>' for inequality)");
        default: return std::nullopt;
        }
    }

    ExprPtr parseComparison() {
        ExprPtr left = parseBitOr();
        const std::optional<BinaryOp> op = comparisonOp();
        if (!op) {
            return left;
        }
        next();
        ExprPtr right = parseBitOr();
        if (comparisonOp()) {
            error(peek().pos, "non-binary comparison (e.g. a = b = c) is not supported; combine "
                              "comparisons with AND");
        }
        return makeBinary(*op, std::move(left), std::move(right));
    }

    ExprPtr parseBitOr() {
        ExprPtr left = parseBitAnd();
        while (barIsOperator_ && accept(TokenType::PIPE)) {
            left = makeBinary(BinaryOp::BIT_OR, std::move(left), parseBitAnd());
        }
        return left;
    }

    ExprPtr parseBitAnd() {
        ExprPtr left = parseShift();
        while (accept(TokenType::AMP)) {
            left = makeBinary(BinaryOp::BIT_AND, std::move(left), parseShift());
        }
        return left;
    }

    ExprPtr parseShift() {
        ExprPtr left = parseAdditive();
        while (at(TokenType::SHIFT_LEFT) || at(TokenType::SHIFT_RIGHT)) {
            const BinaryOp op =
                next().type == TokenType::SHIFT_LEFT ? BinaryOp::SHIFT_LEFT : BinaryOp::SHIFT_RIGHT;
            left = makeBinary(op, std::move(left), parseAdditive());
        }
        return left;
    }

    ExprPtr parseAdditive() {
        ExprPtr left = parseMultiplicative();
        while (at(TokenType::PLUS) || at(TokenType::MINUS)) {
            const BinaryOp op = next().type == TokenType::PLUS ? BinaryOp::ADD : BinaryOp::SUBTRACT;
            left = makeBinary(op, std::move(left), parseMultiplicative());
        }
        return left;
    }

    ExprPtr parseMultiplicative() {
        ExprPtr left = parsePower();
        while (at(TokenType::STAR) || at(TokenType::SLASH) || at(TokenType::PERCENT)) {
            const TokenType t = next().type;
            const BinaryOp op = t == TokenType::STAR    ? BinaryOp::MULTIPLY
                                : t == TokenType::SLASH ? BinaryOp::DIVIDE
                                                        : BinaryOp::MODULO;
            left = makeBinary(op, std::move(left), parsePower());
        }
        return left;
    }

    ExprPtr parsePower() {
        ExprPtr left = parseStringListNull();
        while (accept(TokenType::CARET)) {
            left = makeBinary(BinaryOp::POWER, std::move(left), parseStringListNull());
        }
        return left;
    }

    // One or more '-' followed by a number: a signed literal, as in the reference (`--3` is 3).
    // Returns the number of '-' tokens, 0 if there is no such literal here.
    size_t signedNumberAt() const {
        size_t k = 0;
        while (at(TokenType::MINUS, k)) {
            ++k;
        }
        return k > 0 && (at(TokenType::INTEGER, k) || at(TokenType::DOUBLE, k)) ? k : 0;
    }
    bool atNegativeNumber() const { return signedNumberAt() > 0; }

    // Prefix - and +. `-` in front of a number is part of the literal (parsePrimary).
    ExprPtr parseUnary() {
        if ((at(TokenType::MINUS) && !atNegativeNumber()) || at(TokenType::PLUS)) {
            DepthGuard depth(*this);
            const Token& sign = next();
            const UnaryOp op = sign.type == TokenType::MINUS ? UnaryOp::NEGATE : UnaryOp::PLUS;
            ExprPtr operand = parseUnary();
            return makeUnary(op, sign.pos, std::move(operand));
        }
        return parseFactorial();
    }

    // Postfix ! (at most one), applied to a primary with property access and subscripts.
    ExprPtr parseFactorial() {
        ExprPtr operand = parsePostfix();
        if (at(TokenType::BANG)) {
            next();
            const SourcePos pos = operand->pos;
            return makeUnary(UnaryOp::FACTORIAL, pos, std::move(operand));
        }
        return operand;
    }

    // Infix period predicates (guide/10 TT-03, TT-04). The SQL:2011 predicates are binary
    // operators: OVERLAPS, PRECEDES, SUCCEEDS, IMMEDIATELY PRECEDES / SUCCEEDS, EQUALS (CONTAINS is
    // the string operator, which the binder resolves to the period overload). Allen's relations
    // become calls of ALLEN_<R>(p, q): BEFORE, AFTER, MEETS, MET BY, OVERLAPPED BY, STARTS (not
    // STARTS WITH), STARTED BY, DURING (not DURING VALID TIME, a temporal qualifier), FINISHES,
    // FINISHED BY, each also written with an underscore (MET_BY) or with the ALLEN_ prefix, which
    // is how the relations whose names SQL:2011 also uses are written (ALLEN_OVERLAPS,
    // ALLEN_CONTAINS, ALLEN_EQUALS; guide SPEC_DECISIONS P3). Returns the number of tokens of the
    // operator, 0 if there is none; `function` is set for the Allen forms.
    size_t periodPredicateAt(BinaryOp& op, std::string& function) const {
        function.clear();
        if (atWord("OVERLAPS")) {
            op = BinaryOp::OVERLAPS;
        } else if (atWord("PRECEDES")) {
            op = BinaryOp::PRECEDES;
        } else if (atWord("SUCCEEDS")) {
            op = BinaryOp::SUCCEEDS;
        } else if (atWord("EQUALS")) {
            op = BinaryOp::EQUALS;
        } else if (atWord("IMMEDIATELY") && atWord("PRECEDES", 1)) {
            op = BinaryOp::IMMEDIATELY_PRECEDES;
            return 2;
        } else if (atWord("IMMEDIATELY") && atWord("SUCCEEDS", 1)) {
            op = BinaryOp::IMMEDIATELY_SUCCEEDS;
            return 2;
        } else {
            return allenRelationAt(function);
        }
        return 1;
    }

    size_t allenRelationAt(std::string& function) const {
        static const char* const single[] = {"BEFORE", "AFTER", "MEETS", "STARTS", "DURING", "FINISHES"};
        static const char* const byForms[] = {"MET", "OVERLAPPED", "STARTED", "FINISHED"};
        static const char* const all[] = {"BEFORE", "MEETS", "OVERLAPS", "STARTS", "DURING", "FINISHES",
            "EQUALS", "AFTER", "MET_BY", "OVERLAPPED_BY", "STARTED_BY", "CONTAINS", "FINISHED_BY"};
        if (!at(TokenType::WORD)) {
            return 0;
        }
        std::string word = upper(peek().text);
        if (word.rfind("ALLEN_", 0) == 0) {
            const std::string relation = word.substr(6);
            for (const char* r : all) {
                if (relation == r) {
                    function = word;
                    return 1;
                }
            }
            return 0;
        }
        for (const char* r : single) {
            if (word == r) {
                if ((word == "STARTS" && atWord("WITH", 1)) ||
                    (word == "DURING" && atWord("VALID", 1) && atWord("TIME", 2))) {
                    return 0;
                }
                function = std::string("ALLEN_") + r;
                return 1;
            }
        }
        for (const char* r : byForms) {
            if (word == std::string(r) + "_BY") {
                function = "ALLEN_" + word;
                return 1;
            }
            if (word == r && atWord("BY", 1)) {
                function = "ALLEN_" + word + "_BY";
                return 2;
            }
        }
        return 0;
    }

    // STARTS WITH, ENDS WITH, CONTAINS, =~, IN, IS [NOT] NULL and period predicates; the left
    // operand may carry prefix signs (`-x IS NULL` is `(-x) IS NULL`), the right one is a primary
    // with property access and subscripts.
    ExprPtr parseStringListNull() {
        ExprPtr left = parseUnary();
        while (true) {
            BinaryOp op;
            std::string function;
            size_t opTokens = 1;
            if (atWord("STARTS") && atWord("WITH", 1)) {
                op = BinaryOp::STARTS_WITH;
                opTokens = 2;
            } else if (atWord("ENDS") && atWord("WITH", 1)) {
                op = BinaryOp::ENDS_WITH;
                opTokens = 2;
            } else if (atWord("CONTAINS")) {
                op = BinaryOp::CONTAINS;
            } else if (at(TokenType::REGEX_MATCH)) {
                op = BinaryOp::REGEX_MATCH;
            } else if (atWord("IN")) {
                op = BinaryOp::IN;
            } else if (atWord("IS") && (atWord("NULL", 1) || (atWord("NOT", 1) && atWord("NULL", 2)))) {
                next();
                const bool negated = acceptWord("NOT");
                next();
                const SourcePos pos = left->pos;
                left = makeUnary(negated ? UnaryOp::IS_NOT_NULL : UnaryOp::IS_NULL, pos,
                                 std::move(left));
                continue;
            } else if ((opTokens = periodPredicateAt(op, function)) == 0) {
                return left;
            }
            skip(opTokens);
            if (!function.empty()) {
                const uint32_t leftDepth = left->depth;
                auto f = makeNode<FunctionCallExpr>(left->pos);
                f->name = function;
                f->args.push_back(std::move(left));
                f->args.push_back(parsePostfix());
                f->depth = link(std::max(leftDepth, f->args[1]->depth));
                f->argNames.resize(2);
                f->end = f->args[1]->end;
                left = std::move(f);
                continue;
            }
            left = makeBinary(op, std::move(left), parsePostfix());
        }
    }

    ExprPtr parsePostfix() {
        ExprPtr e = parsePrimary();
        while (true) {
            if (at(TokenType::DOT)) {
                const uint32_t depth = link(e->depth);
                const SourcePos pos = e->pos;
                next();
                if (accept(TokenType::STAR)) {
                    auto all = makeNode<AllPropertiesExpr>(pos);
                    all->depth = depth;
                    all->object = std::move(e);
                    finish(*all);
                    e = std::move(all);
                } else {
                    auto prop = makeNode<PropertyExpr>(pos);
                    prop->depth = depth;
                    prop->name = parseName("a property name");
                    prop->object = std::move(e);
                    finish(*prop);
                    e = std::move(prop);
                }
            } else if (at(TokenType::LBRACKET)) {
                e = parseSubscript(std::move(e));
            } else {
                return e;
            }
        }
    }

    // object[index] | object[from:to] | object[:to] | object[from:] | object[:]
    ExprPtr parseSubscript(ExprPtr object) {
        const uint32_t depth = link(object->depth);
        const SourcePos pos = object->pos;
        next(); // [
        BarScope bar(*this, true);
        ExprPtr first;
        if (!at(TokenType::COLON)) {
            first = parseExpression();
        }
        if (accept(TokenType::COLON)) {
            auto slice = makeNode<SliceExpr>(pos);
            slice->depth = depth;
            slice->object = std::move(object);
            slice->from = std::move(first);
            if (!at(TokenType::RBRACKET)) {
                slice->to = parseExpression();
            }
            expect(TokenType::RBRACKET, "']'");
            finish(*slice);
            return slice;
        }
        if (at(TokenType::DOTDOT)) {
            error(peek().pos, "list slices are written list[from:to]");
        }
        auto sub = makeNode<SubscriptExpr>(pos);
        sub->depth = depth;
        sub->object = std::move(object);
        sub->index = std::move(first);
        expect(TokenType::RBRACKET, "']'");
        finish(*sub);
        return sub;
    }

    ExprPtr makeLiteral(LiteralKind kind, const Token& token) {
        auto lit = makeNode<LiteralExpr>(token.pos);
        lit->literalKind = kind;
        if (kind == LiteralKind::BOOLEAN) {
            lit->boolValue = iequals(token.text, "TRUE");
        } else if (kind != LiteralKind::NULL_VALUE) {
            lit->text = token.text;
        }
        finish(*lit);
        return lit;
    }

    ExprPtr parsePrimary() {
        const Token& t = peek();
        switch (t.type) {
        case TokenType::INTEGER: next(); return makeLiteral(LiteralKind::INTEGER, t);
        case TokenType::DOUBLE: next(); return makeLiteral(LiteralKind::DOUBLE, t);
        case TokenType::STRING: next(); return makeLiteral(LiteralKind::STRING, t);
        case TokenType::MINUS: {
            const size_t signs = signedNumberAt();
            if (signs == 0) {
                errorExpected("an expression");
            }
            skip(signs);
            const Token& number = next();
            auto lit = makeNode<LiteralExpr>(t.pos);
            lit->literalKind =
                number.type == TokenType::INTEGER ? LiteralKind::INTEGER : LiteralKind::DOUBLE;
            lit->text = (signs % 2 == 1 ? "-" : "") + number.text;
            finish(*lit);
            return lit;
        }
        case TokenType::PARAMETER: {
            next();
            auto p = makeNode<ParameterExpr>(t.pos);
            p->name = t.text;
            finish(*p);
            return p;
        }
        case TokenType::LBRACKET: return parseBracketExpression();
        case TokenType::LBRACE: return parseMapLiteral();
        case TokenType::LPAREN: return parseParenthesized();
        case TokenType::QUOTED_NAME:
        case TokenType::WORD: return parseWordExpression();
        default: errorExpected("an expression");
        }
    }

    ExprPtr parseWordExpression() {
        const Token& t = peek();
        if (t.type == TokenType::WORD) {
            if (iequals(t.text, "NULL")) {
                next();
                return makeLiteral(LiteralKind::NULL_VALUE, t);
            }
            if (iequals(t.text, "TRUE") || iequals(t.text, "FALSE")) {
                next();
                return makeLiteral(LiteralKind::BOOLEAN, t);
            }
            if (iequals(t.text, "CASE")) {
                return parseCase();
            }
            if (iequals(t.text, "END") && at(TokenType::LPAREN, 1)) {
                // END(p), the end of a PERIOD (guide/10 TT-02). `CASE ... END` consumes its END
                // before an expression can start, so this is never that keyword.
                const SourcePos pos = t.pos;
                next();
                return parseFunctionCallRest("END", pos);
            }
            if (iequals(t.text, "CAST") && at(TokenType::LPAREN, 1)) {
                return parseCast();
            }
            if ((iequals(t.text, "EXISTS") || iequals(t.text, "COUNT") || iequals(t.text, "VALUE") ||
                    iequals(t.text, "COLLECT")) &&
                at(TokenType::LBRACE, 1)) {
                return parseSubquery();
            }
            if (iequals(t.text, "EXISTS")) {
                next();
                errorExpected("'{' and a subquery after EXISTS");
            }
            if (iequals(t.text, "ALL") || iequals(t.text, "ANY") || iequals(t.text, "NONE") ||
                iequals(t.text, "SINGLE")) {
                return parseQuantifier();
            }
            if (contains(TYPED_LITERAL_TYPES, t.text) && at(TokenType::STRING, 1)) {
                auto cast = makeNode<CastExpr>(t.pos);
                cast->typedLiteral = true;
                cast->type.pos = t.pos;
                cast->type.name = next().text;
                const Token& s = next();
                cast->operand = makeLiteral(LiteralKind::STRING, s);
                finish(*cast);
                return cast;
            }
        }
        if (!atName()) {
            errorExpected("an expression");
        }
        // name(...) or ns.name(...)
        size_t k = 1;
        while (at(TokenType::DOT, k) && atName(k + 1)) {
            k += 2;
        }
        if (at(TokenType::LPAREN, k)) {
            const SourcePos pos = t.pos;
            std::string name = parseFunctionName();
            auto f = parseFunctionCallRest(std::move(name), pos);
            // f(...) OVER ( or OVER name: nothing else may follow a call this way, so OVER stays a plain name.
            if (atWord("OVER") && (at(TokenType::LPAREN, 1) || atName(1))) {
                f->over = parseWindowSpec();
                finish(*f);
            }
            return f;
        }
        auto v = makeNode<VariableExpr>(t.pos);
        v->name = parseName("a variable");
        finish(*v);
        return v;
    }

    // name or ns.name
    std::string parseFunctionName() {
        std::string name = parseName("a function name");
        while (at(TokenType::DOT) && atName(1)) {
            next();
            name += "." + parseName("a function name");
        }
        return name;
    }

    std::unique_ptr<FunctionCallExpr> parseFunctionCallRest(std::string name, SourcePos pos) {
        auto f = makeNode<FunctionCallExpr>(pos);
        f->name = std::move(name);
        expect(TokenType::LPAREN, "'('");
        BarScope bar(*this, true);
        if (at(TokenType::STAR) && at(TokenType::RPAREN, 1)) {
            next();
            f->star = true;
        } else {
            f->distinct = acceptWord("DISTINCT");
            if (!at(TokenType::RPAREN)) {
                do {
                    parseArgument(*f);
                } while (accept(TokenType::COMMA));
            }
        }
        expect(TokenType::RPAREN, "')' or ','");
        finish(*f);
        return f;
    }

    // OVER name | OVER ( ... )
    std::unique_ptr<WindowSpec> parseWindowSpec() {
        expectWord("OVER");
        if (at(TokenType::LPAREN)) {
            return parseWindowBody();
        }
        auto spec = std::make_unique<WindowSpec>();
        spec->baseName = parseName("a window name");
        spec->bareName = true;
        return spec;
    }

    // Is the name at this token the base window of a specification? What follows says: a frame's
    // words would be followed by its bounds, PARTITION by BY.
    bool atBaseWindowName() const {
        return atName() && (at(TokenType::RPAREN, 1) || atWord("ORDER", 1) || atWord("PARTITION", 1) ||
                               atWord("ROWS", 1) || atWord("RANGE", 1) || atWord("GROUPS", 1));
    }

    // ( [base] [PARTITION BY e, ...] [ORDER BY e [ASC|DESC] [NULLS FIRST|LAST], ...] [frame] ): the
    // words are keywords only where the grammar expects them, so they stay usable as names.
    std::unique_ptr<WindowSpec> parseWindowBody() {
        expect(TokenType::LPAREN, "'('");
        BarScope bar(*this, true);
        auto spec = std::make_unique<WindowSpec>();
        if (atBaseWindowName()) {
            spec->baseName = parseName("a window name");
        }
        if (atWord("PARTITION") && atWord("BY", 1)) {
            next();
            next();
            do {
                spec->partitionBy.push_back(parseExpression());
            } while (accept(TokenType::COMMA));
        }
        if (atWord("ORDER") && atWord("BY", 1)) {
            next();
            next();
            do {
                WindowOrderItem item;
                item.expr = parseExpression();
                parseSortDirection(item.descending, item.nulls);
                spec->orderBy.push_back(std::move(item));
            } while (accept(TokenType::COMMA));
        }
        if (atWord("ROWS") || atWord("RANGE") || atWord("GROUPS")) {
            spec->hasFrame = true;
            spec->rangeFrame = atWord("RANGE");
            spec->groupsFrame = atWord("GROUPS");
            next();
            if (acceptWord("BETWEEN")) {
                spec->start = parseWindowBound();
                expectWord("AND");
                spec->end = parseWindowBound();
            } else {
                spec->start = parseWindowBound();
            }
            if (atWord("EXCLUDE")) {
                error(peek().pos, "EXCLUDE is not supported in a window frame");
            }
        }
        expect(TokenType::RPAREN, "')' after the window specification");
        return spec;
    }

    WindowBound parseWindowBound() {
        WindowBound bound;
        if (atWord("UNBOUNDED") && (atWord("PRECEDING", 1) || atWord("FOLLOWING", 1))) {
            next();
            bound.kind = atWord("PRECEDING") ? WindowBoundKind::UNBOUNDED_PRECEDING : WindowBoundKind::UNBOUNDED_FOLLOWING;
            next();
            return bound;
        }
        if (atWord("CURRENT") && atWord("ROW", 1)) {
            next();
            next();
            bound.kind = WindowBoundKind::CURRENT_ROW;
            return bound;
        }
        // The offset stops at the word: no expression continues with PRECEDING or FOLLOWING.
        bound.offset = parseExpression();
        if (acceptWord("PRECEDING")) {
            bound.kind = WindowBoundKind::PRECEDING;
        } else if (acceptWord("FOLLOWING")) {
            bound.kind = WindowBoundKind::FOLLOWING;
        } else {
            errorExpected("PRECEDING or FOLLOWING");
        }
        return bound;
    }

    // `(` name (`,` name)* `)` `->` at the current position?
    bool atLambdaParameterList() const {
        if (!at(TokenType::LPAREN)) {
            return false;
        }
        size_t k = 1;
        while (true) {
            if (!atName(k)) {
                return false;
            }
            ++k;
            if (at(TokenType::COMMA, k)) {
                ++k;
                continue;
            }
            return at(TokenType::RPAREN, k) && at(TokenType::ARROW, k + 1);
        }
    }

    void parseArgument(FunctionCallExpr& f) {
        if (atName() && at(TokenType::COLON_EQ, 1)) {
            f.argNames.push_back(parseName("an argument name"));
            next();
            f.args.push_back(parseExpression());
            return;
        }
        if ((atName() && at(TokenType::ARROW, 1)) || atLambdaParameterList()) {
            auto lambda = makeNode<LambdaExpr>(peek().pos);
            if (accept(TokenType::LPAREN)) {
                do {
                    lambda->params.push_back(parseName("a lambda parameter"));
                } while (accept(TokenType::COMMA));
                expect(TokenType::RPAREN, "')'");
            } else {
                lambda->params.push_back(parseName("a lambda parameter"));
            }
            expect(TokenType::ARROW, "'->'");
            lambda->body = parseExpression();
            finish(*lambda);
            f.argNames.emplace_back();
            f.args.push_back(std::move(lambda));
            return;
        }
        f.argNames.emplace_back();
        f.args.push_back(parseExpression());
    }

    ExprPtr parseCase() {
        auto c = makeNode<CaseExpr>(next().pos);
        if (atWord("ELSE") || atWord("END")) {
            errorExpected("WHEN");
        }
        if (!atWord("WHEN")) {
            c->subject = parseExpression();
        }
        while (atWord("WHEN")) {
            CaseAlternative alt;
            alt.pos = next().pos;
            alt.when = parseExpression();
            expectWord("THEN");
            alt.then = parseExpression();
            c->alternatives.push_back(std::move(alt));
        }
        if (c->alternatives.empty()) {
            errorExpected("WHEN");
        }
        if (acceptWord("ELSE")) {
            c->elseExpr = parseExpression();
        }
        expectWord("END");
        finish(*c);
        return c;
    }

    // CAST(x AS type) or the function form CAST(x, 'type')
    ExprPtr parseCast() {
        const Token& castToken = next();
        expect(TokenType::LPAREN, "'('");
        BarScope bar(*this, true);
        ExprPtr operand = parseExpression();
        if (acceptWord("AS")) {
            auto c = makeNode<CastExpr>(castToken.pos);
            c->operand = std::move(operand);
            c->type = parseType();
            expect(TokenType::RPAREN, "')'");
            finish(*c);
            return c;
        }
        if (!accept(TokenType::COMMA)) {
            errorExpected("AS and a type");
        }
        auto f = makeNode<FunctionCallExpr>(castToken.pos);
        f->name = castToken.text;
        f->args.push_back(std::move(operand));
        f->args.push_back(parseExpression());
        f->argNames.resize(2);
        expect(TokenType::RPAREN, "')'");
        finish(*f);
        return f;
    }

    ExprPtr parseSubquery() {
        auto s = makeNode<SubqueryExpr>(peek().pos);
        s->subquery = atWord("EXISTS")  ? SubqueryKind::EXISTS
                      : atWord("COUNT") ? SubqueryKind::COUNT
                      : atWord("VALUE") ? SubqueryKind::VALUE
                                        : SubqueryKind::COLLECT;
        next();
        expect(TokenType::LBRACE, "'{'");
        if (s->subquery == SubqueryKind::VALUE || s->subquery == SubqueryKind::COLLECT) {
            s->query = parseBracedQuery();
            expect(TokenType::RBRACE, "'}' to close the subquery");
            finish(*s);
            return s;
        }
        BarScope bar(*this, true);
        s->match = makeNode<MatchClause>(peek().pos);
        acceptWord("MATCH");
        parseMatchBody(*s->match);
        if (s->subquery == SubqueryKind::COUNT && atWord("RETURN") && atWord("DISTINCT", 1)) {
            next();
            next();
            do {
                s->returnItems.push_back(parseExpression());
            } while (accept(TokenType::COMMA));
            s->returnDistinct = true;
        }
        expect(TokenType::RBRACE, "'}' to close the subquery");
        finish(*s);
        return s;
    }

    ExprPtr parseQuantifier() {
        auto q = makeNode<QuantifierExpr>(peek().pos);
        const std::string word = upper(next().text);
        q->quantifier = word == "ALL"   ? QuantifierKind::ALL
                        : word == "ANY" ? QuantifierKind::ANY
                        : word == "NONE" ? QuantifierKind::NONE
                                         : QuantifierKind::SINGLE;
        expect(TokenType::LPAREN, "'(' after " + word);
        BarScope bar(*this, true);
        q->variable = parseName("a variable");
        expectWord("IN");
        q->list = parseExpression();
        expectWord("WHERE");
        q->where = parseExpression();
        expect(TokenType::RPAREN, "')'");
        finish(*q);
        return q;
    }

    ExprPtr parseMapLiteral() {
        auto m = makeNode<MapExpr>(peek().pos);
        m->entries = parsePropertyMap();
        finish(*m);
        return m;
    }

    // '(' starts either a relationship pattern used as a predicate or a parenthesized expression.
    ExprPtr parseParenthesized() {
        const SourcePos pos = peek().pos;
        ExprPtr pattern = tryParse(PATTERN_PREDICATE, [&]() -> ExprPtr {
            PatternElement element = parsePatternElement();
            if (element.rels.empty()) {
                error(pos, "not a relationship pattern");
            }
            auto s = makeNode<SubqueryExpr>(pos);
            s->subquery = SubqueryKind::EXISTS;
            s->patternPredicate = true;
            s->match = makeNode<MatchClause>(pos);
            s->match->patterns.push_back(std::move(element));
            finish(*s);
            return s;
        });
        if (pattern) {
            return pattern;
        }
        next(); // (
        BarScope bar(*this, true);
        ExprPtr inner = parseExpression();
        expect(TokenType::RPAREN, "')'");
        // The parentheses belong to the expression's source range.
        inner->pos = pos;
        finish(*inner);
        return inner;
    }

    // '[' starts a list literal, a list comprehension or a pattern comprehension.
    ExprPtr parseBracketExpression() {
        const SourcePos pos = peek().pos;
        if (at(TokenType::LPAREN, 1) ||
            (atName(1) && at(TokenType::EQ, 2) && at(TokenType::LPAREN, 3))) {
            if (ExprPtr e = tryParse(PATTERN_COMPREHENSION,
                                     [&]() -> ExprPtr { return parsePatternComprehension(); })) {
                return e;
            }
        }
        if (atName(1) && atWord("IN", 2)) {
            if (ExprPtr e = tryParse(LIST_COMPREHENSION,
                                     [&]() -> ExprPtr { return parseListComprehension(); })) {
                return e;
            }
        }
        auto list = makeNode<ListExpr>(pos);
        next(); // [
        BarScope bar(*this, true);
        if (!at(TokenType::RBRACKET)) {
            list->elements.push_back(parseExpression());
            while (at(TokenType::COMMA)) {
                const Token& comma = next();
                if (at(TokenType::COMMA) || at(TokenType::RBRACKET)) {
                    // [1,,2] and [1,]: an empty element is NULL
                    auto null = makeNode<LiteralExpr>(comma.pos);
                    null->end = comma.end;
                    list->elements.push_back(std::move(null));
                } else {
                    list->elements.push_back(parseExpression());
                }
            }
        }
        expect(TokenType::RBRACKET, "']' or ','");
        finish(*list);
        return list;
    }

    // [x IN list WHERE p | e]; at least one of WHERE and '|' must be present, otherwise the
    // reference reads `[x IN list]` as a list holding the boolean `x IN list`.
    std::unique_ptr<ListComprehensionExpr> parseListComprehension() {
        auto c = makeNode<ListComprehensionExpr>(next().pos);
        BarScope bar(*this, false);
        c->variable = parseName("a variable");
        expectWord("IN");
        c->list = parseExpression();
        if (acceptWord("WHERE")) {
            c->where = parseExpression();
        }
        if (accept(TokenType::PIPE)) {
            BarScope projectionBar(*this, true);
            c->projection = parseExpression();
        }
        if (!c->where && !c->projection) {
            errorExpected("WHERE or '|'");
        }
        expect(TokenType::RBRACKET, "']'");
        finish(*c);
        return c;
    }

    // [p = (a)-->(b) WHERE c | e]
    std::unique_ptr<PatternComprehensionExpr> parsePatternComprehension() {
        auto c = makeNode<PatternComprehensionExpr>(next().pos);
        BarScope bar(*this, false);
        c->pattern = std::make_unique<PatternElement>(parsePatternElement());
        if (c->pattern->rels.empty()) {
            errorExpected("a relationship pattern");
        }
        if (acceptWord("WHERE")) {
            c->where = parseExpression();
        }
        expect(TokenType::PIPE, "'|' and the projection");
        {
            BarScope projectionBar(*this, true);
            c->projection = parseExpression();
        }
        expect(TokenType::RBRACKET, "']'");
        finish(*c);
        return c;
    }

    std::string_view text_;
    std::vector<Token> tokens_;
    size_t pos_ = 0;
    // Where every statement and clause parsed so far starts (byte offsets into text_); see
    // Statement::clauseStarts.
    std::vector<uint32_t> clauseStarts_;
    bool barIsOperator_ = true;
    size_t depth_ = 0;
    size_t links_ = 0;
    size_t childDepth_ = 0;
    size_t chainUnits_ = 0;
    size_t typeChildMax_ = 0;
    int bracedQueries_ = 0; // inside the braces of VALUE, COLLECT or a CTE
    std::unordered_set<size_t> failedSpeculations_[NUM_SPECULATIONS];
};

} // namespace

bool isReservedWord(std::string_view word) {
    return contains(RESERVED_WORDS, word);
}

std::vector<std::unique_ptr<Statement>> parse(std::string_view text) {
    return Parser(text).parseAll();
}

} // namespace creekdb::parser
