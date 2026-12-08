#include "e2e_file.h"

#include <algorithm>
#include <cctype>
#include <sstream>
#include <stdexcept>

#include "kuzu_test_file.h"
#include "process.h"

namespace creekdb::check {

namespace {

std::string trim(std::string_view s) {
    size_t a = s.find_first_not_of(" \t\r");
    if (a == std::string_view::npos) {
        return "";
    }
    size_t b = s.find_last_not_of(" \t\r");
    return std::string(s.substr(a, b - a + 1));
}

class LiteralParser {
public:
    explicit LiteralParser(std::string_view s) : s_(s) {}

    Value value() {
        skip();
        if (pos_ >= s_.size()) {
            fail("value expected");
        }
        char c = s_[pos_];
        if (c == '\'' || c == '"') {
            return Value(quoted());
        }
        if (c == '[') {
            pos_++;
            std::vector<Value> items;
            skip();
            if (peek(']')) {
                pos_++;
                return Value::nested(LogicalType::list(LogicalType(TypeID::ANY)), {});
            }
            while (true) {
                items.push_back(value());
                skip();
                if (peek(',')) {
                    pos_++;
                    continue;
                }
                if (peek(']')) {
                    pos_++;
                    break;
                }
                fail("',' or ']' expected");
            }
            LogicalType child(TypeID::ANY);
            for (const auto& v : items) {
                if (!v.isNull()) {
                    child = v.type();
                    break;
                }
            }
            return Value::nested(LogicalType::list(child), std::move(items));
        }
        size_t start = pos_;
        while (pos_ < s_.size() && (std::isalnum(static_cast<unsigned char>(s_[pos_])) ||
                                       s_[pos_] == '.' || s_[pos_] == '-' || s_[pos_] == '+' ||
                                       s_[pos_] == '_')) {
            pos_++;
        }
        std::string word(s_.substr(start, pos_ - start));
        std::string lw;
        for (char ch : word) {
            lw += static_cast<char>(std::tolower(static_cast<unsigned char>(ch)));
        }
        skip();
        if (peek('(')) {
            pos_++;
            skip();
            std::string arg = quoted();
            skip();
            if (!peek(')')) {
                fail("')' expected");
            }
            pos_++;
            if (lw == "date") {
                int64_t days;
                if (!parseDate(arg, days)) {
                    fail("bad date");
                }
                return Value::fixed(LogicalType(TypeID::DATE), static_cast<int32_t>(days));
            }
            if (lw == "timestamp") {
                int64_t micros;
                if (!parseTimestamp(arg, micros)) {
                    fail("bad timestamp");
                }
                return Value::fixed(LogicalType(TypeID::TIMESTAMP), micros);
            }
            fail("unknown literal function " + word);
        }
        if (lw == "null") {
            return Value();
        }
        if (lw == "true" || lw == "false") {
            return Value(lw == "true");
        }
        __int128 i;
        if (parseInteger(word, i)) {
            return Value(static_cast<int64_t>(i));
        }
        double d;
        if (parseDouble(word, d)) {
            return Value(d);
        }
        fail("bad literal '" + word + "'");
    }

    bool atEnd() {
        skip();
        return pos_ >= s_.size();
    }
    bool peek(char c) const { return pos_ < s_.size() && s_[pos_] == c; }
    void expect(char c) {
        skip();
        if (!peek(c)) {
            fail(std::string("'") + c + "' expected");
        }
        pos_++;
    }
    std::string name() {
        skip();
        size_t start = pos_;
        while (pos_ < s_.size() &&
               (std::isalnum(static_cast<unsigned char>(s_[pos_])) || s_[pos_] == '_')) {
            pos_++;
        }
        if (start == pos_) {
            fail("parameter name expected");
        }
        return std::string(s_.substr(start, pos_ - start));
    }
    void skip() {
        while (pos_ < s_.size() && std::isspace(static_cast<unsigned char>(s_[pos_]))) {
            pos_++;
        }
    }
    [[noreturn]] void fail(const std::string& why) const {
        throw std::runtime_error(why + " in '" + std::string(s_) + "'");
    }

private:
    std::string quoted() {
        if (!(peek('\'') || peek('"'))) {
            fail("string expected");
        }
        char q = s_[pos_++];
        std::string out;
        while (pos_ < s_.size() && s_[pos_] != q) {
            if (s_[pos_] == '\\' && pos_ + 1 < s_.size()) {
                pos_++;
                char e = s_[pos_];
                out += e == 'n' ? '\n' : e == 't' ? '\t' : e;
            } else {
                out += s_[pos_];
            }
            pos_++;
        }
        if (pos_ >= s_.size()) {
            fail("unterminated string");
        }
        pos_++;
        return out;
    }

    std::string_view s_;
    size_t pos_ = 0;
};

// Option words after a block keyword: ordered, colnames, tol=..., repeat=...
void readOptions(const std::vector<std::string>& words, size_t from, E2EStep& step,
    const std::string& where) {
    for (size_t i = from; i < words.size(); i++) {
        const auto& w = words[i];
        if (w == "ordered") {
            step.ordered = true;
        } else if (w == "colnames") {
            step.checkColumnNames = true;
        } else if (w.rfind("tol=", 0) == 0) {
            double t;
            if (!parseDouble(w.substr(4), t)) {
                throw std::runtime_error(where + ": bad tolerance " + w);
            }
            step.tolerance.absolute = t;
            step.tolerance.relative = t;
        } else if (w.rfind("repeat=", 0) == 0) {
            step.repeat = std::max(1, std::atoi(w.c_str() + 7));
        } else if (w.rfind("timeout=", 0) == 0) {
            step.timeoutMs = std::atoll(w.c_str() + 8);
        } else if (w.rfind("within=", 0) == 0) {
            step.withinMs = std::atof(w.c_str() + 7);
        } else {
            throw std::runtime_error(where + ": unknown option " + w);
        }
    }
}

std::vector<std::string> words(const std::string& line) {
    std::istringstream ss(line);
    std::vector<std::string> w;
    std::string x;
    while (ss >> x) {
        w.push_back(x);
    }
    return w;
}

} // namespace

Value parseLiteral(std::string_view text) {
    LiteralParser p(text);
    Value v = p.value();
    if (!p.atEnd()) {
        p.fail("trailing text");
    }
    return v;
}

ParameterMap parseParameterList(std::string_view text) {
    ParameterMap params;
    LiteralParser p(text);
    if (p.atEnd()) {
        return params;
    }
    while (true) {
        std::string name = p.name();
        p.expect('=');
        params[name] = p.value();
        if (p.atEnd()) {
            break;
        }
        p.expect(',');
    }
    return params;
}

std::string describeParameters(const ParameterMap& parameters) {
    std::vector<std::string> parts;
    for (const auto& [k, v] : parameters) {
        std::string s = v.isNull() ? "null" : v.toString();
        if (v.type().id() == TypeID::STRING) {
            s = "'" + s + "'";
        }
        parts.push_back(k + "=" + s);
    }
    std::sort(parts.begin(), parts.end());
    std::string out;
    for (size_t i = 0; i < parts.size(); i++) {
        out += (i ? ", " : "") + parts[i];
    }
    return out;
}

std::vector<std::string> datasetStatements(const std::string& dir, const std::string& ladybugRoot) {
    std::vector<std::string> out;
    for (const char* f : {"schema.cypher", "copy.cypher"}) {
        std::string path = dir + "/" + f;
        if (!fileExists(path)) {
            continue;
        }
        for (auto s : readStatementLines(path)) {
            s = replaceAll(s, "${DATASET_DIR}", dir);
            s = replaceAll(s, "\"dataset/", "\"" + ladybugRoot + "/dataset/");
            s = replaceAll(s, "'dataset/", "'" + ladybugRoot + "/dataset/");
            out.push_back(s);
        }
    }
    return out;
}

E2EFile parseE2EFile(const std::string& path, const std::string& datasetsDir,
    const std::string& ladybugRoot) {
    E2EFile file;
    file.path = path;
    {
        std::string base = path.substr(path.find_last_of('/') + 1);
        file.name = base.substr(0, base.rfind('.'));
    }
    std::vector<std::string> lines;
    {
        std::istringstream in(readFile(path));
        std::string l;
        while (std::getline(in, l)) {
            if (!l.empty() && l.back() == '\r') {
                l.pop_back();
            }
            lines.push_back(l);
        }
    }
    auto where = [&](size_t i) { return path + ":" + std::to_string(i + 1); };
    E2ECase* current = nullptr;
    ParameterMap pendingParams;
    for (size_t i = 0; i < lines.size(); i++) {
        std::string t = trim(lines[i]);
        if (t.empty() || t[0] == '#') {
            continue;
        }
        auto w = words(t);
        const std::string& kw = w[0];
        if (kw == "dataset") {
            if (w.size() != 2) {
                throw std::runtime_error(where(i) + ": dataset <name>");
            }
            std::string d = w[1];
            file.datasetDirs.push_back(d.rfind("ladybug:", 0) == 0 ?
                                           ladybugRoot + "/dataset/" + d.substr(8) :
                                           datasetsDir + "/" + d);
            continue;
        }
        if (kw == "setup") {
            for (i++; i < lines.size() && trim(lines[i]) != "end"; i++) {
                std::string s = trim(lines[i]);
                if (!s.empty() && s[0] != '#') {
                    file.setup.push_back(s);
                }
            }
            continue;
        }
        if (kw == "case") {
            if (w.size() != 2) {
                throw std::runtime_error(where(i) + ": case <name>");
            }
            for (char c : w[1]) {
                if (!(std::isalnum(static_cast<unsigned char>(c)) || c == '_')) {
                    throw std::runtime_error(where(i) + ": case names are [A-Za-z0-9_]+");
                }
            }
            file.cases.push_back(E2ECase{w[1], static_cast<int>(i + 1), {}, false});
            current = &file.cases.back();
            pendingParams.clear();
            continue;
        }
        if (!current) {
            throw std::runtime_error(where(i) + ": '" + kw + "' outside a case");
        }
        if (kw == "param") {
            auto p = parseParameterList(t.substr(5));
            pendingParams.insert(p.begin(), p.end());
            continue;
        }
        if (kw == "reload") {
            E2EStep s;
            s.kind = E2EStep::Kind::RELOAD;
            s.line = static_cast<int>(i + 1);
            current->steps.push_back(s);
            current->needsDisk = true;
            continue;
        }
        E2EStep step;
        step.line = static_cast<int>(i + 1);
        step.parameters = std::move(pendingParams);
        pendingParams.clear();
        if (kw == "statement") {
            step.kind = E2EStep::Kind::STATEMENT;
            size_t opts = 2;
            if (w.size() >= 2 && w[1] == "error") {
                step.expectError = true;
                if (w.size() >= 3 && w[2].find('=') == std::string::npos) {
                    step.errorKind = w[2];
                    opts = 3;
                }
            } else if (w.size() < 2 || w[1] != "ok") {
                throw std::runtime_error(where(i) + ": statement ok | statement error [KIND] [timeout=MS] [within=MS]");
            }
            readOptions(w, opts, step, where(i));
            for (i++; i < lines.size() && !trim(lines[i]).empty(); i++) {
                step.text += (step.text.empty() ? "" : "\n") + lines[i];
            }
        } else if (kw == "query" || kw == "batch") {
            step.kind = kw == "query" ? E2EStep::Kind::QUERY : E2EStep::Kind::BATCH;
            readOptions(w, 1, step, where(i));
            if (step.kind == E2EStep::Kind::BATCH) {
                while (i + 1 < lines.size() && trim(lines[i + 1]).rfind("params", 0) == 0) {
                    i++;
                    step.parameterSets.push_back(parseParameterList(trim(lines[i]).substr(6)));
                }
                if (step.parameterSets.empty()) {
                    throw std::runtime_error(where(i) + ": batch needs 'params' lines");
                }
            }
            for (i++; i < lines.size() && trim(lines[i]) != "----" && !trim(lines[i]).empty(); i++) {
                step.text += (step.text.empty() ? "" : "\n") + lines[i];
            }
            if (i < lines.size() && trim(lines[i]) == "----") {
                step.hasExpected = true;
                for (i++; i < lines.size() && !trim(lines[i]).empty(); i++) {
                    step.expected.push_back(lines[i]);
                }
            }
        } else {
            throw std::runtime_error(where(i) + ": unknown keyword '" + kw + "'");
        }
        if (step.text.empty()) {
            throw std::runtime_error(where(step.line - 1) + ": empty statement");
        }
        current->steps.push_back(std::move(step));
    }
    return file;
}

} // namespace creekdb::check
