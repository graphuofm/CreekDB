#include "diff_harness.h"

#include <cstdio>
#include <cstdlib>
#include <regex>
#include <set>
#include <sstream>

#include "cell.h"
#include "creekdb_session.h"

namespace creekdb::tsuite {

namespace {

std::string csvQuote(const std::string& s) {
    std::string out = "\"";
    for (char c : s) {
        if (c == '"') {
            out += "\"\"";
        } else {
            out += c;
        }
    }
    return out + "\"";
}

} // namespace

DiffDataset makeDiffDataset(const Scratch& dir, uint64_t seed, int persons) {
    std::mt19937_64 rng(seed);
    DiffDataset d;
    auto chance = [&](int percent) { return static_cast<int>(rng() % 100) < percent; };
    const int cities = std::max(3, persons / 8), orgs = std::max(2, persons / 12);
    static const std::vector<std::string> words{"alpha", "beta", "Gamma", "delta", "n1", "n12", "x y", "ab;cd", "Zeta", "epsilon", "pad", "a-b", "tail", "42", "mixed Case"};
    auto word = [&] { return words[rng() % words.size()]; };
    auto date = [&] {
        char buf[16];
        std::snprintf(buf, sizeof(buf), "%04d-%02d-%02d", 1990 + static_cast<int>(rng() % 40), 1 + static_cast<int>(rng() % 12), 1 + static_cast<int>(rng() % 28));
        return std::string(buf);
    };
    auto stamp = [&] {
        char buf[32];
        std::snprintf(buf, sizeof(buf), "%s %02d:%02d:%02d", date().c_str(), static_cast<int>(rng() % 24), static_cast<int>(rng() % 60), static_cast<int>(rng() % 60));
        return std::string(buf);
    };
    {
        std::ofstream out(dir.file("person.csv"));
        for (int i = 0; i < persons; i++) {
            out << i << "," << csvQuote(word() + std::to_string(i % 7)) << ",";
            out << (chance(15) ? "" : std::to_string(static_cast<int64_t>(rng() % 90))) << ",";
            if (!chance(15)) {
                out << static_cast<double>(static_cast<int64_t>(rng() % 20000) - 10000) / 16.0;
            }
            out << "," << (chance(50) ? "true" : "false") << "," << (chance(10) ? "" : date()) << "," << (chance(10) ? "" : stamp()) << ",";
            std::string list = "[";
            const int n = static_cast<int>(rng() % 5);
            for (int k = 0; k < n; k++) {
                list += (k ? "," : "") + std::to_string(rng() % 20);
            }
            out << csvQuote(list + "]") << "\n";
        }
    }
    {
        std::ofstream out(dir.file("city.csv"));
        for (int i = 0; i < cities; i++) {
            out << i << "," << csvQuote(word()) << "," << (chance(10) ? "" : std::to_string(rng() % 100000)) << "," << static_cast<double>(rng() % 180) / 4.0 << "\n";
        }
    }
    {
        std::ofstream out(dir.file("org.csv"));
        for (int i = 0; i < orgs; i++) {
            out << "org" << i << "," << rng() % 500 << "," << date() << "\n";
        }
    }
    auto person = [&] { return rng() % persons; };
    // No parallel edges: the reference undercounts cyclic patterns over them (reference bug R9); the
    // engine's own answer there is checked by TS-D20 against the plan without intersection.
    std::set<std::pair<uint64_t, uint64_t>> used;
    auto freshPair = [&](auto&& first, auto&& second) {
        for (;;) {
            std::pair<uint64_t, uint64_t> p{first(), second()};
            if (used.insert(p).second) {
                return p;
            }
        }
    };
    {
        std::ofstream out(dir.file("knows.csv"));
        for (int i = 0; i < persons * 4; i++) {
            const auto [a, b] = freshPair(person, person);
            out << a << "," << b << "," << 2000 + rng() % 25 << ",";
            if (!chance(10)) {
                out << static_cast<double>(rng() % 100) / 8.0;
            }
            out << "," << csvQuote(chance(20) ? "" : word()) << "\n";
        }
    }
    {
        std::ofstream out(dir.file("lives.csv"));
        for (int i = 0; i < persons; i++) {
            if (!chance(10)) {
                out << i << "," << rng() % cities << "," << date() << "\n";
            }
        }
    }
    {
        std::ofstream out(dir.file("works.csv"));
        for (int i = 0; i < persons; i++) {
            if (!chance(30)) {
                out << i << ",org" << rng() % orgs << "," << rng() % 100000 << "," << csvQuote(word()) << "\n";
            }
        }
    }
    {
        std::ofstream out(dir.file("near.csv"));
        used.clear();
        auto city = [&] { return rng() % cities; };
        for (int i = 0; i < cities * 2 && static_cast<int>(used.size()) < cities * cities; i++) {
            const auto [a, b] = freshPair(city, city);
            out << a << "," << b << "," << static_cast<double>(rng() % 1000) / 2.0 << "\n";
        }
    }
    {
        std::ofstream out(dir.file("funds.csv"));
        used.clear();
        auto org = [&] { return rng() % orgs; };
        auto city = [&] { return rng() % cities; };
        for (int i = 0; i < orgs * 3 && static_cast<int>(used.size()) < orgs * cities; i++) {
            const auto [a, b] = freshPair(org, city);
            out << "org" << a << "," << b << "," << rng() % 1000 << "\n";
        }
    }
    d.statements = {
        "CREATE NODE TABLE Person(id INT64, name STRING, age INT64, score DOUBLE, active BOOLEAN, birth DATE, joined TIMESTAMP, nums INT64[], PRIMARY KEY(id))",
        "CREATE NODE TABLE City(id INT64, name STRING, pop INT64, lat DOUBLE, PRIMARY KEY(id))",
        "CREATE NODE TABLE Org(name STRING, size INT64, founded DATE, PRIMARY KEY(name))",
        "CREATE REL TABLE Knows(FROM Person TO Person, since INT64, weight DOUBLE, note STRING)",
        "CREATE REL TABLE LivesIn(FROM Person TO City, moved DATE)",
        "CREATE REL TABLE WorksAt(FROM Person TO Org, salary INT64, title STRING)",
        "CREATE REL TABLE Near(FROM City TO City, km DOUBLE)",
        "CREATE REL TABLE Funds(FROM Org TO City, amount INT64)",
    };
    for (const auto& [table, file] : std::vector<std::pair<std::string, std::string>>{{"Person", "person.csv"}, {"City", "city.csv"}, {"Org", "org.csv"},
             {"Knows", "knows.csv"}, {"LivesIn", "lives.csv"}, {"WorksAt", "works.csv"}, {"Near", "near.csv"}, {"Funds", "funds.csv"}}) {
        d.statements.push_back("COPY " + table + " FROM '" + dir.file(file) + "'");
    }
    using G = GType;
    d.schema.tables = {
        {"Person", false, {}, {{"id", G::INT}, {"name", G::STRING}, {"age", G::INT}, {"score", G::DOUBLE}, {"active", G::BOOL}, {"birth", G::DATE}, {"joined", G::TIMESTAMP}, {"nums", G::LIST_INT}}},
        {"City", false, {}, {{"id", G::INT}, {"name", G::STRING}, {"pop", G::INT}, {"lat", G::DOUBLE}}},
        {"Org", false, {}, {{"name", G::STRING}, {"size", G::INT}, {"founded", G::DATE}}},
        {"Knows", true, {{"Person", "Person"}}, {{"since", G::INT}, {"weight", G::DOUBLE}, {"note", G::STRING}}},
        {"LivesIn", true, {{"Person", "City"}}, {{"moved", G::DATE}}},
        {"WorksAt", true, {{"Person", "Org"}}, {{"salary", G::INT}, {"title", G::STRING}}},
        {"Near", true, {{"City", "City"}}, {{"km", G::DOUBLE}}},
        {"Funds", true, {{"Org", "City"}}, {{"amount", G::INT}}},
    };
    return d;
}

std::string DiffCounts::text() const {
    return std::to_string(same) + " same, " + std::to_string(different) + " different rows, " + std::to_string(oursFailed) +
           " ours failed, " + std::to_string(referenceFailed) + " rejected by the reference, " + std::to_string(bothFailed) +
           " failed on both, " + std::to_string(resourceSkipped) + " skipped (time or memory), " + std::to_string(knownReference) +
           " differ by a known reference bug, " + std::to_string(knownDefect) + " by our known CASE error, " + std::to_string(unrepeatable) + " not repeatable";
}

bool hasFinalOrderBy(const std::string& query) {
    const auto ret = query.rfind("RETURN ");
    return ret != std::string::npos && query.find(" ORDER BY ", ret) != std::string::npos;
}

// The keys of the final ORDER BY when it lists every column by alias: (column, descending).
static std::optional<std::vector<std::pair<size_t, bool>>> finalOrderKeys(const std::string& query, const std::vector<std::string>& columns) {
    const auto ret = query.rfind("RETURN ");
    const auto at = ret == std::string::npos ? std::string::npos : query.find(" ORDER BY ", ret);
    if (at == std::string::npos) {
        return std::nullopt;
    }
    std::string list = query.substr(at + 10);
    for (const char* stop : {" SKIP ", " LIMIT "}) {
        if (auto p = list.find(stop); p != std::string::npos) {
            list = list.substr(0, p);
        }
    }
    std::vector<std::pair<size_t, bool>> keys;
    std::stringstream ss(list);
    for (std::string item; std::getline(ss, item, ',');) {
        item.erase(0, item.find_first_not_of(' '));
        bool desc = false;
        if (auto p = item.find(" DESC"); p != std::string::npos) {
            desc = true;
            item = item.substr(0, p);
        }
        auto column = std::find(columns.begin(), columns.end(), item);
        if (column == columns.end()) {
            return std::nullopt;
        }
        keys.emplace_back(static_cast<size_t>(column - columns.begin()), desc);
    }
    return keys;
}

// Whether the rows follow the keys, as far as printed values can tell. NULL sorts last ascending, first
// descending (both systems). Values printed alike as empty and intervals are not judged.
static bool followsOrder(const std::vector<check::Row>& rows, const std::vector<std::pair<size_t, bool>>& keys, const std::vector<check::Row>& typed) {
    // Whether a column holds strings, by the values of our own result, which know their type.
    auto isString = [&](size_t column) {
        for (const auto& row : typed) {
            if (row.at(column).kind == check::Cell::Kind::ATOM) {
                return row.at(column).type == TypeID::STRING;
            }
        }
        return false;
    };
    auto compareCells = [&](const check::Cell& a, const check::Cell& b, size_t column, bool& known) {
        known = true;
        const auto sa = check::render(a), sb = check::render(b);
        if (a.kind == check::Cell::Kind::NUL || b.kind == check::Cell::Kind::NUL || sa.empty() || sb.empty() || sa == "NULL" || sb == "NULL") {
            known = false;
            return 0;
        }
        double da = 0, db = 0;
        if (!isString(column) && check::parseDouble(sa, da) && check::parseDouble(sb, db)) {
            return da < db ? -1 : da > db ? 1 : 0;
        }
        int64_t months = 0, days = 0, micros = 0;
        if (check::parseInterval(sa, months, days, micros)) {
            known = false;
            return 0;
        }
        auto lower = [](std::string s) {
            std::transform(s.begin(), s.end(), s.begin(), [](unsigned char c) { return std::tolower(c); });
            return s;
        };
        if ((lower(sa) == "true" || lower(sa) == "false") && (lower(sb) == "true" || lower(sb) == "false")) {
            return lower(sa).compare(lower(sb));
        }
        return sa.compare(sb);
    };
    for (size_t i = 1; i < rows.size(); i++) {
        for (const auto& [column, desc] : keys) {
            bool known = true;
            const int c = compareCells(rows[i - 1].at(column), rows[i].at(column), column, known);
            if (!known) {
                break; // This pair of rows cannot be judged.
            }
            if (c == 0) {
                continue;
            }
            if ((c > 0) != desc) {
                return false;
            }
            break;
        }
    }
    return true;
}

// The shell's own output inside a value, or bytes that are not text: the reference printed a string it
// had overwritten (reference bug R4).
static bool garbled(const check::Cell& c) {
    const auto text = check::render(c);
    if (text.find("tuples)") != std::string::npos || text.find("(compiling)") != std::string::npos) {
        return true;
    }
    for (unsigned char ch : text) {
        if (ch >= 0x80 || (ch < 0x20 && ch != '\t')) {
            return true;
        }
    }
    return false;
}

bool isResourceError(const std::string& m) {
    for (const char* needle : {"out of memory", "Out of memory", "OutOfMemory", "timed out", "Timeout", "interrupted", "bad_alloc", "Interrupted", "exceeds", "too large"}) {
        if (m.find(needle) != std::string::npos) {
            return true;
        }
    }
    return false;
}

check::ResultTable runOurs(Engine& e, const std::string& query) {
    auto r = e.connection().query(query);
    // Copying a huge result into cells takes the host's memory: such a query counts as too big.
    if (r->isSuccess() && r->getNumRows() > 2'000'000) {
        return check::ResultTable::error("RESOURCE", "result too large to compare: exceeds 2000000 rows");
    }
    try {
        return check::toResultTable(*r);
    } catch (const std::exception& ex) {
        return check::ResultTable::error("RUNTIME", ex.what());
    }
}

DiffKind compareOutcome(const check::ResultTable& reference, const check::ResultTable& ours, const std::string& query, std::string* diff) {
    if (!reference.ok) {
        return ours.ok ? DiffKind::REFERENCE_FAILED : DiffKind::BOTH_FAILED;
    }
    if (!ours.ok) {
        *diff = "reference ok (" + std::to_string(reference.rows.size()) + " rows), ours: " + ours.errorMessage;
        return DiffKind::OURS_FAILED;
    }
    for (const auto& row : reference.rows) {
        for (const auto& cell : row) {
            if (garbled(cell)) {
                return DiffKind::REFERENCE_FAILED;
            }
        }
    }
    // Row order is checked on each side against the ORDER BY: the reference gets computed keys wrong
    // now and then (reference bug R8), and rows tied on all keys may come in any order anyway.
    if (auto keys = finalOrderKeys(query, ours.columns)) {
        if (!followsOrder(ours.rows, *keys, ours.rows)) {
            *diff = "our rows do not follow the ORDER BY";
            return DiffKind::DIFFERENT;
        }
        if (!followsOrder(reference.rows, *keys, ours.rows)) {
            return DiffKind::REFERENCE_FAILED;
        }
    }
    check::CompareOptions options;
    auto outcome = check::compareRows(reference.rows, ours.rows, options, "reference", "ours");
    if (!outcome.equal) {
        *diff = outcome.diff;
        return DiffKind::DIFFERENT;
    }
    return DiffKind::SAME;
}

ReferenceDb::ReferenceDb(const Scratch& dir, const std::vector<std::string>& setup) : shell_(referenceShellPath(), dir.path()), path_(dir.file("reference_db")) {
    auto run = shell_.run(path_, setup, 300);
    if (!run.problem.empty()) {
        throw std::runtime_error("reference setup failed: " + run.problem + "\n" + run.rawOutput);
    }
    for (size_t i = 0; i < run.results.size(); i++) {
        if (!run.results[i].ok) {
            throw std::runtime_error("reference setup failed: " + setup[i] + "\n" + run.results[i].errorMessage);
        }
    }
}

std::vector<std::optional<check::ResultTable>> ReferenceDb::run(const std::vector<std::string>& queries, double timeoutSeconds) const {
    std::vector<std::optional<check::ResultTable>> out(queries.size());
    // Each statement has a time limit and the buffer pool is bounded: a generated query can be huge. A
    // statement that kills the shell is lost and the rest go to a new process.
    for (size_t from = 0; from < queries.size();) {
        std::vector<std::string> statements{"CALL timeout=8000"};
        statements.insert(statements.end(), queries.begin() + from, queries.end());
        auto shellRun = shell_.run(path_, statements, timeoutSeconds, true, {"-d", "2048"});
        for (size_t i = 1; i < shellRun.results.size(); i++) {
            const auto& r = shellRun.results[i];
            if (!r.ok && (r.errorMessage.find("timeout") != std::string::npos || r.errorMessage.find("Interrupted") != std::string::npos ||
                             r.errorMessage.find("Buffer manager") != std::string::npos || r.errorMessage.find("Unable to allocate") != std::string::npos)) {
                continue; // Too big for the reference: not compared.
            }
            out[from + i - 1] = r;
        }
        const size_t answered = shellRun.results.empty() ? 0 : shellRun.results.size() - 1;
        from += answered + 1;
    }
    return out;
}

void ReferenceDb::write(const std::vector<std::string>& statements) const {
    auto run = shell_.run(path_, statements, 300);
    if (!run.problem.empty()) {
        throw std::runtime_error("reference write failed: " + run.problem);
    }
}

DiffRun::DiffRun(ReferenceDb& reference, Engine& ours, std::string archiveSuite, std::string context, int maxArchived)
    : reference_(reference), ours_(ours), suite_(std::move(archiveSuite)), context_(std::move(context)), maxArchived_(maxArchived) {}

bool DiffRun::mismatch(const std::string& query) {
    auto ref = referenceAnswers(reference_, {query}, 30);
    if (!ref[0]) {
        return false;
    }
    std::string diff;
    const auto kind = compareOutcome(*ref[0], runOurs(ours_, query), query, &diff);
    return kind == DiffKind::DIFFERENT || (kind == DiffKind::OURS_FAILED && !isResourceError(diff));
}

namespace {

// The arms of a statement with top-level UNIONs of one kind; empty when it has none. The generator writes no
// "UNION" inside a string or a subquery.
std::vector<std::string> unionArms(const std::string& q, bool& all) {
    std::vector<std::string> arms;
    static const std::regex separator(R"( UNION( ALL)? )");
    size_t from = 0;
    bool anyAll = false, anyDistinct = false;
    for (auto it = std::sregex_iterator(q.begin(), q.end(), separator); it != std::sregex_iterator(); ++it) {
        arms.push_back(q.substr(from, static_cast<size_t>(it->position()) - from));
        from = static_cast<size_t>(it->position() + it->length());
        ((*it)[1].matched ? anyAll : anyDistinct) = true;
    }
    if (arms.empty() || (anyAll && anyDistinct)) {
        return {};
    }
    arms.push_back(q.substr(from));
    all = anyAll;
    return arms;
}

// One row as a key for UNION's duplicates. The arms come rendered by their own types: 1 and 1.000000 are one value.
std::string rowKey(const check::Row& row) {
    std::string key;
    for (const auto& cell : row) {
        const auto text = check::render(cell);
        char* end = nullptr;
        const double number = std::strtod(text.c_str(), &end);
        if (!text.empty() && end == text.c_str() + text.size()) {
            char buffer[64];
            std::snprintf(buffer, sizeof(buffer), "%.6f", number);
            key += buffer;
        } else {
            key += text;
        }
        key += '\x1f';
    }
    return key;
}

} // namespace

std::vector<std::optional<check::ResultTable>> referenceAnswers(const ReferenceDb& reference, const std::vector<std::string>& queries, double timeoutSeconds) {
    auto out = reference.run(queries, timeoutSeconds);
    std::vector<std::string> arms;
    struct Combined {
        size_t query, first, count;
        bool all;
    };
    std::vector<Combined> combined;
    for (size_t i = 0; i < queries.size(); i++) {
        bool all = false;
        auto parts = unionArms(queries[i], all);
        if (!parts.empty() && out[i] && out[i]->ok) {
            combined.push_back({i, arms.size(), parts.size(), all});
            arms.insert(arms.end(), parts.begin(), parts.end());
        }
    }
    if (arms.empty()) {
        return out;
    }
    const auto answers = reference.run(arms, timeoutSeconds);
    for (const auto& c : combined) {
        check::ResultTable table = *out[c.query];
        table.rows.clear();
        std::set<std::string> seen;
        bool lost = false;
        for (size_t a = c.first; a < c.first + c.count; a++) {
            if (!answers[a] || !answers[a]->ok) {
                lost = true;
                break;
            }
            for (const auto& row : answers[a]->rows) {
                if (c.all || seen.insert(rowKey(row)).second) {
                    table.rows.push_back(row);
                }
            }
        }
        if (lost) {
            out[c.query].reset();
        } else {
            out[c.query] = std::move(table);
        }
    }
    return out;
}

const char* knownReferenceBug(const std::string& query) {
    // Each was checked by hand on the reference itself (handoff/tsuite.md). The first match names the bug, so the
    // broad R18 comes last. A query that matches is not looked at further: a blind spot, but the differences of the
    // run of 2026-11-03 were each looked at through their shrunk form first.
    static const std::vector<std::pair<std::regex, const char*>> bugs = {
        {std::regex(R"(\b(list_position|list_indexof|array_position|array_indexof)\()"), "R20 list position with a needle of another numeric type is 0"},
        {std::regex(R"(WHERE (\(|NOT )*coalesce\()"), "R21 WHERE coalesce(..) in a longer plan loses rows"},
        {std::regex(R"(\barray_extract\()"), "R22 array_extract of an empty string"},
        {std::regex(R"(WITH \[[^\]]*\] AS w\d+.*\b(sum|count|min|max|avg)\()"), "R23 constant list as a group key breaks the aggregate"},
        {std::regex(R"(\blist_has_all\()"), "R24 list_has_all filter after WITH DISTINCT passes wrong rows"},
        {std::regex(R"(\b(is_acyclic|is_trail)\()"), "R25 node property wrong after a WHERE on a named path"},
        {std::regex(R"(COUNT \{)"), "R17 COUNT subquery"},
        {std::regex(R"(\b(ANY|ALL|NONE|SINGLE)\(x\d+ IN )"), "D16 list quantifier over a NULL list (deliberate)"},
        {std::regex(R"(RETURN (w\d+) AS c0, (\1|\w+\(\1(, \1)?\)) AS c1\b)"), "R26 two columns over one aggregate of a WITH collapse rows"},
        {std::regex(R"(\bWITH .*\b(sum|count|min|max|avg)\(.*\) AS w\d+ WHERE )"), "R27 WHERE after an aggregating WITH pairs values from different rows"},
        {std::regex(R"(\b(substring|substr|lpad|rpad|array_slice|list_slice)\(|[\w\)\]]\[[^\[\]']*:[^\[\]']*\])"), "R18 three-argument function returns NULL on a filtered vector"},
    };
    for (const auto& [pattern, name] : bugs) {
        if (std::regex_search(query, pattern)) {
            return name;
        }
    }
    return nullptr;
}

void DiffRun::handle(const QPtr& tree, const std::string& text, const check::ResultTable& reference, const check::ResultTable& ours) {
    std::string diff;
    const auto kind = compareOutcome(reference, ours, text, &diff);
    if (kind == DiffKind::DIFFERENT || kind == DiffKind::OURS_FAILED) {
        // Set aside what is already explained, so that a failure of this suite is news.
        if (kind == DiffKind::OURS_FAILED && text.find("CASE") != std::string::npos && diff.find("Overflow error") != std::string::npos) {
            counts_.knownDefect++;
            return;
        }
        if (kind == DiffKind::DIFFERENT) {
            if (const char* bug = knownReferenceBug(text)) {
                counts_.knownReference++;
                counts_.perKnownBug[bug]++;
                // Kept, so that what was set aside can be read afterwards.
                archive(suite_ + "_set_aside", "context: " + context_ + "\nbug: " + bug + "\nquery: " + text + "\ndiff:\n" + diff + "\n");
                return;
            }
            if (!mismatch(text)) {
                counts_.unrepeatable++;
                return;
            }
        }
    }
    switch (kind) {
    case DiffKind::SAME:
        counts_.same++;
        return;
    case DiffKind::REFERENCE_FAILED:
        counts_.referenceFailed++;
        return;
    case DiffKind::BOTH_FAILED:
        counts_.bothFailed++;
        return;
    case DiffKind::OURS_FAILED:
        if (isResourceError(diff)) {
            counts_.resourceSkipped++;
            return;
        }
        counts_.oursFailed++;
        break;
    case DiffKind::DIFFERENT:
        counts_.different++;
        break;
    }
    if (static_cast<int>(failures_.size()) >= maxArchived_) {
        failures_.push_back(text);
        return;
    }
    // Shrink, then archive both forms.
    QNode copy = *tree;
    const std::string small = shrinkQuery(copy, [&](const std::string& t) { return mismatch(t); }, 200);
    std::string smallDiff;
    if (auto ref = referenceAnswers(reference_, {small}, 30); ref[0]) {
        compareOutcome(*ref[0], runOurs(ours_, small), small, &smallDiff);
    }
    const std::string report = "context: " + context_ + "\nquery: " + text + "\nshrunk: " + small + "\ndiff of the original:\n" + diff + "\ndiff of the shrunk:\n" + smallDiff + "\n";
    const auto path = archive(suite_, report);
    failures_.push_back(small);
    std::fprintf(stderr, "[%s] %s\n  shrunk: %s\n  %s\n  archived: %s\n", suite_.c_str(), kind == DiffKind::DIFFERENT ? "DIFFERENT" : "OURS FAILED", small.c_str(),
        smallDiff.substr(0, 300).c_str(), path.c_str());
}

void DiffRun::addQueries(CypherGenerator& gen, int64_t count) {
    constexpr int BATCH = 200;
    for (int64_t done = 0; done < count; done += BATCH) {
        std::vector<QPtr> trees;
        std::vector<std::string> texts;
        for (int i = 0; i < BATCH && done + i < count; i++) {
            trees.push_back(gen.query());
            texts.push_back(trees.back()->render());
        }
        auto ref = referenceAnswers(reference_, texts, 240);
        for (size_t i = 0; i < texts.size(); i++) {
            if (!ref[i]) {
                counts_.resourceSkipped++; // The reference died or ran out of time at this statement.
                continue;
            }
            // Leaves a trace in case the engine brings the process down.
            writeText(archiveDir() + "/" + suite_ + "_current_query.txt", texts[i]);
            handle(trees[i], texts[i], *ref[i], runOurs(ours_, texts[i]));
        }
    }
}

} // namespace creekdb::tsuite
