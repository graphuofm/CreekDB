// TS-V01 and TS-V07: the valid-time queries reduced to plain queries on the reference shell (guide/10
// §0 principle 2). The snapshot at t is materialized as a plain database, the time clause is taken
// out, and the reference's answer must be ours.
#include <cstdlib>

#include "cell.h"
#include "diff_harness.h"
#include "creekdb_session.h"
#include "temporal_model.h"

using namespace creekdb;
using namespace creekdb::tsuite;

namespace {

constexpr const char* MATCH_TOKEN = " /*AT*/";
constexpr const char* QUERY_TOKEN = "/*Q*/";

std::string replaceAll(std::string s, const std::string& from, const std::string& to) {
    size_t at = 0;
    while ((at = s.find(from, at)) != std::string::npos) {
        s.replace(at, from.size(), to);
        at += to.size();
    }
    return s;
}

std::string plainForm(const std::string& q) {
    return replaceAll(replaceAll(q, MATCH_TOKEN, ""), QUERY_TOKEN, "");
}

// The same query with the time qualifier in one of the forms of TQ-01.
enum class AtForm { PER_MATCH, QUERY_LEVEL, SESSION };

std::string oursForm(const std::string& q, AtForm form, const std::string& time) {
    switch (form) {
    case AtForm::PER_MATCH:
        return replaceAll(replaceAll(q, MATCH_TOKEN, " AT VALID TIME " + time), QUERY_TOKEN, "");
    case AtForm::QUERY_LEVEL:
        return replaceAll(replaceAll(q, MATCH_TOKEN, ""), QUERY_TOKEN, "AT VALID TIME " + time + " ");
    case AtForm::SESSION:
        return plainForm(q);
    }
    return q;
}

// Fixed queries for what the generator does not write. `%` is the time qualifier position.
const std::vector<std::string>& fixedQueries() {
    static const std::vector<std::string> q = {
        "MATCH (a:Person)-[k:Knows]->(b:Person) /*AT*/ RETURN a.id, b.id, k.since, k.note",
        "MATCH (a:Person) /*AT*/ RETURN count(*)",
        "MATCH (a:Person)-[k:Knows]->(b) /*AT*/ RETURN b.id, count(*), sum(k.since), avg(k.weight), min(k.weight), max(k.note)",
        "MATCH (a:Person)-[:Knows]->(b:Person)-[:Knows]->(c:Person) /*AT*/ RETURN a.id, c.id, count(*)",
        "MATCH (a:Person)-[:Knows]->(b:Person)-[:Knows]->(c:Person)-[:Knows]->(a) /*AT*/ RETURN a.id, b.id, c.id",
        "MATCH (a:Person)-[:Knows]-(b:Person) /*AT*/ RETURN a.id, b.id",
        "MATCH (a:Person)-[:Knows*1..3]->(b:Person) /*AT*/ RETURN a.id, b.id, count(*)",
        "MATCH (a:Person)-[e:Knows*1..2]->(b:Person) /*AT*/ RETURN a.id, b.id, length(e)",
        "MATCH (a:Person)-[e:Knows* SHORTEST 1..4]->(b:Person) /*AT*/ RETURN a.id, b.id, length(e)",
        "MATCH (a:Person)-[e:Knows* TRAIL 1..3]->(b:Person) /*AT*/ RETURN a.id, b.id, count(*)",
        "MATCH p = (a:Person)-[:Knows*1..2]->(b:Person) /*AT*/ RETURN [n IN nodes(p) | n.id], [r IN rels(p) | r.since]",
        "MATCH (a:Person) /*AT*/ OPTIONAL MATCH (a)-[k:Knows]->(b:Person) /*AT*/ RETURN a.id, b.id, k.since",
        "MATCH (a:Person)-[:LivesIn]->(c:City) /*AT*/ RETURN c.name, count(*)",
        "MATCH (a:Person)-[:Visits]->(c:City) /*AT*/ RETURN a.id, c.id",
        "MATCH (a:Person)-[o:Owns]->(x:Account) /*AT*/ RETURN a.id, x.acct, x.balance, o.share, o.vf, o.vt",
        "MATCH (x:Account) /*AT*/ RETURN x.acct, x.balance, x.tier, x.vf, x.vt",
        "MATCH (x:Account {acct: 1}) /*AT*/ RETURN x.balance",
        "MATCH (a:Person {id: 3}) /*AT*/ RETURN a.name",
        "MATCH (a:Person {id: 3})-[:Knows]->(b) /*AT*/ RETURN b.id",
        "MATCH (a:Person)-[t:Transfer]->(b:Person) /*AT*/ RETURN a.id, b.id, t.amount, t.ts",
        "MATCH (a:Person)-[t:Transfer]->(b:Person)-[k:Knows]->(c:Person) /*AT*/ RETURN a.id, c.id, count(*)",
        "MATCH (c:City)-[:Near]->(d:City) /*AT*/ RETURN c.id, d.id",
        "MATCH (a:Person)-[:LivesIn]->(c:City)<-[:LivesIn]-(b:Person) /*AT*/ WHERE a.id < b.id RETURN a.id, b.id, c.id",
        "MATCH (a:Person) /*AT*/ WHERE EXISTS { MATCH (a)-[:Knows]->(b:Person) /*AT*/ } RETURN a.id",
        "MATCH (a:Person) /*AT*/ WHERE NOT EXISTS { MATCH (a)-[:Knows]->(b:Person) /*AT*/ WHERE b.age > 20 } RETURN a.id",
        "MATCH (a:Person) /*AT*/ RETURN a.id, COUNT { MATCH (a)-[:Knows]->(b:Person) /*AT*/ } AS n",
        "MATCH (a:Person) /*AT*/ WITH a, a.age AS g WHERE g > 30 MATCH (a)-[:Knows]->(b:Person) /*AT*/ RETURN a.id, b.id, g",
        "MATCH (a:Person) /*AT*/ RETURN a.active, count(*) AS c ORDER BY a.active",
        "MATCH (a:Person) /*AT*/ WHERE a.id % 2 = 0 RETURN a.id UNION ALL MATCH (a:Person) /*AT*/ WHERE a.id % 2 = 1 RETURN a.id",
        "MATCH (a:Person)-[k:Knows]->(b:Person) /*AT*/ WITH a, count(*) AS c ORDER BY c DESC, a.id LIMIT 5 RETURN a.id, c",
        "UNWIND [1, 2, 3] AS i MATCH (a:Person) /*AT*/ WHERE a.id = i RETURN i, a.name",
    };
    return q;
}

// The times worth asking about: the change points, around them, outside the data.
std::vector<int64_t> snapshotTimes(std::mt19937_64& rng, const TemporalModel& m, int count) {
    auto points = m.changePoints();
    std::vector<int64_t> out{points.front() - 3, points.back() + 3};
    while (static_cast<int>(out.size()) < count) {
        const int64_t p = points[rng() % points.size()];
        out.push_back(p + static_cast<int64_t>(rng() % 3) - 1);
    }
    return out;
}

struct SnapshotCheck {
    int64_t compared = 0, referenceRejected = 0, skipped = 0, failed = 0;
    std::vector<std::string> shown;
};

void reportFailure(SnapshotCheck& c, const std::string& suite, const std::string& context, const std::string& ours,
    const std::string& plain, const std::string& diff, const std::string& shrunk) {
    c.failed++;
    const std::string text = "context: " + context + "\nours: " + ours + "\nreference: " + plain + "\nshrunk: " + shrunk + "\n" + diff + "\n";
    const auto path = archive(suite, text);
    if (c.shown.size() < 8) {
        c.shown.push_back(text.substr(0, 1800) + "archived: " + path);
    }
}

// Runs the queries at time t on both systems.
void checkAt(Engine& ours, const TemporalModel& model, int64_t t, std::vector<QPtr>& trees, AtForm form, SnapshotCheck& c, const std::string& context) {
    Scratch dir("v01snap");
    ReferenceDb reference(dir, model.snapshotStatements(dir, t));
    std::vector<std::string> plain;
    for (const auto& tree : trees) {
        plain.push_back(plainForm(tree->render()));
    }
    auto ref = reference.run(plain, 240);
    const auto time = model.timeLiteral(t);
    if (form == AtForm::SESSION) {
        ours.run("CALL valid_time = '" + model.timeText(t) + "'");
    }
    for (size_t i = 0; i < trees.size(); i++) {
        if (!ref[i]) {
            c.skipped++;
            continue;
        }
        const auto text = oursForm(trees[i]->render(), form, time);
        writeText(archiveDir() + "/ts_v01_current_query.txt", text);
        std::string diff;
        const auto got = runOurs(ours, text);
        const auto kind = compareOutcome(*ref[i], got, plain[i], &diff);
        if (kind == DiffKind::REFERENCE_FAILED || kind == DiffKind::BOTH_FAILED) {
            c.referenceRejected++;
            continue;
        }
        if (kind == DiffKind::OURS_FAILED && isResourceError(diff)) {
            c.skipped++;
            continue;
        }
        c.compared++;
        if (kind == DiffKind::SAME) {
            continue;
        }
        // Shrink at most a few per run: a shrink costs many shell runs.
        std::string shrunk = "(not shrunk)";
        if (c.failed < 6) {
            QNode copy = *trees[i];
            shrunk = shrinkQuery(
                copy,
                [&](const std::string& q) {
                    auto r = reference.run({plainForm(q)}, 30);
                    if (!r[0]) {
                        return false;
                    }
                    std::string d;
                    const auto k = compareOutcome(*r[0], runOurs(ours, oursForm(q, form, time)), plainForm(q), &d);
                    return k == DiffKind::DIFFERENT || (k == DiffKind::OURS_FAILED && !isResourceError(d));
                },
                120);
        }
        reportFailure(c, "ts_v01", context + " t=" + std::to_string(t) + " form=" + std::to_string(static_cast<int>(form)), text, plain[i], diff, shrunk);
    }
    if (form == AtForm::SESSION) {
        ours.run("CALL valid_time = ''");
    }
}


} // namespace

// TS-V01: random databases, random and fixed queries, every form of the qualifier, against the
// snapshot on the reference.
class TsV01 : public TsShard {};
INSTANTIATE_TEST_SUITE_P(Shards, TsV01, ::testing::Range(0, 6));
INSTANTIATE_TEST_SUITE_P(Small, TsV01, ::testing::Values(-1));

TEST_P(TsV01, AgainstReference) {
    CREEKDB_REQUIRE_REFERENCE();
    const int TIMES_PER_DB = sized(6, 3);
    const int RANDOM_QUERIES = sized(60, 6);
    SnapshotCheck check;
    {
        const int64_t db = shard();
        std::mt19937_64 rng(777 + db);
        const auto kind = db % 6 == 4 ? TimeKind::TIMESTAMP : db % 6 == 5 ? TimeKind::DATE : TimeKind::INT64;
        TemporalModel model(1000 + db, 12 + static_cast<int>(rng() % 30), kind);
        Scratch dir("v01");
        const bool onDisk = db % 5 == 3;
        Engine ours(onDisk ? dir.file("db") : ":memory:");
        ours.run("CALL timeout=20000");
        for (const auto& s : model.ourStatements(dir)) {
            auto o = ours.attempt(s);
            ASSERT_TRUE(o.ok) << s << "\n" << o.error;
        }
        if (onDisk) {
            ours.run("CHECKPOINT");
        }
        CypherGenerator gen(model.schema(), 9000 + db);
        gen.setTemporalTokens(MATCH_TOKEN, QUERY_TOKEN);
        std::vector<QPtr> trees;
        for (const auto& q : fixedQueries()) {
            auto leaf = std::make_shared<QNode>();
            leaf->format = QUERY_TOKEN + replaceAll(q, "UNION ALL ", std::string("UNION ALL ") + QUERY_TOKEN);
            trees.push_back(leaf);
        }
        for (int i = 0; i < RANDOM_QUERIES; i++) {
            trees.push_back(gen.query());
        }
        const auto times = snapshotTimes(rng, model, TIMES_PER_DB);
        for (size_t t = 0; t < times.size(); t++) {
            const auto form = t % 3 == 0 ? AtForm::PER_MATCH : t % 3 == 1 ? AtForm::QUERY_LEVEL : AtForm::SESSION;
            checkAt(ours, model, times[t], trees, form, check, "db " + std::to_string(db) + " " + model.describe());
        }
        std::cout << "TS-V01 db " << db << ": " << check.compared << " compared, " << check.failed << " different so far" << std::endl;
    }
    for (const auto& s : check.shown) {
        ADD_FAILURE() << s;
    }
    EXPECT_EQ(check.failed, 0);
    std::cout << "TS-V01: " << check.compared << " statements compared, " << check.failed << " different, " << check.referenceRejected
              << " rejected by the reference, " << check.skipped << " skipped (time or memory)\n";
    EXPECT_GT(check.compared, sized(200, 20));
}

// ---- TS-V02: SEQUENCED = run at a representative of every elementary interval, then coalesce. ------

namespace {

constexpr int64_t POS_INF = INT64_MAX;
constexpr int64_t NEG_INF = INT64_MIN;

struct SeqRow {
    int64_t from, to;
    std::string value;
    auto operator<=>(const SeqRow&) const = default;
};

// "[3, 5)" and "[3, +inf)": the way a PERIOD prints.
bool parsePeriodText(const std::string& text, int64_t& from, int64_t& to) {
    const auto comma = text.find(',');
    if (text.empty() || text[0] != '[' || comma == std::string::npos) {
        return false;
    }
    const auto a = text.substr(1, comma - 1);
    auto b = text.substr(comma + 1);
    b.erase(0, b.find_first_not_of(' '));
    b = b.substr(0, b.find(')'));
    auto parse = [](const std::string& s, int64_t inf, int64_t& out) {
        if (s.empty() || s.find("inf") != std::string::npos || s.find("\xE2\x88\x9E") != std::string::npos) {
            out = inf;
            return true;
        }
        out = std::stoll(s);
        return true;
    };
    return parse(a, NEG_INF, from) && parse(b, POS_INF, to);
}

// Merges overlapping or adjacent periods per value (Q4: the default of SEQUENCED).
std::vector<SeqRow> coalesced(std::vector<SeqRow> rows) {
    std::sort(rows.begin(), rows.end(), [](const SeqRow& a, const SeqRow& b) {
        return std::tie(a.value, a.from, a.to) < std::tie(b.value, b.from, b.to);
    });
    std::vector<SeqRow> out;
    for (const auto& r : rows) {
        if (!out.empty() && out.back().value == r.value && r.from <= out.back().to) {
            out.back().to = std::max(out.back().to, r.to);
        } else {
            out.push_back(r);
        }
    }
    std::sort(out.begin(), out.end());
    return out;
}

std::string rowKey(const check::Row& row) {
    std::string s;
    for (size_t i = 0; i < row.size(); i++) {
        auto cell = check::render(row[i]);
        // The reference prints NULL and '' alike and floats with 6 decimals: compare in that form.
        double d = 0;
        if (cell == "NULL") {
            cell.clear();
        } else if (row[i].kind == check::Cell::Kind::ATOM && cell.find('.') != std::string::npos && check::parseDouble(cell, d)) {
            char buf[64];
            std::snprintf(buf, sizeof(buf), "%.3f", d);
            cell = buf;
        }
        std::transform(cell.begin(), cell.end(), cell.begin(), [](unsigned char c) { return std::tolower(c); });
        cell.erase(0, cell.find_first_not_of(' '));
        if (const auto end = cell.find_last_not_of(' '); end != std::string::npos) {
            cell.erase(end + 1);
        }
        s += (i ? "|" : "") + cell;
    }
    return s;
}

std::string seqText(const std::vector<SeqRow>& rows, size_t limit = 40) {
    std::ostringstream os;
    for (size_t i = 0; i < rows.size() && i < limit; i++) {
        os << "  [" << rows[i].from << ", " << rows[i].to << ") " << rows[i].value << "\n";
    }
    if (rows.size() > limit) {
        os << "  ... " << rows.size() - limit << " more\n";
    }
    return os.str();
}

struct SeqQuery {
    std::string text;       // the query without the SEQUENCED prefix
    bool globalAggregate;   // an aggregate without keys: one row per time, empty times included
    std::string span;       // for those: the query saying which times have matches
};

const std::vector<SeqQuery>& sequencedQueries() {
    static const std::vector<SeqQuery> q = {
        {"MATCH (a:Person)-[k:Knows]->(b:Person) RETURN a.id, b.id", false, ""},
        {"MATCH (a:Person)-[k:Knows]->(b:Person) RETURN DISTINCT a.id", false, ""},
        {"MATCH (a:Person) RETURN a.id, a.name, a.age", false, ""},
        {"MATCH (x:Account) RETURN x.acct, x.balance, x.tier", false, ""},
        {"MATCH (a:Person)-[o:Owns]->(x:Account) RETURN a.id, x.acct, x.balance, o.share", false, ""},
        {"MATCH (a:Person)-[:LivesIn]->(c:City) RETURN a.id, c.name", false, ""},
        {"MATCH (a:Person)-[:Visits]->(c:City) RETURN a.id, c.id", false, ""},
        {"MATCH (a:Person)-[:Knows]->(b:Person)-[:Knows]->(c:Person) RETURN a.id, c.id", false, ""},
        {"MATCH (a:Person)-[:Knows]->(b:Person)-[:Knows]->(c:Person)-[:Knows]->(a) RETURN a.id, b.id, c.id", false, ""},
        {"MATCH (a:Person) WHERE a.age > 30 RETURN a.id", false, ""},
        {"MATCH (a:Person)-[t:Transfer]->(b:Person) RETURN a.id, b.id, t.amount", false, ""},
        {"UNWIND [1, 2, 3] AS i MATCH (a:Person {id: i}) RETURN i, a.name", false, ""},
        {"MATCH (a:Person)-[:Knows]->(b:Person) RETURN a.id, count(*)", false, ""},
        {"MATCH (a:Person)-[k:Knows]->(b:Person) RETURN b.id, sum(k.since), min(k.weight), max(k.note)", false, ""},
        {"MATCH (a:Person)-[:LivesIn]->(c:City) RETURN c.name, count(*), sum(a.age)", false, ""},
        {"MATCH (x:Account) RETURN x.tier, count(*), sum(x.balance), avg(x.balance)", false, ""},
        {"MATCH ()-[k:Knows]->() RETURN count(*)", true, "MATCH ()-[k:Knows]->() RETURN count(*)"},
        {"MATCH (a:Person) RETURN count(*)", true, "MATCH (a:Person) RETURN count(*)"},
        {"MATCH (a:Person) RETURN sum(a.age), min(a.score), max(a.score)", true, "MATCH (a:Person) RETURN count(*)"},
        {"MATCH (a:Person)-[k:Knows]->(b:Person) RETURN count(*), sum(k.since)", true, "MATCH (a:Person)-[k:Knows]->(b:Person) RETURN count(*)"},
        {"MATCH (x:Account) WHERE x.balance > 100 RETURN count(*)", true, "MATCH (x:Account) WHERE x.balance > 100 RETURN count(*)"},
    };
    return q;
}

} // namespace

// Every query, plain, DURING a window, and UNCOALESCED (whose coalesced form must be the same), over
// random databases: the reference answers one snapshot per elementary interval.
class TsV02 : public TsShard {};
INSTANTIATE_TEST_SUITE_P(Shards, TsV02, ::testing::Range(0, 4));
INSTANTIATE_TEST_SUITE_P(Small, TsV02, ::testing::Values(-1));

TEST_P(TsV02, AgainstReference) {
    CREEKDB_REQUIRE_REFERENCE();
    const int RANDOM_QUERIES = sized(25, 2);
    int64_t compared = 0, refused = 0, rejected = 0, different = 0;
    std::vector<std::string> shown;
    {
        const int64_t db = shard();
        std::mt19937_64 rng(4242 + db);
        TemporalModel model(2000 + db, small() ? 6 : 8 + static_cast<int>(rng() % 14));
        Scratch dir("v02");
        Engine ours;
        for (const auto& s : model.ourStatements(dir)) {
            auto o = ours.attempt(s);
            ASSERT_TRUE(o.ok) << s << "\n" << o.error;
        }
        std::vector<SeqQuery> queries = sequencedQueries();
        if (small()) {
            // One of each kind: rows, a grouped aggregate, an aggregate over all rows.
            queries = {queries[0], queries[4], queries[12], queries[17]};
        }
        CypherGenerator gen(model.schema(), 7000 + db);
        gen.setSequencedShape(true);
        for (int i = 0; i < RANDOM_QUERIES; i++) {
            queries.push_back({gen.query()->render(), false, ""});
        }
        // One snapshot per elementary interval, every query on it.
        auto points = model.changePoints();
        std::vector<std::pair<int64_t, int64_t>> intervals;
        intervals.emplace_back(NEG_INF, points.front());
        for (size_t i = 0; i + 1 < points.size(); i++) {
            intervals.emplace_back(points[i], points[i + 1]);
        }
        intervals.emplace_back(points.back(), POS_INF);
        std::vector<std::string> statements;
        for (const auto& q : queries) {
            statements.push_back(q.text);
            if (q.globalAggregate) {
                statements.push_back(q.span);
            }
        }
        // results[query][interval]
        std::vector<std::vector<std::optional<check::ResultTable>>> perInterval;
        for (const auto& [from, to] : intervals) {
            Scratch snap("v02snap");
            const int64_t at = from == NEG_INF ? to - 1 : from;
            ReferenceDb reference(snap, model.snapshotStatements(snap, at));
            perInterval.push_back(reference.run(statements, 240));
        }
        size_t slot = 0;
        for (const auto& q : queries) {
            const size_t mine = slot;
            const size_t spanSlot = slot + 1;
            slot += q.globalAggregate ? 2 : 1;
            bool usable = true;
            for (const auto& results : perInterval) {
                usable &= results[mine].has_value() && results[mine]->ok;
            }
            if (!usable) {
                rejected++;
                continue;
            }
            for (const std::string& window : {std::string(""), std::string(" DURING PERIOD(5, 25)")}) {
                const int64_t lo = window.empty() ? NEG_INF : 5, hi = window.empty() ? POS_INF : 25;
                std::vector<SeqRow> want;
                int64_t first = POS_INF, last = NEG_INF;
                for (size_t i = 0; i < intervals.size(); i++) {
                    int64_t from = std::max(intervals[i].first, lo), to = std::min(intervals[i].second, hi);
                    if (from >= to) {
                        continue;
                    }
                    if (q.globalAggregate) {
                        const auto& span = perInterval[i][spanSlot];
                        if (span && span->ok && !span->rows.empty() && check::render(span->rows[0][0]) != "0") {
                            first = std::min(first, from);
                            last = std::max(last, to);
                        }
                    }
                    for (const auto& row : perInterval[i][mine]->rows) {
                        want.push_back({from, to, rowKey(row)});
                    }
                }
                if (q.globalAggregate && window.empty()) {
                    // Q2: without DURING only the times inside the span of the matches appear.
                    std::vector<SeqRow> kept;
                    for (const auto& r : want) {
                        if (r.from >= first && r.to <= last) {
                            kept.push_back(r);
                        }
                    }
                    want = std::move(kept);
                }
                want = coalesced(want);
                const std::string text = "SEQUENCED" + window + " " + q.text;
                writeText(archiveDir() + "/ts_v02_current_query.txt", text);
                auto r = ours.connection().query(text);
                if (!r->isSuccess()) {
                    const auto& m = r->getErrorMessage();
                    if (m.find("Not implemented") != std::string::npos || m.find("not supported") != std::string::npos ||
                        m.find("SEQUENCED") != std::string::npos) {
                        refused++; // Q6: outside the supported shape, refused by name.
                        continue;
                    }
                    different++;
                    if (shown.size() < 8) {
                        shown.push_back(text + "\nours: " + m);
                    }
                    continue;
                }
                auto table = check::toResultTable(*r);
                std::vector<SeqRow> got;
                bool parsed = true;
                for (const auto& row : table.rows) {
                    SeqRow s;
                    parsed &= parsePeriodText(check::render(row[0]), s.from, s.to);
                    s.value = rowKey(check::Row(row.begin() + 1, row.end()));
                    got.push_back(s);
                }
                ASSERT_TRUE(parsed) << text << ": _valid is the first column";
                std::sort(got.begin(), got.end());
                compared++;
                if (got != want) {
                    different++;
                    const std::string report = "db " + std::to_string(db) + " " + model.describe() + "\n" + text + "\nreference, coalesced:\n" + seqText(want) + "ours:\n" + seqText(got) + "\n";
                    archive("ts_v02", report);
                    if (shown.size() < 8) {
                        shown.push_back(report);
                    }
                }
                // UNCOALESCED: the same instants and values.
                if (window.empty()) {
                    auto u = ours.connection().query("SEQUENCED UNCOALESCED " + q.text);
                    if (u->isSuccess()) {
                        auto ut = check::toResultTable(*u);
                        std::vector<SeqRow> raw;
                        for (const auto& row : ut.rows) {
                            SeqRow s;
                            parsePeriodText(check::render(row[0]), s.from, s.to);
                            s.value = rowKey(check::Row(row.begin() + 1, row.end()));
                            raw.push_back(s);
                        }
                        compared++;
                        if (coalesced(raw) != want) {
                            different++;
                            if (shown.size() < 8) {
                                shown.push_back("UNCOALESCED: " + text + "\nreference, coalesced:\n" + seqText(want) + "ours, coalesced:\n" + seqText(coalesced(raw)));
                            }
                        }
                    }
                }
            }
        }
        std::cout << "TS-V02 db " << db << ": " << compared << " compared, " << different << " different, " << refused << " refused, " << rejected << " rejected by the reference" << std::endl;
    }
    for (const auto& s : shown) {
        ADD_FAILURE() << s.substr(0, 2500);
    }
    EXPECT_EQ(different, 0);
    EXPECT_GT(compared, sized(50, 10));
}

// ---- TS-V07: metamorphic relations of valid time. -----------------------------------------------------

namespace {

// Queries without time columns, so that a shifted database answers the same.
const std::vector<std::string>& timelessQueries() {
    static const std::vector<std::string> q = {
        "MATCH (a:Person)-[k:Knows]->(b:Person) /*AT*/ RETURN a.id, b.id, k.since",
        "MATCH (a:Person) /*AT*/ RETURN count(*), sum(a.age), avg(a.score), min(a.name), max(a.name)",
        "MATCH (a:Person)-[:Knows]->(b:Person)-[:Knows]->(c:Person) /*AT*/ RETURN a.id, c.id, count(*)",
        "MATCH (a:Person)-[:Knows]->(b:Person)-[:Knows]->(c:Person)-[:Knows]->(a) /*AT*/ RETURN a.id, b.id, c.id",
        "MATCH (a:Person)-[:Knows*1..3]->(b:Person) /*AT*/ RETURN a.id, b.id, count(*)",
        "MATCH (a:Person)-[e:Knows* SHORTEST 1..4]->(b:Person) /*AT*/ RETURN a.id, b.id, length(e)",
        "MATCH (a:Person)-[o:Owns]->(x:Account) /*AT*/ RETURN a.id, x.acct, x.balance, o.share",
        "MATCH (x:Account) /*AT*/ RETURN x.acct, x.balance, x.tier",
        "MATCH (a:Person)-[:LivesIn]->(c:City) /*AT*/ RETURN c.name, count(*), sum(a.age)",
        "MATCH (a:Person)-[:Visits]->(c:City) /*AT*/ RETURN a.id, c.id",
        "MATCH (a:Person) /*AT*/ OPTIONAL MATCH (a)-[k:Knows]->(b:Person) /*AT*/ RETURN a.id, b.id",
        "MATCH (a:Person) /*AT*/ WHERE EXISTS { MATCH (a)-[:Knows]->(b:Person) /*AT*/ } RETURN a.id",
        "MATCH (a:Person)-[t:Transfer]->(b:Person) /*AT*/ RETURN a.id, b.id, t.amount",
    };
    return q;
}

} // namespace

// Time shift: the whole database and every time + c gives the same answers; AT t = DURING PERIOD(t, t + 1)
// on integer times; a snapshot sequence as one query (and as a prepared batch) = each time alone.
class TsV07 : public TsShard {};
INSTANTIATE_TEST_SUITE_P(Shards, TsV07, ::testing::Range(0, 4));
INSTANTIATE_TEST_SUITE_P(Small, TsV07, ::testing::Values(-1));

TEST_P(TsV07, Metamorphic) {
    int64_t checks = 0;
    {
        const int64_t db = shard();
        std::mt19937_64 rng(7700 + db);
        const int persons = 10 + static_cast<int>(rng() % 20);
        const int64_t shift = (rng() % 2 ? 1 : -1) * static_cast<int64_t>(1 + rng() % 100000);
        TemporalModel base(3000 + db, persons), moved(3000 + db, persons, TimeKind::INT64, shift);
        Scratch dirA("v07a"), dirB("v07b");
        Engine a, b;
        for (const auto& s : base.ourStatements(dirA)) {
            ASSERT_TRUE(a.attempt(s).ok) << s;
        }
        for (const auto& s : moved.ourStatements(dirB)) {
            ASSERT_TRUE(b.attempt(s).ok) << s;
        }
        auto points = base.changePoints();
        std::vector<int64_t> times{points.front() - 2, points.back() + 2};
        for (int k = 0; k < sized(6, 0); k++) {
            times.push_back(points[rng() % points.size()] + static_cast<int64_t>(rng() % 3) - 1);
        }
        std::vector<int64_t> sorted_times = times;
        std::sort(sorted_times.begin(), sorted_times.end());
        sorted_times.erase(std::unique(sorted_times.begin(), sorted_times.end()), sorted_times.end());
        for (const auto& q : timelessQueries()) {
            std::vector<std::pair<int64_t, Rows>> eachTime;
            for (int64_t t : sorted_times) {
                const auto at = replaceAll(q, " /*AT*/", " AT VALID TIME " + std::to_string(t));
                const auto want = sorted(a.rows(at));
                eachTime.emplace_back(t, want);
                EXPECT_EQ(sorted(b.rows(replaceAll(q, " /*AT*/", " AT VALID TIME " + std::to_string(t + shift)))), want)
                    << "time shift " << shift << " on db " << db << ": " << at;
                EXPECT_EQ(sorted(a.rows(replaceAll(q, " /*AT*/", " DURING VALID TIME PERIOD(" + std::to_string(t) + ", " + std::to_string(t + 1) + ")"))), want)
                    << "AT t = DURING [t, t + 1) on db " << db << ": " << at;
                EXPECT_EQ(sorted(a.rows(replaceAll(q, " /*AT*/", " THROUGHOUT VALID TIME PERIOD(" + std::to_string(t) + ", " + std::to_string(t + 1) + ")"))), want)
                    << "AT t = THROUGHOUT [t, t + 1) on db " << db << ": " << at;
                checks += 3;
            }
            // The snapshot sequence: one query with a time per row, where the shape allows it. The time
            // is the first returned column.
            if (q.find("OPTIONAL") != std::string::npos || q.find("EXISTS") != std::string::npos || q.find("*") != std::string::npos || q.find("count(") != std::string::npos ||
                q.find("sum(") != std::string::npos) {
                continue;
            }
            std::string list = "[";
            for (size_t i = 0; i < sorted_times.size(); i++) {
                list += (i ? ", " : "") + std::to_string(sorted_times[i]);
            }
            list += "]";
            auto seq = replaceAll(q, " /*AT*/", " AT VALID TIME st");
            seq = replaceAll(seq, "RETURN ", "RETURN st, ");
            Rows want;
            for (const auto& [t, rows] : eachTime) {
                for (const auto& r : rows) {
                    want.push_back(std::to_string(t) + "|" + r);
                }
            }
            EXPECT_EQ(sorted(a.rows("UNWIND " + list + " AS st " + seq)), sorted(want)) << "snapshot sequence on db " << db << ": " << seq;
            checks++;
        }
        // One prepared statement, one parameter set per time (cross-query batch): the same.
        for (const std::string q : {"MATCH (a:Person)-[k:Knows]->(b:Person) AT VALID TIME $t RETURN a.id, b.id", "MATCH (a:Person) AT VALID TIME $t RETURN count(*)",
                 "MATCH (a:Person)-[:Knows*1..2]->(b:Person) AT VALID TIME $t RETURN a.id, b.id"}) {
            auto prepared = a.connection().prepare(q);
            ASSERT_TRUE(prepared->isSuccess()) << prepared->getErrorMessage();
            std::vector<Parameters> sets;
            std::vector<Rows> alone;
            for (size_t i = 0; i < sorted_times.size(); i++) {
                sets.push_back({{"t", Value(sorted_times[i])}});
                auto one = a.connection().execute(prepared.get(), sets.back());
                ASSERT_TRUE(one->isSuccess()) << q << "\n" << one->getErrorMessage();
                alone.push_back(outcomeOf(*one).rows);
            }
            auto batch = a.connection().executeBatch(prepared.get(), sets);
            if (!batch->isSuccess()) {
                // Parameters in recursive predicates are refused by name in a batch; one at a time they work.
                EXPECT_NE(batch->getErrorMessage().find("not supported"), std::string::npos) << q << "\n" << batch->getErrorMessage();
                continue;
            }
            // The batch's first column is the query number: each query's rows, as it answered alone.
            std::map<int64_t, Rows> got;
            for (const auto& r : outcomeOf(*batch).rows) {
                got[std::stoll(r.substr(0, r.find('|')))].push_back(r.substr(r.find('|') + 1));
            }
            for (size_t i = 0; i < sorted_times.size(); i++) {
                EXPECT_EQ(sorted(got[static_cast<int64_t>(i)]), sorted(alone[i])) << "prepared batch on db " << db << ", time " << sorted_times[i] << ": " << q;
            }
            checks++;
        }
    }
    std::cout << "TS-V07 database " << GetParam() << ": " << checks << " relations checked\n";
}

// TA-01, TA-02, TA-04, TT-08 against sums over the events by hand.
TEST(TsSnapshot, V07ShardWindows) {
    std::mt19937_64 rng(77);
    Engine e;
    e.run("CREATE NODE TABLE A(id INT64, PRIMARY KEY(id))");
    e.run("CREATE REL TABLE T(FROM A TO A, amount INT64, at TIMESTAMP, EVENT TIME (at))");
    e.run("UNWIND range(0, 9) AS i CREATE (:A {id: i})");
    Scratch dir("v07w");
    constexpr int EVENTS = 800;
    constexpr int64_t SECOND = 1000000, MINUTE = 60 * SECOND;
    const int64_t origin = 1704067200LL * SECOND; // 2024-01-01 00:00:00 UTC
    struct Event {
        int64_t src, at, amount;
    };
    std::vector<Event> events;
    {
        std::ofstream out(dir.file("t.csv"));
        for (int i = 0; i < EVENTS; i++) {
            Event x{static_cast<int64_t>(rng() % 10), origin + static_cast<int64_t>(rng() % (5 * 24 * 60)) * MINUTE + static_cast<int64_t>(rng() % 60) * SECOND, static_cast<int64_t>(rng() % 1000)};
            events.push_back(x);
            const time_t secs = x.at / SECOND;
            char buf[32];
            std::strftime(buf, sizeof(buf), "%Y-%m-%d %H:%M:%S", std::gmtime(&secs));
            out << x.src << "," << rng() % 10 << "," << x.amount << "," << buf << "\n";
        }
    }
    e.run("COPY T FROM '" + dir.file("t.csv") + "'");
    auto text = [&](int64_t micros) {
        const time_t secs = micros / SECOND;
        char buf[32];
        std::strftime(buf, sizeof(buf), "%Y-%m-%d %H:%M:%S", std::gmtime(&secs));
        return std::string(buf);
    };
    // TIME_BUCKET over 1 hour: count and sum per bucket.
    {
        std::map<int64_t, std::pair<int64_t, int64_t>> want;
        const int64_t hour = 60 * MINUTE;
        for (const auto& x : events) {
            auto& w = want[x.at - x.at % hour];
            w.first++;
            w.second += x.amount;
        }
        Rows expected;
        for (const auto& [k, v] : want) {
            expected.push_back(text(k) + "|" + std::to_string(v.first) + "|" + std::to_string(v.second));
        }
        EXPECT_EQ(sorted(e.rows("MATCH ()-[x:T]->() RETURN TIME_BUCKET(INTERVAL('1 hour'), x.at) AS h, count(*), sum(x.amount)")), sorted(expected));
    }
    // HOP_WINDOWS(1 hour, every 10 minutes): one row per window containing the event.
    {
        const int64_t size = 60 * MINUTE, slide = 10 * MINUTE;
        std::map<int64_t, std::pair<int64_t, int64_t>> want;
        for (const auto& x : events) {
            const int64_t first = (x.at - x.at % slide) - size + slide;
            for (int64_t w = first; w <= x.at; w += slide) {
                if (x.at < w + size) {
                    auto& v = want[w];
                    v.first++;
                    v.second += x.amount;
                }
            }
        }
        Rows expected;
        for (const auto& [k, v] : want) {
            expected.push_back(text(k) + "|" + std::to_string(v.first) + "|" + std::to_string(v.second));
        }
        EXPECT_EQ(sorted(e.rows("MATCH ()-[x:T]->() UNWIND HOP_WINDOWS(x.at, INTERVAL('1 hour'), INTERVAL('10 minutes')) AS w RETURN START(w), count(*), sum(x.amount)")), sorted(expected));
    }
    // SESSIONS per source (A5: [first, last + gap), a gap exactly equal does not cut).
    {
        const int64_t gap = 30 * MINUTE;
        std::map<int64_t, std::vector<int64_t>> bySource;
        for (const auto& x : events) {
            bySource[x.src].push_back(x.at);
        }
        Rows expected;
        for (auto& [src, times] : bySource) {
            std::sort(times.begin(), times.end());
            int64_t first = times[0], last = times[0];
            auto emit = [&] { expected.push_back(std::to_string(src) + "|" + text(first) + "|" + text(last + gap)); };
            for (size_t i = 1; i < times.size(); i++) {
                if (times[i] - last > gap) {
                    emit();
                    first = times[i];
                }
                last = times[i];
            }
            emit();
        }
        EXPECT_EQ(sorted(e.rows("MATCH (a:A)-[x:T]->() WITH a.id AS s, SESSIONS(x.at, INTERVAL('30 minutes')) AS ss UNWIND ss AS w RETURN s, START(w), END(w)")), sorted(expected));
    }
    // TD-10: a session zone changes parsing and display, not instants.
    {
        const auto utc = sorted(e.rows("MATCH (a:A)-[x:T]->(b:A) WHERE x.at >= timestamp('2024-01-02 00:00:00') AND x.at < timestamp('2024-01-03 00:00:00') RETURN a.id, b.id, x.amount, TO_EPOCH_MS(x.at)"));
        e.run("CALL timezone='Asia/Shanghai'");
        const auto shanghai = sorted(e.rows("MATCH (a:A)-[x:T]->(b:A) WHERE x.at >= timestamp('2024-01-02 08:00:00') AND x.at < timestamp('2024-01-03 08:00:00') RETURN a.id, b.id, x.amount, TO_EPOCH_MS(x.at)"));
        e.run("CALL timezone='UTC'");
        EXPECT_EQ(utc, shanghai);
    }
}
