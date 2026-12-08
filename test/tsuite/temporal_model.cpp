#include "temporal_model.h"

#include <cstdio>

namespace creekdb::tsuite {

namespace {

std::string quote(const std::string& s) {
    return "\"" + s + "\"";
}

// 2020-01-01 is day 18262; INT64 times stay as they are.
constexpr int64_t EPOCH_DAY = 18262;

std::string civilDate(int64_t days) {
    // Howard Hinnant's days-to-civil.
    int64_t z = days + 719468;
    const int64_t era = (z >= 0 ? z : z - 146096) / 146097;
    const int64_t doe = z - era * 146097;
    const int64_t yoe = (doe - doe / 1460 + doe / 36524 - doe / 146096) / 365;
    int64_t y = yoe + era * 400;
    const int64_t doy = doe - (365 * yoe + yoe / 4 - yoe / 100);
    const int64_t mp = (5 * doy + 2) / 153;
    const int64_t d = doy - (153 * mp + 2) / 5 + 1;
    const int64_t m = mp + (mp < 10 ? 3 : -9);
    y += m <= 2;
    char buf[32];
    std::snprintf(buf, sizeof(buf), "%04d-%02d-%02d", static_cast<int>(y), static_cast<int>(m), static_cast<int>(d));
    return buf;
}

} // namespace

TemporalModel::TemporalModel(uint64_t seed, int persons, TimeKind kind, int64_t shift) : kind_(kind), shift_(shift) {
    std::mt19937_64 rng(seed);
    auto chance = [&](int percent) { return static_cast<int>(rng() % 100) < percent; };
    static const std::vector<std::string> words{"alpha", "beta", "Gamma", "delta", "n1", "x y", "ab;cd", "Zeta", "epsilon", "tail", "42", "mixed Case"};
    auto word = [&] { return words[rng() % words.size()]; };
    auto validity = [&]() {
        Validity v;
        v.from = shift_ + static_cast<int64_t>(rng() % 30);
        if (!chance(25)) {
            v.to = v.from + 1 + static_cast<int64_t>(rng() % 15);
        }
        return v;
    };
    auto date = [&] {
        char buf[16];
        std::snprintf(buf, sizeof(buf), "%04d-%02d-%02d", 1990 + static_cast<int>(rng() % 40), 1 + static_cast<int>(rng() % 12), 1 + static_cast<int>(rng() % 28));
        return std::string(buf);
    };
    const int cities = std::max(2, persons / 6), accounts = std::max(2, persons / 4);
    for (int i = 0; i < persons; i++) {
        ModelNode n;
        n.key = i;
        std::ostringstream os;
        os << i << "," << quote(word() + std::to_string(i % 5)) << ",";
        os << (chance(15) ? "" : std::to_string(rng() % 90)) << ",";
        if (!chance(15)) {
            os << static_cast<double>(static_cast<int64_t>(rng() % 2000) - 1000) / 8.0;
        }
        os << "," << (chance(50) ? "true" : "false") << "," << (chance(10) ? "" : date()) << ",";
        std::string list = "[";
        const int m = static_cast<int>(rng() % 4);
        for (int k = 0; k < m; k++) {
            list += (k ? "," : "") + std::to_string(rng() % 10);
        }
        os << quote(list + "]");
        n.fields = os.str();
        n.valid = validity();
        persons_.push_back(n);
    }
    // Accounts: a run of versions per key with gaps, none overlapping.
    for (int i = 0; i < accounts; i++) {
        int64_t at = shift_ + static_cast<int64_t>(rng() % 10);
        const int versions = 1 + static_cast<int>(rng() % 4);
        for (int v = 0; v < versions; v++) {
            ModelNode n;
            n.key = i;
            n.fields = std::to_string(i) + "," + std::to_string(rng() % 1000) + "," + quote(word());
            n.valid.from = at;
            const int64_t len = 1 + static_cast<int64_t>(rng() % 12);
            if (v + 1 < versions || chance(50)) {
                n.valid.to = at + len;
            }
            accounts_.push_back(n);
            at += len + (chance(30) ? static_cast<int64_t>(rng() % 5) : 0);
        }
    }
    for (int i = 0; i < cities; i++) {
        cities_.push_back(std::to_string(i) + "," + quote(word()) + "," + (chance(10) ? "" : std::to_string(rng() % 10000)) + "," +
                          std::to_string(static_cast<double>(rng() % 180) / 4.0));
    }
    auto person = [&] { return static_cast<int64_t>(rng() % persons); };
    // No pair twice: the reference undercounts cyclic patterns over parallel edges (R9).
    std::set<std::pair<int64_t, int64_t>> pairs;
    for (int i = 0; i < persons * 3; i++) {
        ModelRel r;
        do {
            r.src = person();
            r.dst = person();
        } while (!pairs.insert({r.src, r.dst}).second);
        std::ostringstream os;
        os << r.src << "," << r.dst << "," << 2000 + rng() % 25 << ",";
        if (!chance(10)) {
            os << static_cast<double>(rng() % 100) / 8.0;
        }
        os << "," << quote(chance(20) ? "" : word());
        r.fields = os.str();
        r.valid = validity();
        knows_.push_back(r);
    }
    for (int i = 0; i < persons; i++) {
        ModelRel r;
        r.src = i;
        r.dst = static_cast<int64_t>(rng() % cities);
        r.fields = std::to_string(r.src) + "," + std::to_string(r.dst) + "," + date();
        r.valid = validity();
        livesIn_.push_back(r);
        if (chance(50)) {
            visits_.push_back(std::to_string(i) + "," + std::to_string(rng() % cities) + "," + std::to_string(rng() % 50));
        }
    }
    // Owns: a rel period that meets at least one version of the account.
    for (int i = 0; i < persons; i++) {
        const auto& version = accounts_[rng() % accounts_.size()];
        ModelRel r;
        r.src = person();
        r.dst = version.key;
        r.fields = std::to_string(r.src) + "," + std::to_string(r.dst) + "," + std::to_string(rng() % 100);
        r.valid.from = version.valid.from + static_cast<int64_t>(rng() % 3) - 1;
        if (!chance(25)) {
            r.valid.to = version.valid.from + 1 + static_cast<int64_t>(rng() % 12);
        }
        owns_.push_back(r);
    }
    for (int i = 0; i < cities * 2; i++) {
        near_.push_back(std::to_string(rng() % cities) + "," + std::to_string(rng() % cities) + "," + std::to_string(static_cast<double>(rng() % 1000) / 2.0));
    }
    for (int i = 0; i < persons * 2; i++) {
        ModelEvent e;
        e.src = person();
        e.dst = person();
        e.amount = std::to_string(static_cast<double>(rng() % 10000) / 4.0);
        e.ts = shift_ + static_cast<int64_t>(rng() % 40);
        transfers_.push_back(e);
    }
    using G = GType;
    const G timeG = kind_ == TimeKind::INT64 ? G::INT : kind_ == TimeKind::TIMESTAMP ? G::TIMESTAMP : G::DATE;
    const std::vector<GenColumn> times{{"vf", timeG}, {"vt", timeG}};
    auto withTimes = [&](std::vector<GenColumn> c) {
        c.insert(c.end(), times.begin(), times.end());
        return c;
    };
    schema_.tables = {
        {"Person", false, {}, withTimes({{"id", G::INT}, {"name", G::STRING}, {"age", G::INT}, {"score", G::DOUBLE}, {"active", G::BOOL}, {"birth", G::DATE}, {"nums", G::LIST_INT}})},
        {"Account", false, {}, withTimes({{"acct", G::INT}, {"balance", G::INT}, {"tier", G::STRING}})},
        {"City", false, {}, {{"id", G::INT}, {"name", G::STRING}, {"pop", G::INT}, {"lat", G::DOUBLE}}},
        {"Knows", true, {{"Person", "Person"}}, withTimes({{"since", G::INT}, {"weight", G::DOUBLE}, {"note", G::STRING}})},
        {"LivesIn", true, {{"Person", "City"}}, withTimes({{"moved", G::DATE}})},
        {"Owns", true, {{"Person", "Account"}}, withTimes({{"share", G::INT}})},
        {"Visits", true, {{"Person", "City"}}, {{"times", G::INT}}},
        {"Near", true, {{"City", "City"}}, {{"km", G::DOUBLE}}},
        {"Transfer", true, {{"Person", "Person"}}, {{"amount", G::DOUBLE}, {"ts", timeG}}},
    };
}

std::string TemporalModel::timeTypeName() const {
    return kind_ == TimeKind::INT64 ? "INT64" : kind_ == TimeKind::TIMESTAMP ? "TIMESTAMP" : "DATE";
}

std::string TemporalModel::timeText(int64_t t) const {
    switch (kind_) {
    case TimeKind::INT64:
        return std::to_string(t);
    case TimeKind::DATE:
        return civilDate(EPOCH_DAY + t);
    case TimeKind::TIMESTAMP: {
        // One unit of model time is a minute.
        const int64_t minutes = t;
        const int64_t days = minutes >= 0 ? minutes / 1440 : -((-minutes + 1439) / 1440);
        const int64_t rest = minutes - days * 1440;
        char buf[16];
        std::snprintf(buf, sizeof(buf), "%02d:%02d:00", static_cast<int>(rest / 60), static_cast<int>(rest % 60));
        return civilDate(EPOCH_DAY + days) + " " + buf;
    }
    }
    return "";
}

std::string TemporalModel::timeLiteral(int64_t t) const {
    switch (kind_) {
    case TimeKind::INT64:
        return std::to_string(t);
    case TimeKind::DATE:
        return "DATE('" + timeText(t) + "')";
    case TimeKind::TIMESTAMP:
        return "TIMESTAMP('" + timeText(t) + "')";
    }
    return "";
}

void TemporalModel::writeRows(const std::string& path, const std::vector<ModelNode>& rows, const Validity*) const {
    std::ofstream out(path);
    for (const auto& r : rows) {
        out << r.fields << "," << timeText(r.valid.from) << "," << endText(r.valid.to) << "\n";
    }
}

void TemporalModel::writeRels(const std::string& path, const std::vector<ModelRel>& rows) const {
    std::ofstream out(path);
    for (const auto& r : rows) {
        out << r.fields << "," << timeText(r.valid.from) << "," << endText(r.valid.to) << "\n";
    }
}

std::vector<std::string> TemporalModel::ourStatements(const Scratch& dir) const {
    const auto T = timeTypeName();
    const std::string times = "vf " + T + ", vt " + T;
    std::vector<std::string> s = {
        "CREATE NODE TABLE Person(id INT64, name STRING, age INT64, score DOUBLE, active BOOLEAN, birth DATE, nums INT64[], " + times + ", PRIMARY KEY(id), VALID TIME (vf, vt))",
        "CREATE NODE TABLE Account(acct INT64, balance INT64, tier STRING, " + times + ", PRIMARY KEY(acct) WITHOUT OVERLAPS, VALID TIME (vf, vt))",
        "CREATE NODE TABLE City(id INT64, name STRING, pop INT64, lat DOUBLE, PRIMARY KEY(id))",
        "CREATE REL TABLE Knows(FROM Person TO Person, since INT64, weight DOUBLE, note STRING, " + times + ", VALID TIME (vf, vt))",
        "CREATE REL TABLE LivesIn(FROM Person TO City, moved DATE, " + times + ", VALID TIME (vf, vt))",
        "CREATE REL TABLE Owns(FROM Person TO Account, share INT64, " + times + ", VALID TIME (vf, vt))",
        "CREATE REL TABLE Visits(FROM Person TO City, times INT64)",
        "CREATE REL TABLE Near(FROM City TO City, km DOUBLE)",
        "CREATE REL TABLE Transfer(FROM Person TO Person, amount DOUBLE, ts " + T + ", EVENT TIME (ts))",
    };
    writeRows(dir.file("person.csv"), persons_, nullptr);
    writeRows(dir.file("account.csv"), accounts_, nullptr);
    {
        std::ofstream out(dir.file("city.csv"));
        for (const auto& c : cities_) {
            out << c << "\n";
        }
    }
    writeRels(dir.file("knows.csv"), knows_);
    writeRels(dir.file("lives.csv"), livesIn_);
    writeRels(dir.file("owns.csv"), owns_);
    {
        std::ofstream out(dir.file("visits.csv"));
        for (const auto& c : visits_) {
            out << c << "\n";
        }
    }
    {
        std::ofstream out(dir.file("near.csv"));
        for (const auto& c : near_) {
            out << c << "\n";
        }
    }
    {
        std::ofstream out(dir.file("transfer.csv"));
        for (const auto& e : transfers_) {
            out << e.src << "," << e.dst << "," << e.amount << "," << timeText(e.ts) << "\n";
        }
    }
    for (const auto& [table, file] : std::vector<std::pair<std::string, std::string>>{{"Person", "person.csv"}, {"Account", "account.csv"}, {"City", "city.csv"},
             {"Knows", "knows.csv"}, {"LivesIn", "lives.csv"}, {"Owns", "owns.csv"}, {"Visits", "visits.csv"}, {"Near", "near.csv"}, {"Transfer", "transfer.csv"}}) {
        s.push_back("COPY " + table + " FROM '" + dir.file(file) + "'");
    }
    return s;
}

std::vector<std::string> TemporalModel::snapshotStatements(const Scratch& dir, int64_t t) const {
    const auto T = timeTypeName();
    const std::string times = "vf " + T + ", vt " + T;
    std::vector<std::string> s = {
        "CREATE NODE TABLE Person(id INT64, name STRING, age INT64, score DOUBLE, active BOOLEAN, birth DATE, nums INT64[], " + times + ", PRIMARY KEY(id))",
        "CREATE NODE TABLE Account(acct INT64, balance INT64, tier STRING, " + times + ", PRIMARY KEY(acct))",
        "CREATE NODE TABLE City(id INT64, name STRING, pop INT64, lat DOUBLE, PRIMARY KEY(id))",
        "CREATE REL TABLE Knows(FROM Person TO Person, since INT64, weight DOUBLE, note STRING, " + times + ")",
        "CREATE REL TABLE LivesIn(FROM Person TO City, moved DATE, " + times + ")",
        "CREATE REL TABLE Owns(FROM Person TO Account, share INT64, " + times + ")",
        "CREATE REL TABLE Visits(FROM Person TO City, times INT64)",
        "CREATE REL TABLE Near(FROM City TO City, km DOUBLE)",
        "CREATE REL TABLE Transfer(FROM Person TO Person, amount DOUBLE, ts " + T + ")",
    };
    std::set<int64_t> livePersons, liveCity;
    std::map<int64_t, const ModelNode*> liveAccount;
    std::vector<ModelNode> personRows, accountRows;
    for (const auto& n : persons_) {
        if (n.valid.holds(t)) {
            personRows.push_back(n);
            livePersons.insert(n.key);
        }
    }
    for (const auto& n : accounts_) {
        if (n.valid.holds(t)) {
            accountRows.push_back(n);
            liveAccount[n.key] = &n;
        }
    }
    std::vector<ModelRel> knows, lives, owns;
    for (const auto& r : knows_) {
        if (r.valid.holds(t) && livePersons.count(r.src) && livePersons.count(r.dst)) {
            knows.push_back(r);
        }
    }
    for (const auto& r : livesIn_) {
        if (r.valid.holds(t) && livePersons.count(r.src)) {
            lives.push_back(r);
        }
    }
    for (const auto& r : owns_) {
        auto version = liveAccount.find(r.dst);
        if (r.valid.holds(t) && livePersons.count(r.src) && version != liveAccount.end()) {
            // SPEC_DECISIONS V3: the rel row of this version has its period cut to the version.
            ModelRel cut = r;
            const auto& v = version->second->valid;
            cut.valid.from = std::max(r.valid.from, v.from);
            cut.valid.to = !r.valid.to ? v.to : !v.to ? r.valid.to : std::optional<int64_t>(std::min(*r.valid.to, *v.to));
            owns.push_back(cut);
        }
    }
    const auto prefix = "t" + std::to_string(t) + "_";
    writeRows(dir.file(prefix + "person.csv"), personRows, nullptr);
    writeRows(dir.file(prefix + "account.csv"), accountRows, nullptr);
    writeRels(dir.file(prefix + "knows.csv"), knows);
    writeRels(dir.file(prefix + "lives.csv"), lives);
    writeRels(dir.file(prefix + "owns.csv"), owns);
    {
        std::ofstream out(dir.file(prefix + "city.csv"));
        for (const auto& c : cities_) {
            out << c << "\n";
        }
    }
    {
        std::ofstream out(dir.file(prefix + "visits.csv"));
        for (const auto& c : visits_) {
            if (livePersons.count(std::stoll(c.substr(0, c.find(','))))) {
                out << c << "\n";
            }
        }
    }
    {
        std::ofstream out(dir.file(prefix + "near.csv"));
        for (const auto& c : near_) {
            out << c << "\n";
        }
    }
    {
        std::ofstream out(dir.file(prefix + "transfer.csv"));
        for (const auto& e : transfers_) {
            if (livePersons.count(e.src) && livePersons.count(e.dst)) {
                out << e.src << "," << e.dst << "," << e.amount << "," << timeText(e.ts) << "\n";
            }
        }
    }
    auto copy = [&](const std::string& table, const std::string& file) {
        std::ifstream in(dir.file(prefix + file));
        std::string line;
        if (std::getline(in, line)) { // The reference refuses to sniff an empty file.
            s.push_back("COPY " + table + " FROM '" + dir.file(prefix + file) + "'");
        }
    };
    copy("Person", "person.csv");
    copy("Account", "account.csv");
    copy("City", "city.csv");
    copy("Knows", "knows.csv");
    copy("LivesIn", "lives.csv");
    copy("Owns", "owns.csv");
    copy("Visits", "visits.csv");
    copy("Near", "near.csv");
    copy("Transfer", "transfer.csv");
    return s;
}

std::vector<int64_t> TemporalModel::changePoints() const {
    std::set<int64_t> points;
    auto add = [&](const Validity& v) {
        points.insert(v.from);
        if (v.to) {
            points.insert(*v.to);
        }
    };
    for (const auto& n : persons_) {
        add(n.valid);
    }
    for (const auto& n : accounts_) {
        add(n.valid);
    }
    for (const auto& r : knows_) {
        add(r.valid);
    }
    for (const auto& r : livesIn_) {
        add(r.valid);
    }
    for (const auto& r : owns_) {
        add(r.valid);
    }
    return {points.begin(), points.end()};
}

std::string TemporalModel::describe() const {
    std::ostringstream os;
    os << persons_.size() << " persons, " << accounts_.size() << " account versions, " << knows_.size() << " knows, " << owns_.size() << " owns, " << transfers_.size() << " transfers";
    return os.str();
}

} // namespace creekdb::tsuite
