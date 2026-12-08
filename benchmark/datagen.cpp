// datagen: deterministic synthetic social graph (TS-D01, benchmark data).
//
//   datagen --out DIR [--persons N] [--degree D] [--skew S] [--seed X]
//
// Writes CSV files with headers plus schema.cypher / copy.cypher (paths as ${DATASET_DIR}, filled
// in by the loaders) and schema_temporal.cypher (the same with EVENT TIME on Transfer, guide/10
// TD-01). The same arguments give byte-identical files: every table has its own random stream
// (xoshiro256** seeded by splitmix64 from the seed and the table), no library distributions, no
// locale-dependent formatting.
//
// Schema (sizes for N persons, D = average out-degree of Knows):
//   Person(id, firstName, lastName, gender, birthday DATE, creationDate TIMESTAMP, age, score)  N
//   City(id, name, country, population)                                                        N/1000 + 10
//   Post(id, creationDate TIMESTAMP, length, language)                                         2N
//   Knows(Person->Person, since TIMESTAMP, weight DOUBLE)                                       D*N
//   LivesIn(Person->City)                                                                      N
//   HasCreator(Post->Person)                                                                   2N
//   Likes(Person->Post, creationDate TIMESTAMP)                                                5N
//   Transfer(Person->Person, amount DOUBLE, ts TIMESTAMP)                                      4N
// Endpoints of Knows, Likes and Transfer are drawn from a Zipf distribution with exponent S over a
// fixed random permutation of the vertices (S = 0: uniform), so the degree skew is controllable.
#include <algorithm>
#include <charconv>
#include <cmath>
#include <cstdint>
#include <cstdio>
#include <cstring>
#include <filesystem>
#include <iostream>
#include <string>
#include <thread>
#include <vector>

namespace {

uint64_t splitmix64(uint64_t& x) {
    uint64_t z = (x += 0x9e3779b97f4a7c15ULL);
    z = (z ^ (z >> 30)) * 0xbf58476d1ce4e5b9ULL;
    z = (z ^ (z >> 27)) * 0x94d049bb133111ebULL;
    return z ^ (z >> 31);
}

class Rng {
public:
    Rng(uint64_t seed, uint64_t stream) {
        uint64_t x = seed * 0x9e3779b97f4a7c15ULL + stream * 0xda942042e4dd58b5ULL + 1;
        for (auto& v : s_) {
            v = splitmix64(x);
        }
    }
    uint64_t next() {
        const uint64_t result = rotl(s_[1] * 5, 7) * 9;
        const uint64_t t = s_[1] << 17;
        s_[2] ^= s_[0];
        s_[3] ^= s_[1];
        s_[1] ^= s_[2];
        s_[0] ^= s_[3];
        s_[2] ^= t;
        s_[3] = rotl(s_[3], 45);
        return result;
    }
    // Uniform in [0, n) (Lemire's multiply-shift; the tiny bias is irrelevant here).
    uint64_t below(uint64_t n) { return static_cast<uint64_t>((static_cast<unsigned __int128>(next()) * n) >> 64); }
    // Uniform in [0, 1) with 53 bits.
    double unit() { return static_cast<double>(next() >> 11) * 0x1.0p-53; }

private:
    static uint64_t rotl(uint64_t x, int k) { return (x << k) | (x >> (64 - k)); }
    uint64_t s_[4];
};

// Zipf over [0, n) by inverse CDF on a table, with ranks mapped through a permutation so that the
// high-degree vertices are spread over the id range.
class Zipf {
public:
    Zipf(uint64_t n, double s, uint64_t seed) : n_(n), uniform_(s <= 0) {
        if (uniform_) {
            return;
        }
        cdf_.resize(n);
        double sum = 0;
        for (uint64_t i = 0; i < n; i++) {
            sum += 1.0 / std::pow(static_cast<double>(i + 1), s);
            cdf_[i] = sum;
        }
        for (auto& c : cdf_) {
            c /= sum;
        }
        perm_.resize(n);
        for (uint64_t i = 0; i < n; i++) {
            perm_[i] = i;
        }
        Rng r(seed, 999);
        for (uint64_t i = n; i > 1; i--) {
            std::swap(perm_[i - 1], perm_[r.below(i)]);
        }
    }
    uint64_t sample(Rng& r) const {
        if (uniform_) {
            return r.below(n_);
        }
        double u = r.unit();
        auto it = std::lower_bound(cdf_.begin(), cdf_.end(), u);
        uint64_t rank = std::min<uint64_t>(static_cast<uint64_t>(it - cdf_.begin()), n_ - 1);
        return perm_[rank];
    }

private:
    uint64_t n_;
    bool uniform_;
    std::vector<double> cdf_;
    std::vector<uint64_t> perm_;
};

// Buffered CSV writer with locale-free number formatting.
class Writer {
public:
    explicit Writer(const std::string& path) : f_(std::fopen(path.c_str(), "wb")) {
        if (!f_) {
            std::cerr << "cannot write " << path << "\n";
            std::exit(1);
        }
        buf_.reserve(1 << 22);
    }
    ~Writer() {
        flush();
        std::fclose(f_);
    }
    Writer& s(std::string_view v) {
        buf_.append(v);
        return *this;
    }
    Writer& c(char ch) {
        buf_.push_back(ch);
        return *this;
    }
    Writer& i(int64_t v) {
        char tmp[24];
        auto [p, ec] = std::to_chars(tmp, tmp + sizeof(tmp), v);
        buf_.append(tmp, p);
        return *this;
    }
    // Fixed-point with `digits` decimals, computed in integers (no rounding-mode surprises).
    Writer& fixed(double v, int digits) {
        int64_t scale = 1;
        for (int k = 0; k < digits; k++) {
            scale *= 10;
        }
        int64_t x = static_cast<int64_t>(std::llround(v * static_cast<double>(scale)));
        if (x < 0) {
            c('-');
            x = -x;
        }
        i(x / scale);
        if (digits > 0) {
            c('.');
            std::string frac = std::to_string(x % scale);
            buf_.append(static_cast<size_t>(digits) - frac.size(), '0');
            buf_.append(frac);
        }
        return *this;
    }
    Writer& date(int64_t days) {
        // days since 1970-01-01 -> YYYY-MM-DD (civil_from_days)
        int64_t z = days + 719468;
        const int64_t era = (z >= 0 ? z : z - 146096) / 146097;
        const uint64_t doe = static_cast<uint64_t>(z - era * 146097);
        const uint64_t yoe = (doe - doe / 1460 + doe / 36524 - doe / 146096) / 365;
        int64_t y = static_cast<int64_t>(yoe) + era * 400;
        const uint64_t doy = doe - (365 * yoe + yoe / 4 - yoe / 100);
        const uint64_t mp = (5 * doy + 2) / 153;
        const uint64_t d = doy - (153 * mp + 2) / 5 + 1;
        const uint64_t m = mp < 10 ? mp + 3 : mp - 9;
        y += m <= 2;
        pad(y, 4).c('-').pad(static_cast<int64_t>(m), 2).c('-').pad(static_cast<int64_t>(d), 2);
        return *this;
    }
    Writer& timestamp(int64_t seconds) {
        int64_t days = seconds / 86400, rem = seconds % 86400;
        date(days).c(' ').pad(rem / 3600, 2).c(':').pad(rem / 60 % 60, 2).c(':').pad(rem % 60, 2);
        return *this;
    }
    Writer& nl() {
        buf_.push_back('\n');
        if (buf_.size() > (1 << 22) - 4096) {
            flush();
        }
        return *this;
    }

private:
    Writer& pad(int64_t v, int width) {
        std::string t = std::to_string(v);
        if (static_cast<int>(t.size()) < width) {
            buf_.append(static_cast<size_t>(width) - t.size(), '0');
        }
        buf_.append(t);
        return *this;
    }
    void flush() {
        std::fwrite(buf_.data(), 1, buf_.size(), f_);
        buf_.clear();
    }
    FILE* f_;
    std::string buf_;
};

const char* FIRST[] = {"Ada", "Ben", "Chen", "Dana", "Eli", "Fatima", "Gus", "Hana", "Ivan", "Jia",
    "Kofi", "Lena", "Mateo", "Nia", "Omar", "Priya", "Quinn", "Rosa", "Sven", "Tara", "Umar", "Vera",
    "Wei", "Xena", "Yusuf", "Zoe", "Arjun", "Bea", "Carlos", "Dmitri", "Emma", "Farid"};
const char* LAST[] = {"Smith", "Wang", "Garcia", "Kim", "Okafor", "Novak", "Silva", "Ito", "Muller",
    "Rossi", "Khan", "Dubois", "Larsen", "Costa", "Nguyen", "Cohen"};
const char* LANG[] = {"en", "zh", "es", "de", "fr", "ja", "pt", "hi"};
const char* COUNTRY[] = {"Canada", "China", "Germany", "Brazil", "India", "Japan", "Kenya", "Peru"};

constexpr int64_t T0 = 1262304000; // 2010-01-01 00:00:00 UTC, seconds
constexpr int64_t SPAN = 12 * 365 * 86400LL;

struct Config {
    std::string out;
    int64_t persons = 10000;
    double degree = 10;
    double skew = 0.8;
    uint64_t seed = 42;
};

} // namespace

int main(int argc, char** argv) {
    Config cfg;
    for (int a = 1; a < argc; a++) {
        std::string k = argv[a];
        auto v = [&]() -> std::string {
            if (a + 1 >= argc) {
                std::cerr << "missing value for " << k << "\n";
                std::exit(2);
            }
            return argv[++a];
        };
        if (k == "--out") {
            cfg.out = v();
        } else if (k == "--persons") {
            cfg.persons = std::stoll(v());
        } else if (k == "--degree") {
            cfg.degree = std::stod(v());
        } else if (k == "--skew") {
            cfg.skew = std::stod(v());
        } else if (k == "--seed") {
            cfg.seed = std::stoull(v());
        } else {
            std::cerr << "usage: datagen --out DIR [--persons N] [--degree D] [--skew S] [--seed X]\n";
            return 2;
        }
    }
    if (cfg.out.empty() || cfg.persons < 1) {
        std::cerr << "usage: datagen --out DIR [--persons N] [--degree D] [--skew S] [--seed X]\n";
        return 2;
    }
    std::filesystem::create_directories(cfg.out);
    const int64_t N = cfg.persons;
    const int64_t cities = N / 1000 + 10;
    const int64_t posts = 2 * N;
    const int64_t knows = static_cast<int64_t>(std::llround(cfg.degree * static_cast<double>(N)));
    const std::string dir = cfg.out;
    const Zipf personZipf(static_cast<uint64_t>(N), cfg.skew, cfg.seed);
    const Zipf postZipf(static_cast<uint64_t>(posts), cfg.skew, cfg.seed + 1);

    std::vector<std::thread> threads;
    threads.emplace_back([&] {
        Rng r(cfg.seed, 1);
        Writer w(dir + "/person.csv");
        w.s("id,firstName,lastName,gender,birthday,creationDate,age,score").nl();
        for (int64_t i = 0; i < N; i++) {
            int64_t birth = -3650 + static_cast<int64_t>(r.below(18000)); // 1960..2009
            int64_t age = (2026 - 1970) - birth / 365;
            w.i(i).c(',').s(FIRST[r.below(32)]).c(',').s(LAST[r.below(16)]).c(',')
                .s(r.below(2) ? "female" : "male").c(',').date(birth).c(',')
                .timestamp(T0 + static_cast<int64_t>(r.below(SPAN))).c(',').i(age).c(',')
                .fixed(r.unit() * 100, 2).nl();
        }
    });
    threads.emplace_back([&] {
        Rng r(cfg.seed, 2);
        Writer w(dir + "/city.csv");
        w.s("id,name,country,population").nl();
        for (int64_t i = 0; i < cities; i++) {
            w.i(i).c(',').s("city").i(i).c(',').s(COUNTRY[r.below(8)]).c(',')
                .i(10000 + static_cast<int64_t>(r.below(5'000'000))).nl();
        }
        Writer l(dir + "/lives_in.csv");
        l.s("from,to").nl();
        Rng r2(cfg.seed, 3);
        for (int64_t i = 0; i < N; i++) {
            l.i(i).c(',').i(static_cast<int64_t>(r2.below(static_cast<uint64_t>(cities)))).nl();
        }
    });
    threads.emplace_back([&] {
        Rng r(cfg.seed, 4);
        Writer w(dir + "/post.csv");
        w.s("id,creationDate,length,language").nl();
        Writer h(dir + "/has_creator.csv");
        h.s("from,to").nl();
        for (int64_t i = 0; i < posts; i++) {
            w.i(i).c(',').timestamp(T0 + static_cast<int64_t>(r.below(SPAN))).c(',')
                .i(static_cast<int64_t>(r.below(2000))).c(',').s(LANG[r.below(8)]).nl();
            h.i(i).c(',').i(static_cast<int64_t>(personZipf.sample(r))).nl();
        }
    });
    threads.emplace_back([&] {
        Rng r(cfg.seed, 5);
        Writer w(dir + "/knows.csv");
        w.s("from,to,since,weight").nl();
        for (int64_t e = 0; e < knows; e++) {
            // Sources uniform (every person has friends), destinations skewed (popular people).
            int64_t a = static_cast<int64_t>(r.below(static_cast<uint64_t>(N)));
            int64_t b = static_cast<int64_t>(personZipf.sample(r));
            if (a == b) {
                b = (b + 1) % N;
            }
            w.i(a).c(',').i(b).c(',').timestamp(T0 + static_cast<int64_t>(r.below(SPAN))).c(',')
                .fixed(r.unit(), 3).nl();
        }
    });
    threads.emplace_back([&] {
        Rng r(cfg.seed, 6);
        Writer w(dir + "/likes.csv");
        w.s("from,to,creationDate").nl();
        for (int64_t e = 0; e < 5 * N; e++) {
            w.i(static_cast<int64_t>(r.below(static_cast<uint64_t>(N)))).c(',')
                .i(static_cast<int64_t>(postZipf.sample(r))).c(',')
                .timestamp(T0 + static_cast<int64_t>(r.below(SPAN))).nl();
        }
    });
    threads.emplace_back([&] {
        Rng r(cfg.seed, 7);
        Writer w(dir + "/transfer.csv");
        w.s("from,to,amount,ts").nl();
        for (int64_t e = 0; e < 4 * N; e++) {
            int64_t a = static_cast<int64_t>(personZipf.sample(r));
            int64_t b = static_cast<int64_t>(personZipf.sample(r));
            // Bursty times: a few hot days receive most events.
            int64_t day = r.below(4) == 0 ? static_cast<int64_t>(r.below(16)) * 271 :
                                            static_cast<int64_t>(r.below(SPAN / 86400));
            w.i(a).c(',').i(b).c(',').fixed(1 + r.unit() * 9999, 2).c(',')
                .timestamp(T0 + day * 86400 + static_cast<int64_t>(r.below(86400))).nl();
        }
    });
    for (auto& t : threads) {
        t.join();
    }

    auto writeText = [&](const std::string& name, const std::string& text) {
        FILE* f = std::fopen((dir + "/" + name).c_str(), "wb");
        std::fwrite(text.data(), 1, text.size(), f);
        std::fclose(f);
    };
    const std::string nodes =
        "CREATE NODE TABLE Person(id INT64, firstName STRING, lastName STRING, gender STRING, birthday DATE, creationDate TIMESTAMP, age INT64, score DOUBLE, PRIMARY KEY(id));\n"
        "CREATE NODE TABLE City(id INT64, name STRING, country STRING, population INT64, PRIMARY KEY(id));\n"
        "CREATE NODE TABLE Post(id INT64, creationDate TIMESTAMP, length INT64, language STRING, PRIMARY KEY(id));\n"
        "CREATE REL TABLE Knows(FROM Person TO Person, since TIMESTAMP, weight DOUBLE);\n"
        "CREATE REL TABLE LivesIn(FROM Person TO City, MANY_ONE);\n"
        "CREATE REL TABLE HasCreator(FROM Post TO Person, MANY_ONE);\n"
        "CREATE REL TABLE Likes(FROM Person TO Post, creationDate TIMESTAMP);\n";
    writeText("schema.cypher",
        nodes + "CREATE REL TABLE Transfer(FROM Person TO Person, amount DOUBLE, ts TIMESTAMP);\n");
    writeText("schema_temporal.cypher",
        nodes + "CREATE REL TABLE Transfer(FROM Person TO Person, amount DOUBLE, ts TIMESTAMP, EVENT TIME (ts));\n");
    writeText("copy.cypher",
        "COPY Person FROM \"${DATASET_DIR}/person.csv\" (HEADER=true);\n"
        "COPY City FROM \"${DATASET_DIR}/city.csv\" (HEADER=true);\n"
        "COPY Post FROM \"${DATASET_DIR}/post.csv\" (HEADER=true);\n"
        "COPY Knows FROM \"${DATASET_DIR}/knows.csv\" (HEADER=true);\n"
        "COPY LivesIn FROM \"${DATASET_DIR}/lives_in.csv\" (HEADER=true);\n"
        "COPY HasCreator FROM \"${DATASET_DIR}/has_creator.csv\" (HEADER=true);\n"
        "COPY Likes FROM \"${DATASET_DIR}/likes.csv\" (HEADER=true);\n"
        "COPY Transfer FROM \"${DATASET_DIR}/transfer.csv\" (HEADER=true);\n");
    char info[256];
    std::snprintf(info, sizeof(info),
        "persons=%lld degree=%g skew=%g seed=%llu\nrows: Person %lld, City %lld, Post %lld, Knows %lld, "
        "LivesIn %lld, HasCreator %lld, Likes %lld, Transfer %lld\n",
        static_cast<long long>(N), cfg.degree, cfg.skew, static_cast<unsigned long long>(cfg.seed),
        static_cast<long long>(N), static_cast<long long>(cities), static_cast<long long>(posts),
        static_cast<long long>(knows), static_cast<long long>(N), static_cast<long long>(posts),
        static_cast<long long>(5 * N), static_cast<long long>(4 * N));
    writeText("DATASET.txt", info);
    std::cout << info;
    return 0;
}
