// tgen: deterministic temporal edge lists for the temporal benchmarks (guide/06 BM-20, BM-21).
//   tgen --out DIR --vertices N --degree D [--skew S] [--dst-skew S] [--burst B] [--span T] [--seed X] [--valid L]
// Writes node.csv (id) and edge.csv (from,to,ts[,vf,vt]); edge times are integers in [0, T).
//   --skew / --dst-skew  Zipf exponent of sources / destinations, ranks over a fixed permutation (0: uniform)
//   --burst B            fraction of the events inside 16 narrow hot windows (B = 0: uniform times)
//   --valid L            adds a validity period per edge: vf = ts, vt = vf + exponential(mean L), 20% open (empty vt)
#include <algorithm>
#include <cmath>
#include <cstdint>
#include <cstdio>
#include <filesystem>
#include <iostream>
#include <string>
#include <thread>
#include <vector>

namespace {
uint64_t splitmix(uint64_t& x) {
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
            v = splitmix(x);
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
    uint64_t below(uint64_t n) { return static_cast<uint64_t>((static_cast<unsigned __int128>(next()) * n) >> 64); }
    double unit() { return static_cast<double>(next() >> 11) * 0x1.0p-53; }

private:
    static uint64_t rotl(uint64_t x, int k) { return (x << k) | (x >> (64 - k)); }
    uint64_t s_[4];
};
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
        auto it = std::lower_bound(cdf_.begin(), cdf_.end(), r.unit());
        return perm_[std::min<uint64_t>(static_cast<uint64_t>(it - cdf_.begin()), n_ - 1)];
    }

private:
    uint64_t n_;
    bool uniform_;
    std::vector<double> cdf_;
    std::vector<uint64_t> perm_;
};
} // namespace

int main(int argc, char** argv) {
    std::string out;
    int64_t vertices = 1000;
    double degree = 10, skew = 0, dstSkew = 0, burst = 0, valid = 0;
    int64_t span = 1000000000;
    uint64_t seed = 42;
    for (int a = 1; a < argc; a++) {
        std::string k = argv[a];
        auto v = [&]() -> std::string {
            if (a + 1 >= argc) {
                std::cerr << "missing value for " << k << "\n";
                std::exit(2);
            }
            return argv[++a];
        };
        if (k == "--out") out = v();
        else if (k == "--vertices") vertices = std::stoll(v());
        else if (k == "--degree") degree = std::stod(v());
        else if (k == "--skew") skew = std::stod(v());
        else if (k == "--dst-skew") dstSkew = std::stod(v());
        else if (k == "--burst") burst = std::stod(v());
        else if (k == "--span") span = std::stoll(v());
        else if (k == "--seed") seed = std::stoull(v());
        else if (k == "--valid") valid = std::stod(v());
        else {
            std::cerr << "unknown option " << k << "\n";
            return 2;
        }
    }
    if (out.empty()) {
        std::cerr << "--out is required\n";
        return 2;
    }
    std::filesystem::create_directories(out);
    const auto m = static_cast<int64_t>(std::llround(degree * static_cast<double>(vertices)));
    {
        FILE* f = std::fopen((out + "/node.csv").c_str(), "wb");
        std::fputs("id\n", f);
        for (int64_t i = 0; i < vertices; i++) {
            std::fprintf(f, "%lld\n", static_cast<long long>(i));
        }
        std::fclose(f);
    }
    const Zipf srcZ(static_cast<uint64_t>(vertices), skew, seed);
    const Zipf dstZ(static_cast<uint64_t>(vertices), dstSkew, seed + 1);
    // Hot windows: 16 stretches of 0.1% of the span.
    std::vector<int64_t> hot(16);
    {
        Rng r(seed, 55);
        for (auto& h : hot) {
            h = static_cast<int64_t>(r.below(static_cast<uint64_t>(span)));
        }
    }
    const int64_t hotWidth = std::max<int64_t>(1, span / 1000);
    FILE* f = std::fopen((out + "/edge.csv").c_str(), "wb");
    std::fputs(valid > 0 ? "from,to,ts,vf,vt\n" : "from,to,ts\n", f);
    Rng r(seed, 7);
    std::vector<char> buf(1 << 22);
    std::setvbuf(f, buf.data(), _IOFBF, buf.size());
    for (int64_t e = 0; e < m; e++) {
        const auto a = static_cast<long long>(srcZ.sample(r));
        auto b = static_cast<long long>(dstZ.sample(r));
        if (a == b) {
            b = (b + 1) % vertices;
        }
        int64_t t;
        if (burst > 0 && r.unit() < burst) {
            t = std::min<int64_t>(span - 1, hot[r.below(16)] + static_cast<int64_t>(r.below(static_cast<uint64_t>(hotWidth))));
        } else {
            t = static_cast<int64_t>(r.below(static_cast<uint64_t>(span)));
        }
        if (valid > 0) {
            if (r.unit() < 0.2) {
                std::fprintf(f, "%lld,%lld,%lld,%lld,\n", a, b, static_cast<long long>(t), static_cast<long long>(t));
            } else {
                const auto life = static_cast<int64_t>(-std::log(1 - r.unit()) * valid) + 1;
                std::fprintf(f, "%lld,%lld,%lld,%lld,%lld\n", a, b, static_cast<long long>(t), static_cast<long long>(t),
                    static_cast<long long>(t + life));
            }
        } else {
            std::fprintf(f, "%lld,%lld,%lld\n", a, b, static_cast<long long>(t));
        }
    }
    std::fclose(f);
    std::cout << "vertices=" << vertices << " edges=" << m << " skew=" << skew << " dst_skew=" << dstSkew
              << " burst=" << burst << " span=" << span << " seed=" << seed << "\n";
    return 0;
}
