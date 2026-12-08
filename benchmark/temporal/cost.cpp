#include "cost.h"

#include <immintrin.h>

#include <algorithm>
#include <array>
#include <charconv>
#include <chrono>
#include <cstdio>
#include <cstring>
#include <fstream>
#include <map>
#include <numeric>
#include <queue>
#include <stdexcept>
#include <unordered_map>
#include <unordered_set>

namespace tbench::cost {

std::string str(const Check& c) {
    return "rows=" + std::to_string(c.rows) + " time=" + std::to_string(c.sumTime) + " hops=" +
           std::to_string(c.sumHops) + " node=" + std::to_string(c.sumNode);
}

EdgeList readEdges(const std::string& path) {
    FILE* f = std::fopen(path.c_str(), "rb");
    if (!f) {
        throw std::runtime_error("cannot read " + path);
    }
    std::fseek(f, 0, SEEK_END);
    const long size = std::ftell(f);
    std::fseek(f, 0, SEEK_SET);
    std::string text(static_cast<size_t>(size), '\0');
    if (std::fread(text.data(), 1, text.size(), f) != text.size()) {
        std::fclose(f);
        throw std::runtime_error("short read of " + path);
    }
    std::fclose(f);
    EdgeList e;
    const char* p = text.data();
    const char* end = p + text.size();
    const bool header = !text.empty() && !(text[0] >= '0' && text[0] <= '9') && text[0] != '-';
    if (header) {
        p = static_cast<const char*>(std::memchr(p, '\n', static_cast<size_t>(end - p)));
        p = p ? p + 1 : end;
    }
    int64_t maxV = -1;
    while (p < end) {
        int64_t a = 0, b = 0, t = 0;
        auto skip = [&] {
            while (p < end && (*p == ' ' || *p == ',' || *p == '\t')) {
                p++;
            }
        };
        auto r = std::from_chars(p, end, a);
        p = r.ptr;
        skip();
        r = std::from_chars(p, end, b);
        p = r.ptr;
        skip();
        r = std::from_chars(p, end, t);
        p = r.ptr;
        const char* nl = static_cast<const char*>(std::memchr(p, '\n', static_cast<size_t>(end - p)));
        p = nl ? nl + 1 : end;
        e.src.push_back(static_cast<int32_t>(a));
        e.dst.push_back(static_cast<int32_t>(b));
        e.t.push_back(t);
        maxV = std::max({maxV, a, b});
    }
    e.n = maxV + 1;
    return e;
}

static void buildCsr(Csr& c, int64_t n, const std::vector<int32_t>& from, const std::vector<int32_t>& to,
    const std::vector<int64_t>& t, const std::vector<int64_t>& order) {
    const int64_t m = static_cast<int64_t>(from.size());
    c.off.assign(static_cast<size_t>(n + 1), 0);
    for (int64_t i = 0; i < m; i++) {
        c.off[static_cast<size_t>(from[static_cast<size_t>(i)]) + 1]++;
    }
    std::partial_sum(c.off.begin(), c.off.end(), c.off.begin());
    c.nbr.resize(static_cast<size_t>(m));
    c.t.resize(static_cast<size_t>(m));
    c.eid.resize(static_cast<size_t>(m));
    std::vector<int64_t> pos(c.off.begin(), c.off.end() - 1);
    for (int64_t i : order) { // global (t, eid) order keeps every segment sorted
        auto u = static_cast<size_t>(i);
        auto k = static_cast<size_t>(pos[static_cast<size_t>(from[u])]++);
        c.nbr[k] = to[u];
        c.t[k] = t[u];
        c.eid[k] = i;
    }
}

Graph buildGraph(const EdgeList& e) {
    auto t0 = std::chrono::steady_clock::now();
    Graph g;
    g.n = e.n;
    const int64_t m = e.m();
    std::vector<int64_t> order(static_cast<size_t>(m));
    std::iota(order.begin(), order.end(), 0);
    std::stable_sort(order.begin(), order.end(), [&](int64_t a, int64_t b) {
        return e.t[static_cast<size_t>(a)] < e.t[static_cast<size_t>(b)];
    });
    buildCsr(g.out, e.n, e.src, e.dst, e.t, order);
    buildCsr(g.in, e.n, e.dst, e.src, e.t, order);
    g.ssrc.resize(static_cast<size_t>(m));
    g.sdst.resize(static_cast<size_t>(m));
    g.st.resize(static_cast<size_t>(m));
    for (int64_t i = 0; i < m; i++) {
        auto o = static_cast<size_t>(order[static_cast<size_t>(i)]);
        g.ssrc[static_cast<size_t>(i)] = e.src[o];
        g.sdst[static_cast<size_t>(i)] = e.dst[o];
        g.st[static_cast<size_t>(i)] = e.t[o];
    }
    g.buildMs = std::chrono::duration<double, std::milli>(std::chrono::steady_clock::now() - t0).count();
    return g;
}

Reach::Reach(const Graph& g)
    : g_(g), arr_(static_cast<size_t>(g.n)), hops_(static_cast<size_t>(g.n)), stamp_(static_cast<size_t>(g.n), 0) {}

Check Reach::frontier(const Seed& s, int64_t deadline) {
    const int32_t ep = ++epoch_;
    using Item = std::pair<int64_t, int32_t>;
    std::priority_queue<Item, std::vector<Item>, std::greater<>> pq;
    auto v0 = static_cast<size_t>(s.v);
    stamp_[v0] = ep;
    arr_[v0] = s.t0;
    hops_[v0] = 0;
    pq.push({s.t0, s.v});
    Check c;
    while (!pq.empty()) {
        auto [tau, u] = pq.top();
        pq.pop();
        auto uu = static_cast<size_t>(u);
        if (tau != arr_[uu]) {
            continue;
        }
        const int64_t b = g_.out.off[uu], e = g_.out.off[uu + 1];
        const int64_t* ts = g_.out.t.data();
        const int64_t first = std::upper_bound(ts + b, ts + e, tau) - ts;
        const int32_t h = hops_[uu] + 1;
        for (int64_t k = first; k < e; k++) {
            const int64_t t = ts[k];
            if (t > deadline) {
                break;
            }
            auto w = static_cast<size_t>(g_.out.nbr[static_cast<size_t>(k)]);
            if (stamp_[w] != ep) {
                stamp_[w] = ep;
                arr_[w] = t;
                hops_[w] = h;
                pq.push({t, static_cast<int32_t>(w)});
            } else if (t < arr_[w]) {
                arr_[w] = t;
                hops_[w] = h;
                pq.push({t, static_cast<int32_t>(w)});
            } else if (t == arr_[w] && h < hops_[w]) {
                hops_[w] = h;
            }
        }
        c.rows++;
        c.sumTime += tau;
        c.sumNode += u;
        c.sumHops += hops_[uu];
    }
    return c;
}

Check Reach::stream(const Seed& s, int64_t deadline) {
    const int32_t ep = ++epoch_;
    auto v0 = static_cast<size_t>(s.v);
    stamp_[v0] = ep;
    arr_[v0] = s.t0;
    hops_[v0] = 0;
    Check c;
    c.rows = 1;
    c.sumTime = s.t0;
    c.sumNode = s.v;
    const auto m = static_cast<int64_t>(g_.st.size());
    const int64_t* st = g_.st.data();
    const int32_t* src = g_.ssrc.data();
    const int32_t* dst = g_.sdst.data();
    int64_t k = std::upper_bound(st, st + m, s.t0) - st;
    int32_t* stamp = stamp_.data();
    int64_t* arr = arr_.data();
    int32_t* hops = hops_.data();
    for (; k < m && st[k] <= deadline; k++) {
        const auto u = static_cast<size_t>(src[k]);
        if (stamp[u] != ep) {
            continue;
        }
        const int64_t t = st[k];
        if (arr[u] >= t) {
            continue;
        }
        const auto w = static_cast<size_t>(dst[k]);
        if (stamp[w] != ep) {
            stamp[w] = ep;
            arr[w] = t;
            hops[w] = hops[u] + 1;
            c.rows++;
            c.sumTime += t;
            c.sumNode += static_cast<int64_t>(w);
            c.sumHops += hops[w];
        } else if (arr[w] == t && hops[u] + 1 < hops[w]) {
            c.sumHops -= hops[w] - (hops[u] + 1);
            hops[w] = hops[u] + 1;
        }
    }
    return c;
}

void reachBitParallel(const Graph& g, const std::vector<Seed>& seeds, bool useDeadline, std::vector<Check>& out) {
    out.assign(seeds.size(), Check{});
    const auto m = static_cast<int64_t>(g.st.size());
    constexpr size_t W = 256;
    std::vector<size_t> order(seeds.size());
    std::iota(order.begin(), order.end(), size_t{0});
    // Sources with close start times share a word: fewer edges to scan for the rest.
    std::stable_sort(order.begin(), order.end(), [&](size_t a, size_t b) { return seeds[a].t0 < seeds[b].t0; });
    const auto words = static_cast<size_t>(g.n);
    auto* reached = static_cast<__m256i*>(std::aligned_alloc(32, words * sizeof(__m256i)));
    std::vector<std::pair<int32_t, std::array<uint64_t, 4>>> pending;
    for (size_t base = 0; base < order.size(); base += W) {
        const size_t cnt = std::min(W, order.size() - base);
        std::memset(static_cast<void*>(reached), 0, words * sizeof(__m256i));
        // Rows of the seeds themselves.
        int64_t maxDeadline = INT64_MIN;
        for (size_t i = 0; i < cnt; i++) {
            const Seed& s = seeds[order[base + i]];
            Check& c = out[order[base + i]];
            c.rows = 1;
            c.sumTime = s.t0;
            c.sumNode = s.v;
            maxDeadline = std::max(maxDeadline, useDeadline ? s.param : NO_DEADLINE);
        }
        int64_t k = std::upper_bound(g.st.data(), g.st.data() + m, seeds[order[base]].t0) - g.st.data();
        size_t nextSeed = 0;
        const bool sameDeadline = [&] {
            for (size_t i = 0; i < cnt; i++) {
                if (useDeadline && seeds[order[base + i]].param != maxDeadline) {
                    return false;
                }
            }
            return true;
        }();
        pending.clear();
        auto flush = [&](int64_t t) {
            for (auto& [w, bits] : pending) {
                auto* r = reinterpret_cast<uint64_t*>(&reached[static_cast<size_t>(w)]);
                for (int x = 0; x < 4; x++) {
                    uint64_t fresh = bits[static_cast<size_t>(x)] & ~r[x];
                    r[x] |= fresh;
                    while (fresh) {
                        const int bit = __builtin_ctzll(fresh);
                        fresh &= fresh - 1;
                        const size_t idx = order[base + static_cast<size_t>(x) * 64 + static_cast<size_t>(bit)];
                        if (sameDeadline || t <= seeds[idx].param) {
                            Check& c = out[idx];
                            c.rows++;
                            c.sumTime += t;
                            c.sumNode += w;
                        } // past the source's deadline: anything reached through this bit is later still
                    }
                }
            }
            pending.clear();
        };
        const int64_t* st = g.st.data();
        const int32_t* src = g.ssrc.data();
        const int32_t* dst = g.sdst.data();
        int64_t groupT = k < m ? st[k] : 0;
        for (; k < m; k++) {
            const int64_t t = st[k];
            if (t > maxDeadline) {
                break;
            }
            if (t != groupT) {
                flush(groupT);
                groupT = t;
            }
            // Sources that start before this edge's time are active from here on.
            while (nextSeed < cnt && seeds[order[base + nextSeed]].t0 < t) {
                auto* r = reinterpret_cast<uint64_t*>(&reached[static_cast<size_t>(seeds[order[base + nextSeed]].v)]);
                r[nextSeed / 64] |= uint64_t{1} << (nextSeed % 64);
                nextSeed++;
            }
            const __m256i a = _mm256_load_si256(&reached[static_cast<size_t>(src[k])]);
            const __m256i b = _mm256_load_si256(&reached[static_cast<size_t>(dst[k])]);
            const __m256i fresh = _mm256_andnot_si256(b, a);
            if (!_mm256_testz_si256(fresh, fresh)) {
                std::array<uint64_t, 4> bits;
                _mm256_storeu_si256(reinterpret_cast<__m256i*>(bits.data()), fresh);
                pending.emplace_back(dst[k], bits);
            }
        }
        flush(groupT);
    }
    std::free(reached);
}

Check kHop(const Graph& g, const Seed& s, int32_t k, int64_t deadline, std::vector<int64_t>& arr,
    std::vector<int32_t>& hops, std::vector<int32_t>& stamp, int32_t& epoch) {
    const int32_t ep = ++epoch;
    auto v0 = static_cast<size_t>(s.v);
    stamp[v0] = ep;
    arr[v0] = s.t0;
    hops[v0] = 0;
    std::vector<int32_t> touched{s.v};
    std::vector<std::pair<int32_t, int64_t>> frontier{{s.v, s.t0}};
    std::vector<std::pair<int32_t, int64_t>> next;
    for (int32_t h = 1; h <= k && !frontier.empty(); h++) {
        next.clear();
        for (auto [u, tau] : frontier) {
            const auto uu = static_cast<size_t>(u);
            const int64_t b = g.out.off[uu], e = g.out.off[uu + 1];
            const int64_t* ts = g.out.t.data();
            for (int64_t x = std::upper_bound(ts + b, ts + e, tau) - ts; x < e && ts[x] <= deadline; x++) {
                const auto w = static_cast<size_t>(g.out.nbr[static_cast<size_t>(x)]);
                const int64_t t = ts[x];
                if (stamp[w] != ep) {
                    stamp[w] = ep;
                    touched.push_back(static_cast<int32_t>(w));
                    arr[w] = t;
                    hops[w] = h;
                    next.emplace_back(static_cast<int32_t>(w), t);
                } else if (t < arr[w]) {
                    arr[w] = t;
                    hops[w] = h;
                    next.emplace_back(static_cast<int32_t>(w), t);
                }
            }
        }
        frontier.swap(next);
        // Within a layer only the smallest time per vertex needs to expand.
        std::sort(frontier.begin(), frontier.end());
        frontier.erase(std::unique(frontier.begin(), frontier.end(),
                           [](const auto& a, const auto& b) { return a.first == b.first; }),
            frontier.end());
    }
    Check c;
    for (int32_t v : touched) {
        c.rows++;
        c.sumTime += arr[static_cast<size_t>(v)];
        c.sumHops += hops[static_cast<size_t>(v)];
        c.sumNode += v;
    }
    return c;
}

Check expand(const Graph& g, const Seed& s, int64_t deadline) {
    const auto v = static_cast<size_t>(s.v);
    const int64_t b = g.out.off[v], e = g.out.off[v + 1];
    const int64_t* ts = g.out.t.data();
    Check c;
    for (int64_t x = std::upper_bound(ts + b, ts + e, s.t0) - ts; x < e && ts[x] <= deadline; x++) {
        c.rows++;
        c.sumTime += ts[x];
        c.sumNode += g.out.nbr[static_cast<size_t>(x)];
    }
    return c;
}

Check reachWait(const Graph& g, const Seed& s, int64_t delta) {
    struct Hash {
        size_t operator()(const std::pair<int32_t, int64_t>& p) const {
            return std::hash<int64_t>()(p.second * 1000003 + p.first);
        }
    };
    std::unordered_set<std::pair<int32_t, int64_t>, Hash> seen;
    std::unordered_map<int32_t, std::pair<int64_t, int32_t>> best;
    best[s.v] = {s.t0, 0};
    seen.insert({s.v, s.t0});
    std::vector<std::pair<int32_t, int64_t>> frontier{{s.v, s.t0}}, next;
    for (int32_t h = 1; !frontier.empty(); h++) {
        next.clear();
        for (auto [u, tau] : frontier) {
            const auto uu = static_cast<size_t>(u);
            const int64_t b = g.out.off[uu], e = g.out.off[uu + 1];
            const int64_t* ts = g.out.t.data();
            const int64_t limit = tau > INT64_MAX - delta ? INT64_MAX : tau + delta;
            for (int64_t x = std::upper_bound(ts + b, ts + e, tau) - ts; x < e && ts[x] <= limit; x++) {
                const int32_t w = g.out.nbr[static_cast<size_t>(x)];
                if (seen.insert({w, ts[x]}).second) {
                    next.emplace_back(w, ts[x]);
                    auto it = best.find(w);
                    if (it == best.end() || ts[x] < it->second.first) {
                        best[w] = {ts[x], h};
                    }
                }
            }
        }
        frontier.swap(next);
    }
    Check c;
    for (auto& [v, b] : best) {
        c.rows++;
        c.sumTime += b.first;
        c.sumHops += b.second;
        c.sumNode += v;
    }
    return c;
}

Check cycle(const Graph& g, const Seed& s, int32_t k, int64_t deadline) {
    std::unordered_map<int32_t, int64_t> best;
    best[s.v] = s.t0;
    std::vector<std::pair<int32_t, int64_t>> frontier{{s.v, s.t0}}, next;
    int64_t ret = INT64_MAX;
    int32_t retHops = 0;
    for (int32_t h = 1; h <= k && !frontier.empty(); h++) {
        next.clear();
        for (auto [u, tau] : frontier) {
            const auto uu = static_cast<size_t>(u);
            const int64_t b = g.out.off[uu], e = g.out.off[uu + 1];
            const int64_t* ts = g.out.t.data();
            for (int64_t x = std::upper_bound(ts + b, ts + e, tau) - ts; x < e && ts[x] <= deadline; x++) {
                const int32_t w = g.out.nbr[static_cast<size_t>(x)];
                const int64_t t = ts[x];
                if (w == s.v) {
                    if (t < ret) {
                        ret = t;
                        retHops = h;
                    }
                    continue; // the seed state itself dominates any return
                }
                auto it = best.find(w);
                if (it == best.end() || t < it->second) {
                    best[w] = t;
                    next.emplace_back(w, t);
                }
            }
        }
        frontier.swap(next);
    }
    Check c;
    if (ret != INT64_MAX) {
        c.rows = 1;
        c.sumTime = ret;
        c.sumHops = retHops;
    }
    return c;
}

Check sampleRecent(const Graph& g, const Seed& s, const std::vector<int32_t>& fanouts) {
    Check c;
    std::vector<std::pair<int32_t, int64_t>> frontier{{s.v, s.t0}}, next;
    int32_t layer = 1;
    for (int32_t k : fanouts) {
        std::sort(frontier.begin(), frontier.end());
        frontier.erase(std::unique(frontier.begin(), frontier.end()), frontier.end());
        next.clear();
        for (auto [v, tau] : frontier) {
            const auto vv = static_cast<size_t>(v);
            const int64_t b = g.in.off[vv], e = g.in.off[vv + 1];
            const int64_t* ts = g.in.t.data();
            const int64_t end = std::lower_bound(ts + b, ts + e, tau) - ts;
            for (int64_t x = std::max(b, end - k); x < end; x++) {
                const int32_t u = g.in.nbr[static_cast<size_t>(x)];
                c.rows++;
                c.sumTime += ts[x];
                c.sumNode += u;
                c.sumHops += layer;
                next.emplace_back(u, ts[x]);
            }
        }
        frontier.swap(next);
        layer++;
    }
    return c;
}

Check lastForward(const Graph& g, const Seed& s, int32_t k) {
    const auto v = static_cast<size_t>(s.v);
    const int64_t b = g.out.off[v], e = g.out.off[v + 1];
    const int64_t* ts = g.out.t.data();
    const int64_t first = std::upper_bound(ts + b, ts + e, s.t0) - ts;
    Check c;
    for (int64_t x = std::max(first, e - k); x < e; x++) {
        c.rows++;
        c.sumTime += ts[x];
        c.sumNode += g.out.nbr[static_cast<size_t>(x)];
        c.sumHops += 1;
    }
    return c;
}

static uint64_t splitmix64(uint64_t x) {
    x += 0x9E3779B97F4A7C15ull;
    uint64_t z = x;
    z = (z ^ (z >> 30)) * 0xBF58476D1CE4E5B9ull;
    z = (z ^ (z >> 27)) * 0x94D049BB133111EBull;
    return z ^ (z >> 31);
}

uint64_t counterHash6(int64_t a, int64_t b, int64_t c, int64_t d, int64_t e, int64_t f) {
    uint64_t h = 0x243F6A8885A308D3ull;
    for (int64_t x : {a, b, c, d, e, f}) {
        h = splitmix64(h ^ static_cast<uint64_t>(x));
    }
    return h;
}

uint32_t pick(uint64_t u, uint32_t n) {
    return static_cast<uint32_t>(((u >> 32) * static_cast<uint64_t>(n)) >> 32);
}

Check walk(const Graph& g, const Seed& s, int64_t q, int32_t length, int64_t rngSeed) {
    Check c;
    int32_t v = s.v;
    int64_t tau = s.t0;
    for (int32_t hop = 0; hop < length; hop++) {
        const auto vv = static_cast<size_t>(v);
        const int64_t b = g.out.off[vv], e = g.out.off[vv + 1];
        const int64_t* ts = g.out.t.data();
        const int64_t first = std::upper_bound(ts + b, ts + e, tau) - ts;
        const int64_t n = e - first;
        if (n == 0) {
            break;
        }
        const uint32_t idx = pick(counterHash6(rngSeed, q, hop, v, tau, 0), static_cast<uint32_t>(n));
        const int64_t x = first + idx;
        v = g.out.nbr[static_cast<size_t>(x)];
        tau = ts[x];
        c.rows++;
        c.sumTime += tau;
        c.sumNode += v;
        c.sumHops += hop + 1;
    }
    return c;
}

void reachSeries(const Graph& g, int32_t v, const std::vector<int64_t>& times, int64_t window, std::vector<int64_t>& counts) {
    Reach r(g);
    counts.resize(times.size());
    for (size_t i = 0; i < times.size(); i++) {
        Seed s{v, times[i], 0};
        counts[i] = r.frontier(s, times[i] + window).rows - 1;
    }
}

Check countPaths(const Graph& g, const Seed& s, int32_t k) {
    struct H {
        size_t operator()(const std::pair<int32_t, int64_t>& p) const {
            return std::hash<int64_t>()(p.second * 1000003 + p.first);
        }
    };
    std::unordered_map<std::pair<int32_t, int64_t>, uint64_t, H> layer, next;
    std::unordered_map<int32_t, uint64_t> total;
    layer[{s.v, s.t0}] = 1;
    for (int32_t h = 1; h <= k && !layer.empty(); h++) {
        next.clear();
        for (const auto& [st, cnt] : layer) {
            const auto uu = static_cast<size_t>(st.first);
            const int64_t b = g.out.off[uu], e = g.out.off[uu + 1];
            const int64_t* ts = g.out.t.data();
            for (int64_t x = std::upper_bound(ts + b, ts + e, st.second) - ts; x < e; x++) {
                const int32_t w = g.out.nbr[static_cast<size_t>(x)];
                next[{w, ts[x]}] += cnt;
                total[w] += cnt;
            }
        }
        layer.swap(next);
    }
    Check c;
    for (auto& [v, n] : total) {
        c.rows++;
        c.sumHops = static_cast<int64_t>(static_cast<uint64_t>(c.sumHops) + n);
        c.sumNode += v;
    }
    return c;
}

Check triangles(const Graph& g, const Seed& s, int64_t delta) {
    Check c;
    const auto a = static_cast<size_t>(s.v);
    const int64_t* ts = g.out.t.data();
    for (int64_t x = std::upper_bound(ts + g.out.off[a], ts + g.out.off[a + 1], s.t0) - ts; x < g.out.off[a + 1]; x++) {
        const int64_t t1 = ts[x];
        const int64_t limit = t1 > INT64_MAX - delta ? INT64_MAX : t1 + delta;
        const auto b = static_cast<size_t>(g.out.nbr[static_cast<size_t>(x)]);
        for (int64_t y = std::upper_bound(ts + g.out.off[b], ts + g.out.off[b + 1], t1) - ts;
             y < g.out.off[b + 1] && ts[y] <= limit; y++) {
            const int64_t t2 = ts[y];
            const auto cc = static_cast<size_t>(g.out.nbr[static_cast<size_t>(y)]);
            for (int64_t z = std::upper_bound(ts + g.out.off[cc], ts + g.out.off[cc + 1], t2) - ts;
                 z < g.out.off[cc + 1] && ts[z] <= limit; z++) {
                if (g.out.nbr[static_cast<size_t>(z)] == s.v) {
                    c.rows++;
                    c.sumTime += ts[z];
                    c.sumNode += static_cast<int64_t>(cc);
                    c.sumHops += static_cast<int64_t>(b);
                }
            }
        }
    }
    return c;
}

Check asOf(const Graph& g, const Seed& s, int64_t window, bool in) {
    const Csr& csr = in ? g.in : g.out;
    const auto v = static_cast<size_t>(s.v);
    const int64_t b = csr.off[v], e = csr.off[v + 1];
    const int64_t* ts = csr.t.data();
    const int64_t lo = s.t0 < INT64_MIN + window ? INT64_MIN : s.t0 - window;
    Check c;
    for (int64_t x = std::lower_bound(ts + b, ts + e, lo) - ts; x < e && ts[x] < s.t0; x++) {
        c.rows++;
        c.sumTime += ts[x];
        c.sumNode += csr.nbr[static_cast<size_t>(x)];
    }
    return c;
}

Check latestDeparture(const Graph& g, const Seed& s) {
    // One backward pass over the stream: an edge u -> w at t lets u leave at t when w can still be
    // left at a time later than t.
    const auto m = static_cast<int64_t>(g.st.size());
    std::vector<int64_t> dep(static_cast<size_t>(g.n), INT64_MIN);
    std::vector<int32_t> hops(static_cast<size_t>(g.n), 0);
    dep[static_cast<size_t>(s.v)] = s.t0;
    int64_t k = (std::lower_bound(g.st.data(), g.st.data() + m, s.t0) - g.st.data()) - 1;
    for (; k >= 0; k--) {
        const auto u = static_cast<size_t>(g.ssrc[static_cast<size_t>(k)]);
        const auto w = static_cast<size_t>(g.sdst[static_cast<size_t>(k)]);
        const int64_t t = g.st[static_cast<size_t>(k)];
        if (dep[w] > t) {
            if (t > dep[u]) {
                dep[u] = t;
                hops[u] = hops[w] + 1;
            } else if (t == dep[u] && hops[w] + 1 < hops[u]) {
                hops[u] = hops[w] + 1;
            }
        }
    }
    Check c;
    for (int64_t v = 0; v < g.n; v++) {
        if (dep[static_cast<size_t>(v)] != INT64_MIN) {
            c.rows++;
            c.sumTime += dep[static_cast<size_t>(v)];
            c.sumHops += hops[static_cast<size_t>(v)];
            c.sumNode += v;
        }
    }
    return c;
}

Check fastest(const Graph& g, const Seed& s) {
    // One pass over the stream (Wu et al. 2014): per vertex the Pareto list of (departure, arrival),
    // departures increasing with arrivals; the latest departure already arrived before t is the best
    // predecessor of an edge at t.
    const auto m = static_cast<int64_t>(g.st.size());
    std::vector<std::vector<std::pair<int64_t, int64_t>>> lists(static_cast<size_t>(g.n));
    std::vector<int64_t> dur(static_cast<size_t>(g.n), INT64_MAX);
    int64_t k = std::upper_bound(g.st.data(), g.st.data() + m, s.t0) - g.st.data();
    for (; k < m; k++) {
        const auto u = static_cast<size_t>(g.ssrc[static_cast<size_t>(k)]);
        const auto w = static_cast<size_t>(g.sdst[static_cast<size_t>(k)]);
        const int64_t t = g.st[static_cast<size_t>(k)];
        int64_t dep = INT64_MIN;
        if (g.ssrc[static_cast<size_t>(k)] == s.v) {
            dep = t;
        } else {
            auto& l = lists[u];
            auto it = std::lower_bound(l.begin(), l.end(), t,
                [](const std::pair<int64_t, int64_t>& p, int64_t x) { return p.second < x; });
            if (it != l.begin()) {
                dep = std::prev(it)->first;
            }
        }
        if (dep == INT64_MIN) {
            continue;
        }
        auto& l = lists[w];
        // Keep (dep, t) if no entry leaves as late and arrives as early.
        while (!l.empty() && l.back().first <= dep && l.back().second == t) {
            l.pop_back();
        }
        if (l.empty() || l.back().first < dep) {
            l.emplace_back(dep, t);
        }
        if (static_cast<int64_t>(w) != s.v) {
            dur[w] = std::min(dur[w], t - dep);
        }
    }
    Check c;
    for (int64_t v = 0; v < g.n; v++) {
        if (dur[static_cast<size_t>(v)] != INT64_MAX) {
            c.rows++;
            c.sumTime += dur[static_cast<size_t>(v)];
            c.sumNode += v;
        }
    }
    return c;
}

Check fewestHops(const Graph& g, const Seed& s) {
    std::vector<int64_t> arr(static_cast<size_t>(g.n), INT64_MAX), firstArr(static_cast<size_t>(g.n), INT64_MAX);
    std::vector<int32_t> hops(static_cast<size_t>(g.n), -1);
    arr[static_cast<size_t>(s.v)] = s.t0;
    firstArr[static_cast<size_t>(s.v)] = s.t0;
    hops[static_cast<size_t>(s.v)] = 0;
    std::vector<std::pair<int32_t, int64_t>> frontier{{s.v, s.t0}}, next;
    for (int32_t h = 1; !frontier.empty(); h++) {
        next.clear();
        std::unordered_map<int32_t, int64_t> layer;
        for (auto [u, tau] : frontier) {
            const auto uu = static_cast<size_t>(u);
            const int64_t b = g.out.off[uu], e = g.out.off[uu + 1];
            const int64_t* ts = g.out.t.data();
            // A vertex reached with fewer hops is revisited only when this arrival is strictly earlier.
            for (int64_t x = std::upper_bound(ts + b, ts + e, tau) - ts; x < e; x++) {
                const int32_t w = g.out.nbr[static_cast<size_t>(x)];
                if (ts[x] < arr[static_cast<size_t>(w)]) {
                    auto it = layer.find(w);
                    if (it == layer.end() || ts[x] < it->second) {
                        layer[w] = ts[x];
                    }
                }
            }
        }
        for (auto [w, t] : layer) {
            const auto ww = static_cast<size_t>(w);
            arr[ww] = t;
            if (hops[ww] < 0) {
                hops[ww] = h;
                firstArr[ww] = t;
            }
            next.emplace_back(w, t);
        }
        frontier.swap(next);
    }
    Check c;
    for (int64_t v = 0; v < g.n; v++) {
        if (hops[static_cast<size_t>(v)] >= 0) {
            c.rows++;
            c.sumTime += firstArr[static_cast<size_t>(v)];
            c.sumHops += hops[static_cast<size_t>(v)];
            c.sumNode += v;
        }
    }
    return c;
}

} // namespace tbench::cost
