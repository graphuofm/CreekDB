#pragma once

// Snowball stemmers for languages beyond English (XT-21), as host / device functions over a
// UTF-8 word (graph/detail/stemmer.h's StemWord). Positions are byte offsets at code point
// boundaries; regions, hops and character classes work on code points. Each algorithm follows
// its Snowball definition and is checked against Kuzu's STEM() (test/graph/data).

#include <cstdint>

#include "graph/detail/stemmer.h"

namespace creekdb::graph::detail {

// ------------------------------------------------------------------ toolkit

// Start of the code point ending at `end` (end > 0).
GG_HD int sbPrev(const StemWord& w, int end) {
    int i = end - 1;
    while (i > 0 && (static_cast<unsigned char>(w.c[i]) & 0xC0) == 0x80) i--;
    return i;
}

// Code point starting at byte i; *next = the byte after it.
GG_HD uint32_t sbDecode(const StemWord& w, int i, int* next) {
    unsigned char b = static_cast<unsigned char>(w.c[i]);
    uint32_t cp;
    int n;
    if (b < 0x80) { cp = b; n = 1; }
    else if ((b & 0xE0) == 0xC0) { cp = b & 0x1F; n = 2; }
    else if ((b & 0xF0) == 0xE0) { cp = b & 0x0F; n = 3; }
    else { cp = b & 0x07; n = 4; }
    for (int k = 1; k < n && i + k < w.len; k++) {
        cp = (cp << 6) | (static_cast<unsigned char>(w.c[i + k]) & 0x3F);
    }
    if (next) *next = i + n;
    return cp;
}

// Code point ending at `end` (0 if end == 0); *start = where it begins.
GG_HD uint32_t sbBefore(const StemWord& w, int end, int* start) {
    if (end <= 0) {
        if (start) *start = 0;
        return 0;
    }
    int s = sbPrev(w, end);
    if (start) *start = s;
    return sbDecode(w, s, nullptr);
}

GG_HD bool sbIn(uint32_t cp, const char32_t* set) {
    for (int i = 0; set[i]; i++) {
        if (static_cast<uint32_t>(set[i]) == cp) return true;
    }
    return false;
}

GG_HD int sbLen(const char* s) {
    int n = 0;
    while (s[n]) n++;
    return n;
}

GG_HD bool sbEndsAt(const StemWord& w, int end, const char* s) {
    int n = sbLen(s);
    if (end < n) return false;
    for (int i = 0; i < n; i++) {
        if (w.c[end - n + i] != s[i]) return false;
    }
    return true;
}

GG_HD bool sbEndsWith(const StemWord& w, const char* s) {
    return sbEndsAt(w, w.len, s);
}

// Replaces w[start, len) by s.
GG_HD void sbReplace(StemWord& w, int start, const char* s) {
    int n = sbLen(s);
    for (int i = 0; i < n; i++) w.c[start + i] = s[i];
    w.len = start + n;
}

// Replaces w[start, end) by s, keeping what follows.
GG_HD void sbReplaceRange(StemWord& w, int start, int end, const char* s) {
    int n = sbLen(s);
    int tail = w.len - end;
    char tmp[kMaxStemWord + 1];
    for (int i = 0; i < tail; i++) tmp[i] = w.c[end + i];
    for (int i = 0; i < n; i++) w.c[start + i] = s[i];
    for (int i = 0; i < tail; i++) w.c[start + n + i] = tmp[i];
    w.len = start + n + tail;
}

// Snowball `among` on a suffix ending at `end`: the longest of the list (UTF-8) whose start is
// >= minStart. Returns its index or -1; *start = where it begins.
template <int N>
GG_HD int sbAmong(const StemWord& w, int end, const char* const (&list)[N], int minStart, int* start) {
    int best = -1, bestLen = -1;
    for (int i = 0; i < N; i++) {
        int n = sbLen(list[i]);
        if (n > bestLen && end - n >= minStart && sbEndsAt(w, end, list[i])) {
            best = i;
            bestLen = n;
        }
    }
    if (best >= 0 && start) *start = end - bestLen;
    return best;
}

template <int N>
GG_HD int sbIndex(const char* const (&list)[N], const char* s) {
    for (int i = 0; i < N; i++) {
        int k = 0;
        while (list[i][k] && list[i][k] == s[k]) k++;
        if (list[i][k] == 0 && s[k] == 0) return i;
    }
    return -1;
}

// Byte position after `count` code points from `from`, or -1 if the word is shorter.
GG_HD int sbHop(const StemWord& w, int from, int count) {
    int i = from;
    for (int k = 0; k < count; k++) {
        if (i >= w.len) return -1;
        sbDecode(w, i, &i);
    }
    return i;
}

// Backward hop: position `count` code points before `from`, or -1.
GG_HD int sbHopBack(const StemWord& w, int from, int count) {
    int i = from;
    for (int k = 0; k < count; k++) {
        if (i <= 0) return -1;
        i = sbPrev(w, i);
    }
    return i;
}

// "gopast v gopast non-v" from `from`: the position after the first non-vowel that follows a
// vowel, or -1.
GG_HD int sbRegion(const StemWord& w, int from, const char32_t* vowels) {
    int i = from;
    bool seenVowel = false;
    while (i < w.len) {
        int next;
        uint32_t cp = sbDecode(w, i, &next);
        bool v = sbIn(cp, vowels);
        if (seenVowel && !v) return next;
        if (v) seenVowel = true;
        i = next;
    }
    return -1;
}

// ------------------------------------------------------------------ Scandinavian

// p1 for danish / norwegian / swedish: the standard R1 but at least 3 characters in.
GG_HD int sbScandinavianP1(const StemWord& w, const char32_t* vowels) {
    int x = sbHop(w, 0, 3);
    if (x < 0) return w.len;
    int p1 = sbRegion(w, 0, vowels);
    if (p1 < 0) return w.len;
    return p1 < x ? x : p1;
}

GG_HD void sbDanishConsonantPair(StemWord& w, int p1) {
    const char* const pairs[] = {"gd", "dt", "gt", "kt"};
    int start;
    if (sbAmong(w, w.len, pairs, p1, &start) >= 0) {
        w.len = sbPrev(w, w.len);
    }
}

GG_HD void stemDanish(StemWord& w) {
    const char32_t v[] = U"aeiouyæåø";
    const char32_t c[] = U"bcdfghjklmnpqrstvwxz";
    const char32_t sEnding[] = U"abcdfghjklmnoprtvyzå";
    int p1 = sbScandinavianP1(w, v);
    {
        const char* const list[] = {"hed", "ethed", "ered", "e", "erede", "ende", "erende", "ene",
            "erne", "ere", "en", "heden", "eren", "er", "heder", "erer", "heds", "es", "endes",
            "erendes", "enes", "ernes", "eres", "ens", "hedens", "erens", "ers", "ets", "erets",
            "et", "eret", "s"};
        int start;
        int r = sbAmong(w, w.len, list, p1, &start);
        if (r >= 0) {
            if (r == 31) {
                if (start > 0 && sbIn(sbBefore(w, start, nullptr), sEnding)) w.len = start;
            } else {
                w.len = start;
            }
        }
    }
    sbDanishConsonantPair(w, p1);
    if (sbEndsWith(w, "igst")) w.len -= 2;
    {
        const char* const list[] = {"ig", "lig", "elig", "els", "løst"};
        int start;
        int r = sbAmong(w, w.len, list, p1, &start);
        if (r >= 0 && r <= 3) {
            w.len = start;
            sbDanishConsonantPair(w, p1);
        } else if (r == 4) {
            w.len -= 1; // løst -> løs
        }
    }
    // undouble
    if (w.len > p1) {
        int s;
        uint32_t ch = sbBefore(w, w.len, &s);
        if (s >= p1 && sbIn(ch, c) && s > 0) {
            uint32_t prev = sbBefore(w, s, nullptr);
            if (prev == ch) w.len = s;
        }
    }
}

GG_HD void stemNorwegian(StemWord& w) {
    const char32_t v[] = U"aeiouyæåø";
    const char32_t sEnding[] = U"bcdfghjlmnoprtvyz";
    int p1 = sbScandinavianP1(w, v);
    {
        const char* const list[] = {"a", "e", "ede", "ande", "ende", "ane", "ene", "hetene", "en",
            "heten", "ar", "er", "heter", "as", "es", "edes", "endes", "enes", "hetenes", "ens",
            "hetens", "ers", "ets", "et", "het", "ast", "s", "erte", "ert"};
        int start;
        int r = sbAmong(w, w.len, list, p1, &start);
        if (r >= 0) {
            if (r == 26) { // s
                bool ok = false;
                if (start > 0) {
                    int s1;
                    uint32_t b = sbBefore(w, start, &s1);
                    ok = sbIn(b, sEnding);
                    if (!ok && b == 'k' && s1 > 0) ok = !sbIn(sbBefore(w, s1, nullptr), v);
                }
                if (ok) w.len = start;
            } else if (r == 27 || r == 28) {
                sbReplace(w, start, "er");
            } else {
                w.len = start;
            }
        }
    }
    {
        const char* const pairs[] = {"dt", "vt"};
        int start;
        if (sbAmong(w, w.len, pairs, p1, &start) >= 0) w.len = sbPrev(w, w.len);
    }
    {
        const char* const list[] = {"leg", "eleg", "ig", "eig", "lig", "elig", "els", "lov",
            "elov", "slov", "hetslov"};
        int start;
        if (sbAmong(w, w.len, list, p1, &start) >= 0) w.len = start;
    }
}

GG_HD void stemSwedish(StemWord& w) {
    const char32_t v[] = U"aeiouyäåö";
    const char32_t sEnding[] = U"bcdfghjklmnoprtvy";
    int p1 = sbScandinavianP1(w, v);
    {
        const char* const list[] = {"a", "arna", "erna", "heterna", "orna", "ad", "e", "ade",
            "ande", "arne", "are", "aste", "en", "anden", "aren", "heten", "ern", "ar", "er",
            "heter", "or", "as", "arnas", "ernas", "ornas", "es", "ades", "andes", "ens", "arens",
            "hetens", "erns", "at", "andet", "het", "ast", "s"};
        int start;
        int r = sbAmong(w, w.len, list, p1, &start);
        if (r >= 0) {
            if (r == 36) {
                if (start > 0 && sbIn(sbBefore(w, start, nullptr), sEnding)) w.len = start;
            } else {
                w.len = start;
            }
        }
    }
    {
        const char* const pairs[] = {"dd", "gd", "nn", "dt", "gt", "kt", "tt"};
        int start;
        if (sbAmong(w, w.len, pairs, p1, &start) >= 0) w.len = sbPrev(w, w.len);
    }
    {
        const char* const list[] = {"lig", "ig", "els", "löst", "fullt"};
        int start;
        int r = sbAmong(w, w.len, list, p1, &start);
        if (r >= 0 && r <= 2) w.len = start;
        else if (r == 3 || r == 4) w.len -= 1; // löst -> lös, fullt -> full
    }
}

// ------------------------------------------------------------------ German

GG_HD void stemGerman(StemWord& w) {
    const char32_t v[] = U"aeiouyäöü";
    const char32_t sEnding[] = U"bdfghklmnrt";
    const char32_t stEnding[] = U"bdfghklmnt";
    // prelude: ß -> ss; u / y between vowels -> U / Y.
    for (int i = 0; i + 1 < w.len; i++) {
        if (static_cast<unsigned char>(w.c[i]) == 0xC3 && static_cast<unsigned char>(w.c[i + 1]) == 0x9F) {
            w.c[i] = 's';
            w.c[i + 1] = 's';
        }
    }
    {
        int i = 0;
        while (i < w.len) {
            int next;
            uint32_t cp = sbDecode(w, i, &next);
            if (sbIn(cp, v) && next < w.len && (w.c[next] == 'u' || w.c[next] == 'y')) {
                int after;
                sbDecode(w, next, &after);
                if (after < w.len) {
                    uint32_t third = sbDecode(w, after, nullptr);
                    if (sbIn(third, v)) w.c[next] = w.c[next] == 'u' ? 'U' : 'Y';
                }
            }
            i = next;
        }
    }
    int p1 = w.len, p2 = w.len;
    {
        int x = sbHop(w, 0, 3);
        int r1 = sbRegion(w, 0, v);
        if (x >= 0 && r1 >= 0) {
            p1 = r1 < x ? x : r1;
            int r2 = sbRegion(w, r1, v); // continues from the unadjusted cursor
            p2 = r2 >= 0 ? r2 : w.len;
        } else if (x < 0) {
            // test (hop 3) failed: no regions.
        }
    }
    // step 1
    {
        const char* const list[] = {"em", "ern", "er", "e", "en", "es", "s"};
        int start;
        int r = sbAmong(w, w.len, list, 0, &start);
        if (r >= 0 && start >= p1) {
            if (r <= 2) {
                w.len = start;
            } else if (r <= 5) {
                w.len = start;
                if (sbEndsWith(w, "niss")) w.len -= 1;
            } else if (start > 0 && sbIn(sbBefore(w, start, nullptr), sEnding)) {
                w.len = start;
            }
        }
    }
    // step 2
    {
        const char* const list[] = {"en", "er", "est", "st"};
        int start;
        int r = sbAmong(w, w.len, list, 0, &start);
        if (r >= 0 && start >= p1) {
            if (r <= 2) {
                w.len = start;
            } else if (start > 0) {
                int s1;
                uint32_t b = sbBefore(w, start, &s1);
                if (sbIn(b, stEnding) && sbHopBack(w, s1, 3) >= 0) w.len = start;
            }
        }
    }
    // step 3
    {
        const char* const list[] = {"end", "ung", "ig", "ik", "isch", "lich", "heit", "keit"};
        int start;
        int r = sbAmong(w, w.len, list, 0, &start);
        if (r >= 0 && start >= p2) {
            if (r <= 1) {
                w.len = start;
                if (sbEndsWith(w, "ig") && w.len - 2 >= p2) {
                    int s = w.len - 2;
                    if (!(s > 0 && w.c[s - 1] == 'e')) w.len = s;
                }
            } else if (r <= 4) {
                if (!(start > 0 && w.c[start - 1] == 'e')) w.len = start;
            } else if (r <= 6) {
                w.len = start;
                const char* const more[] = {"er", "en"};
                int s2;
                if (sbAmong(w, w.len, more, 0, &s2) >= 0 && s2 >= p1) w.len = s2;
            } else {
                w.len = start;
                const char* const more[] = {"lich", "ig"};
                int s2;
                if (sbAmong(w, w.len, more, 0, &s2) >= 0 && s2 >= p2) w.len = s2;
            }
        }
    }
    // postlude: Y -> y, U -> u, ä -> a, ö -> o, ü -> u.
    {
        int out = 0;
        int i = 0;
        while (i < w.len) {
            int next;
            uint32_t cp = sbDecode(w, i, &next);
            char single = 0;
            if (cp == 'Y') single = 'y';
            else if (cp == 'U') single = 'u';
            else if (cp == 0xE4) single = 'a';
            else if (cp == 0xF6) single = 'o';
            else if (cp == 0xFC) single = 'u';
            if (single) {
                w.c[out++] = single;
            } else {
                for (int k = i; k < next; k++) w.c[out++] = w.c[k];
            }
            i = next;
        }
        w.len = out;
    }
}

// ------------------------------------------------------------------ Romance (spanish, italian, portuguese)

// pV, p1, p2 of the Romance algorithms.
GG_HD void sbRomanceRegions(const StemWord& w, const char32_t* v, int* pV, int* p1, int* p2) {
    *pV = *p1 = *p2 = w.len;
    int i1, i2;
    if (w.len > 0) {
        uint32_t c0 = sbDecode(w, 0, &i1);
        if (i1 < w.len) {
            uint32_t c1 = sbDecode(w, i1, &i2);
            bool v0 = sbIn(c0, v), v1 = sbIn(c1, v);
            int r = -1;
            if (v0) {
                if (!v1) {
                    // gopast v from i2
                    for (int i = i2; i < w.len;) {
                        int n;
                        if (sbIn(sbDecode(w, i, &n), v)) { r = n; break; }
                        i = n;
                    }
                }
                if (r < 0 && v1) {
                    for (int i = i2; i < w.len;) {
                        int n;
                        if (!sbIn(sbDecode(w, i, &n), v)) { r = n; break; }
                        i = n;
                    }
                }
            } else {
                if (!v1) {
                    for (int i = i2; i < w.len;) {
                        int n;
                        if (sbIn(sbDecode(w, i, &n), v)) { r = n; break; }
                        i = n;
                    }
                }
                if (r < 0 && v1 && i2 < w.len) {
                    int n;
                    sbDecode(w, i2, &n);
                    r = n;
                }
            }
            if (r >= 0) *pV = r;
        }
    }
    int r1 = sbRegion(w, 0, v);
    if (r1 >= 0) {
        *p1 = r1;
        int r2 = sbRegion(w, r1, v);
        if (r2 >= 0) *p2 = r2;
    }
}

// Maps single code points in place (from[i] -> to[i], each a UTF-8 string).
template <int N>
GG_HD void sbMapChars(StemWord& w, const char* const (&from)[N], const char* const (&to)[N]) {
    char out[kMaxStemWord + 8];
    int o = 0;
    int i = 0;
    while (i < w.len) {
        int best = -1, bestLen = 0;
        for (int k = 0; k < N; k++) {
            int n = sbLen(from[k]);
            if (n > bestLen && i + n <= w.len) {
                bool eq = true;
                for (int j = 0; j < n && eq; j++) eq = w.c[i + j] == from[k][j];
                if (eq) { best = k; bestLen = n; }
            }
        }
        if (best >= 0) {
            int n = sbLen(to[best]);
            for (int j = 0; j < n && o < kMaxStemWord; j++) out[o++] = to[best][j];
            i += bestLen;
        } else {
            if (o < kMaxStemWord) out[o++] = w.c[i];
            i++;
        }
    }
    for (int j = 0; j < o; j++) w.c[j] = out[j];
    w.len = o;
}

GG_HD bool sbSpanishStandard(StemWord& w, int pV, int p1, int p2) {
    const char* const list[] = {"anza", "anzas", "ico", "ica", "icos", "icas", "ismo", "ismos",
        "able", "ables", "ible", "ibles", "ista", "istas", "oso", "osa", "osos", "osas", "amiento",
        "amientos", "imiento", "imientos", // 0..21
        "adora", "ador", "ación", "adoras", "adores", "aciones", "ante", "antes", "ancia",
        "ancias", // 22..31
        "logía", "logías", // 32, 33
        "ución", "uciones", // 34, 35
        "encia", "encias", // 36, 37
        "amente", // 38
        "mente", // 39
        "idad", "idades", // 40, 41
        "iva", "ivo", "ivas", "ivos"}; // 42..45
    (void)pV;
    int st;
    int r = sbAmong(w, w.len, list, 0, &st);
    if (r < 0) return false;
    if (r <= 21) {
        if (st < p2) return false;
        w.len = st;
    } else if (r <= 31) {
        if (st < p2) return false;
        w.len = st;
        if (sbEndsWith(w, "ic") && w.len - 2 >= p2) w.len -= 2;
    } else if (r <= 33) {
        if (st < p2) return false;
        sbReplace(w, st, "log");
    } else if (r <= 35) {
        if (st < p2) return false;
        sbReplace(w, st, "u");
    } else if (r <= 37) {
        if (st < p2) return false;
        sbReplace(w, st, "ente");
    } else if (r == 38) {
        if (st < p1) return false;
        w.len = st;
        const char* const more[] = {"iv", "os", "ic", "ad"};
        int s2;
        int k = sbAmong(w, w.len, more, 0, &s2);
        if (k >= 0 && s2 >= p2) {
            w.len = s2;
            if (k == 0 && sbEndsWith(w, "at") && w.len - 2 >= p2) w.len -= 2;
        }
    } else if (r == 39) {
        if (st < p2) return false;
        w.len = st;
        const char* const more[] = {"ante", "able", "ible"};
        int s2;
        if (sbAmong(w, w.len, more, 0, &s2) >= 0 && s2 >= p2) w.len = s2;
    } else if (r <= 41) {
        if (st < p2) return false;
        w.len = st;
        const char* const more[] = {"abil", "ic", "iv"};
        int s2;
        if (sbAmong(w, w.len, more, 0, &s2) >= 0 && s2 >= p2) w.len = s2;
    } else {
        if (st < p2) return false;
        w.len = st;
        if (sbEndsWith(w, "at") && w.len - 2 >= p2) w.len -= 2;
    }
    return true;
}

GG_HD void stemSpanish(StemWord& w) {
    const char32_t v[] = U"aeiouáéíóúü";
    int pV, p1, p2;
    sbRomanceRegions(w, v, &pV, &p1, &p2);
    // attached pronoun
    {
        const char* const pron[] = {"me", "se", "sela", "selo", "selas", "selos", "la", "le",
            "lo", "las", "les", "los", "nos"};
        int ps;
        if (sbAmong(w, w.len, pron, 0, &ps) >= 0) {
            const char* const verbs[] = {"iéndo", "ándo", "ár", "ér",
                "ír", "ando", "iendo", "ar", "er", "ir", "yendo"};
            const char* const plain[] = {"iendo", "ando", "ar", "er", "ir"};
            int vs;
            int r = sbAmong(w, ps, verbs, 0, &vs);
            if (r >= 0 && vs >= pV) {
                if (r <= 4) sbReplace(w, vs, plain[r]);
                else if (r <= 9) w.len = ps;
                else if (vs > 0 && w.c[vs - 1] == 'u') w.len = ps;
            }
        }
    }
    bool done = sbSpanishStandard(w, pV, p1, p2);
    if (!done) {
        const char* const list[] = {"ya", "ye", "yan", "yen", "yeron", "yendo", "yo", "yó",
            "yas", "yes", "yais", "yamos"};
        int st;
        if (sbAmong(w, w.len, list, pV, &st) >= 0 && st > 0 && w.c[st - 1] == 'u') {
            w.len = st;
            done = true;
        }
    }
    if (!done) {
        const char* const list[] = {"en", "es", "éis", "emos", // 0..3
            "arían", "arías", "arán", "arás", "aríais", "aría",
            "aréis", "aríamos", "aremos", "ará", "aré", "erían",
            "erías", "erán", "erás", "eríais", "ería", "eréis",
            "eríamos", "eremos", "erá", "eré", "irían", "irías",
            "irán", "irás", "iríais", "iría", "iréis", "iríamos",
            "iremos", "irá", "iré", "aba", "ada", "ida", "ía", "ara", "iera", "ad",
            "ed", "id", "ase", "iese", "aste", "iste", "an", "aban", "ían", "aran", "ieran",
            "asen", "iesen", "aron", "ieron", "ado", "ido", "ando", "iendo", "ió", "ar", "er",
            "ir", "as", "abas", "adas", "idas", "ías", "aras", "ieras", "ases", "ieses",
            "ís", "áis", "abais", "íais", "arais", "ierais", "aseis", "ieseis",
            "asteis", "isteis", "ados", "idos", "amos", "ábamos", "íamos", "imos",
            "áramos", "iéramos", "iésemos", "ásemos"};
        int st;
        int r = sbAmong(w, w.len, list, pV, &st);
        if (r >= 0) {
            if (r <= 3 && st >= 2 && w.c[st - 1] == 'u' && w.c[st - 2] == 'g') w.len = st - 1;
            else w.len = st;
        }
    }
    // residual
    {
        const char* const list[] = {"os", "a", "o", "á", "í", "ó", "e", "é"};
        int st;
        int r = sbAmong(w, w.len, list, 0, &st);
        if (r >= 0 && st >= pV) {
            w.len = st;
            if (r >= 6 && sbEndsWith(w, "u") && w.len >= 2 && w.c[w.len - 2] == 'g' &&
                w.len - 1 >= pV) {
                w.len -= 1;
            }
        }
    }
    const char* const from[] = {"á", "é", "í", "ó", "ú"};
    const char* const to[] = {"a", "e", "i", "o", "u"};
    sbMapChars(w, from, to);
}

GG_HD bool sbItalianStandard(StemWord& w, int pV, int p1, int p2) {
    const char* const list[] = {"anza", "anze", "ico", "ici", "ica", "ice", "iche", "ichi", "ismo",
        "ismi", "abile", "abili", "ibile", "ibili", "ista", "iste", "isti", "istà",
        "istè", "istì", "oso", "osi", "osa", "ose", "mente", "atrice", "atrici", "ante",
        "anti", // 0..28
        "azione", "azioni", "atore", "atori", // 29..32
        "logia", "logie", // 33, 34
        "uzione", "uzioni", "usione", "usioni", // 35..38
        "enza", "enze", // 39, 40
        "amento", "amenti", "imento", "imenti", // 41..44
        "amente", // 45
        "ità", // 46
        "ivo", "ivi", "iva", "ive"}; // 47..50
    int st;
    int r = sbAmong(w, w.len, list, 0, &st);
    if (r < 0) return false;
    if (r <= 28) {
        if (st < p2) return false;
        w.len = st;
    } else if (r <= 32) {
        if (st < p2) return false;
        w.len = st;
        if (sbEndsWith(w, "ic") && w.len - 2 >= p2) w.len -= 2;
    } else if (r <= 34) {
        if (st < p2) return false;
        sbReplace(w, st, "log");
    } else if (r <= 38) {
        if (st < p2) return false;
        sbReplace(w, st, "u");
    } else if (r <= 40) {
        if (st < p2) return false;
        sbReplace(w, st, "ente");
    } else if (r <= 44) {
        if (st < pV) return false;
        w.len = st;
    } else if (r == 45) {
        if (st < p1) return false;
        w.len = st;
        const char* const more[] = {"iv", "os", "ic", "abil"};
        int s2;
        int k = sbAmong(w, w.len, more, 0, &s2);
        if (k >= 0 && s2 >= p2) {
            w.len = s2;
            if (k == 0 && sbEndsWith(w, "at") && w.len - 2 >= p2) w.len -= 2;
        }
    } else if (r == 46) {
        if (st < p2) return false;
        w.len = st;
        const char* const more[] = {"abil", "ic", "iv"};
        int s2;
        if (sbAmong(w, w.len, more, 0, &s2) >= 0 && s2 >= p2) w.len = s2;
    } else {
        if (st < p2) return false;
        w.len = st;
        if (sbEndsWith(w, "at") && w.len - 2 >= p2) {
            w.len -= 2;
            if (sbEndsWith(w, "ic") && w.len - 2 >= p2) w.len -= 2;
        }
    }
    return true;
}

GG_HD void stemItalian(StemWord& w) {
    const char32_t v[] = U"aeiouàèìòù";
    const char32_t aeio[] = U"aeioàèìò";
    {
        const char* const from[] = {"á", "é", "í", "ó", "ú", "qu"};
        const char* const to[] = {"à", "è", "ì", "ò", "ù", "qU"};
        sbMapChars(w, from, to);
    }
    {
        int i = 0;
        while (i < w.len) {
            int next;
            uint32_t cp = sbDecode(w, i, &next);
            if (sbIn(cp, v) && next < w.len && (w.c[next] == 'u' || w.c[next] == 'i')) {
                int after = next + 1;
                if (after < w.len && sbIn(sbDecode(w, after, nullptr), v)) {
                    w.c[next] = w.c[next] == 'u' ? 'U' : 'I';
                }
            }
            i = next;
        }
    }
    int pV, p1, p2;
    sbRomanceRegions(w, v, &pV, &p1, &p2);
    {
        const char* const pron[] = {"ci", "gli", "la", "le", "li", "lo", "mi", "ne", "si", "ti",
            "vi", "sene", "gliela", "gliele", "glieli", "glielo", "gliene", "mela", "mele", "meli",
            "melo", "mene", "tela", "tele", "teli", "telo", "tene", "cela", "cele", "celi", "celo",
            "cene", "vela", "vele", "veli", "velo", "vene"};
        int ps;
        if (sbAmong(w, w.len, pron, 0, &ps) >= 0) {
            const char* const verbs[] = {"ando", "endo", "ar", "er", "ir"};
            int vs;
            int r = sbAmong(w, ps, verbs, 0, &vs);
            if (r >= 0 && vs >= pV) {
                if (r <= 1) w.len = ps;
                else sbReplace(w, ps, "e");
            }
        }
    }
    if (!sbItalianStandard(w, pV, p1, p2)) {
        const char* const list[] = {"ammo", "ando", "ano", "are", "arono", "asse", "assero",
            "assi", "assimo", "ata", "ate", "ati", "ato", "ava", "avamo", "avano", "avate", "avi",
            "avo", "emmo", "enda", "ende", "endi", "endo", "erà", "erai", "eranno", "ere",
            "erebbe", "erebbero", "erei", "eremmo", "eremo", "ereste", "eresti", "erete", "erò",
            "erono", "essero", "ete", "eva", "evamo", "evano", "evate", "evi", "evo", "Yamo",
            "iamo", "immo", "irà", "irai", "iranno", "ire", "irebbe", "irebbero", "irei",
            "iremmo", "iremo", "ireste", "iresti", "irete", "irò", "irono", "isca", "iscano",
            "isce", "isci", "isco", "iscono", "issero", "ita", "ite", "iti", "ito", "iva", "ivamo",
            "ivano", "ivate", "ivi", "ivo", "ono", "uta", "ute", "uti", "uto", "ar", "ir"};
        int st;
        if (sbAmong(w, w.len, list, pV, &st) >= 0) w.len = st;
    }
    // vowel suffix
    if (w.len > 0) {
        int s;
        uint32_t last = sbBefore(w, w.len, &s);
        if (sbIn(last, aeio) && s >= pV) {
            w.len = s;
            if (w.len > 0 && w.c[w.len - 1] == 'i' && w.len - 1 >= pV) w.len -= 1;
        }
    }
    // ['h'] CG RV delete: RV is tested where CG leaves the cursor, before the c / g.
    if (w.len >= 2 && w.c[w.len - 1] == 'h' && (w.c[w.len - 2] == 'c' || w.c[w.len - 2] == 'g') &&
        w.len - 2 >= pV) {
        w.len -= 1;
    }
    const char* const from[] = {"I", "U"};
    const char* const to[] = {"i", "u"};
    sbMapChars(w, from, to);
}

GG_HD bool sbPortugueseStandard(StemWord& w, int pV, int p1, int p2) {
    const char* const list[] = {"eza", "ezas", "ico", "ica", "icos", "icas", "ismo", "ismos",
        "ável", "ível", "ista", "istas", "oso", "osa", "osos", "osas", "amento",
        "amentos", "imento", "imentos", "adora", "ador", "aça~o", "adoras", "adores",
        "aço~es", "ante", "antes", "ância", // 0..28
        "logía", "logías", // 29, 30
        "uça~o", "uço~es", // 31, 32
        "ência", "ências", // 33, 34
        "amente", // 35
        "mente", // 36
        "idade", "idades", // 37, 38
        "iva", "ivo", "ivas", "ivos", // 39..42
        "ira", "iras"}; // 43, 44
    int st;
    int r = sbAmong(w, w.len, list, 0, &st);
    if (r < 0) return false;
    if (r <= 28) {
        if (st < p2) return false;
        w.len = st;
    } else if (r <= 30) {
        if (st < p2) return false;
        sbReplace(w, st, "log");
    } else if (r <= 32) {
        if (st < p2) return false;
        sbReplace(w, st, "u");
    } else if (r <= 34) {
        if (st < p2) return false;
        sbReplace(w, st, "ente");
    } else if (r == 35) {
        if (st < p1) return false;
        w.len = st;
        const char* const more[] = {"iv", "os", "ic", "ad"};
        int s2;
        int k = sbAmong(w, w.len, more, 0, &s2);
        if (k >= 0 && s2 >= p2) {
            w.len = s2;
            if (k == 0 && sbEndsWith(w, "at") && w.len - 2 >= p2) w.len -= 2;
        }
    } else if (r == 36) {
        if (st < p2) return false;
        w.len = st;
        const char* const more[] = {"ante", "avel", "ível"};
        int s2;
        if (sbAmong(w, w.len, more, 0, &s2) >= 0 && s2 >= p2) w.len = s2;
    } else if (r <= 38) {
        if (st < p2) return false;
        w.len = st;
        const char* const more[] = {"abil", "ic", "iv"};
        int s2;
        if (sbAmong(w, w.len, more, 0, &s2) >= 0 && s2 >= p2) w.len = s2;
    } else if (r <= 42) {
        if (st < p2) return false;
        w.len = st;
        if (sbEndsWith(w, "at") && w.len - 2 >= p2) w.len -= 2;
    } else {
        if (st < pV || st == 0 || w.c[st - 1] != 'e') return false;
        sbReplace(w, st, "ir");
    }
    return true;
}

GG_HD void stemPortuguese(StemWord& w) {
    const char32_t v[] = U"aeiouáéíóúâêô";
    {
        const char* const from[] = {"ã", "õ"};
        const char* const to[] = {"a~", "o~"};
        sbMapChars(w, from, to);
    }
    int pV, p1, p2;
    sbRomanceRegions(w, v, &pV, &p1, &p2);
    bool done = sbPortugueseStandard(w, pV, p1, p2);
    if (!done) {
        const char* const list[] = {"ada", "ida", "ia", "aria", "eria", "iria", "ará", "ara",
            "erá", "era", "irá", "ava", "asse", "esse", "isse", "aste", "este", "iste",
            "ei", "arei", "erei", "irei", "am", "iam", "ariam", "eriam", "iriam", "aram", "eram",
            "iram", "avam", "em", "arem", "erem", "irem", "assem", "essem", "issem", "ado", "ido",
            "ando", "endo", "indo", "ara~o", "era~o", "ira~o", "ar", "er", "ir", "as", "adas",
            "idas", "ias", "arias", "erias", "irias", "arás", "aras", "erás", "eras",
            "irás", "avas", "es", "ardes", "erdes", "irdes", "ares", "eres", "ires", "asses",
            "esses", "isses", "astes", "estes", "istes", "is", "ais", "eis", "íeis",
            "aríeis", "eríeis", "iríeis", "áreis", "areis", "éreis",
            "ereis", "íreis", "ireis", "ásseis", "ésseis", "ísseis",
            "áveis", "ados", "idos", "ámos", "amos", "íamos", "aríamos",
            "eríamos", "iríamos", "áramos", "éramos", "íramos",
            "ávamos", "emos", "aremos", "eremos", "iremos", "ássemos", "êssemos",
            "íssemos", "imos", "armos", "ermos", "irmos", "eu", "iu", "ou", "ira", "iras"};
        int st;
        if (sbAmong(w, w.len, list, pV, &st) >= 0) {
            w.len = st;
            done = true;
        }
    }
    if (done) {
        if (w.len >= 2 && w.c[w.len - 1] == 'i' && w.c[w.len - 2] == 'c' && w.len - 1 >= pV) {
            w.len -= 1;
        }
    } else {
        const char* const list[] = {"os", "a", "i", "o", "á", "í", "ó"};
        int st;
        if (sbAmong(w, w.len, list, 0, &st) >= 0 && st >= pV) w.len = st;
    }
    // residual form
    {
        const char* const list[] = {"e", "é", "ê", "ç"};
        int st;
        int r = sbAmong(w, w.len, list, 0, &st);
        if (r >= 0 && r <= 2) {
            if (st >= pV) {
                w.len = st;
                if (w.len >= 2 && ((w.c[w.len - 1] == 'u' && w.c[w.len - 2] == 'g') ||
                                      (w.c[w.len - 1] == 'i' && w.c[w.len - 2] == 'c')) &&
                    w.len - 1 >= pV) {
                    w.len -= 1;
                }
            }
        } else if (r == 3) {
            sbReplace(w, st, "c");
        }
    }
    const char* const from[] = {"a~", "o~"};
    const char* const to[] = {"ã", "õ"};
    sbMapChars(w, from, to);
}

// ------------------------------------------------------------------ Dutch

GG_HD bool sbDutchUndouble(StemWord& w) {
    if (sbEndsWith(w, "kk") || sbEndsWith(w, "dd") || sbEndsWith(w, "tt")) {
        w.len -= 1;
        return true;
    }
    return false;
}

GG_HD void stemDutch(StemWord& w) {
    const char32_t v[] = U"aeiouyè";
    const char32_t vI[] = U"aeiouyèI";
    const char32_t vj[] = U"aeiouyèj";
    {
        const char* const from[] = {"ä", "á", "ë", "é", "ï", "í",
            "ö", "ó", "ü", "ú"};
        const char* const to[] = {"a", "a", "e", "e", "i", "i", "o", "o", "u", "u"};
        sbMapChars(w, from, to);
    }
    if (w.len > 0 && w.c[0] == 'y') w.c[0] = 'Y';
    {
        int i = 0;
        while (i < w.len) {
            int next;
            uint32_t cp = sbDecode(w, i, &next);
            if (sbIn(cp, v) && next < w.len) {
                if (w.c[next] == 'i' && next + 1 < w.len && sbIn(sbDecode(w, next + 1, nullptr), v)) {
                    w.c[next] = 'I';
                } else if (w.c[next] == 'y') {
                    w.c[next] = 'Y';
                }
            }
            i = next;
        }
    }
    // Regions as in Snowball's dutch.sbl: `try($p1 < 3 $p1 = 3)` compares byte offsets in the
    // UTF-8 implementation (Kuzu's), not characters.
    int p1 = w.len, p2 = w.len;
    {
        int r1 = sbRegion(w, 0, v);
        if (r1 >= 0) {
            p1 = r1 < 3 ? 3 : r1;
            int r2 = sbRegion(w, r1, v);
            p2 = r2 >= 0 ? r2 : w.len;
        }
    }
    auto nonV = [&](int pos) { // char before pos exists and is not a vowel
        return pos > 0 && !sbIn(sbBefore(w, pos, nullptr), v);
    };
    // en_ending on suffix starting at st: returns whether deleted.
    auto enEnding = [&](int st) {
        if (st < p1 || !nonV(st)) return false;
        if (st >= 3 && w.c[st - 3] == 'g' && w.c[st - 2] == 'e' && w.c[st - 1] == 'm') return false;
        w.len = st;
        sbDutchUndouble(w);
        return true;
    };
    bool eFound = false;
    auto eEnding = [&]() {
        eFound = false;
        if (w.len > 0 && w.c[w.len - 1] == 'e' && w.len - 1 >= p1 && nonV(w.len - 1)) {
            w.len -= 1;
            eFound = true;
            sbDutchUndouble(w);
        }
    };
    {
        const char* const list[] = {"heden", "en", "ene", "s", "se"};
        int st;
        int r = sbAmong(w, w.len, list, 0, &st);
        if (r == 0) {
            if (st >= p1) sbReplace(w, st, "heid");
        } else if (r == 1 || r == 2) {
            enEnding(st);
        } else if (r >= 3) {
            if (st >= p1 && st > 0 && !sbIn(sbBefore(w, st, nullptr), vj)) w.len = st;
        }
    }
    eEnding();
    if (sbEndsWith(w, "heid") && w.len - 4 >= p2 && !(w.len >= 5 && w.c[w.len - 5] == 'c')) {
        w.len -= 4;
        if (sbEndsWith(w, "en")) enEnding(w.len - 2);
    }
    {
        const char* const list[] = {"end", "ing", "ig", "lijk", "baar", "bar"};
        int st;
        int r = sbAmong(w, w.len, list, 0, &st);
        if (r == 0 || r == 1) {
            if (st >= p2) {
                w.len = st;
                if (sbEndsWith(w, "ig") && w.len - 2 >= p2 && !(w.len >= 3 && w.c[w.len - 3] == 'e')) {
                    w.len -= 2;
                } else {
                    sbDutchUndouble(w);
                }
            }
        } else if (r == 2) {
            if (st >= p2 && !(st > 0 && w.c[st - 1] == 'e')) w.len = st;
        } else if (r == 3) {
            if (st >= p2) {
                w.len = st;
                eEnding();
            }
        } else if (r == 4) {
            if (st >= p2) w.len = st;
        } else if (r == 5) {
            if (st >= p2 && eFound) w.len = st;
        }
    }
    // undouble vowel: non-v_I, then aa / ee / oo / uu, then non-v
    if (w.len >= 4) {
        int s;
        uint32_t last = sbBefore(w, w.len, &s);
        if (!sbIn(last, vI) && s >= 3) {
            char a = w.c[s - 1], b = w.c[s - 2];
            if (a == b && (a == 'a' || a == 'e' || a == 'o' || a == 'u') && nonV(s - 2)) {
                // delete the second vowel of the pair
                for (int i = s - 1; i < w.len - 1; i++) w.c[i] = w.c[i + 1];
                w.len -= 1;
            }
        }
    }
    const char* const from[] = {"Y", "I"};
    const char* const to[] = {"y", "i"};
    sbMapChars(w, from, to);
}

// ------------------------------------------------------------------ French

GG_HD bool sbFrenchStandard(StemWord& w, int pV, int p1, int p2, const char32_t* v) {
    const char* const list[] = {"ance", "iqUe", "isme", "able", "iste", "eux", "ances", "iqUes",
        "ismes", "ables", "istes", // 0..10
        "atrice", "ateur", "ation", "atrices", "ateurs", "ations", // 11..16
        "logie", "logies", // 17, 18
        "usion", "ution", "usions", "utions", // 19..22
        "ence", "ences", // 23, 24
        "ement", "ements", // 25, 26
        "ité", "ités", // 27, 28
        "if", "ive", "ifs", "ives", // 29..32
        "eaux", // 33
        "aux", // 34
        "euse", "euses", // 35, 36
        "issement", "issements", // 37, 38
        "amment", // 39
        "emment", // 40
        "ment", "ments"}; // 41, 42
    int st;
    int r = sbAmong(w, w.len, list, 0, &st);
    if (r < 0) return false;
    auto icRule = [&]() { // try ( ['ic'] (R2 delete) or <-'iqU' )
        if (sbEndsWith(w, "ic")) {
            int s2 = w.len - 2;
            if (s2 >= p2) w.len = s2;
            else sbReplace(w, s2, "iqU");
        }
    };
    if (r <= 10) {
        if (st < p2) return false;
        w.len = st;
    } else if (r <= 16) {
        if (st < p2) return false;
        w.len = st;
        icRule();
    } else if (r <= 18) {
        if (st < p2) return false;
        sbReplace(w, st, "log");
    } else if (r <= 22) {
        if (st < p2) return false;
        sbReplace(w, st, "u");
    } else if (r <= 24) {
        if (st < p2) return false;
        sbReplace(w, st, "ent");
    } else if (r <= 26) {
        if (st < pV) return false;
        w.len = st;
        const char* const more[] = {"iv", "eus", "abl", "iqU", "ièr", "Ièr"};
        int s2;
        int k = sbAmong(w, w.len, more, 0, &s2);
        if (k == 0) {
            if (s2 >= p2) {
                w.len = s2;
                if (sbEndsWith(w, "at") && w.len - 2 >= p2) w.len -= 2;
            }
        } else if (k == 1) {
            if (s2 >= p2) w.len = s2;
            else if (s2 >= p1) sbReplace(w, s2, "eux");
        } else if (k == 2 || k == 3) {
            if (s2 >= p2) w.len = s2;
        } else if (k >= 4) {
            if (s2 >= pV) sbReplace(w, s2, "i");
        }
    } else if (r <= 28) {
        if (st < p2) return false;
        w.len = st;
        const char* const more[] = {"abil", "ic", "iv"};
        int s2;
        int k = sbAmong(w, w.len, more, 0, &s2);
        if (k == 0) {
            if (s2 >= p2) w.len = s2;
            else sbReplace(w, s2, "abl");
        } else if (k == 1) {
            if (s2 >= p2) w.len = s2;
            else sbReplace(w, s2, "iqU");
        } else if (k == 2) {
            if (s2 >= p2) w.len = s2;
        }
    } else if (r <= 32) {
        if (st < p2) return false;
        w.len = st;
        if (sbEndsWith(w, "at") && w.len - 2 >= p2) {
            w.len -= 2;
            icRule();
        }
    } else if (r == 33) {
        sbReplace(w, st, "eau");
    } else if (r == 34) {
        if (st < p1) return false;
        sbReplace(w, st, "al");
    } else if (r <= 36) {
        if (st >= p2) w.len = st;
        else if (st >= p1) sbReplace(w, st, "eux");
        else return false;
    } else if (r <= 38) {
        if (st < p1 || st == 0 || sbIn(sbBefore(w, st, nullptr), v)) return false;
        w.len = st;
    } else if (r == 39) {
        if (st >= pV) sbReplace(w, st, "ant");
        return false; // fail(...): changes kept, verb suffixes tried next
    } else if (r == 40) {
        if (st >= pV) sbReplace(w, st, "ent");
        return false;
    } else {
        int s1;
        if (st > 0 && sbIn(sbBefore(w, st, &s1), v) && s1 >= pV) w.len = st;
        return false;
    }
    return true;
}

GG_HD void stemFrench(StemWord& w) {
    const char32_t v[] = U"aeiouyâàëéêèïîôûù";
    const char32_t keepWithS[] = U"aiouès";
    // prelude: `repeat goto (...)` leaves the cursor where an alternative matched, so after a
    // replacement every alternative is tried again at the same position.
    {
        int i = 0;
        while (i < w.len) {
            int next;
            uint32_t cp = sbDecode(w, i, &next);
            if (sbIn(cp, v) && next < w.len) {
                char c = w.c[next];
                bool followedByVowel = false;
                if (next + 1 < w.len) followedByVowel = sbIn(sbDecode(w, next + 1, nullptr), v);
                if (c == 'u' && followedByVowel) { w.c[next] = 'U'; continue; }
                if (c == 'i' && followedByVowel) { w.c[next] = 'I'; continue; }
                if (c == 'y') { w.c[next] = 'Y'; continue; }
            }
            if (cp == 0xEB) { w.c[i] = 'H'; w.c[i + 1] = 'e'; continue; }
            if (cp == 0xEF) { w.c[i] = 'H'; w.c[i + 1] = 'i'; continue; }
            if (cp == 'y' && next < w.len && sbIn(sbDecode(w, next, nullptr), v)) {
                w.c[i] = 'Y';
                continue;
            }
            if (cp == 'q' && next < w.len && w.c[next] == 'u') {
                w.c[next] = 'U';
                continue;
            }
            i = next;
        }
    }
    // regions
    int pV = w.len, p1 = w.len, p2 = w.len;
    {
        int i1, i2;
        int r = -1;
        if (w.len > 0) {
            uint32_t c0 = sbDecode(w, 0, &i1);
            if (i1 < w.len) {
                uint32_t c1 = sbDecode(w, i1, &i2);
                if (sbIn(c0, v) && sbIn(c1, v) && i2 < w.len) {
                    int n;
                    sbDecode(w, i2, &n);
                    r = n;
                }
            }
            if (r < 0 && (sbEndsAt(w, 3, "par") || sbEndsAt(w, 3, "col") || sbEndsAt(w, 3, "tap")) &&
                w.len >= 3) {
                r = 3;
            }
            if (r < 0) {
                for (int i = i1; i < w.len;) {
                    int n;
                    if (sbIn(sbDecode(w, i, &n), v)) { r = n; break; }
                    i = n;
                }
            }
        }
        if (r >= 0) pV = r;
        int r1 = sbRegion(w, 0, v);
        if (r1 >= 0) {
            p1 = r1;
            int r2 = sbRegion(w, r1, v);
            if (r2 >= 0) p2 = r2;
        }
    }
    bool done = sbFrenchStandard(w, pV, p1, p2, v);
    if (!done) {
        const char* const list[] = {"îmes", "ît", "îtes", "i", "ie", "ies", "ir",
            "ira", "irai", "iraIent", "irais", "irait", "iras", "irent", "irez", "iriez", "irions",
            "irons", "iront", "is", "issaIent", "issais", "issait", "issant", "issante",
            "issantes", "issants", "isse", "issent", "isses", "issez", "issiez", "issions",
            "issons", "it"};
        int st;
        if (sbAmong(w, w.len, list, pV, &st) >= 0 && st > 0) {
            int s1;
            uint32_t b = sbBefore(w, st, &s1);
            // The limit at pV also binds the action: the checked character lies after pV.
            if (s1 >= pV && b != 'H' && !sbIn(b, v)) {
                w.len = st;
                done = true;
            }
        }
    }
    if (!done) {
        const char* const list[] = {"ions", // 0
            "é", "ée", "ées", "és", "èrent", "er", "era", "erai",
            "eraIent", "erais", "erait", "eras", "erez", "eriez", "erions", "erons", "eront", "ez",
            "iez", // 1..19
            "âmes", "ât", "âtes", "a", "ai", "aIent", "ais", "ait", "ant", "ante",
            "antes", "ants", "as", "asse", "assent", "asses", "assiez", "assions"}; // 20..
        int st;
        int r = sbAmong(w, w.len, list, pV, &st);
        if (r == 0) {
            if (st >= p2) {
                w.len = st;
                done = true;
            }
        } else if (r >= 1 && r <= 19) {
            w.len = st;
            done = true;
        } else if (r >= 20) {
            w.len = st;
            if (w.len > 0 && w.c[w.len - 1] == 'e' && w.len - 1 >= pV) w.len -= 1;
            done = true;
        }
    }
    if (done) {
        if (w.len > 0 && w.c[w.len - 1] == 'Y') {
            w.c[w.len - 1] = 'i';
        } else if (sbEndsWith(w, "ç")) {
            sbReplace(w, w.len - 2, "c");
        }
    } else {
        // residual suffix
        if (w.len > 0 && w.c[w.len - 1] == 's') {
            int st = w.len - 1;
            bool ok = st >= 2 && w.c[st - 2] == 'H' && w.c[st - 1] == 'i';
            if (!ok && st > 0) ok = !sbIn(sbBefore(w, st, nullptr), keepWithS);
            if (ok) w.len = st;
        }
        const char* const list[] = {"ion", "ier", "ière", "Ier", "Ière", "e",
            "ë"};
        int st;
        int r = sbAmong(w, w.len, list, pV, &st);
        if (r == 0) {
            if (st >= p2 && st - 1 >= pV && (w.c[st - 1] == 's' || w.c[st - 1] == 't')) w.len = st;
        } else if (r >= 1 && r <= 4) {
            sbReplace(w, st, "i");
        } else if (r == 5) {
            w.len = st;
        } else if (r == 6) {
            if (st - 2 >= pV && w.c[st - 2] == 'g' && w.c[st - 1] == 'u') w.len = st;
        }
    }
    // un_double
    if (sbEndsWith(w, "enn") || sbEndsWith(w, "onn") || sbEndsWith(w, "ett") ||
        sbEndsWith(w, "ell") || sbEndsWith(w, "eill")) {
        w.len -= 1;
    }
    // un_accent: at least one non-vowel at the end, then é / è -> e
    {
        int i = w.len;
        int count = 0;
        while (i > 0) {
            int s;
            uint32_t cp = sbBefore(w, i, &s);
            if (sbIn(cp, v)) break;
            i = s;
            count++;
        }
        if (count >= 1 && i > 0) {
            int s;
            uint32_t cp = sbBefore(w, i, &s);
            if (cp == 0xE9 || cp == 0xE8) sbReplaceRange(w, s, i, "e");
        }
    }
    // postlude
    {
        const char* const from[] = {"I", "U", "Y", "He", "Hi", "H"};
        const char* const to[] = {"i", "u", "y", "ë", "ï", ""};
        sbMapChars(w, from, to);
    }
}

} // namespace creekdb::graph::detail
