#pragma once

// Snowball stemmers as host / device functions over byte buffers: "english" (Porter2) and the
// original "porter". Words are lowercase; bytes >= 0x80 (UTF-8 of non-ASCII letters) count as
// non-vowels. Words longer than kMaxStemWord bytes are left unchanged.

#include <cstdint>

#include "common/gpu.h"

namespace creekdb::graph::detail {

constexpr int kMaxStemWord = 96;

struct StemWord {
    char c[kMaxStemWord + 1];
    int len;   // limit
    bool yFound;
};

GG_HD bool stemIsVowel(char ch) {
    return ch == 'a' || ch == 'e' || ch == 'i' || ch == 'o' || ch == 'u' || ch == 'y';
}

GG_HD bool stemEndsWith(const StemWord& w, int end, const char* s, int n) {
    if (end < n) {
        return false;
    }
    for (int i = 0; i < n; i++) {
        if (w.c[end - n + i] != s[i]) {
            return false;
        }
    }
    return true;
}

GG_HD int stemLen(const char* s) {
    int n = 0;
    while (s[n]) n++;
    return n;
}

// Replace w[start, len) by s.
GG_HD void stemReplace(StemWord& w, int start, const char* s) {
    int n = stemLen(s);
    for (int i = 0; i < n; i++) w.c[start + i] = s[i];
    w.len = start + n;
}

// Position after "gopast v, gopast non-v" from `from`, or len.
GG_HD int stemRegion(const StemWord& w, int from) {
    int i = from;
    while (i < w.len && !stemIsVowel(w.c[i])) i++;
    if (i >= w.len) return w.len;
    while (i < w.len && stemIsVowel(w.c[i])) i++;
    if (i >= w.len) return w.len;
    return i + 1;
}

GG_HD bool stemVowelBefore(const StemWord& w, int end) {
    for (int i = 0; i < end; i++) {
        if (stemIsVowel(w.c[i])) return true;
    }
    return false;
}

// Short syllable ending at position end (exclusive). english: also vowel at start + non-vowel.
GG_HD bool stemShortV(const StemWord& w, int end, bool english) {
    // non-v_WXY v non-v (read forward: non-v, v, non-v_WXY) ending at end
    if (end >= 3) {
        char a = w.c[end - 3], b = w.c[end - 2], c = w.c[end - 1];
        if (!stemIsVowel(a) && stemIsVowel(b) && !stemIsVowel(c) && c != 'w' && c != 'x' &&
            c != 'Y') {
            return true;
        }
    }
    if (english && end == 2) {
        return stemIsVowel(w.c[0]) && !stemIsVowel(w.c[1]);
    }
    return false;
}

GG_HD void stemMarkY(StemWord& w) {
    w.yFound = false;
    if (w.len > 0 && w.c[0] == 'y') {
        w.c[0] = 'Y';
        w.yFound = true;
    }
    for (int i = 1; i < w.len; i++) {
        if (w.c[i] == 'y' && stemIsVowel(w.c[i - 1])) {
            w.c[i] = 'Y';
            w.yFound = true;
        }
    }
}

GG_HD void stemUnmarkY(StemWord& w) {
    for (int i = 0; i < w.len; i++) {
        if (w.c[i] == 'Y') w.c[i] = 'y';
    }
}

GG_HD bool stemIsDouble(const StemWord& w) {
    if (w.len < 2) return false;
    char a = w.c[w.len - 1];
    if (a != w.c[w.len - 2]) return false;
    return a == 'b' || a == 'd' || a == 'f' || a == 'g' || a == 'm' || a == 'n' || a == 'p' ||
           a == 'r' || a == 't';
}

// Step 1b tail shared by both algorithms, after deleting ed / ing.
GG_HD void stemStep1bTail(StemWord& w, int p1, bool english) {
    if (stemEndsWith(w, w.len, "at", 2) || stemEndsWith(w, w.len, "bl", 2) ||
        stemEndsWith(w, w.len, "iz", 2)) {
        w.c[w.len++] = 'e';
    } else if (stemIsDouble(w)) {
        w.len--;
    } else if (p1 >= w.len && stemShortV(w, w.len, english)) {
        w.c[w.len++] = 'e';
    }
}

struct StemRule {
    const char* suffix;
    const char* replacement; // nullptr: special handling by index
};

// Longest matching suffix among rules (Snowball `among`): index or -1.
template <int N>
GG_HD int stemLongest(const StemWord& w, const StemRule (&rules)[N]) {
    int best = -1, bestLen = 0;
    for (int i = 0; i < N; i++) {
        int n = stemLen(rules[i].suffix);
        if (n > bestLen && stemEndsWith(w, w.len, rules[i].suffix, n)) {
            best = i;
            bestLen = n;
        }
    }
    return best;
}

GG_HD bool stemValidLi(char c) {
    return c == 'c' || c == 'd' || c == 'e' || c == 'g' || c == 'h' || c == 'k' || c == 'm' ||
           c == 'n' || c == 'r' || c == 't';
}

GG_HD bool stemWordIs(const StemWord& w, const char* s) {
    int n = stemLen(s);
    return w.len == n && stemEndsWith(w, n, s, n);
}

// ------------------------------------------------------------------ english (Porter2)

GG_HD void stemEnglish(StemWord& w) {
    // exception1
    {
        const char* from[] = {"skis", "skies", "dying", "lying", "tying", "idly", "gently", "ugly",
            "early", "only", "singly", "sky", "news", "howe", "atlas", "cosmos", "bias", "andes"};
        const char* to[] = {"ski", "sky", "die", "lie", "tie", "idl", "gentl", "ugli", "earli",
            "onli", "singl", "sky", "news", "howe", "atlas", "cosmos", "bias", "andes"};
        for (int i = 0; i < 18; i++) {
            if (stemWordIs(w, from[i])) {
                stemReplace(w, 0, to[i]);
                return;
            }
        }
    }
    if (w.len < 3) {
        return;
    }
    stemMarkY(w);
    // mark_regions
    int p1 = w.len, p2 = w.len;
    {
        int start = -1;
        if (w.len >= 5 && stemEndsWith(w, 5, "gener", 5)) start = 5;
        else if (w.len >= 6 && stemEndsWith(w, 6, "commun", 6)) start = 6;
        else if (w.len >= 5 && stemEndsWith(w, 5, "arsen", 5)) start = 5;
        p1 = start >= 0 ? start : stemRegion(w, 0);
        p2 = stemRegion(w, p1);
    }
    // Step 1a
    {
        static constexpr StemRule rules[] = {{"sses", "ss"}, {"ied", nullptr}, {"ies", nullptr},
            {"s", nullptr}, {"us", ""}, {"ss", ""}};
        int r = stemLongest(w, rules);
        if (r == 0) {
            w.len -= 2;
        } else if (r == 1 || r == 2) {
            int start = w.len - 3;
            stemReplace(w, start, start >= 2 ? "i" : "ie");
        } else if (r == 3) {
            // next gopast v: a vowel before the letter preceding the s
            if (w.len >= 2 && stemVowelBefore(w, w.len - 2)) {
                w.len -= 1;
            }
        }
    }
    // exception2
    {
        const char* inv[] = {"inning", "outing", "canning", "herring", "earring", "proceed",
            "exceed", "succeed"};
        for (int i = 0; i < 8; i++) {
            if (stemWordIs(w, inv[i])) {
                stemUnmarkY(w);
                return;
            }
        }
    }
    // Step 1b
    {
        static constexpr StemRule rules[] = {{"eed", nullptr}, {"eedly", nullptr},
            {"ed", nullptr}, {"edly", nullptr}, {"ing", nullptr}, {"ingly", nullptr}};
        int r = stemLongest(w, rules);
        if (r == 0 || r == 1) {
            int start = w.len - stemLen(rules[r].suffix);
            if (start >= p1) {
                stemReplace(w, start, "ee");
            }
        } else if (r >= 2) {
            int start = w.len - stemLen(rules[r].suffix);
            if (stemVowelBefore(w, start)) {
                w.len = start;
                stemStep1bTail(w, p1, true);
            }
        }
    }
    // Step 1c
    if (w.len >= 3 && (w.c[w.len - 1] == 'y' || w.c[w.len - 1] == 'Y') &&
        !stemIsVowel(w.c[w.len - 2])) {
        w.c[w.len - 1] = 'i';
    }
    // Step 2
    {
        static constexpr StemRule rules[] = {{"tional", "tion"}, {"enci", "ence"},
            {"anci", "ance"}, {"abli", "able"}, {"entli", "ent"}, {"izer", "ize"},
            {"ization", "ize"}, {"ational", "ate"}, {"ation", "ate"}, {"ator", "ate"},
            {"alism", "al"}, {"aliti", "al"}, {"alli", "al"}, {"fulness", "ful"},
            {"ousli", "ous"}, {"ousness", "ous"}, {"iveness", "ive"}, {"iviti", "ive"},
            {"biliti", "ble"}, {"bli", "ble"}, {"ogi", nullptr}, {"fulli", "ful"},
            {"lessli", "less"}, {"li", nullptr}};
        int r = stemLongest(w, rules);
        if (r >= 0) {
            int start = w.len - stemLen(rules[r].suffix);
            if (start >= p1) {
                if (r == 20) {
                    if (start >= 1 && w.c[start - 1] == 'l') stemReplace(w, start, "og");
                } else if (r == 23) {
                    if (start >= 1 && stemValidLi(w.c[start - 1])) w.len = start;
                } else {
                    stemReplace(w, start, rules[r].replacement);
                }
            }
        }
    }
    // Step 3
    {
        static constexpr StemRule rules[] = {{"tional", "tion"}, {"ational", "ate"},
            {"alize", "al"}, {"icate", "ic"}, {"iciti", "ic"}, {"ical", "ic"}, {"ful", ""},
            {"ness", ""}, {"ative", nullptr}};
        int r = stemLongest(w, rules);
        if (r >= 0) {
            int start = w.len - stemLen(rules[r].suffix);
            if (start >= p1) {
                if (r == 8) {
                    if (start >= p2) w.len = start;
                } else {
                    stemReplace(w, start, rules[r].replacement);
                }
            }
        }
    }
    // Step 4
    {
        static constexpr StemRule rules[] = {{"al", ""}, {"ance", ""}, {"ence", ""}, {"er", ""},
            {"ic", ""}, {"able", ""}, {"ible", ""}, {"ant", ""}, {"ement", ""}, {"ment", ""},
            {"ent", ""}, {"ism", ""}, {"ate", ""}, {"iti", ""}, {"ous", ""}, {"ive", ""},
            {"ize", ""}, {"ion", nullptr}};
        int r = stemLongest(w, rules);
        if (r >= 0) {
            int start = w.len - stemLen(rules[r].suffix);
            if (start >= p2) {
                if (r == 17) {
                    if (start >= 1 && (w.c[start - 1] == 's' || w.c[start - 1] == 't')) {
                        w.len = start;
                    }
                } else {
                    w.len = start;
                }
            }
        }
    }
    // Step 5
    if (w.len >= 1 && w.c[w.len - 1] == 'e') {
        int start = w.len - 1;
        if (start >= p2 || (start >= p1 && !stemShortV(w, start, true))) {
            w.len = start;
        }
    } else if (w.len >= 1 && w.c[w.len - 1] == 'l') {
        int start = w.len - 1;
        if (start >= p2 && start >= 1 && w.c[start - 1] == 'l') {
            w.len = start;
        }
    }
    stemUnmarkY(w);
}

// ------------------------------------------------------------------ porter

GG_HD void stemPorter(StemWord& w) {
    // Snowball's porter has no minimum length ("as" -> "a", "s" -> "").
    if (w.len == 0) {
        return;
    }
    stemMarkY(w);
    int p1 = stemRegion(w, 0);
    int p2 = stemRegion(w, p1);
    // Step 1a
    {
        static constexpr StemRule rules[] = {{"sses", "ss"}, {"ies", "i"}, {"ss", "ss"},
            {"s", ""}};
        int r = stemLongest(w, rules);
        if (r >= 0) {
            stemReplace(w, w.len - stemLen(rules[r].suffix), rules[r].replacement);
        }
    }
    // Step 1b
    {
        static constexpr StemRule rules[] = {{"eed", nullptr}, {"ed", nullptr},
            {"ing", nullptr}};
        int r = stemLongest(w, rules);
        if (r == 0) {
            int start = w.len - 3;
            if (start >= p1) stemReplace(w, start, "ee");
        } else if (r > 0) {
            int start = w.len - stemLen(rules[r].suffix);
            if (stemVowelBefore(w, start)) {
                w.len = start;
                stemStep1bTail(w, p1, false);
            }
        }
    }
    // Step 1c
    if (w.len >= 1 && (w.c[w.len - 1] == 'y' || w.c[w.len - 1] == 'Y') &&
        stemVowelBefore(w, w.len - 1)) {
        w.c[w.len - 1] = 'i';
    }
    // Step 2
    {
        static constexpr StemRule rules[] = {{"tional", "tion"}, {"enci", "ence"},
            {"anci", "ance"}, {"abli", "able"}, {"entli", "ent"}, {"eli", "e"}, {"izer", "ize"},
            {"ization", "ize"}, {"ational", "ate"}, {"ation", "ate"}, {"ator", "ate"},
            {"alli", "al"}, {"alism", "al"}, {"aliti", "al"}, {"ousli", "ous"},
            {"ousness", "ous"}, {"iveness", "ive"}, {"iviti", "ive"}, {"biliti", "ble"},
            {"fulness", "ful"}};
        int r = stemLongest(w, rules);
        if (r >= 0) {
            int start = w.len - stemLen(rules[r].suffix);
            if (start >= p1) stemReplace(w, start, rules[r].replacement);
        }
    }
    // Step 3
    {
        static constexpr StemRule rules[] = {{"alize", "al"}, {"icate", "ic"}, {"iciti", "ic"},
            {"ical", "ic"}, {"ative", ""}, {"ful", ""}, {"ness", ""}};
        int r = stemLongest(w, rules);
        if (r >= 0) {
            int start = w.len - stemLen(rules[r].suffix);
            if (start >= p1) stemReplace(w, start, rules[r].replacement);
        }
    }
    // Step 4
    {
        static constexpr StemRule rules[] = {{"al", ""}, {"ance", ""}, {"ence", ""}, {"er", ""},
            {"ic", ""}, {"able", ""}, {"ible", ""}, {"ant", ""}, {"ement", ""}, {"ment", ""},
            {"ent", ""}, {"ou", ""}, {"ism", ""}, {"ate", ""}, {"iti", ""}, {"ous", ""},
            {"ive", ""}, {"ize", ""}, {"ion", nullptr}};
        int r = stemLongest(w, rules);
        if (r >= 0) {
            int start = w.len - stemLen(rules[r].suffix);
            if (start >= p2) {
                if (r == 18) {
                    if (start >= 1 && (w.c[start - 1] == 's' || w.c[start - 1] == 't')) {
                        w.len = start;
                    }
                } else {
                    w.len = start;
                }
            }
        }
    }
    // Step 5a
    if (w.len >= 1 && w.c[w.len - 1] == 'e') {
        int start = w.len - 1;
        if (start >= p2 || (start >= p1 && !stemShortV(w, start, false))) {
            w.len = start;
        }
    }
    // Step 5b
    if (w.len >= 2 && w.c[w.len - 1] == 'l' && w.c[w.len - 2] == 'l' && w.len - 1 >= p2) {
        w.len -= 1;
    }
    stemUnmarkY(w);
}

} // namespace creekdb::graph::detail
