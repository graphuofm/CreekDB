#pragma once

// JSON documents as node tapes on the GPU (guide/09 XT-41), for the functions that look at a
// document as a tree: JSON_CONTAINS, JSON_STRUCTURE, JSON_MERGE_PATCH. A tape lists the values of
// one document in document order, so a subtree is a contiguous range and a node's children come
// after it. One thread handles one row, with no recursion: everything a walk needs is in links
// stored in per-row ranges of scratch buffers the caller sizes from the tape's node count.
//
// Results follow the reference implementation (checked against its shell).

#include <cstdint>

#include "extension/json/json_device.cuh"

namespace creekdb::json {

struct TapeNode {
    int32_t begin;  // the value's bytes in the document
    int32_t end;
    int32_t key;    // an object member's key (at its opening quote), -1 otherwise
    int32_t next;   // the tape index after this subtree: the next sibling, if there is one
    int32_t parent; // -1 for the root
};

// Counts (out == nullptr) or writes the nodes of the validated value [vb, ve) of `doc`.
__device__ inline int32_t buildTape(const char* doc, const char* vb, const char* ve, TapeNode* out) {
    int32_t n = 0;
    int32_t open = -1; // the innermost open container
    int32_t key = -1;
    const char* p = vb;
    while (true) {
        p = skipWs(p, ve);
        if (p >= ve) {
            return n;
        }
        const char c = *p;
        if (c == ',') {
            ++p;
            continue;
        }
        if (c == '}' || c == ']') {
            ++p;
            if (out) {
                out[open].end = static_cast<int32_t>(p - doc);
                out[open].next = n;
                open = out[open].parent;
            }
            continue;
        }
        const bool container = c == '{' || c == '[';
        const char* q = p + 1;
        if (!container) {
            q = skipScalar(p, ve);
            if (c == '"') {
                const char* r = skipWs(q, ve);
                if (r < ve && *r == ':') {
                    key = static_cast<int32_t>(p - doc);
                    p = r + 1;
                    continue;
                }
            }
        }
        if (out) {
            out[n] = TapeNode{static_cast<int32_t>(p - doc), static_cast<int32_t>(q - doc), key, n + 1, open};
            if (container) {
                open = n;
            }
        }
        key = -1;
        ++n;
        p = q;
    }
}

// Two validated strings (at their opening quotes) with the same decoded bytes?
__device__ inline bool sameString(const char* a, const char* b) {
    char bufA[4];
    char bufB[4];
    const char* pa = a + 1;
    const char* pb = b + 1;
    int ia = 0, na = 0, ib = 0, nb = 0;
    while (true) {
        if (ia == na) {
            na = decodeNext(pa, bufA);
            ia = 0;
        }
        if (ib == nb) {
            nb = decodeNext(pb, bufB);
            ib = 0;
        }
        if (na == 0 || nb == 0) {
            return na == 0 && nb == 0;
        }
        if (bufA[ia++] != bufB[ib++]) {
            return false;
        }
    }
}

enum NumberClass : uint8_t { NUMBER_UNSIGNED, NUMBER_INTEGER, NUMBER_DOUBLE };

// Non-negative integers that fit 64 bits are unsigned, negative ones that fit are integers (-0 too),
// everything else is a double.
__device__ inline NumberClass classifyNumber(const char* p, const char* e, uint64_t& u, int64_t& i) {
    u = 0;
    i = 0;
    const bool negative = *p == '-';
    unsigned __int128 m = 0;
    for (const char* q = negative ? p + 1 : p; q < e; ++q) {
        if (!isDigit(*q)) {
            return NUMBER_DOUBLE;
        }
        m = m * 10 + static_cast<unsigned>(*q - '0');
        if (m > static_cast<unsigned __int128>(UINT64_MAX)) {
            return NUMBER_DOUBLE;
        }
    }
    if (!negative) {
        u = static_cast<uint64_t>(m);
        return NUMBER_UNSIGNED;
    }
    if (m > (static_cast<unsigned __int128>(1) << 63)) {
        return NUMBER_DOUBLE;
    }
    i = static_cast<int64_t>(static_cast<uint64_t>(0) - static_cast<uint64_t>(m));
    return NUMBER_INTEGER;
}

__device__ inline bool isNumberStart(char c) {
    return c == '-' || isDigit(c);
}

// Integers compare by value, doubles by their bits, and an integer never equals a double.
__device__ inline bool numbersEqual(const char* a, const char* ae, const char* b, const char* be) {
    uint64_t ua, ub;
    int64_t ia, ib;
    const NumberClass ca = classifyNumber(a, ae, ua, ia);
    const NumberClass cb = classifyNumber(b, be, ub, ib);
    if (ca == NUMBER_DOUBLE || cb == NUMBER_DOUBLE) {
        if (ca != cb) {
            return false;
        }
        if (ae - a == be - b) { // the same token is the same number, whatever it rounds to
            const char* x = a;
            const char* y = b;
            while (x < ae && *x == *y) {
                ++x;
                ++y;
            }
            if (x == ae) {
                return true;
            }
        }
        const union { double d; uint64_t bits; } da{numberValue(a, ae)}, db{numberValue(b, be)};
        return da.bits == db.bits;
    }
    if (ca == cb) {
        return ca == NUMBER_INTEGER ? ia == ib : ua == ub;
    }
    return ca == NUMBER_INTEGER ? ia >= 0 && static_cast<uint64_t>(ia) == ub
                                : ib >= 0 && static_cast<uint64_t>(ib) == ua;
}

// ----------------------------------------------------------------------------------- JSON_CONTAINS

// Scratch words for a haystack of h nodes and a needle of n nodes: two bits per pair of nodes.
__device__ inline int64_t containsWords(int32_t h, int32_t n) {
    return (static_cast<int64_t>(h) * n * 2 + 63) / 64;
}

// JSON_CONTAINS(haystack, needle): the needle matches some value of the haystack, at any depth.
// Matching itself does not search deeper: an array needle's elements each match a direct element,
// an object needle's members each match the first member of that name; strict equality also counts.
// Pairs are filled from the last node to the first, because a node's descendants come after it.
struct ContainsTable {
    const char* hd;
    const TapeNode* h;
    int32_t hn;
    const char* nd;
    const TapeNode* n;
    int32_t nn;
    uint64_t* bits; // zeroed

    __device__ int64_t index(int32_t hi, int32_t ni) const {
        return (static_cast<int64_t>(hi) * nn + ni) * 2;
    }
    __device__ bool get(int64_t b) const {
        return (bits[b >> 6] >> (b & 63)) & 1;
    }
    __device__ void set(int64_t b) const {
        bits[b >> 6] |= uint64_t{1} << (b & 63);
    }
    __device__ bool equalAt(int32_t hi, int32_t ni) const { return get(index(hi, ni)); }
    __device__ bool matchAt(int32_t hi, int32_t ni) const { return get(index(hi, ni) + 1); }
    __device__ bool sameKey(int32_t hm, int32_t nm) const {
        return sameString(hd + h[hm].key, nd + n[nm].key);
    }

    __device__ bool strictlyEqual(int32_t hi, int32_t ni) const {
        const char hc = hd[h[hi].begin];
        const char nc = nd[n[ni].begin];
        if (isNumberStart(hc) && isNumberStart(nc)) {
            return numbersEqual(hd + h[hi].begin, hd + h[hi].end, nd + n[ni].begin, nd + n[ni].end);
        }
        if (hc != nc) {
            return false;
        }
        if (hc == '"') {
            return sameString(hd + h[hi].begin, nd + n[ni].begin);
        }
        const int32_t hEnd = h[hi].next;
        const int32_t nEnd = n[ni].next;
        if (hc == '[') {
            int32_t c = hi + 1;
            int32_t m = ni + 1;
            for (; c < hEnd && m < nEnd; c = h[c].next, m = n[m].next) {
                if (!equalAt(c, m)) {
                    return false;
                }
            }
            return c == hEnd && m == nEnd;
        }
        if (hc != '{') {
            return true; // the literals: the first letter tells them apart
        }
        int32_t hCount = 0;
        int32_t nCount = 0;
        for (int32_t c = hi + 1; c < hEnd; c = h[c].next) {
            ++hCount;
        }
        for (int32_t m = ni + 1; m < nEnd; m = n[m].next) {
            ++nCount;
        }
        if (hCount != nCount) {
            return false;
        }
        // Each member finds its counterpart searching on from the previous match, wrapping around;
        // this only matters for duplicate names.
        int32_t cursor = ni + 1;
        for (int32_t c = hi + 1; c < hEnd; c = h[c].next) {
            int32_t m = cursor;
            bool found = false;
            for (int32_t tried = 0; tried < nCount; ++tried) {
                if (m >= nEnd) {
                    m = ni + 1;
                }
                if (sameKey(c, m)) {
                    found = true;
                    break;
                }
                m = n[m].next;
            }
            if (!found || !equalAt(c, m)) {
                return false;
            }
            cursor = n[m].next;
        }
        return true;
    }
    __device__ bool matches(int32_t hi, int32_t ni) const {
        const char hc = hd[h[hi].begin];
        const char nc = nd[n[ni].begin];
        if (hc != nc || (nc != '{' && nc != '[')) {
            return false;
        }
        for (int32_t m = ni + 1; m < n[ni].next; m = n[m].next) {
            bool found = false;
            for (int32_t c = hi + 1; c < h[hi].next && !found; c = h[c].next) {
                if (nc == '[') {
                    found = matchAt(c, m);
                } else if (sameKey(c, m)) {
                    if (!matchAt(c, m)) {
                        return false;
                    }
                    found = true;
                }
            }
            if (!found) {
                return false;
            }
        }
        return true;
    }
    __device__ bool run() const {
        for (int32_t hi = hn - 1; hi >= 0; --hi) {
            for (int32_t ni = nn - 1; ni >= 0; --ni) {
                const bool equal = strictlyEqual(hi, ni);
                const bool match = equal || matches(hi, ni);
                if (equal) {
                    set(index(hi, ni));
                }
                if (match) {
                    if (ni == 0) {
                        return true;
                    }
                    set(index(hi, ni) + 1);
                }
            }
        }
        return false;
    }
};

// ---------------------------------------------------------------------------------- JSON_STRUCTURE

enum ShapeKind : uint8_t { SHAPE_ANY, SHAPE_BOOL, SHAPE_INT, SHAPE_DOUBLE, SHAPE_STRING, SHAPE_LIST, SHAPE_STRUCT };

// The type of all values at one schema path of a document. Values are folded into their path in
// document order, which gives the same result as combining finished types: integer widening does
// not depend on grouping, STRING absorbs and ANY (null) is neutral. Only duplicate member names
// inside nested lists can tell the two apart.
struct ShapeNode {
    int32_t parent;
    int32_t first; // LIST: the element's shape; STRUCT: the first field
    int32_t last;
    int32_t next; // the next field of the parent STRUCT
    int32_t key;  // this field's name in the document
    uint8_t kind;
    bool isSigned; // SHAPE_INT
    uint8_t bits;  // SHAPE_INT: 8 .. 128
};

__device__ inline void unifyValue(ShapeNode& a, const char* doc, const TapeNode& v) {
    const char c = doc[v.begin];
    uint8_t kind = SHAPE_STRING;
    bool isSigned = false;
    uint8_t bits = 8;
    switch (c) {
    case 'n': return; // null: no information
    case 't':
    case 'f': kind = SHAPE_BOOL; break;
    case '"': kind = SHAPE_STRING; break;
    case '[': kind = SHAPE_LIST; break;
    case '{': kind = SHAPE_STRUCT; break;
    default: {
        uint64_t u;
        int64_t i;
        const NumberClass number = classifyNumber(doc + v.begin, doc + v.end, u, i);
        if (number == NUMBER_DOUBLE) {
            kind = SHAPE_DOUBLE;
        } else if (number == NUMBER_UNSIGNED) {
            kind = SHAPE_INT;
            bits = u <= UINT8_MAX ? 8 : u <= UINT16_MAX ? 16 : u <= UINT32_MAX ? 32 : 64;
        } else {
            kind = SHAPE_INT;
            isSigned = true;
            bits = i >= INT8_MIN ? 8 : i >= INT16_MIN ? 16 : i >= INT32_MIN ? 32 : 64;
        }
    }
    }
    if (a.kind == SHAPE_ANY) {
        a.kind = kind;
        a.isSigned = isSigned;
        a.bits = bits;
    } else if (a.kind == SHAPE_INT && kind == SHAPE_INT) {
        if (a.isSigned == isSigned) {
            a.bits = a.bits > bits ? a.bits : bits;
        } else {
            const int unsignedBits = (a.isSigned ? bits : a.bits) * 2;
            const int signedBits = a.isSigned ? a.bits : bits;
            a.isSigned = true;
            a.bits = static_cast<uint8_t>(signedBits > unsignedBits ? signedBits : unsignedBits);
        }
    } else if ((a.kind == SHAPE_INT || a.kind == SHAPE_DOUBLE) && (kind == SHAPE_INT || kind == SHAPE_DOUBLE)) {
        a.kind = SHAPE_DOUBLE;
    } else if (a.kind != kind || (kind != SHAPE_BOOL && kind != SHAPE_LIST && kind != SHAPE_STRUCT)) {
        a.kind = SHAPE_STRING;
    }
}

// One level of the walk over (value, shape) pairs.
struct ShapeFrame {
    int32_t value;
    int32_t shape;
    int32_t cursor;
    int32_t existing; // SHAPE_STRUCT: the last field from before this object, -1 if none
    bool members;     // SHAPE_STRUCT: past the existing fields, adding the object's new names
};

// Folds a document into `shapes` (room for `capacity` nodes). Each field that exists takes the
// object's first member of its name, and members with new names become new fields, every one of
// them: duplicate names stay apart within an object. Without duplicate names a document has at most
// one shape per node; with them a member can go into several fields, so this returns false when
// `capacity` is too small. `frames` has one entry per tape node.
__device__ inline bool buildShapes(const char* doc, const TapeNode* t, ShapeNode* shapes, int64_t capacity,
    ShapeFrame* frames) {
    int64_t count = 1;
    shapes[0] = ShapeNode{-1, -1, -1, -1, -1, SHAPE_ANY, false, 8};
    int32_t depth = 0;
    int32_t value = 0; // entering this value and shape, -1 when resuming the top frame
    int32_t shape = 0;
    while (true) {
        if (value >= 0) {
            unifyValue(shapes[shape], doc, t[value]);
            const uint8_t kind = shapes[shape].kind;
            if (kind == SHAPE_LIST) {
                frames[depth++] = ShapeFrame{value, shape, value + 1, -1, false};
            } else if (kind == SHAPE_STRUCT) {
                const int32_t existing = shapes[shape].last;
                frames[depth++] = ShapeFrame{value, shape, existing >= 0 ? shapes[shape].first : value + 1, existing,
                                             existing < 0};
            }
            value = -1;
        }
        if (depth == 0) {
            return true;
        }
        ShapeFrame& f = frames[depth - 1];
        const int32_t end = t[f.value].next;
        ShapeNode& s = shapes[f.shape];
        if (s.kind == SHAPE_LIST) {
            if (f.cursor >= end) {
                --depth;
                continue;
            }
            if (s.first < 0) {
                if (count == capacity) {
                    return false;
                }
                const int32_t c = static_cast<int32_t>(count++);
                shapes[c] = ShapeNode{f.shape, -1, -1, -1, -1, SHAPE_ANY, false, 8};
                s.first = s.last = c;
            }
            value = f.cursor;
            shape = s.first;
            f.cursor = t[f.cursor].next;
            continue;
        }
        if (!f.members) {
            const int32_t field = f.cursor;
            f.members = field == f.existing;
            f.cursor = f.members ? f.value + 1 : shapes[field].next;
            for (int32_t m = f.value + 1; m < end; m = t[m].next) {
                if (sameString(doc + shapes[field].key, doc + t[m].key)) {
                    value = m;
                    shape = field;
                    break;
                }
            }
            continue;
        }
        if (f.cursor >= end) {
            --depth;
            continue;
        }
        const int32_t m = f.cursor;
        f.cursor = t[m].next;
        bool known = false;
        if (f.existing >= 0) {
            for (int32_t field = s.first;; field = shapes[field].next) {
                known = sameString(doc + shapes[field].key, doc + t[m].key);
                if (known || field == f.existing) {
                    break;
                }
            }
        }
        if (known) {
            continue;
        }
        if (count == capacity) {
            return false;
        }
        const int32_t c = static_cast<int32_t>(count++);
        shapes[c] = ShapeNode{f.shape, -1, -1, -1, t[m].key, SHAPE_ANY, false, 8};
        if (s.first < 0) {
            s.first = c;
        } else {
            shapes[s.last].next = c;
        }
        s.last = c;
        value = m;
        shape = c;
    }
}

// Text output that only counts when out is null.
struct JsonEmit {
    char* out;
    int64_t len = 0; // 64 bits: see escapeBytes

    __device__ char* here() const { return out ? out + len : nullptr; }
    __device__ void text(const char* s) {
        for (; *s; ++s) {
            if (out) {
                out[len] = *s;
            }
            ++len;
        }
    }
    __device__ void ch(char c) {
        if (out) {
            out[len] = c;
        }
        ++len;
    }
};

// The type name: UINT8, STRING, UINT8[], STRUCT(a UINT8, b STRING[]), ...
__device__ inline int64_t writeShape(const char* doc, const ShapeNode* s, char* out) {
    JsonEmit emit{out};
    int32_t cur = 0;
    while (true) {
        const ShapeNode& x = s[cur];
        if (x.kind == SHAPE_LIST && x.first >= 0) {
            cur = x.first;
            continue;
        }
        if (x.kind == SHAPE_STRUCT && x.first >= 0) {
            emit.text("STRUCT(");
            emit.len += decodeString(doc + s[x.first].key, emit.here());
            emit.ch(' ');
            cur = x.first;
            continue;
        }
        switch (x.kind) {
        case SHAPE_ANY: emit.text("ANY"); break;
        case SHAPE_BOOL: emit.text("BOOL"); break;
        case SHAPE_DOUBLE: emit.text("DOUBLE"); break;
        case SHAPE_STRING: emit.text("STRING"); break;
        case SHAPE_LIST: emit.text("ANY[]"); break;
        case SHAPE_STRUCT: emit.text("STRUCT()"); break;
        default:
            emit.text(x.isSigned ? "INT" : "UINT");
            emit.len += formatUnsigned(x.bits, emit.here());
        }
        // Up to the next thing to enter.
        while (true) {
            const int32_t p = s[cur].parent;
            if (p < 0) {
                return emit.len;
            }
            if (s[p].kind == SHAPE_LIST) {
                emit.text("[]");
                cur = p;
                continue;
            }
            const int32_t sibling = s[cur].next;
            if (sibling >= 0) {
                emit.text(", ");
                emit.len += decodeString(doc + s[sibling].key, emit.here());
                emit.ch(' ');
                cur = sibling;
                break;
            }
            emit.ch(')');
            cur = p;
        }
    }
}

// -------------------------------------------------------------------------------- JSON_MERGE_PATCH

// JSON_MERGE_PATCH (RFC 7396) keeps the reference's order: an object is first the target's members
// whose names the patch does not mention, then the patch's non-null members in patch order, each
// merged with the target's first member of its name. targetOf[i] holds that target value (or -1)
// for every patch member visited, with one entry per patch node.
__device__ inline void matchMergeTargets(const char* td, const TapeNode* t, const char* pd, const TapeNode* p,
    int32_t pn, int32_t* targetOf) {
    targetOf[0] = 0;
    int32_t i = 0;
    while (i < pn) {
        if (i > 0) {
            const int32_t o = targetOf[p[i].parent];
            int32_t found = -1;
            if (o >= 0 && td[t[o].begin] == '{') {
                for (int32_t c = o + 1; c < t[o].next; c = t[c].next) {
                    if (sameString(td + t[c].key, pd + p[i].key)) {
                        found = c;
                        break;
                    }
                }
            }
            targetOf[i] = found;
        }
        // Only objects merge; anything else is copied whole.
        i = pd[p[i].begin] == '{' ? i + 1 : p[i].next;
    }
}

__device__ inline void writeKey(JsonEmit& emit, const char* key, const char* docEnd) {
    emit.len += writeValue(key, skipString(key, docEnd), emit.here());
    emit.ch(':');
}

// The merged document as normalized JSON; the patch's root is an object.
__device__ inline int64_t writeMerge(const char* td, const char* tEnd, const TapeNode* t, const char* pd, const char* pEnd,
    const TapeNode* p, const int32_t* targetOf, char* out) {
    JsonEmit emit{out};
    int32_t object = 0;
    int32_t c = 0;
    bool first = true;
    bool entering = true;
    while (true) {
        if (entering) {
            entering = false;
            emit.ch('{');
            first = true;
            c = object + 1;
            const int32_t o = targetOf[object];
            if (o >= 0 && td[t[o].begin] == '{') {
                for (int32_t tm = o + 1; tm < t[o].next; tm = t[tm].next) {
                    bool mentioned = false;
                    for (int32_t pm = object + 1; pm < p[object].next && !mentioned; pm = p[pm].next) {
                        mentioned = sameString(td + t[tm].key, pd + p[pm].key);
                    }
                    if (!mentioned) {
                        if (!first) {
                            emit.ch(',');
                        }
                        first = false;
                        writeKey(emit, td + t[tm].key, tEnd);
                        emit.len += writeValue(td + t[tm].begin, td + t[tm].end, emit.here());
                    }
                }
            }
        }
        if (c >= p[object].next) {
            emit.ch('}');
            if (object == 0) {
                return emit.len;
            }
            c = p[object].next;
            object = p[object].parent;
            first = false;
            continue;
        }
        const int32_t m = c;
        c = p[m].next;
        const char value = pd[p[m].begin];
        if (value == 'n') {
            continue;
        }
        if (!first) {
            emit.ch(',');
        }
        first = false;
        writeKey(emit, pd + p[m].key, pEnd);
        if (value == '{') {
            object = m;
            entering = true;
        } else {
            emit.len += writeValue(pd + p[m].begin, pd + p[m].end, emit.here());
        }
    }
}

} // namespace creekdb::json
