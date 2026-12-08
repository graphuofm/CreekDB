// FN-STR, EXP-06: expectations checked against the reference shell.

#include <random>

#include <gtest/gtest.h>

#include "creekdb/exception.h"
#include "test_util.h"

using namespace creekdb;
using namespace creekdb::test;

namespace {

class StringTest : public ExprTest {};

using V = std::vector<std::string>;

TEST_F(StringTest, SlicesCountCharacters) {
    EXPECT_EQ(call("SUBSTRING", {S("héllo"), I(2), I(3)}), "éll");
    EXPECT_EQ(call("SUBSTR", {S("abc"), I(0), I(2)}), "");
    EXPECT_EQ(call("SUBSTRING", {S("abc"), I(-1), I(2)}), "");
    EXPECT_EQ(call("SUBSTRING", {S("abc"), I(2), I(10)}), "bc");
    EXPECT_EQ(call("SUBSTRING", {S("abc"), I(5), I(1)}), "");
    EXPECT_EQ(call("SUBSTRING", {S("abc"), I(2), I(-1)}), "");
    EXPECT_EQ(call("SUBSTRING", {S("abc"), N(TypeID::INT64), I(1)}), "NULL");
    EXPECT_EQ(call("LEFT", {S("héllo"), I(2)}), "hé");
    EXPECT_EQ(call("RIGHT", {S("héllo"), I(2)}), "lo");
    EXPECT_EQ(call("LEFT", {S("abc"), I(-1)}), "ab");
    EXPECT_EQ(call("RIGHT", {S("abc"), I(-1)}), "bc");
    EXPECT_EQ(call("LEFT", {S("abc"), I(10)}), "abc");
    EXPECT_EQ(call("ARRAY_EXTRACT", {S("héllo"), I(2)}), "é");
    EXPECT_EQ(call("ARRAY_EXTRACT", {S("abc"), I(0)}), "");
    EXPECT_EQ(call("ARRAY_EXTRACT", {S("abc"), I(-1)}), "c");
    EXPECT_EQ(call("ARRAY_EXTRACT", {S("abc"), I(5)}), "c");
    EXPECT_EQ(call("SIZE", {S("héllo")}), "5");
    // x[i] and x[a:b] on strings.
    EXPECT_EQ(eval1(expr::subscript(lit(S("abc")), lit(I(2)))).toString(), "b");
    EXPECT_EQ(eval1(expr::subscript(lit(S("abc")), lit(I(5)))).toString(), "");
    EXPECT_EQ(eval1(expr::subscript(lit(S("abc")), lit(I(0)))).toString(), "");
    EXPECT_EQ(eval1(expr::slice(lit(S("abcdef")), lit(I(2)), lit(I(4)))).toString(), "bcd");
}

TEST_F(StringTest, CaseTrimPadRepeat) {
    EXPECT_EQ(call("UPPER", {S("héllo")}), "HÉLLO");
    EXPECT_EQ(call("UCASE", {S("a")}), "A");
    EXPECT_EQ(call("TOUPPER", {S("a")}), "A");
    EXPECT_EQ(call("LOWER", {S("ÀBC")}), "àbc");
    EXPECT_EQ(call("LCASE", {S("A")}), "a");
    EXPECT_EQ(call("TOLOWER", {S("A")}), "a");
    EXPECT_EQ(call("INITCAP", {S("hello wORLD")}), "Hello world");
    EXPECT_EQ(call("INITCAP", {S("élan vital-x")}), "Élan vital-x");
    EXPECT_EQ(call("TRIM", {S("  a b  ")}), "a b");
    EXPECT_EQ(call("LTRIM", {S("  a ")}), "a ");
    EXPECT_EQ(call("RTRIM", {S(" a  ")}), " a");
    EXPECT_EQ(call("REVERSE", {S("héllo")}), "olléh");
    EXPECT_EQ(call("REPEAT", {S("ab"), I(3)}), "ababab");
    EXPECT_EQ(call("REPEAT", {S("ab"), I(0)}), "");
    EXPECT_EQ(call("REPEAT", {S("ab"), I(-1)}), "");
    EXPECT_EQ(call("LPAD", {S("abc"), I(5), S("xy")}), "xyabc");
    EXPECT_EQ(call("RPAD", {S("abc"), I(6), S("xy")}), "abcxyx");
    EXPECT_EQ(call("LPAD", {S("abc"), I(2), S("x")}), "ab");
    EXPECT_EQ(call("LPAD", {S("abc"), I(5), S("")}), "abc");
    EXPECT_EQ(call("LPAD", {S("abc"), I(-1), S("x")}), "");
    EXPECT_EQ(call("LPAD", {S("héllo"), I(7), S("é")}), "ééhéllo");
}

TEST_F(StringTest, ConcatAndSearch) {
    EXPECT_EQ(call("CONCAT", {S("a"), S("b"), S("c")}), "abc");
    EXPECT_EQ(call("CONCAT", {S("a"), N(TypeID::STRING)}), "a");
    EXPECT_EQ(call("CONCAT", {S("a"), I(1)}), "a1");
    EXPECT_EQ(call("CONCAT", {}), "");
    EXPECT_EQ(call("CONCAT", {S("x")}), "x");
    EXPECT_EQ(call("CONCAT_WS", {S("-"), S("a"), S("b")}), "a-b");
    EXPECT_EQ(call("CONCAT_WS", {S("-"), S("a"), N(TypeID::STRING), S("b")}), "a-b");
    EXPECT_EQ(call("CONCAT_WS", {S("-"), S("a"), N(TypeID::STRING)}), "a");
    EXPECT_EQ(call("CONCAT_WS", {N(TypeID::STRING), S("a"), S("b")}), "NULL");
    EXPECT_EQ(call("CONCAT_WS", {S("-"), S("a")}), "a");
    EXPECT_EQ(call("+", {S("a"), S("b")}), "ab");
    EXPECT_EQ(call("+", {S("a"), N(TypeID::STRING)}), "NULL");
    EXPECT_EQ(call("STARTS_WITH", {S("abc"), S("ab")}), "true");
    EXPECT_EQ(call("PREFIX", {S("abc"), S("b")}), "false");
    EXPECT_EQ(call("ENDS_WITH", {S("abc"), S("bc")}), "true");
    EXPECT_EQ(call("SUFFIX", {S("abc"), S("")}), "true");
    EXPECT_EQ(call("CONTAINS", {S("abc"), S("b")}), "true");
    EXPECT_EQ(call("CONTAINS", {S("abc"), S("d")}), "false");
    auto chunk = makeChunk({{TypeID::STRING, {S("abc"), N(TypeID::STRING), S("xbz")}},
        {TypeID::STRING, {S("a"), S("b"), S("z")}}});
    auto s = expr::column(0, TypeID::STRING);
    auto t = expr::column(1, TypeID::STRING);
    EXPECT_EQ(strings(eval(fn("STARTS_WITH", {s, t}), chunk)), (V{"true", "NULL", "false"}));
    EXPECT_EQ(strings(eval(fn("CONCAT_WS", {t, s, lit(S("q"))}), chunk)), (V{"abcaq", "q", "xbzzq"}));
    EXPECT_EQ(strings(eval(fn("CONCAT", {s, t}), chunk)), (V{"abca", "b", "xbzz"}));
}

TEST_F(StringTest, RegularExpressions) {
    EXPECT_EQ(call("REGEXP_FULL_MATCH", {S("abc"), S("a.c")}), "true");
    EXPECT_EQ(call("REGEXP_FULL_MATCH", {S("abc"), S("a")}), "false");
    EXPECT_EQ(call("REGEXP_FULL_MATCH", {S("ab"), S("a|ab")}), "true");
    EXPECT_EQ(call("REGEXP_MATCHES", {S("abc"), S("b")}), "true");
    EXPECT_EQ(call("REGEXP_MATCHES", {S("abc"), S("^b")}), "false");
    EXPECT_EQ(call("REGEXP_MATCHES", {S("abc"), N(TypeID::STRING)}), "NULL");
    EXPECT_EQ(call("REGEXP_REPLACE", {S("aaa"), S("a"), S("b")}), "baa");
    EXPECT_EQ(call("REGEXP_REPLACE", {S("aaa"), S("a"), S("b"), S("g")}), "bbb");
    EXPECT_EQ(call("REGEXP_REPLACE", {S("abcabc"), S("b(c)"), S("X\\1")}), "aXcabc");
    EXPECT_EQ(call("REGEXP_REPLACE", {S("abcabc"), S("b(c)"), S("X\\1"), S("g")}), "aXcaXc");
    EXPECT_THROW(call("REGEXP_REPLACE", {S("a"), S("a"), S("b"), S("i")}), RuntimeException);
    EXPECT_EQ(call("REGEXP_EXTRACT", {S("abc123def"), S("[0-9]+")}), "123");
    EXPECT_EQ(call("REGEXP_EXTRACT", {S("abc123def"), S("([a-z]+)([0-9]+)"), I(2)}), "123");
    EXPECT_EQ(call("REGEXP_EXTRACT", {S("abc"), S("x")}), "");
    EXPECT_THROW(call("REGEXP_EXTRACT", {S("abc"), S("x"), I(1)}), RuntimeException);
    EXPECT_EQ(call("REGEXP_EXTRACT_ALL", {S("a1b22c333"), S("[0-9]+")}), "[1, 22, 333]");
    EXPECT_EQ(call("REGEXP_EXTRACT_ALL", {S("a1b22"), S("([a-z])([0-9]+)"), I(2)}), "[1, 22]");
    EXPECT_EQ(call("REGEXP_EXTRACT_ALL", {S("a1b22"), S("([a-z])([0-9]+)"), I(1)}), "[a, b]");
    EXPECT_EQ(call("REGEXP_EXTRACT_ALL", {S("abc"), S("x")}), "[]");
    EXPECT_EQ(call("REGEXP_SPLIT_TO_ARRAY", {S("a1b22c"), S("[0-9]+")}), "[a, b, c]");
    EXPECT_EQ(call("REGEXP_SPLIT_TO_ARRAY", {S(""), S(",")}), "[]");
    // =~ is a full match.
    auto chunk = makeChunk({{TypeID::STRING, {S("abc"), S("abd"), N(TypeID::STRING)}}});
    EXPECT_EQ(strings(eval(fn("REGEXP_FULL_MATCH", {expr::column(0, TypeID::STRING), lit(S("ab[c]"))}), chunk)),
        (V{"true", "false", "NULL"}));
    // Patterns that differ between rows: one GPU pass per distinct pattern.
    auto rows = makeChunk({{TypeID::STRING, {S("abc"), S("xyz"), S("abc"), N(TypeID::STRING), S("a1")}},
        {TypeID::STRING, {S("b"), S("^x"), S("^b"), S("a"), N(TypeID::STRING)}}});
    auto str = expr::column(0, TypeID::STRING);
    auto pat = expr::column(1, TypeID::STRING);
    EXPECT_EQ(strings(eval(fn("REGEXP_MATCHES", {str, pat}), rows)), (V{"true", "true", "false", "NULL", "NULL"}));
    EXPECT_EQ(strings(eval(fn("REGEXP_REPLACE", {str, pat, lit(S("_"))}), rows)), (V{"a_c", "_yz", "abc", "NULL", "NULL"}));
    EXPECT_EQ(strings(eval(fn("REGEXP_EXTRACT_ALL", {str, pat}), rows)), (V{"[b]", "[x]", "[]", "NULL", "NULL"}));
    EXPECT_EQ(strings(eval(fn("STRING_SPLIT", {str, pat}), rows)), (V{"[a, c]", "[xyz]", "[abc]", "NULL", "NULL"}));
}

TEST_F(StringTest, SplitLevenshteinMisc) {
    EXPECT_EQ(call("STRING_SPLIT", {S("a,b,,c"), S(",")}), "[a, b, c]");
    EXPECT_EQ(call("STR_SPLIT", {S("abc"), S("")}), "[a, b, c]");
    EXPECT_EQ(call("STRING_TO_ARRAY", {S("a b"), S(" ")}), "[a, b]");
    EXPECT_EQ(call("STRING_SPLIT", {S("a, b"), S(", ")}), "[a, b]");
    EXPECT_EQ(eval1(fn("SIZE", {fn("STRING_SPLIT", {lit(S("")), lit(S(","))})})).toString(), "1");
    EXPECT_EQ(call("SPLIT_PART", {S("a,b,c"), S(","), I(2)}), "b");
    EXPECT_EQ(call("SPLIT_PART", {S("a,b,c"), S(","), I(5)}), "");
    EXPECT_EQ(call("SPLIT_PART", {S("a,b,c"), S(","), I(0)}), "");
    EXPECT_EQ(call("SPLIT_PART", {S("a,b,c"), S(","), I(-1)}), "");
    EXPECT_EQ(call("SPLIT_PART", {S("a,,b"), S(","), I(2)}), "");
    EXPECT_EQ(call("SPLIT_PART", {N(TypeID::STRING), S(","), I(1)}), "NULL");
    EXPECT_EQ(call("LEVENSHTEIN", {S("kitten"), S("sitting")}), "3");
    EXPECT_EQ(call("LEVENSHTEIN", {S("héllo"), S("hello")}), "2");
    EXPECT_EQ(call("LEVENSHTEIN", {S(""), S("abc")}), "3");
    EXPECT_EQ(call("INTERNAL_ID", {I(0), I(3)}), "0:3");
}

// Property check: SUBSTRING on random ASCII strings equals std::string::substr.
TEST_F(StringTest, RandomSubstringsMatchHost) {
    std::mt19937_64 rng(3);
    std::vector<Value> s, a, b;
    std::vector<std::string> expect;
    for (int i = 0; i < 3000; i++) {
        std::string str(rng() % 20, 'a');
        for (auto& c : str) {
            c = static_cast<char>('a' + rng() % 26);
        }
        const int64_t start = static_cast<int64_t>(rng() % 25) - 2;
        const int64_t len = static_cast<int64_t>(rng() % 25) - 2;
        s.push_back(S(str));
        a.push_back(I(start));
        b.push_back(I(len));
        const int64_t n = static_cast<int64_t>(str.size());
        expect.push_back(start >= 1 && len >= 1 && start <= n ? str.substr(start - 1, len) : "");
    }
    auto chunk = makeChunk({{TypeID::STRING, s}, {TypeID::INT64, a}, {TypeID::INT64, b}});
    auto out = eval(fn("SUBSTRING", {expr::column(0, TypeID::STRING), expr::column(1, TypeID::INT64),
                                        expr::column(2, TypeID::INT64)}),
        chunk);
    for (size_t i = 0; i < expect.size(); i++) {
        ASSERT_EQ(out[i].toString(), expect[i]) << i;
    }
}

} // namespace
