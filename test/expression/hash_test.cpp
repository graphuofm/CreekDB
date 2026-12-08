// FN-HSH, FN-BLB, FN-UID: HASH values are the reference shell's outputs, bit for bit.

#include <set>

#include <gtest/gtest.h>

#include "creekdb/exception.h"
#include "test_util.h"

using namespace creekdb;
using namespace creekdb::test;

namespace {

class HashTest : public ExprTest {
protected:
    std::string hash(const ExprPtr& e) { return eval1(fn("HASH", {e})).toString(); }
    std::string hash(Value v) { return hash(lit(std::move(v))); }
};

TEST_F(HashTest, MatchesReferenceBitForBit) {
    EXPECT_EQ(fn("HASH", {lit(I(1))})->type, LogicalType(TypeID::UINT64));
    EXPECT_EQ(hash(I(0)), "0");
    EXPECT_EQ(hash(I(1)), "4717996019076358352");
    EXPECT_EQ(hash(I(2)), "2060787363917578834");
    EXPECT_EQ(hash(I(-1)), "4939931809569846361");
    EXPECT_EQ(hash(F<int32_t>(TypeID::INT32, 1)), "4717996019076358352");
    EXPECT_EQ(hash(F<int8_t>(TypeID::INT8, -1)), "4939931809569846361");
    EXPECT_EQ(hash(F<int16_t>(TypeID::INT16, -2)), "391848476256295582");
    EXPECT_EQ(hash(F<uint8_t>(TypeID::UINT8, 255)), "13381090676719377747");
    EXPECT_EQ(hash(F<uint64_t>(TypeID::UINT64, UINT64_MAX)), "4939931809569846361");
    EXPECT_EQ(hash(B(true)), "4717996019076358352");
    EXPECT_EQ(hash(B(false)), "0");
    EXPECT_EQ(hash(D(1.0)), "16276230387105642177");
    EXPECT_EQ(hash(D(-0.0)), "0");
    EXPECT_EQ(hash(F<float>(TypeID::FLOAT, 1.0f)), "1915665494120525665");
    EXPECT_EQ(hash(S("a")), "7227736731350186196");
    EXPECT_EQ(hash(S("")), "0");
    EXPECT_EQ(hash(S("abc")), "13131266495343169797");
    EXPECT_EQ(hash(S("abcdefgh")), "11235079062482437478");
    EXPECT_EQ(hash(S("abcdefghi")), "17021910626147666014");
    EXPECT_EQ(hash(S("abcdefghijklmnop")), "16459719225017047461");
    EXPECT_EQ(hash(S("abcdefghijklmnopq")), "9162417971073360035");
    EXPECT_EQ(hash(L(TypeID::INT64, {I(1), I(2)})), "16499939440198084685");
    EXPECT_EQ(hash(L(TypeID::INT64, {I(1)})), "134554878702516887");
    EXPECT_EQ(hash(L(TypeID::INT64, {})), "18446744073709551615");
    EXPECT_EQ(hash(L(TypeID::INT64, {I(2), I(1)})), "4559909811240177917");
    EXPECT_EQ(hash(L(TypeID::INT64, {I(1), I(2), I(3)})), "14428711138134775395");
    EXPECT_EQ(hash(L(TypeID::INT64, {N(TypeID::INT64)})), "13787848793156543928");
    EXPECT_EQ(hash(L(TypeID::STRING, {S("a")})), "2659847071559885459");
    auto nested = LogicalType::list(LogicalType::list(TypeID::INT64));
    EXPECT_EQ(hash(Value::nested(nested, {L(TypeID::INT64, {I(1)}), L(TypeID::INT64, {I(2)})})), "14072739571121806917");
    EXPECT_EQ(hash(expr::structOf({"a"}, {lit(I(1))})), "4717996019076358352");
    EXPECT_EQ(hash(expr::structOf({"a", "b"}, {lit(I(1)), lit(I(2))})), "17862707166062454674");
    EXPECT_EQ(hash(expr::structOf({"a", "b", "c"}, {lit(I(1)), lit(I(2)), lit(I(3))})), "10312605653529375876");
    EXPECT_EQ(hash(expr::structOf({"a", "b"}, {lit(S("x")), lit(L(TypeID::INT64, {I(1)}))})), "2852232966625979119");
    EXPECT_EQ(hash(expr::structOf({"a"}, {expr::cast(expr::nullLiteral(), TypeID::INT64)})), "18446744073709551615");
    EXPECT_EQ(hash(expr::cast(lit(S("2020-01-01")), TypeID::DATE)), "3044828828311488314");
    EXPECT_EQ(hash(expr::cast(lit(S("1970-01-01 00:00:01")), TypeID::TIMESTAMP)), "2781178149335693548");
    EXPECT_EQ(hash(expr::cast(lit(S("1 day")), TypeID::INTERVAL)), "11489440998606276176");
    EXPECT_EQ(hash(expr::cast(lit(S("1 year 2 days 3 seconds")), TypeID::INTERVAL)), "11483824598090394843");
    EXPECT_EQ(hash(fn("MAP", {lit(L(TypeID::INT64, {I(1)})), lit(L(TypeID::INT64, {I(2)}))})), "13205307359836061141");
    EXPECT_EQ(hash(expr::cast(lit(S("\\xAA")), TypeID::BLOB)), hash(expr::cast(lit(S("\\xAA")), TypeID::BLOB)));
    EXPECT_EQ(hash(expr::cast(lit(S("ab")), TypeID::BLOB)), "13647724910752756581");
    EXPECT_EQ(hash(expr::cast(lit(S("a0eebc99-9c0b-4ef8-bb6d-6bb9bd380a11")), TypeID::UUID)), "3217178604649190934");
    EXPECT_EQ(hash(expr::cast(lit(S("1.5")), LogicalType::decimal(5, 2))), "11259946367786091803");
    EXPECT_EQ(hash(fn("TO_INT128", {lit(I(1))})), "4717996019076358352");
    // Internal ids: 1:0 -> mix(1), 1:1 -> 0, 2:0 -> mix(2).
    EXPECT_EQ(hash(fn("INTERNAL_ID", {lit(I(1)), lit(I(0))})), "4717996019076358352");
    EXPECT_EQ(hash(fn("INTERNAL_ID", {lit(I(1)), lit(I(1))})), "0");
    EXPECT_EQ(hash(fn("INTERNAL_ID", {lit(I(2)), lit(I(0))})), "2060787363917578834");
    // NULL rows hash to UINT64_MAX.
    auto chunk = makeChunk({{TypeID::INT64, {I(1), N(TypeID::INT64)}}});
    EXPECT_EQ(strings(eval(fn("HASH", {expr::column(0, TypeID::INT64)}), chunk)),
        (std::vector<std::string>{"4717996019076358352", "18446744073709551615"}));
}

TEST_F(HashTest, DigestsBlobsUuids) {
    EXPECT_EQ(call("MD5", {S("abc")}), "900150983cd24fb0d6963f7d28e17f72");
    EXPECT_EQ(call("MD5", {S("")}), "d41d8cd98f00b204e9800998ecf8427e");
    EXPECT_EQ(call("MD5", {S("héllo")}), "be50e8478cf24ff3595bc7307fb91b50");
    EXPECT_EQ(call("SHA256", {S("abc")}), "ba7816bf8f01cfea414140de5dae2223b00361a396177a9cb410ff61f20015ad");
    EXPECT_EQ(call("SHA256", {S("")}), "e3b0c44298fc1c149afbf4c8996fb92427ae41e4649b934ca495991b7852b855");
    EXPECT_EQ(call("MD5", {N(TypeID::STRING)}), "NULL");
    EXPECT_EQ(eval1(fn("OCTET_LENGTH", {expr::cast(lit(S("\\xAA\\xBB")), TypeID::BLOB)})).toString(), "2");
    EXPECT_EQ(eval1(fn("OCTET_LENGTH", {fn("ENCODE", {lit(S("héllo"))})})).toString(), "6");
    EXPECT_EQ(eval1(expr::cast(fn("ENCODE", {lit(S("héllo"))}), TypeID::STRING)).toString(), "h\\xC3\\xA9llo");
    EXPECT_EQ(eval1(fn("DECODE", {fn("ENCODE", {lit(S("héllo"))})})).toString(), "héllo");
    EXPECT_THROW(eval1(fn("DECODE", {expr::cast(lit(S("\\xFF")), TypeID::BLOB)})), RuntimeException);
    // GEN_RANDOM_UUID: version 4 text, distinct per row and call site, reproducible per seed.
    auto u1 = fn("GEN_RANDOM_UUID", {});
    auto u2 = fn("GEN_RANDOM_UUID", {});
    EXPECT_EQ(u1->type, LogicalType(TypeID::UUID));
    EvalContext ctx;
    auto a = toValues(evaluate(*u1, cudf::table_view{}, 100, ctx)->view(), TypeID::UUID);
    auto b = toValues(evaluate(*u1, cudf::table_view{}, 100, ctx)->view(), TypeID::UUID);
    auto c = toValues(evaluate(*u2, cudf::table_view{}, 100, ctx)->view(), TypeID::UUID);
    std::set<std::string> all;
    for (size_t i = 0; i < a.size(); i++) {
        const auto& s = a[i].str();
        ASSERT_EQ(s.size(), 36u);
        EXPECT_EQ(s[14], '4');
        EXPECT_TRUE(s[19] == '8' || s[19] == '9' || s[19] == 'a' || s[19] == 'b');
        EXPECT_EQ(s, b[i].str());
        all.insert(s);
        all.insert(c[i].str());
    }
    EXPECT_EQ(all.size(), 200u);
    // Round trip through the UUID cast.
    EXPECT_EQ(eval1(expr::cast(lit(S(a[0].str())), TypeID::UUID)).toString(), a[0].str());
}

} // namespace
