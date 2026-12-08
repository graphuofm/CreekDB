#include <gtest/gtest.h>
#include <cmath>
#include <limits>

#include "cell.h"
#include "result.h"

using namespace creekdb;
using namespace creekdb::check;

namespace {

Row textRow(std::initializer_list<const char*> cells) {
    Row r;
    for (auto c : cells) {
        r.push_back(parseCell(c));
    }
    return r;
}

Value intList(std::vector<int64_t> v) {
    std::vector<Value> items;
    for (auto x : v) {
        items.emplace_back(x);
    }
    return Value::nested(LogicalType::list(LogicalType(TypeID::INT64)), std::move(items));
}

} // namespace

TEST(CellParse, Scalars) {
    __int128 i;
    EXPECT_TRUE(parseInteger("-42", i));
    EXPECT_EQ(i, -42);
    EXPECT_FALSE(parseInteger("4.2", i));
    double d;
    EXPECT_TRUE(parseDouble("5.000000", d));
    EXPECT_EQ(d, 5.0);
    EXPECT_TRUE(parseDouble("1e-9", d));
    EXPECT_FALSE(parseDouble("0x10", d));
    EXPECT_FALSE(parseDouble("abc", d));
    int64_t days;
    EXPECT_TRUE(parseDate("1970-01-02", days));
    EXPECT_EQ(days, 1);
    int64_t us;
    EXPECT_TRUE(parseTimestamp("1970-01-01 00:00:01.5", us));
    EXPECT_EQ(us, 1'500'000);
    EXPECT_TRUE(parseTimestamp("2011-08-20 11:25:30Z+00:00", us));
    int64_t us2;
    EXPECT_TRUE(parseTimestamp("2011-08-20T13:25:30+02:00", us2));
    EXPECT_EQ(us, us2);
    int64_t m, dd, mu;
    EXPECT_TRUE(parseInterval("1 year 2 months 3 days 04:00:05.000006", m, dd, mu));
    EXPECT_EQ(m, 14);
    EXPECT_EQ(dd, 3);
    EXPECT_EQ(mu, 4 * 3600'000'000LL + 5'000'006);
    EXPECT_TRUE(parseInterval("-4 days -01:00:00", m, dd, mu));
    EXPECT_EQ(dd, -4);
    EXPECT_EQ(mu, -3600'000'000LL);
    EXPECT_TRUE(parseInterval("10 years 5 months 13 hours 24 us", m, dd, mu));
    EXPECT_EQ(m, 125);
    EXPECT_EQ(mu, 13 * 3600'000'000LL + 24);
}

TEST(CellParse, Nested) {
    Cell l = parseCell("[1,2,[3, 4]]");
    ASSERT_EQ(l.kind, Cell::Kind::LIST);
    ASSERT_EQ(l.children.size(), 3u);
    EXPECT_EQ(l.children[2].kind, Cell::Kind::LIST);

    Cell s = parseCell("{x: 1, y: [1,2], z: }");
    ASSERT_EQ(s.kind, Cell::Kind::STRUCT);
    EXPECT_EQ(s.names, (std::vector<std::string>{"x", "y", "z"}));

    Cell m = parseCell("{a=[1], 2021-01-01 10:00:00=b}");
    ASSERT_EQ(m.kind, Cell::Kind::MAP);
    EXPECT_EQ(m.children.size(), 4u);

    Cell n = parseCell("{_ID: 0:0, _LABEL: User, name: Adam, age: 30}");
    ASSERT_EQ(n.kind, Cell::Kind::NODE);
    EXPECT_EQ(n.text, "User");
    EXPECT_EQ(n.names, (std::vector<std::string>{"name", "age"}));

    Cell r = parseCell("(0:0)-{_LABEL: Follows, _ID: 2:0, since: 2020}->(0:1)");
    ASSERT_EQ(r.kind, Cell::Kind::REL);
    EXPECT_EQ(r.text, "Follows");
    EXPECT_EQ(r.names, (std::vector<std::string>{"since"}));

    // Not a well-formed nested value: stays one atom.
    Cell a = parseCell("[abc] def");
    EXPECT_EQ(a.kind, Cell::Kind::ATOM);
}

TEST(CellCompare, NumbersAndText) {
    EXPECT_TRUE(cellsEqual(cellFromValue(Value(5.0)), parseCell("5.000000")));
    EXPECT_TRUE(cellsEqual(cellFromValue(Value(0.1 + 0.2)), parseCell("0.300000")));
    EXPECT_FALSE(cellsEqual(cellFromValue(Value(0.31)), parseCell("0.300000")));
    EXPECT_TRUE(cellsEqual(cellFromValue(Value(int64_t{7})), parseCell("7")));
    EXPECT_FALSE(cellsEqual(cellFromValue(Value(int64_t{7})), parseCell("8")));
    EXPECT_TRUE(cellsEqual(cellFromValue(Value(true)), parseCell("True")));
    EXPECT_TRUE(cellsEqual(parseCell("1.0000001"), parseCell("1.000000")));
    // A string that looks like a list compares as text.
    EXPECT_TRUE(cellsEqual(cellFromValue(Value("[a,b]")), parseCell("[a,b]")));
    EXPECT_FALSE(cellsEqual(cellFromValue(Value("x")), parseCell("y")));
    EXPECT_TRUE(cellsEqual(cellFromValue(Value::fixed(LogicalType(TypeID::DATE), int32_t{1})),
        parseCell("1970-01-02")));
}

TEST(CellCompare, Nulls) {
    // Kuzu prints NULL and '' alike.
    EXPECT_TRUE(cellsEqual(cellFromValue(Value()), parseCell("")));
    EXPECT_TRUE(cellsEqual(cellFromValue(Value("")), parseCell("")));
    // Two engine values stay strict.
    EXPECT_FALSE(cellsEqual(cellFromValue(Value()), cellFromValue(Value(""))));
    EXPECT_TRUE(cellsEqual(cellFromValue(Value()), parseCell("NULL", "NULL")));
    // NULL inside a list prints as nothing.
    std::vector<Value> items{Value(), Value(int64_t{1})};
    Value list = Value::nested(LogicalType::list(LogicalType(TypeID::INT64)), items);
    EXPECT_TRUE(cellsEqual(cellFromValue(list), parseCell("[,1]")));
}

TEST(CellCompare, ReferenceListPrinting) {
    auto strings = [](std::vector<std::string> v) {
        std::vector<Value> items;
        for (auto& s : v) {
            items.emplace_back(s);
        }
        return Value::nested(LogicalType::list(LogicalType(TypeID::STRING)), items);
    };
    // The shell prints strings in lists without quotes: a comma inside one is not a separator.
    EXPECT_TRUE(cellsEqual(cellFromValue(strings({"a,b", "c"})), parseCell("[a,b,c]")));
    EXPECT_TRUE(cellsEqual(cellFromValue(strings({"a", " b"})), parseCell("[a, b]")));
    EXPECT_FALSE(cellsEqual(cellFromValue(strings({"a,b", "d"})), parseCell("[a,b,c]")));
    // Spaces around a string inside a struct or list do not survive the printing; at the top level
    // they do.
    EXPECT_TRUE(cellsEqual(cellFromValue(strings({" a"})), parseCell("[a]")));
    EXPECT_FALSE(cellsEqual(cellFromValue(Value(" a")), parseCell("a")));
    // [NULL] prints as [].
    std::vector<Value> one{Value()};
    Value nullList = Value::nested(LogicalType::list(LogicalType(TypeID::INT64)), one);
    EXPECT_TRUE(cellsEqual(cellFromValue(nullList), parseCell("[]")));
    EXPECT_EQ(sortKey(cellFromValue(nullList)), sortKey(parseCell("[]")));
    EXPECT_FALSE(cellsEqual(cellFromValue(nullList), parseCell("[1]")));
}

TEST(CellCompare, SpecialDoubles) {
    auto doubles = [](std::vector<double> v) {
        std::vector<Value> items;
        for (double d : v) {
            items.emplace_back(d);
        }
        return Value::nested(LogicalType::list(LogicalType(TypeID::DOUBLE)), items);
    };
    const double inf = std::numeric_limits<double>::infinity();
    EXPECT_TRUE(cellsEqual(cellFromValue(doubles({42, inf, -inf, -42})), parseCell("[42.000000,inf,-inf,-42.000000]")));
    EXPECT_TRUE(cellsEqual(cellFromValue(doubles({std::nan("")})), parseCell("[nan]")));
    EXPECT_TRUE(cellsEqual(cellFromValue(doubles({inf})), parseCell("[inf]")));
    EXPECT_FALSE(cellsEqual(cellFromValue(doubles({inf})), parseCell("[-inf]")));
}

TEST(CellCompare, TextOfValues) {
    Tolerance tol;
    tol.textOfValues = true;
    EXPECT_FALSE(cellsEqual(cellFromValue(Value("true")), parseCell("True")));
    EXPECT_TRUE(cellsEqual(cellFromValue(Value("true")), parseCell("True"), tol));
    EXPECT_TRUE(cellsEqual(cellFromValue(Value("4.5")), parseCell("4.500000"), tol));
    EXPECT_TRUE(cellsEqual(cellFromValue(Value("[1, 2]")), parseCell("[1,2]"), tol));
    EXPECT_TRUE(cellsEqual(cellFromValue(Value("{a: 1.5, b: x}")), parseCell("{a: 1.500000, b: x}"), tol));
    EXPECT_FALSE(cellsEqual(cellFromValue(Value("[1, 2]")), parseCell("[1,3]"), tol));
    EXPECT_FALSE(cellsEqual(cellFromValue(Value("abc")), parseCell("abd"), tol));
}

TEST(CellCompare, ListsStructsNodes) {
    EXPECT_TRUE(cellsEqual(cellFromValue(intList({1, 2})), parseCell("[1,2]")));
    EXPECT_TRUE(cellsEqual(cellFromValue(intList({1, 2})), parseCell("[1, 2]")));
    EXPECT_FALSE(cellsEqual(cellFromValue(intList({1, 2})), parseCell("[2,1]")));

    auto nodeType = LogicalType::node({StructField("name", LogicalType(TypeID::STRING)),
        StructField("age", LogicalType(TypeID::INT64))});
    Value node = Value::nested(nodeType, {Value::fixed(LogicalType(TypeID::INTERNAL_ID), int64_t{5}),
                                             Value("User"), Value("Adam"), Value(int64_t{30})});
    // Internal IDs differ between systems and are ignored.
    EXPECT_TRUE(cellsEqual(cellFromValue(node), parseCell("{_ID: 3:7, _LABEL: User, name: Adam, age: 30}")));
    EXPECT_FALSE(cellsEqual(cellFromValue(node), parseCell("{_ID: 0:0, _LABEL: User, name: Adam, age: 31}")));
    EXPECT_FALSE(cellsEqual(cellFromValue(node), parseCell("{_ID: 0:0, _LABEL: City, name: Adam, age: 30}")));
    // A property missing on one side must be NULL on the other.
    EXPECT_TRUE(cellsEqual(cellFromValue(node), parseCell("{_ID: 0:0, _LABEL: User, name: Adam, age: 30, extra: }")));
    EXPECT_TRUE(cellsEqual(parseCell("{a: 1, b: 2}"), parseCell("{b: 2, a: 1}")));
}

TEST(RowCompare, MultisetAndOrdered) {
    std::vector<Row> a{textRow({"1", "x"}), textRow({"2", "y"}), textRow({"2", "y"})};
    std::vector<Row> b{textRow({"2", "y"}), textRow({"1.000000", "x"}), textRow({"2", "y"})};
    EXPECT_TRUE(compareRows(a, b, {}).equal);
    CompareOptions ordered;
    ordered.ordered = true;
    EXPECT_FALSE(compareRows(a, b, ordered).equal);
    std::vector<Row> c{textRow({"2", "y"}), textRow({"1", "x"}), textRow({"3", "y"})};
    auto outcome = compareRows(a, c, {});
    EXPECT_FALSE(outcome.equal);
    EXPECT_NE(outcome.diff.find("only in expected (1)"), std::string::npos) << outcome.diff;
    EXPECT_NE(outcome.diff.find("3|y"), std::string::npos) << outcome.diff;
    // Values on either side of a rounding boundary of the sort key still match.
    std::vector<Row> d{textRow({"1.0000049"}), textRow({"7"})};
    std::vector<Row> e{textRow({"7"}), textRow({"1.0000051"})};
    EXPECT_TRUE(compareRows(d, e, {}).equal);
}

TEST(RowCompare, SplitRow) {
    EXPECT_EQ(splitRow("a|[1|2]|{x: 1}", 3), (std::vector<std::string>{"a", "[1|2]", "{x: 1}"}));
    EXPECT_EQ(splitRow("a|b", 1), (std::vector<std::string>{"a|b"}));
}

TEST(RowCompare, LargeMultisetWithStringIds) {
    // Typed string ids (ours) against the same ids printed by the reference: keys must agree
    // exactly, or large results fall back to quadratic matching.
    std::vector<Row> ours, ref;
    for (int i = 0; i < 20000; i++) {
        ours.push_back({cellFromValue(Value(std::to_string(100000 + i))), cellFromValue(Value("x"))});
        ref.push_back({parseCell(std::to_string(100000 + 19999 - i)), parseCell("x")});
    }
    EXPECT_TRUE(compareRows(ref, ours, {}).equal);
}

TEST(CellCompare, InternalIdsAreIgnored) {
    Value id = Value::fixed(LogicalType(TypeID::INTERNAL_ID), (int64_t{3} << 48) | 12);
    EXPECT_TRUE(cellsEqual(cellFromValue(id), parseCell("5:2")));
}

TEST(CellCompare, StringsKeepSurroundingSpaces) {
    EXPECT_TRUE(cellsEqual(cellFromValue(Value("calendar; ")), parseCell("calendar; ")));
    EXPECT_FALSE(cellsEqual(cellFromValue(Value("calendar; ")), parseCell("calendar;")));
}
