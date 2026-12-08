// FN-DAT, FN-TSF, FN-INT, EXP-12: expectations checked against the reference shell.

#include <gtest/gtest.h>

#include "creekdb/exception.h"
#include "test_util.h"

using namespace creekdb;
using namespace creekdb::test;

namespace {

class DateTimeTest : public ExprTest {
protected:
    static ExprPtr date(const char* s) { return expr::cast(lit(S(s)), TypeID::DATE); }
    static ExprPtr ts(const char* s) { return expr::cast(lit(S(s)), TypeID::TIMESTAMP); }
    static ExprPtr iv(const char* s) { return expr::cast(lit(S(s)), TypeID::INTERVAL); }
    std::string text(const ExprPtr& e) {
        auto v = eval1(e);
        return v.isNull() ? "NULL" : v.toString();
    }
    std::string f(const char* name, std::vector<ExprPtr> args) { return text(fn(name, std::move(args))); }
};

TEST_F(DateTimeTest, DatePart) {
    auto t = ts("2020-03-15 10:20:30.5");
    auto d = date("2020-03-15");
    EXPECT_EQ(f("DATE_PART", {lit(S("year")), d}), "2020");
    EXPECT_EQ(f("DATE_PART", {lit(S("month")), d}), "3");
    EXPECT_EQ(f("DATE_PART", {lit(S("day")), t}), "15");
    EXPECT_EQ(f("DATE_PART", {lit(S("hour")), t}), "10");
    EXPECT_EQ(f("DATE_PART", {lit(S("minute")), t}), "20");
    EXPECT_EQ(f("DATE_PART", {lit(S("second")), t}), "30");
    EXPECT_EQ(f("DATE_PART", {lit(S("millisecond")), t}), "30500");
    EXPECT_EQ(f("DATE_PART", {lit(S("microsecond")), t}), "30500000");
    EXPECT_EQ(f("DATE_PART", {lit(S("decade")), d}), "202");
    EXPECT_EQ(f("DATE_PART", {lit(S("century")), d}), "21");
    EXPECT_EQ(f("DATE_PART", {lit(S("millennium")), d}), "3");
    EXPECT_EQ(f("DATE_PART", {lit(S("quarter")), d}), "1");
    EXPECT_EQ(f("DATEPART", {lit(S("YEARS")), d}), "2020");
    EXPECT_EQ(f("DATE_PART", {lit(S("yr")), d}), "2020");
    EXPECT_EQ(f("DATE_PART", {lit(S("hour")), d}), "0");
    // ISO week (the reference returns 0 here).
    EXPECT_EQ(f("DATE_PART", {lit(S("week")), date("2020-03-18")}), "12");
    EXPECT_EQ(f("DATE_PART", {lit(S("week")), date("2021-01-01")}), "53");
    EXPECT_THROW(f("DATE_PART", {lit(S("foo")), d}), ConversionException);
    // Intervals.
    EXPECT_EQ(f("DATE_PART", {lit(S("year")), iv("14 months 3 days")}), "1");
    EXPECT_EQ(f("DATE_PART", {lit(S("month")), iv("14 months 3 days")}), "2");
    EXPECT_EQ(f("DATE_PART", {lit(S("day")), iv("14 months 3 days")}), "3");
    EXPECT_EQ(f("DATE_PART", {lit(S("hour")), iv("26 hours")}), "26");
    EXPECT_EQ(f("DATE_PART", {lit(S("minute")), iv("90 minutes")}), "30");
    EXPECT_EQ(f("DATE_PART", {lit(S("second")), iv("90.5 seconds")}), "30");
    EXPECT_EQ(f("DATE_PART", {lit(S("millisecond")), iv("90.5 seconds")}), "30500");
    EXPECT_EQ(f("DATE_PART", {lit(S("microsecond")), iv("1.5 seconds")}), "1500000");
    EXPECT_EQ(f("DATE_PART", {lit(S("decade")), iv("25 years")}), "2");
    EXPECT_EQ(f("DATE_PART", {lit(S("quarter")), iv("5 months")}), "2");
    EXPECT_EQ(f("DATE_PART", {lit(S("hour")), iv("1 day 2 hours")}), "2");
    // Part names from a column.
    auto chunk = makeChunk({{TypeID::STRING, {S("year"), S("month"), N(TypeID::STRING)}}});
    EXPECT_EQ(strings(eval(fn("DATE_PART", {expr::column(0, TypeID::STRING), d}), chunk)),
        (std::vector<std::string>{"2020", "3", "NULL"}));
}

TEST_F(DateTimeTest, DateTrunc) {
    EXPECT_EQ(f("DATE_TRUNC", {lit(S("month")), date("2020-03-15")}), "2020-03-01");
    EXPECT_EQ(fn("DATE_TRUNC", {lit(S("month")), date("2020-03-15")})->type, LogicalType(TypeID::DATE));
    EXPECT_EQ(f("DATE_TRUNC", {lit(S("hour")), ts("2020-03-15 10:20:30")}), "2020-03-15 10:00:00");
    EXPECT_EQ(f("DATE_TRUNC", {lit(S("year")), ts("2020-03-15 10:20:30")}), "2020-01-01 00:00:00");
    EXPECT_EQ(f("DATE_TRUNC", {lit(S("quarter")), date("2020-08-15")}), "2020-07-01");
    EXPECT_EQ(f("DATE_TRUNC", {lit(S("decade")), date("2025-03-15")}), "2020-01-01");
    EXPECT_EQ(f("DATE_TRUNC", {lit(S("century")), date("2020-03-15")}), "2000-01-01");
    EXPECT_EQ(f("DATE_TRUNC", {lit(S("millennium")), date("2020-03-15")}), "2000-01-01");
    EXPECT_EQ(f("DATETRUNC", {lit(S("second")), ts("2020-03-15 10:20:30.5")}), "2020-03-15 10:20:30");
    EXPECT_EQ(f("DATE_TRUNC", {lit(S("millisecond")), ts("2020-03-15 10:20:30.1234")}), "2020-03-15 10:20:30.123");
    EXPECT_EQ(f("DATE_TRUNC", {lit(S("day")), date("2020-03-15")}), "2020-03-15");
    // Weeks start on Monday (the reference returns the date unchanged).
    EXPECT_EQ(f("DATE_TRUNC", {lit(S("week")), date("2020-03-18")}), "2020-03-16");
    EXPECT_EQ(f("DATE_TRUNC", {lit(S("week")), date("2020-03-15")}), "2020-03-09");
    EXPECT_EQ(f("DATE_TRUNC", {lit(S("hour")), ts("1969-12-31 23:30:00")}), "1969-12-31 23:00:00");
}

TEST_F(DateTimeTest, NamesAndCalendar) {
    EXPECT_EQ(f("DAYNAME", {date("2020-03-15")}), "Sunday");
    EXPECT_EQ(f("DAYNAME", {ts("1970-01-01 10:00:00")}), "Thursday");
    EXPECT_EQ(f("MONTHNAME", {ts("2020-03-15 10:00:00")}), "March");
    EXPECT_EQ(f("MONTHNAME", {date("1969-12-31")}), "December");
    EXPECT_EQ(f("LAST_DAY", {date("2020-02-03")}), "2020-02-29");
    EXPECT_EQ(f("LAST_DAY", {ts("2021-02-03 10:00:00")}), "2021-02-28");
    EXPECT_EQ(fn("LAST_DAY", {ts("2021-02-03 10:00:00")})->type, LogicalType(TypeID::DATE));
    EXPECT_EQ(f("MAKE_DATE", {lit(I(2020)), lit(I(2)), lit(I(29))}), "2020-02-29");
    EXPECT_THROW(f("MAKE_DATE", {lit(I(2021)), lit(I(2)), lit(I(29))}), ConversionException);
    EXPECT_EQ(f("GREATEST", {date("2020-01-01"), date("2021-01-01")}), "2021-01-01");
    EXPECT_EQ(f("LEAST", {ts("2020-01-01"), ts("2021-01-01")}), "2020-01-01 00:00:00");
    EXPECT_EQ(f("GREATEST", {date("2020-01-01"), expr::nullLiteral()}), "NULL");
    EXPECT_EQ(f("CENTURY", {ts("2020-01-01")}), "21");
    EXPECT_EQ(f("CENTURY", {date("2001-01-01")}), "21");
    EXPECT_EQ(f("CENTURY", {date("2000-12-31")}), "20");
    EXPECT_EQ(f("EPOCH_MS", {lit(I(1500))}), "1970-01-01 00:00:01.5");
    EXPECT_EQ(f("TO_TIMESTAMP", {lit(D(1.5))}), "1970-01-01 00:00:01.5");
    EXPECT_EQ(f("TO_TIMESTAMP", {lit(D(-1.5))}), "1969-12-31 23:59:58.5");
    EXPECT_EQ(f("TO_EPOCH_MS", {ts("1970-01-01 00:00:01.5")}), "1500");
    EXPECT_EQ(fn("TO_EPOCH_MS", {ts("1970-01-01")})->type, LogicalType(TypeID::INT64));
}

TEST_F(DateTimeTest, CurrentDateAndTimestampAreFixedPerQuery) {
    EvalContext ctx;
    ctx.queryTimestamp = int64_t{1'600'000'000} * 1'000'000 + 5;
    auto d = fn("CURRENT_DATE", {});
    auto t = fn("CURRENT_TIMESTAMP", {});
    EXPECT_FALSE(d->isConstant());
    auto dc = evaluate(*d, cudf::table_view{}, 3, ctx);
    auto tc = evaluate(*t, cudf::table_view{}, 3, ctx);
    EXPECT_EQ(strings(toValues(dc->view(), TypeID::DATE)),
        (std::vector<std::string>{"2020-09-13", "2020-09-13", "2020-09-13"}));
    EXPECT_EQ(toValues(tc->view(), TypeID::TIMESTAMP)[2].toString(), "2020-09-13 12:26:40.000005");
}

TEST_F(DateTimeTest, IntervalConstructors) {
    EXPECT_EQ(f("TO_YEARS", {lit(I(2))}), "2 years");
    EXPECT_EQ(f("TO_MONTHS", {lit(I(3))}), "3 months");
    EXPECT_EQ(f("TO_DAYS", {lit(I(4))}), "4 days");
    EXPECT_EQ(f("TO_HOURS", {lit(I(5))}), "05:00:00");
    EXPECT_EQ(f("TO_MINUTES", {lit(I(6))}), "00:06:00");
    EXPECT_EQ(f("TO_SECONDS", {lit(I(7))}), "00:00:07");
    EXPECT_EQ(f("TO_MILLISECONDS", {lit(I(8))}), "00:00:00.008");
    EXPECT_EQ(f("TO_MICROSECONDS", {lit(I(9))}), "00:00:00.000009");
    EXPECT_EQ(f("TO_DAYS", {lit(I(-1))}), "-1 day");
    EXPECT_THROW(f("TO_YEARS", {lit(I(INT64_MAX))}), OverflowException);
    EXPECT_THROW(fn("TO_SECONDS", {lit(D(7.5))}), BinderException);
}

TEST_F(DateTimeTest, Arithmetic) {
    EXPECT_EQ(f("+", {date("2020-01-31"), iv("1 month")}), "2020-02-29");
    EXPECT_EQ(f("-", {date("2020-03-31"), iv("1 month")}), "2020-02-29");
    EXPECT_EQ(f("+", {date("2020-01-01"), lit(I(30))}), "2020-01-31");
    EXPECT_EQ(f("+", {lit(I(30)), date("2020-01-01")}), "2020-01-31");
    EXPECT_EQ(f("-", {date("2020-01-05"), lit(I(3))}), "2020-01-02");
    EXPECT_EQ(f("-", {date("2020-03-01"), date("2020-01-01")}), "60");
    EXPECT_EQ(fn("-", {date("2020-03-01"), date("2020-01-01")})->type, LogicalType(TypeID::INT64));
    EXPECT_EQ(f("+", {ts("2020-01-31 10:00:00"), iv("1 month 1 day 2 hours")}), "2020-03-01 12:00:00");
    EXPECT_EQ(f("+", {iv("1 hour"), ts("2020-01-01")}), "2020-01-01 01:00:00");
    EXPECT_EQ(f("-", {ts("2020-01-01"), iv("1 month")}), "2019-12-01 00:00:00");
    EXPECT_EQ(f("-", {ts("2020-01-02 00:00:00"), ts("2020-01-01 12:00:00")}), "12:00:00");
    EXPECT_EQ(f("-", {ts("2020-01-03 01:00:00"), ts("2020-01-01")}), "2 days 01:00:00");
    EXPECT_EQ(f("-", {ts("2020-01-01"), ts("2020-01-03 01:00:00")}), "-2 days -01:00:00");
    EXPECT_EQ(f("+", {iv("1 day"), iv("2 hours")}), "1 day 02:00:00");
    EXPECT_EQ(f("-", {iv("1 day"), iv("2 hours")}), "1 day -02:00:00");
    EXPECT_EQ(f("+", {date("2020-01-01"), iv("36 hours")}), "2020-01-02");
    EXPECT_EQ(f("-", {date("2020-01-01"), iv("1 day 1 hour")}), "2019-12-31");
    EXPECT_EQ(f("+", {iv("1 day"), date("2020-01-01")}), "2020-01-02");
    EXPECT_EQ(f("/", {iv("1 day"), lit(I(2))}), "12:00:00");
    EXPECT_EQ(f("/", {iv("3 months"), lit(I(2))}), "1 month 15 days");
    EXPECT_EQ(f("/", {iv("3 days"), lit(I(2))}), "1 day 12:00:00");
    EXPECT_EQ(f("/", {iv("1 year 1 day 1 second"), lit(I(3))}), "4 months 08:00:00.333333");
    EXPECT_THROW(f("/", {iv("1 day"), lit(I(0))}), RuntimeException);
    // Comparisons of intervals normalize months to 30 days.
    EXPECT_EQ(text(expr::comparison(CmpOp::EQ, iv("1 month"), iv("30 days"))), "true");
    EXPECT_EQ(text(expr::comparison(CmpOp::LT, iv("23 hours"), iv("1 day"))), "true");
    // Date and timestamp compare as timestamps.
    EXPECT_EQ(text(expr::comparison(CmpOp::GT, ts("2020-01-01 00:00:01"), date("2020-01-01"))), "true");
    EXPECT_EQ(text(expr::comparison(CmpOp::LT, date("2020-01-01"), lit(S("2021-01-01")))), "true");
}

TEST_F(DateTimeTest, Columns) {
    auto chunk = makeChunk({{TypeID::DATE, {F<int32_t>(TypeID::DATE, 0), N(TypeID::DATE), F<int32_t>(TypeID::DATE, -1)}}});
    auto d = expr::column(0, TypeID::DATE);
    EXPECT_EQ(strings(eval(fn("+", {d, iv("1 month")}), chunk)),
        (std::vector<std::string>{"1970-02-01", "NULL", "1970-01-31"}));
    EXPECT_EQ(strings(eval(fn("DAYNAME", {d}), chunk)),
        (std::vector<std::string>{"Thursday", "NULL", "Wednesday"}));
    EXPECT_EQ(strings(eval(fn("DATE_PART", {lit(S("year")), d}), chunk)),
        (std::vector<std::string>{"1970", "NULL", "1969"}));
}

} // namespace
