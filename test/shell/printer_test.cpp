// Shell pieces that need no database: statement splitting, result printing, size parsing.
#include <gtest/gtest.h>

#include <cmath>
#include <sstream>

#include "byte_size.h"
#include "result_printer.h"
#include "statement_splitter.h"

namespace creekdb::shell {
namespace {

TEST(StatementSplitterTest, SplitsOnSemicolonsOutsideStringsAndComments) {
    auto r = splitStatements("RETURN 1; RETURN ';' AS `a;b`; // c;\nRETURN \"x\\\";\" /* ; */; RETURN");
    ASSERT_EQ(r.statements.size(), 3u);
    EXPECT_EQ(r.statements[0], "RETURN 1;");
    EXPECT_EQ(r.statements[1], " RETURN ';' AS `a;b`;");
    EXPECT_EQ(r.statements[2], " // c;\nRETURN \"x\\\";\" /* ; */;");
    EXPECT_EQ(r.rest, " RETURN");
    // An unterminated string keeps the statement open.
    auto open = splitStatements("RETURN 'a;");
    EXPECT_TRUE(open.statements.empty());
    EXPECT_EQ(open.rest, "RETURN 'a;");
    // Empty statements are dropped.
    EXPECT_TRUE(splitStatements(" ; ;\n").statements.empty());
    EXPECT_EQ(splitStatements("MATCH (`a``;`) RETURN 1;").statements.size(), 1u);
}

TEST(StatementSplitterTest, Blank) {
    EXPECT_TRUE(isBlank(""));
    EXPECT_TRUE(isBlank("  \n ; // comment\n /* block */ "));
    EXPECT_FALSE(isBlank("RETURN 1"));
    EXPECT_FALSE(isBlank("/* x */ y"));
}

TableView sample() {
    TableView t;
    t.names = {"name", "n", "tags"};
    t.types = {LogicalType(TypeID::STRING), LogicalType(TypeID::INT64),
               LogicalType::list(LogicalType(TypeID::STRING))};
    const std::vector<std::vector<Value>> rows = {
        {Value("Alice"), Value(int64_t{3}), Value::nested(t.types[2], {Value("a"), Value("b,c")})},
        {Value("Bob \"B\"\nsecond line"), Value::null(LogicalType(TypeID::INT64)),
         Value::nested(t.types[2], {})},
        {Value("名字"), Value(int64_t{-12345}), Value::null(t.types[2])},
    };
    t.numRows = rows.size();
    t.value = [rows](uint64_t r, uint64_t c) { return rows[r][c]; };
    return t;
}

std::string print(const TableView& t, OutputMode mode, uint64_t maxRows = 0) {
    PrintOptions options;
    options.mode = mode;
    options.maxRows = maxRows;
    std::ostringstream out;
    printTable(out, t, options);
    return out.str();
}

TEST(ResultPrinterTest, Box) {
    EXPECT_EQ(print(sample(), OutputMode::BOX),
              "┌──────────────────────┬────────┬──────────┐\n"
              "│ name                 │ n      │ tags     │\n"
              "│ STRING               │ INT64  │ STRING[] │\n"
              "├──────────────────────┼────────┼──────────┤\n"
              "│ Alice                │      3 │ [a, b,c] │\n"
              "│ Bob \"B\"\\nsecond line │        │ []       │\n"
              "│ 名字                 │ -12345 │          │\n"
              "└──────────────────────┴────────┴──────────┘\n"
              "(3 rows, 3 columns)\n");
}

TEST(ResultPrinterTest, BoxRowLimitAndCellWidth) {
    const std::string limited = print(sample(), OutputMode::BOX, 1);
    EXPECT_NE(limited.find("│ …"), std::string::npos);
    EXPECT_NE(limited.find("(3 rows, 3 columns; 2 more rows not shown)"), std::string::npos);
    EXPECT_EQ(limited.find("Bob"), std::string::npos);

    TableView wide;
    wide.names = {"s"};
    wide.types = {LogicalType(TypeID::STRING)};
    wide.numRows = 1;
    wide.value = [](uint64_t, uint64_t) { return Value(std::string(100, 'x')); };
    PrintOptions options;
    options.maxColumnWidth = 10;
    std::ostringstream out;
    printTable(out, wide, options);
    EXPECT_NE(out.str().find("│ xxxxxxxxx… │"), std::string::npos);
}

TEST(ResultPrinterTest, CsvTsv) {
    EXPECT_EQ(print(sample(), OutputMode::CSV),
              "name,n,tags\n"
              "Alice,3,\"[a, b,c]\"\n"
              "\"Bob \"\"B\"\"\nsecond line\",,[]\n"
              "名字,-12345,\n");
    EXPECT_EQ(print(sample(), OutputMode::TSV),
              "name\tn\ttags\n"
              "Alice\t3\t[a, b,c]\n"
              "Bob \"B\"\\nsecond line\t\t[]\n"
              "名字\t-12345\t\n");
    EXPECT_EQ(print(sample(), OutputMode::CSV, 1), "name,n,tags\nAlice,3,\"[a, b,c]\"\n");
}

TEST(ResultPrinterTest, Json) {
    EXPECT_EQ(print(sample(), OutputMode::JSON),
              "[\n"
              "  {\"name\": \"Alice\", \"n\": 3, \"tags\": [\"a\", \"b,c\"]},\n"
              "  {\"name\": \"Bob \\\"B\\\"\\nsecond line\", \"n\": null, \"tags\": []},\n"
              "  {\"name\": \"名字\", \"n\": -12345, \"tags\": null}\n"
              "]\n");
    EXPECT_EQ(print(sample(), OutputMode::JSONL, 1), "{\"name\": \"Alice\", \"n\": 3, \"tags\": [\"a\", \"b,c\"]}\n");
    TableView empty = sample();
    empty.numRows = 0;
    EXPECT_EQ(print(empty, OutputMode::JSON), "[]\n");
}

TEST(ResultPrinterTest, Markdown) {
    EXPECT_EQ(print(sample(), OutputMode::MARKDOWN, 2),
              "| name | n | tags |\n"
              "| --- | ---: | --- |\n"
              "| Alice | 3 | [a, b,c] |\n"
              "| Bob \"B\"\\\\nsecond line |  | [] |\n"
              "\n(3 rows, 3 columns; 1 more rows not shown)\n");
}

TEST(ResultPrinterTest, JsonValues) {
    EXPECT_EQ(toJson(Value(true)), "true");
    EXPECT_EQ(toJson(Value(1.5)), "1.5");
    EXPECT_EQ(toJson(Value(std::nan(""))), "null");
    EXPECT_EQ(toJson(Value::fixed(LogicalType(TypeID::DATE), int32_t{0})), "\"1970-01-01\"");
    const auto internal = Value::fixed(LogicalType(TypeID::INTERNAL_ID), int64_t{(int64_t{2} << 48) | 7});
    EXPECT_EQ(toJson(internal), "{\"table\": 2, \"offset\": 7}");
    const auto structType = LogicalType::structOf({StructField("a", LogicalType(TypeID::INT64)),
                                                   StructField("b", LogicalType(TypeID::STRING))});
    EXPECT_EQ(toJson(Value::nested(structType, {Value(int64_t{1}), Value("x")})), "{\"a\": 1, \"b\": \"x\"}");
    const auto mapType = LogicalType::map(LogicalType(TypeID::STRING), LogicalType(TypeID::INT64));
    const auto entryType = mapType.childType();
    EXPECT_EQ(toJson(Value::nested(mapType, {Value::nested(entryType, {Value("k"), Value(int64_t{9})})})),
              "[{\"key\": \"k\", \"value\": 9}]");
    EXPECT_EQ(toJson(Value("tab\there\x01")), "\"tab\\there\\u0001\"");
}

TEST(ResultPrinterTest, Helpers) {
    EXPECT_EQ(displayWidth("abc"), 3u);
    EXPECT_EQ(displayWidth("名字"), 4u);
    EXPECT_EQ(displayWidth("é"), 1u);
    EXPECT_EQ(csvField("plain"), "plain");
    EXPECT_EQ(csvField(" padded"), "\" padded\"");
    OutputMode mode;
    EXPECT_TRUE(parseOutputMode("JSON", mode));
    EXPECT_EQ(mode, OutputMode::JSON);
    EXPECT_TRUE(parseOutputMode("md", mode));
    EXPECT_EQ(mode, OutputMode::MARKDOWN);
    EXPECT_FALSE(parseOutputMode("xml", mode));
}

// Security review 2026-11-17, A-7 and A-16: text from the database cannot drive the terminal, start
// a spreadsheet formula, break a Markdown table or make JSON unparsable.
TEST(ResultPrinterTest, HostileText) {
    TableView t;
    t.names = {"c\x1b[2J"};
    t.types = {LogicalType(TypeID::STRING)};
    const std::vector<std::string> cells = {"red\x1b[31mRED\x07 bs\b c1\xc2\x9b" "31m del\x7f", "=HYPERLINK(\"http://evil\")",
                                            "a\\|b <img src=x> &", "bad\xff\xfe\xc3", "-12.5", "\xc3\xa9t\xc3\xa9"};
    t.numRows = cells.size();
    t.value = [cells](uint64_t r, uint64_t) { return Value(cells[r]); };

    const std::string box = print(t, OutputMode::BOX);
    EXPECT_EQ(box.find('\x1b'), std::string::npos);
    EXPECT_EQ(box.find('\x07'), std::string::npos);
    EXPECT_EQ(box.find('\b'), std::string::npos);
    EXPECT_EQ(box.find("\xc2\x9b"), std::string::npos);
    EXPECT_NE(box.find("red\\x1b[31mRED\\x07 bs\\x08 c1\\u{9b}31m del\\x7f"), std::string::npos) << box;
    EXPECT_NE(box.find("c\\x1b[2J"), std::string::npos);
    EXPECT_NE(box.find("\xc3\xa9t\xc3\xa9"), std::string::npos); // ordinary non-ASCII text is untouched

    PrintOptions options;
    options.mode = OutputMode::CSV;
    std::ostringstream raw;
    printTable(raw, t, options);
    EXPECT_NE(raw.str().find('\x1b'), std::string::npos); // a file gets the bytes
    options.escapeControls = true;
    options.guardFormulas = true;
    for (const OutputMode mode : {OutputMode::CSV, OutputMode::TSV}) {
        options.mode = mode;
        std::ostringstream out;
        printTable(out, t, options);
        EXPECT_EQ(out.str().find('\x1b'), std::string::npos);
        EXPECT_EQ(out.str().find("\xc2\x9b"), std::string::npos);
        EXPECT_NE(out.str().find("'=HYPERLINK"), std::string::npos) << out.str();
        EXPECT_NE(out.str().find("\n-12.5\n"), std::string::npos) << out.str(); // a number is no formula
    }

    const std::string markdown = print(t, OutputMode::MARKDOWN);
    EXPECT_NE(markdown.find("a\\\\\\|b &lt;img src=x> &amp;"), std::string::npos) << markdown;

    const std::string json = print(t, OutputMode::JSONL);
    EXPECT_NE(json.find("bad\xef\xbf\xbd\xef\xbf\xbd\xef\xbf\xbd\""), std::string::npos) << json;
    EXPECT_NE(json.find("c1\\u009b31m del\\u007f"), std::string::npos) << json;
    EXPECT_EQ(json.find('\x1b'), std::string::npos);
    EXPECT_EQ(escapeControls("a\nb\tc\x1b", true), "a\nb\tc\\x1b");
    EXPECT_EQ(escapeControls("a\nb", false), "a\\x0ab");
}

TEST(ByteSizeTest, Parse) {
    uint64_t b = 0;
    EXPECT_TRUE(parseByteSize("1GiB", b));
    EXPECT_EQ(b, uint64_t{1} << 30);
    EXPECT_TRUE(parseByteSize("512M", b));
    EXPECT_EQ(b, uint64_t{512} << 20);
    EXPECT_TRUE(parseByteSize("2gb", b));
    EXPECT_EQ(b, uint64_t{2} << 30);
    EXPECT_TRUE(parseByteSize("1000", b));
    EXPECT_EQ(b, 1000u);
    EXPECT_FALSE(parseByteSize("1.5G", b));
    EXPECT_FALSE(parseByteSize("lots", b));
    EXPECT_FALSE(parseByteSize("99999999999T", b));
}

} // namespace
} // namespace creekdb::shell
