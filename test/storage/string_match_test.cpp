// The kernels that replaced three fixed libcudf regular expressions (storage/string_match.h), and
// the file reads that replaced kvikio (storage/transfer.h). Each matcher is checked against fixed
// expectations taken from the old regex and, while libcudf is still linked, against the old
// pattern itself.
#include <gtest/gtest.h>

#include <fcntl.h>
#include <unistd.h>

#include <cudf/copying.hpp>
#include <cudf/strings/contains.hpp>
#include <cudf/strings/regex/regex_program.hpp>
#include <cudf/strings/strings_column_view.hpp>
#include <rmm/device_buffer.hpp>

#include <algorithm>
#include <fstream>

#include "storage/string_match.h"
#include "storage/transfer.h"
#include "test_util.h"

using namespace creekdb;
using namespace creekdb::storage;
using namespace creekdb::storage::test;

namespace {

constexpr int NUL = -1;

std::unique_ptr<cudf::column> texts(const std::vector<std::optional<std::string>>& rows) {
    std::vector<Value> boxed;
    for (const auto& r : rows) {
        boxed.push_back(r ? Value(*r) : Value::null(LogicalType(TypeID::STRING)));
    }
    return valuesToColumn(boxed, TypeID::STRING);
}

// 1 / 0, or NUL for a null row.
std::vector<int> bools(const cudf::column_view& v) {
    std::vector<int> out;
    for (const auto& b : columnToValues(v, TypeID::BOOL)) {
        out.push_back(b.isNull() ? NUL : (b.get<uint8_t>() ? 1 : 0));
    }
    return out;
}

std::vector<int> oldRegex(const cudf::column_view& v, const std::string& pattern) {
    auto program = cudf::strings::regex_program::create(pattern);
    auto r = cudf::strings::contains_re(cudf::strings_column_view(v), *program, gpu::stream());
    return bools(r->view());
}

using Rows = std::vector<std::optional<std::string>>;

} // namespace

// ^\s*[IiUuDd] and ^\s*[Dd] (COPY ... CHANGELOG): \s is Unicode white space, and characters are
// read as libcudf reads them (lead byte gives the length, no validation).
TEST(StringMatch, ChangelogOperation) {
    initGpu();
    Rows rows{" i", "\tD", "\x0b" "D", "\x0cu", "\x85" "D", "\xc2\x85" "D", "\xc2\xa0" "D", "\x1c" "D", "",
        " ", "\nD", std::string("\0D", 2), "\xc3" "D", "x", "\r\nu", "\xc2 D", "\xc1\x04", "\xe0\x80\x80" "D",
        "\xe1\x9a\x80" "D", "D\xc2", "INSERT", "update", "  delete", "drop", "\xe3\x80\x80" "d", std::nullopt,
        "\xf0\x9f\x98\x80" "D"};
    auto col = texts(rows);
    std::vector<int> op{1, 1, 1, 1, 0, 1, 1, 1, 0, 0, 1, 0, 0, 0, 1, 1, 0, 0, 1, 1, 1, 1, 1, 1, 1, NUL, 0};
    std::vector<int> del{0, 1, 1, 0, 0, 1, 1, 1, 0, 0, 1, 0, 0, 0, 0, 1, 0, 0, 1, 1, 0, 0, 1, 1, 1, NUL, 0};
    EXPECT_EQ(bools(firstAfterSpaceIn(col->view(), "IiUuDd")->view()), op);
    EXPECT_EQ(bools(firstAfterSpaceIn(col->view(), "Dd")->view()), del);
    EXPECT_EQ(oldRegex(col->view(), "^\\s*[IiUuDd]"), op);
    EXPECT_EQ(oldRegex(col->view(), "^\\s*[Dd]"), del);
    // U+2000..U+200A are white space for \s; U+180E and U+FEFF are not.
    Rows uni;
    std::vector<int> uniOp, uniDel;
    for (int k = 0; k <= 0x0A; k++) {
        uni.push_back(std::string("\xe2\x80") + static_cast<char>(0x80 + k) + (k % 2 ? "d" : "U"));
        uniOp.push_back(1);
        uniDel.push_back(k % 2);
    }
    for (const char* t : {"\xe1\xa0\x8e" "D", "\xef\xbb\xbf" "D", "\xef\xbb\xbf"}) {
        uni.push_back(t);
        uniOp.push_back(0);
        uniDel.push_back(0);
    }
    auto uniCol = texts(uni);
    EXPECT_EQ(bools(firstAfterSpaceIn(uniCol->view(), "IiUuDd")->view()), uniOp);
    EXPECT_EQ(bools(firstAfterSpaceIn(uniCol->view(), "Dd")->view()), uniDel);
    EXPECT_EQ(oldRegex(uniCol->view(), "^\\s*[IiUuDd]"), uniOp);
    EXPECT_EQ(oldRegex(uniCol->view(), "^\\s*[Dd]"), uniDel);
    // A sliced column reads its own rows.
    auto part = cudf::slice(col->view(), {3, 9})[0];
    EXPECT_EQ(bools(firstAfterSpaceIn(part, "Dd")->view()), std::vector<int>(del.begin() + 3, del.begin() + 9));
    EXPECT_EQ(bools(firstAfterSpaceIn(texts({})->view(), "Dd")->view()), std::vector<int>{});
}

// ^\s*-?[0-9]+-[0-9]+-[0-9]+.*([Zz]|[+-][0-9]+(:[0-9]+)?)\s*$ (session time zone: the text has
// its own offset).
TEST(StringMatch, ExplicitZone) {
    initGpu();
    Rows rows{"2020-01-01", "2020-01-01Z", "2020-01-01-05", "2020-1-1", "2020-1-1Z", " -2020-01-01T00:00+05:30 ",
        "2020-01-01\nZ", "2020-01-01 x\n", "2020-01-01 +5\n", "2020-01-01 +5:", "2020-01-01\r+5", "2020-01-01\xc3+5",
        "2020-01-01\xc3\n+5", "2020-01-01 +05\xc3", "2020-01-01 \xc3Z", "2020-01-0z", "--2020-01-01Z",
        "2020-01-01+05\xc2\xa0", "2020-01-01+05\xc2\x85", std::string("2020-01-01Z\0", 12),
        std::string("2020-01-01\0Z", 12), "2020-01-01 \xe2\x80\xa8Z", "2020-01-01 \xc2\x85Z", "2020-01-01\xc0:",
        "\xc0\xb0" "2020-01-01Z", "2020-01-01 +5\xc2 ", "2020-01-01\xc0\nZ", "", std::nullopt, "   ",
        "2024-03-10 02:30:00", "2024-03-10 02:30:00+01", "2024-03-10T02:30:00.123-08:00", "2024-03-10 02:30:00 z",
        "2024-03-10 02:30:00 UTC", "2024-03-10 02:30:00+", "2024-03-10 02:30:00+01:", "-1-2-3+4:5\t\n ",
        "1-2-3Z\n\n", "1-2-3\nZ", "a2020-01-01Z", "2020-01-01Z ", "\xe3\x80\x80" "2020-01-01Z\xe3\x80\x80",
        "2020-01-01 \xe6\x97\xa5Z", "2020-01-01Z\xe6\x97\xa5"};
    auto col = texts(rows);
    std::vector<int> expected{0, 1, 1, 0, 1, 1, 0, 0, 1, 0, 1, 0, 1, 0, 0, 1, 0, 1, 1, 0, 1, 1, 1, 0, 0, 1, 1,
        0, NUL, 0, 0, 1, 1, 1, 0, 0, 0, 1, 1, 0, 0, 1, 1, 1, 0};
    EXPECT_EQ(bools(hasExplicitZone(col->view())->view()), expected);
    EXPECT_EQ(oldRegex(col->view(), "^\\s*-?[0-9]+-[0-9]+-[0-9]+.*([Zz]|[+-][0-9]+(:[0-9]+)?)\\s*$"), expected);
    Rows uni;
    std::vector<int> uniWant;
    for (int k = 0; k <= 0x0A; k++) {
        std::string space = std::string("\xe2\x80") + static_cast<char>(0x80 + k);
        uni.push_back(space + "2020-01-01+05" + space);
        uniWant.push_back(1);
    }
    for (const char* t : {"2020-01-01Z\xe1\xa0\x8e", "\xe1\xa0\x8e" "2020-01-01Z", "2020-01-01Z\xef\xbb\xbf",
             "\xef\xbb\xbf" "2020-01-01Z"}) {
        uni.push_back(t);
        uniWant.push_back(0);
    }
    auto uniCol = texts(uni);
    EXPECT_EQ(bools(hasExplicitZone(uniCol->view())->view()), uniWant);
    EXPECT_EQ(oldRegex(uniCol->view(), "^\\s*-?[0-9]+-[0-9]+-[0-9]+.*([Zz]|[+-][0-9]+(:[0-9]+)?)\\s*$"), uniWant);
    auto part = cudf::slice(col->view(), {20, 30})[0];
    EXPECT_EQ(bools(hasExplicitZone(part)->view()), std::vector<int>(expected.begin() + 20, expected.begin() + 30));
}

// <delimiter>|<quote>|<escape>|\n|\r (CSV writer with QUOTE or ESCAPE other than '"').
TEST(StringMatch, CsvFieldNeedsQuotes) {
    initGpu();
    Rows rows{"a,b", "a\nb", "\"x", "plain", "", std::nullopt, "tab\there", "cr\r", "back\\slash", "'q'", "\xe2\x82\xac"};
    auto col = texts(rows);
    std::vector<int> expected{1, 1, 1, 0, 0, NUL, 0, 1, 1, 0, 0};
    EXPECT_EQ(bools(containsAnyByte(col->view(), std::string{',', '"', '\\', '\n', '\r'})->view()), expected);
    EXPECT_EQ(oldRegex(col->view(), ",|\"|\\\\|\\n|\\r"), expected);
    std::vector<int> tabs{0, 1, 0, 0, 0, NUL, 1, 1, 0, 1, 0};
    EXPECT_EQ(bools(containsAnyByte(col->view(), std::string{'\t', '\'', '\'', '\n', '\r'})->view()), tabs);
    EXPECT_EQ(oldRegex(col->view(), "\\t|'|'|\\n|\\r"), tabs);
    // Changed on purpose: the regex read an invalid UTF-8 lead byte and the delimiter after it as one
    // character and left such a field unquoted, which broke the row; bytes are compared now.
    Rows bad{"\xc3,", "\xe2,x", "\xc3\"", "\xf0\"aa"};
    auto badCol = texts(bad);
    EXPECT_EQ(oldRegex(badCol->view(), ",|\"|\\n|\\r"), (std::vector<int>{0, 0, 0, 0}));
    EXPECT_EQ(bools(containsAnyByte(badCol->view(), std::string{',', '"', '"', '\n', '\r'})->view()),
        (std::vector<int>{1, 1, 1, 1}));
}

// uploadFromFile without kvikio: the same bytes with direct storage on and off, across the 16 MiB
// staging blocks, and the same errors.
TEST(Transfer, UploadFromFile) {
    initGpu();
    TempDir dir("transfer");
    std::filesystem::create_directories(dir.path());
    auto path = dir.path() + "/data.bin";
    const size_t bytes = (size_t{33} << 20) + 12345;
    std::vector<char> data(bytes + 100);
    for (size_t i = 0; i < data.size(); i++) {
        data[i] = static_cast<char>((i * 2654435761u) >> 13);
    }
    std::ofstream(path, std::ios::binary).write(data.data(), static_cast<std::streamsize>(data.size()));
    auto& engine = TransferEngine::instance();
    const bool saved = engine.directStorage();
    for (bool direct : {false, true}) {
        engine.setDirectStorage(direct);
        EXPECT_EQ(engine.directStorageStatus(), direct ? "compatibility" : "off");
        auto before = engine.stats().directBytes;
        rmm::device_buffer dst(bytes, gpu::stream(), gpu::memoryResource());
        engine.uploadFromFile(path, 77, bytes, dst.data());
        std::vector<char> back(bytes);
        engine.download(dst.data(), bytes, back.data());
        EXPECT_TRUE(std::equal(back.begin(), back.end(), data.begin() + 77)) << direct;
        EXPECT_EQ(engine.stats().directBytes - before, direct ? bytes : 0) << direct;
        rmm::device_buffer small(10, gpu::stream(), gpu::memoryResource());
        try {
            engine.uploadFromFile(path, data.size() - 5, 10, small.data());
            ADD_FAILURE() << "read past the end";
        } catch (const StorageException& e) {
            // The two messages the cuFile and the plain path gave.
            std::string want = direct ? "Cannot read " + path + ": unexpected end of file."
                                      : "Cannot read a file: unexpected end of file";
            EXPECT_NE(std::string(e.what()).find(want), std::string::npos) << e.what();
        }
        EXPECT_THROW(engine.uploadFromFile(dir.path() + "/missing.bin", 0, 10, small.data()), StorageException);
        // A read that fails on the third 16 MiB block: the copies of the first two must not still be
        // writing into the buffer once the caller frees it on gpu::stream().
        for (int round = 0; round < 3; round++) {
            {
                rmm::device_buffer big(size_t{48} << 20, gpu::stream(), gpu::memoryResource());
                try {
                    engine.uploadFromFile(path, 0, big.size(), big.data());
                    ADD_FAILURE() << "read past the end";
                } catch (const StorageException& e) {
                    std::string want = direct ? "Cannot read " + path + ": unexpected end of file."
                                              : "Cannot read a file: unexpected end of file";
                    EXPECT_NE(std::string(e.what()).find(want), std::string::npos) << e.what();
                }
            } // freed on gpu::stream()
            rmm::device_buffer reuse(size_t{48} << 20, gpu::stream(), gpu::memoryResource());
            GG_CUDA_CHECK(cudaMemsetAsync(reuse.data(), 0, reuse.size(), gpu::stream().get()));
            std::vector<char> zeros(reuse.size(), 1);
            engine.download(reuse.data(), reuse.size(), zeros.data());
            EXPECT_TRUE(std::all_of(zeros.begin(), zeros.end(), [](char c) { return c == 0; })) << direct;
            EXPECT_EQ(cudaStreamSynchronize(gpu::stream().get()), cudaSuccess);
            EXPECT_EQ(cudaGetLastError(), cudaSuccess);
        }
        // And the engine still reads correctly afterwards.
        rmm::device_buffer again(bytes, gpu::stream(), gpu::memoryResource());
        engine.uploadFromFile(path, 77, bytes, again.data());
        std::vector<char> back2(bytes);
        engine.download(again.data(), bytes, back2.data());
        EXPECT_TRUE(std::equal(back2.begin(), back2.end(), data.begin() + 77)) << direct;
    }
    engine.setDirectStorage(saved);
}
