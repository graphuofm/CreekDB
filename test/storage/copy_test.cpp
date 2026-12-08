#include <chrono>
#include <fstream>
#include <map>
#include <set>
#include <sstream>

#include <gtest/gtest.h>

#include "common/datetime.h"
#include "graph/csr.h"
#include "ref_corpus.h"
#include "storage/csv_tokenizer.h"
#include "storage/file_reader.h"
#include "storage/file_writer.h"
#include "test_util.h"

using namespace creekdb;
using namespace creekdb::storage;
using namespace creekdb::storage::test;

namespace {

const std::string DATASET = refcorpus::ladybugDataset();

std::vector<std::vector<Value>> tokenizeText(const std::string& text, const CsvOptions& options,
    int columns, std::vector<bool>* bad = nullptr) {
    initGpu();
    rmm::device_buffer buffer(text.data(), text.size(), gpu::stream(), gpu::memoryResource());
    auto fields = tokenizeCsv(buffer, options, columns);
    std::vector<std::vector<Value>> rows(fields.numRows);
    for (auto& c : fields.columns) {
        auto values = columnToValues(c->view(), TypeID::STRING);
        for (size_t r = 0; r < values.size(); r++) {
            rows[r].push_back(values[r]);
        }
    }
    if (bad) {
        for (auto& v : columnToValues(fields.badRow->view(), TypeID::BOOL)) {
            bad->push_back(v.get<uint8_t>());
        }
    }
    return rows;
}

catalog::PropertyDefinition prop(const std::string& name, LogicalType type) {
    return catalog::PropertyDefinition(name, std::move(type));
}

// tinysnb's schema.cypher with the types we lack replaced: UNION -> STRING, INT128 -> DOUBLE.
// movies (TIMESTAMP_NS / _MS / _SEC / _TZ, INT128, UNION) is left out.
void createTinySnb(Transaction& txn) {
    using LT = LogicalType;
    catalog::NodeTableDefinition person;
    person.name = "person";
    person.properties = {prop("ID", TypeID::INT64), prop("fName", TypeID::STRING),
        prop("gender", TypeID::INT64), prop("isStudent", TypeID::BOOL),
        prop("isWorker", TypeID::BOOL), prop("age", TypeID::INT64), prop("eyeSight", TypeID::DOUBLE),
        prop("birthdate", TypeID::DATE), prop("registerTime", TypeID::TIMESTAMP),
        prop("lastJobDuration", TypeID::INTERVAL), prop("workedHours", LT::list(TypeID::INT64)),
        prop("usedNames", LT::list(TypeID::STRING)),
        prop("courseScoresPerTerm", LT::list(LT::list(TypeID::INT64))),
        prop("grades", LT::array(TypeID::INT64, 4)), prop("height", TypeID::FLOAT),
        prop("u", TypeID::UUID)};
    person.primaryKey = "ID";
    txn.createNodeTable(person);
    catalog::NodeTableDefinition org;
    org.name = "organisation";
    auto stock = LT::structOf({StructField("price", LT::list(TypeID::INT64)),
        StructField("volume", TypeID::INT64)});
    org.properties = {prop("ID", TypeID::INT64), prop("name", TypeID::STRING),
        prop("orgCode", TypeID::INT64), prop("mark", TypeID::DOUBLE), prop("score", TypeID::INT64),
        prop("history", TypeID::STRING), prop("licenseValidInterval", TypeID::INTERVAL),
        prop("rating", TypeID::DOUBLE),
        prop("state", LT::structOf({StructField("revenue", TypeID::INT16),
                          StructField("location", LT::list(TypeID::STRING)),
                          StructField("stock", stock)})),
        prop("info", TypeID::STRING)};
    org.primaryKey = "ID";
    txn.createNodeTable(org);
    auto rel = [&](const std::string& name, const std::string& from, const std::string& to,
                   std::vector<catalog::PropertyDefinition> props, catalog::Multiplicity src,
                   catalog::Multiplicity dst) {
        catalog::RelTableDefinition def;
        def.name = name;
        def.fromTo = {{from, to}};
        def.properties = std::move(props);
        def.srcMultiplicity = src;
        def.dstMultiplicity = dst;
        txn.createRelTable(def);
    };
    using M = catalog::Multiplicity;
    rel("knows", "person", "person",
        {prop("date", TypeID::DATE), prop("meetTime", TypeID::TIMESTAMP),
            prop("validInterval", TypeID::INTERVAL), prop("comments", LT::list(TypeID::STRING)),
            prop("summary", LT::structOf({StructField("locations", LT::list(TypeID::STRING)),
                                StructField("transfer",
                                    LT::structOf({StructField("day", TypeID::DATE),
                                        StructField("amount", LT::list(TypeID::INT64))}))})),
            prop("notes", TypeID::STRING), prop("someMap", LT::map(TypeID::STRING, TypeID::STRING))},
        M::MANY, M::MANY);
    rel("studyAt", "person", "organisation",
        {prop("year", TypeID::INT64), prop("places", LT::list(TypeID::STRING)),
            prop("length", TypeID::INT16), prop("level", TypeID::INT8), prop("code", TypeID::UINT64),
            prop("temperature", TypeID::UINT32), prop("ulength", TypeID::UINT16),
            prop("ulevel", TypeID::UINT8), prop("hugedata", TypeID::DOUBLE)},
        M::MANY, M::ONE);
    rel("workAt", "person", "organisation",
        {prop("year", TypeID::INT64), prop("grading", LT::array(TypeID::DOUBLE, 2)),
            prop("rating", TypeID::FLOAT)},
        M::MANY, M::ONE);
    rel("meets", "person", "person",
        {prop("location", LT::array(TypeID::FLOAT, 2)), prop("times", TypeID::INT64),
            prop("data", TypeID::BLOB)},
        M::MANY, M::ONE);
    rel("marries", "person", "person",
        {prop("usedAddress", LT::list(TypeID::STRING)), prop("address", LT::array(TypeID::INT16, 2)),
            prop("note", TypeID::STRING)},
        M::ONE, M::ONE);
}

void copyTinySnb(Transaction& txn) {
    auto& cat = txn.catalog();
    ReadOptions opts;
    auto dir = DATASET + "tinysnb/";
    txn.copyFrom(cat.getTable("person").id, {dir + "vPerson.csv"}, opts);
    txn.copyFrom(cat.getTable("person").id, {dir + "vPerson2.csv"}, opts);
    txn.copyFrom(cat.getTable("organisation").id, {dir + "vOrganisation.csv"}, opts);
    txn.copyFrom(cat.getTable("knows").id, {dir + "eKnows.csv"}, opts);
    txn.copyFrom(cat.getTable("knows").id, {dir + "eKnows_2.csv"}, opts);
    txn.copyFrom(cat.getTable("studyAt").id, {dir + "eStudyAt.csv"}, opts);
    txn.copyFrom(cat.getTable("workAt").id, {dir + "eWorkAt.csv"}, opts);
    txn.copyFrom(cat.getTable("meets").id, {dir + "eMeets.csv"}, opts);
    txn.copyFrom(cat.getTable("marries").id, {dir + "eMarries.csv"}, opts);
}

// First two fields of each line of a headerless CSV of rels (host reference).
std::vector<std::pair<int64_t, int64_t>> edgeList(const std::string& path, bool header) {
    std::ifstream in(path);
    std::string line;
    std::vector<std::pair<int64_t, int64_t>> edges;
    bool first = true;
    while (std::getline(in, line)) {
        if (line.empty() || (header && first)) {
            first = false;
            continue;
        }
        first = false;
        auto c1 = line.find(',');
        auto c2 = line.find(',', c1 + 1);
        edges.emplace_back(std::stoll(line.substr(0, c1)),
            std::stoll(line.substr(c1 + 1, c2 - c1 - 1)));
    }
    return edges;
}

} // namespace

TEST(CsvTest, Tokenizer) {
    CsvOptions o;
    auto rows = tokenizeText("a,b,c\n1,\"x,y\",\"q\\\"z\"\r\n\n2,,\"\"\n3,\"multi\nline\",\"a\"\"b\"", o, 3);
    ASSERT_EQ(rows.size(), 4u);
    EXPECT_EQ(rows[0][2], str("c"));
    EXPECT_EQ(rows[1][1], str("x,y"));
    EXPECT_EQ(rows[1][2], str("q\"z"));
    EXPECT_TRUE(rows[2][1].isNull()); // unquoted empty
    EXPECT_TRUE(rows[2][2].isNull()); // quoted empty: NULL too, as in the reference
    EXPECT_EQ(rows[3][1], str("multi\nline"));
    EXPECT_EQ(rows[3][2], str("a\"b"));
    std::vector<bool> bad;
    auto r2 = tokenizeText("1|2\n3|4|5\n6\n", CsvOptions{std::nullopt, '|'}, 2, &bad);
    ASSERT_EQ(r2.size(), 3u);
    EXPECT_EQ(r2[0][1], str("2"));
    EXPECT_EQ(bad, (std::vector<bool>{false, true, true}));
    // Long input: chunk boundaries inside quoted fields.
    std::string big;
    for (int i = 0; i < 5000; i++) {
        big += std::to_string(i) + ",\"" + std::string(i % 300, 'x') + ",\n\"\n";
    }
    auto r3 = tokenizeText(big, o, 2);
    ASSERT_EQ(r3.size(), 5000u);
    EXPECT_EQ(r3[4999][1].str(), std::string(4999 % 300, 'x') + ",\n");
}

TEST(CopyTest, TinySnb) {
    CREEKDB_REQUIRE_REF_CORPUS(DATASET);
    initGpu();
    auto sm = StorageManager::open({});
    auto txn = sm->beginWrite();
    createTinySnb(*txn);
    copyTinySnb(*txn);
    sm->commit(*txn);
    auto r = sm->beginReadOnly();
    auto& cat = r->catalog();
    auto& person = cat.getTable("person");
    EXPECT_EQ(r->numRows(person.id), 8u);
    EXPECT_EQ(r->numRows(cat.getTable("organisation").id), 3u);
    auto knows = cat.getTable("knows");
    EXPECT_EQ(r->numRows(knows.id), 14u);
    EXPECT_EQ(r->numRows(cat.getTable("studyAt").id), 3u);
    EXPECT_EQ(r->numRows(cat.getTable("workAt").id), 3u);
    EXPECT_EQ(r->numRows(cat.getTable("meets").id), 7u);
    EXPECT_EQ(r->numRows(cat.getTable("marries").id), 3u);

    // Spot values against the reference (Kuzu prints these for the same data).
    auto rows = scanAll(*r, person.id,
        {person.findProperty("ID")->id, person.findProperty("fName")->id,
            person.findProperty("registerTime")->id, person.findProperty("lastJobDuration")->id,
            person.findProperty("u")->id, person.findProperty("courseScoresPerTerm")->id,
            person.findProperty("grades")->id});
    EXPECT_EQ(rows[1][0], i64(2));
    EXPECT_EQ(rows[1][1], str("Bob"));
    EXPECT_EQ(rows[1][2].toString(), "2008-11-03 15:25:30.000526");
    EXPECT_EQ(rows[0][3].toString(), "3 years 2 days 13:02:00");
    EXPECT_EQ(rows[3][4].str(), "a0eebc99-9c0b-4ef8-bb6d-6bb9bd380a14");
    EXPECT_EQ(rows[3][5].toString(), "[[7, 4], [8, 8], [9]]");
    EXPECT_EQ(rows[7][1], str("Hubert Blaine Wolfeschlegelsteinhausenbergerdorff"));
    EXPECT_EQ(rows[0][6].children().size(), 4u);
    auto& org = cat.getTable("organisation");
    auto orgs = scanAll(*r, org.id, {org.findProperty("state")->id, org.findProperty("info")->id});
    EXPECT_EQ(orgs[1][0].toString(),
        "{revenue: 152, location: [\"vanco,uver north area\"], stock: {price: [15, 78, 671], volume: 432}}");
    EXPECT_EQ(orgs[0][1], str("3.12"));
    auto kn = scanAll(*r, knows.id, {knows.findProperty("someMap")->id, knows.findProperty("summary")->id});
    EXPECT_EQ(kn[1][0].toString(), "{c=d, e=f, 1=2}");
    EXPECT_TRUE(kn[2][0].isNull());
    EXPECT_EQ(kn[0][1].toString(),
        "{locations: ['toronto', 'waterloo'], transfer: {day: 2021-01-02, amount: [100, 200]}}");

    // CSR of knows equals the edge list of the two files (person IDs map to offsets by PK).
    auto edges = edgeList(DATASET + "tinysnb/eKnows.csv", false);
    auto more = edgeList(DATASET + "tinysnb/eKnows_2.csv", false);
    edges.insert(edges.end(), more.begin(), more.end());
    std::vector<int64_t> keys;
    for (auto& [s, d] : edges) {
        keys.push_back(s);
        keys.push_back(d);
    }
    auto keyCol = int64Column(keys);
    auto offs = columnValues(r->lookupPrimaryKey(person.id, keyCol->view())->view(), TypeID::INT64);
    std::multiset<std::pair<int64_t, int64_t>> expected, actual;
    for (size_t i = 0; i < edges.size(); i++) {
        expected.insert({offs[2 * i].get<int64_t>(), offs[2 * i + 1].get<int64_t>()});
    }
    auto topo = r->topology(knows.id);
    auto fwd = topo->forward.view();
    std::vector<int64_t> o(fwd.numSources + 1), idx(fwd.numEdges);
    cudaMemcpy(o.data(), fwd.offsets, o.size() * 8, cudaMemcpyDeviceToHost);
    cudaMemcpy(idx.data(), fwd.indices, idx.size() * 8, cudaMemcpyDeviceToHost);
    for (int64_t v = 0; v < fwd.numSources; v++) {
        for (auto e = o[v]; e < o[v + 1]; e++) {
            actual.insert({v, idx[e]});
        }
    }
    EXPECT_EQ(actual, expected);
    // studyAt is MANY_ONE: a second university for the same person is rejected.
    auto w = sm->beginWrite();
    auto study = w->catalog().getTable("studyAt").id;
    auto extra = DATASET + "tinysnb/eStudyAt.csv";
    EXPECT_THROW(w->copyFrom(study, {extra}, ReadOptions{}), RuntimeException);
    EXPECT_EQ(w->numRows(study), 3u); // the failed COPY left nothing behind
    sm->rollback(*w);
}

TEST(CopyTest, Types50kCsvAndParquetGlob) {
    CREEKDB_REQUIRE_REF_CORPUS(DATASET);
    initGpu();
    StorageConfig config;
    config.segmentSizeLog2 = 14;
    auto sm = StorageManager::open(config);
    auto txn = sm->beginWrite();
    using LT = LogicalType;
    catalog::NodeTableDefinition csvDef;
    csvDef.name = "csvTypes";
    csvDef.properties = {prop("id", TypeID::INT64), prop("int64Column", TypeID::INT64),
        prop("doubleColumn", TypeID::DOUBLE), prop("booleanColumn", TypeID::BOOL),
        prop("dateColumn", TypeID::DATE), prop("timestampColumn", TypeID::TIMESTAMP),
        prop("stringColumn", TypeID::STRING), prop("listOfInt", LT::list(TypeID::INT64))};
    csvDef.primaryKey = "id";
    auto csvTable = txn->createNodeTable(csvDef);
    auto res = txn->copyFrom(csvTable, {DATASET + "copy-test/node/csv/types_50k.csv"}, ReadOptions{});
    EXPECT_EQ(res.rowsCopied, 49999u); // the first line is a header
    EXPECT_EQ(txn->numSegments(csvTable), 4u);
    auto& e = txn->catalog().getTable(csvTable);
    auto ids = int64Column({20, 21, 22, 23, 24});
    auto offs = txn->lookupPrimaryKey(csvTable, ids->view());
    std::vector<property_id_t> cols;
    for (auto& p : e.properties) {
        cols.push_back(p.id);
    }
    auto rows = txn->gather(csvTable, offs->view(), cols);
    std::vector<std::vector<Value>> got(5);
    for (int c = 0; c < rows.numColumns(); c++) {
        auto v = columnToValues(rows.table->view().column(c), rows.types[c]);
        for (int i = 0; i < 5; i++) {
            got[i].push_back(v[i]);
        }
    }
    auto line = [](const std::vector<Value>& row) {
        std::string s;
        for (size_t i = 0; i < row.size(); i++) {
            s += (i ? "|" : "") + row[i].toString();
        }
        return s;
    };
    // Reference rows from Kuzu's copy_partial_column.test (our own float / bool formatting).
    // Doubles are compared exactly against the file text, not Kuzu's 6-digit printing.
    EXPECT_EQ(line(got[0]),
        "20|0|57.57927988444504|true|1731-09-26|1731-09-26 03:30:08|OdM|[93, , 86, 37]");
    EXPECT_EQ(line(got[1]).substr(0, 9), "21|7|64.6");
    EXPECT_EQ(line(got[3]),
        "23|58|42.77495690534291|false|1181-10-16|1181-10-16 18:19:43|ISImRVpUjynGMFRQyYmeIUVjM|");

    catalog::NodeTableDefinition pqDef;
    pqDef.name = "pqTypes";
    pqDef.properties = {prop("id", TypeID::INT64), prop("int64Column", TypeID::INT64),
        prop("doubleColumn", TypeID::DOUBLE), prop("booleanColumn", TypeID::BOOL),
        prop("dateColumn", TypeID::DATE), prop("stringColumn", TypeID::STRING),
        prop("listOfInt64", LT::list(TypeID::INT64)), prop("listOfString", LT::list(TypeID::STRING)),
        prop("listOfListOfInt64", LT::list(LT::list(TypeID::INT64))),
        prop("structColumn", LT::structOf({StructField("ID", TypeID::INT64),
                                 StructField("name", TypeID::STRING)}))};
    pqDef.primaryKey = "id";
    auto pqTable = txn->createNodeTable(pqDef);
    auto pq = txn->copyFrom(pqTable, {DATASET + "copy-test/node/parquet/types_50k*.parquet"},
        ReadOptions{});
    EXPECT_EQ(pq.rowsCopied, txn->numRows(pqTable));
    EXPECT_GT(pq.rowsCopied, 49000u);
    sm->commit(*txn);
}

TEST(CopyTest, DemoDbCsvEqualsParquet) {
    CREEKDB_REQUIRE_REF_CORPUS(DATASET);
    initGpu();
    auto sm = StorageManager::open({});
    auto txn = sm->beginWrite();
    for (auto suffix : {"Csv", "Pq"}) {
        std::string s = suffix;
        catalog::NodeTableDefinition user;
        user.name = "User" + s;
        user.properties = {prop("name", TypeID::STRING), prop("age", TypeID::INT64)};
        user.primaryKey = "name";
        txn->createNodeTable(user);
        catalog::NodeTableDefinition city;
        city.name = "City" + s;
        city.properties = {prop("name", TypeID::STRING), prop("population", TypeID::INT64)};
        city.primaryKey = "name";
        txn->createNodeTable(city);
        catalog::RelTableDefinition follows;
        follows.name = "Follows" + s;
        follows.fromTo = {{"User" + s, "User" + s}};
        follows.properties = {prop("since", TypeID::INT64)};
        txn->createRelTable(follows);
        catalog::RelTableDefinition lives;
        lives.name = "LivesIn" + s;
        lives.fromTo = {{"User" + s, "City" + s}};
        txn->createRelTable(lives);
        auto dir = DATASET + "demo-db/" + (s == "Csv" ? "csv/" : "parquet/");
        auto ext = s == "Csv" ? ".csv" : ".parquet";
        auto& cat = txn->catalog();
        txn->copyFrom(cat.getTable("User" + s).id, {dir + "user" + ext}, ReadOptions{});
        txn->copyFrom(cat.getTable("City" + s).id, {dir + "city" + ext}, ReadOptions{});
        txn->copyFrom(cat.getTable("Follows" + s).id, {dir + "follows" + ext}, ReadOptions{});
        txn->copyFrom(cat.getTable("LivesIn" + s).id, {dir + "lives-in" + ext}, ReadOptions{});
    }
    auto& cat = txn->catalog();
    for (auto name : {"User", "City", "Follows", "LivesIn"}) {
        auto a = cat.getTable(std::string(name) + "Csv");
        auto b = cat.getTable(std::string(name) + "Pq");
        std::vector<property_id_t> ca, cb;
        for (size_t i = 0; i < a.properties.size(); i++) {
            ca.push_back(a.properties[i].id);
            cb.push_back(b.properties[i].id);
        }
        if (a.isRel()) {
            ca.insert(ca.begin(), {SRC_COLUMN, DST_COLUMN});
            cb.insert(cb.begin(), {SRC_COLUMN, DST_COLUMN});
        }
        auto ra = scanAll(*txn, a.id, ca);
        auto rb = scanAll(*txn, b.id, cb);
        ASSERT_EQ(ra.size(), rb.size()) << name;
        EXPECT_GT(ra.size(), 0u);
        for (size_t i = 0; i < ra.size(); i++) {
            for (size_t c = 0; c < ra[i].size(); c++) {
                if (c < 2 && a.isRel()) {
                    EXPECT_EQ(offsetOf(ra[i][c].get<int64_t>()), offsetOf(rb[i][c].get<int64_t>()));
                } else {
                    EXPECT_EQ(ra[i][c], rb[i][c]) << name << " row " << i;
                }
            }
        }
    }
    sm->rollback(*txn);
}

TEST(CopyTest, ErrorsAndIgnoreErrors) {
    initGpu();
    TempDir dir("copyerr");
    std::filesystem::create_directories(dir.path());
    auto file = dir.path() + "/p.csv";
    {
        std::ofstream out(file);
        out << "id,name,age\n1,a,10\n2,b,x\n3,c,30,99\n4,d,40\n1,dup,50\n";
    }
    auto sm = StorageManager::open({});
    auto txn = sm->beginWrite();
    catalog::NodeTableDefinition def;
    def.name = "P";
    def.properties = {prop("id", TypeID::INT64), prop("name", TypeID::STRING),
        prop("age", TypeID::INT64)};
    def.primaryKey = "id";
    auto t = txn->createNodeTable(def);
    try {
        txn->copyFrom(t, {file}, ReadOptions{});
        FAIL();
    } catch (CopyException& e) {
        EXPECT_NE(std::string(e.what()).find("on line 3"), std::string::npos) << e.what();
        EXPECT_NE(std::string(e.what()).find("Could not convert \"x\" to INT64"), std::string::npos)
            << e.what();
    }
    EXPECT_EQ(txn->numRows(t), 0u);
    ReadOptions ignore;
    ignore.csv.ignoreErrors = true;
    auto res = txn->copyFrom(t, {file}, ignore);
    EXPECT_EQ(res.rowsCopied, 2u); // 1 and 4; 2 bad value, 3 too many fields, 1 again duplicate
    ASSERT_GE(res.warnings.size(), 3u);
    EXPECT_EQ(res.warnings[0].line, 3u);
    EXPECT_EQ(res.warnings[1].line, 4u);
    // Explicit HEADER / SKIP / DELIM / partial columns.
    auto file2 = dir.path() + "/q.tsv";
    {
        std::ofstream out(file2);
        out << "skipme\t0\n7\t70\n8\t80\n";
    }
    ReadOptions tsv;
    tsv.csv.delimiter = '\t';
    tsv.csv.header = false;
    tsv.csv.skip = 1;
    auto& e = txn->catalog().getTable(t);
    auto r2 = txn->copyFrom(t, {file2}, tsv, {e.findProperty("id")->id, e.findProperty("age")->id});
    EXPECT_EQ(r2.rowsCopied, 2u);
    auto rows = scanAll(*txn, t, {e.findProperty("id")->id, e.findProperty("name")->id,
                                     e.findProperty("age")->id});
    EXPECT_EQ(rows.back()[0], i64(8));
    EXPECT_TRUE(rows.back()[1].isNull());
    EXPECT_EQ(rows.back()[2], i64(80));
    // Rels whose endpoints do not exist.
    catalog::RelTableDefinition r;
    r.name = "R";
    r.fromTo = {{"P", "P"}};
    auto rel = txn->createRelTable(r);
    auto file3 = dir.path() + "/r.csv";
    {
        std::ofstream out(file3);
        out << "1,4\n4,99\n";
    }
    EXPECT_THROW(txn->copyFrom(rel, {file3}, ReadOptions{}), CopyException);
    auto r3 = txn->copyFrom(rel, {file3}, ignore);
    EXPECT_EQ(r3.rowsCopied, 1u);
    EXPECT_THROW(txn->copyFrom(t, {dir.path() + "/none*.csv"}, ReadOptions{}), CopyException);
    sm->rollback(*txn);
}

TEST(CopyTest, SniffSchema) {
    CREEKDB_REQUIRE_REF_CORPUS(DATASET);
    initGpu();
    ReadOptions o;
    auto s = sniffFile(DATASET + "copy-test/node/csv/types_50k.csv", o);
    ASSERT_EQ(s.types.size(), 8u);
    EXPECT_EQ(s.names[0], "id");
    EXPECT_EQ(s.types[0], LogicalType(TypeID::INT64));
    EXPECT_EQ(s.types[2], LogicalType::decimal(19, 17)); // what the reference shell sniffs
    EXPECT_EQ(s.types[3], LogicalType(TypeID::BOOL));
    EXPECT_EQ(s.types[4], LogicalType(TypeID::DATE));
    EXPECT_EQ(s.types[5], LogicalType(TypeID::TIMESTAMP));
    EXPECT_EQ(s.types[6], LogicalType(TypeID::STRING));
    EXPECT_EQ(s.types[7], LogicalType::list(TypeID::INT64));
    auto p = sniffFile(DATASET + "demo-db/parquet/user.parquet", o);
    EXPECT_EQ(p.names, (std::vector<std::string>{"f0", "f1"})); // as stored in the file
    EXPECT_EQ(p.types[1], LogicalType(TypeID::INT64));
}

TEST(CopyTest, CopyToRoundTrip) {
    CREEKDB_REQUIRE_REF_CORPUS(DATASET);
    initGpu();
    TempDir dir("copyto");
    std::filesystem::create_directories(dir.path());
    auto sm = StorageManager::open({});
    auto txn = sm->beginWrite();
    createTinySnb(*txn);
    copyTinySnb(*txn);
    for (auto table : {"person", "organisation"}) {
        auto& entry = txn->catalog().getTable(table);
        std::vector<property_id_t> cols;
        for (auto& p : entry.properties) {
            cols.push_back(p.id);
        }
        auto original = scanAll(*txn, entry.id, cols);
        for (auto ext : {".csv", ".parquet"}) {
            auto path = dir.path() + "/" + table + ext;
            std::vector<std::string> names;
            std::vector<LogicalType> types;
            for (auto& p : entry.properties) {
                names.push_back(p.name);
                types.push_back(p.type);
            }
            {
                FileWriter writer(path, names, types, WriteOptions{});
                for (uint32_t s = 0; s < txn->numSegments(entry.id); s++) {
                    writer.write(txn->readSegment(entry.id, s, cols));
                }
                EXPECT_EQ(writer.close(), original.size());
            }
            catalog::NodeTableDefinition copyDef;
            copyDef.name = std::string(table) + "_copy" + (ext[1] == 'c' ? "csv" : "pq");
            copyDef.properties = entry.properties;
            for (auto& p : copyDef.properties) {
                p.id = catalog::INVALID_PROPERTY_ID;
            }
            copyDef.primaryKey = "ID";
            auto copyId = txn->createNodeTable(copyDef);
            ReadOptions ro;
            ro.csv.header = true;
            txn->copyFrom(copyId, {path}, ro);
            std::vector<property_id_t> copyCols;
            for (auto& p : txn->catalog().getTable(copyId).properties) {
                copyCols.push_back(p.id);
            }
            EXPECT_EQ(scanAll(*txn, copyId, copyCols), original) << table << ext;
        }
    }
    sm->rollback(*txn);
}

TEST(CopyTest, BlockwiseEqualsWholeFile) {
    CREEKDB_REQUIRE_REF_CORPUS(DATASET);
    initGpu();
    StorageConfig config;
    config.segmentSizeLog2 = 12;
    auto sm = StorageManager::open(config);
    auto txn = sm->beginWrite();
    using LT = LogicalType;
    std::vector<table_id_t> tables;
    for (auto name : {"whole", "blocks", "pqWhole", "pqBlocks"}) {
        catalog::NodeTableDefinition def;
        def.name = name;
        if (std::string(name).substr(0, 2) == "pq") {
            def.properties = {prop("id", TypeID::INT64), prop("int64Column", TypeID::INT64),
                prop("doubleColumn", TypeID::DOUBLE), prop("booleanColumn", TypeID::BOOL),
                prop("dateColumn", TypeID::DATE), prop("stringColumn", TypeID::STRING),
                prop("listOfInt64", LT::list(TypeID::INT64)),
                prop("listOfString", LT::list(TypeID::STRING)),
                prop("listOfListOfInt64", LT::list(LT::list(TypeID::INT64))),
                prop("structColumn", LT::structOf({StructField("ID", TypeID::INT64),
                                         StructField("name", TypeID::STRING)}))};
        } else {
            def.properties = {prop("id", TypeID::INT64), prop("int64Column", TypeID::INT64),
                prop("doubleColumn", TypeID::DOUBLE), prop("booleanColumn", TypeID::BOOL),
                prop("dateColumn", TypeID::DATE), prop("timestampColumn", TypeID::TIMESTAMP),
                prop("stringColumn", TypeID::STRING), prop("listOfInt", LT::list(TypeID::INT64))};
        }
        def.primaryKey = "id";
        tables.push_back(txn->createNodeTable(def));
    }
    ReadOptions whole, small;
    small.blockBytes = 64 << 10;
    auto csv = DATASET + "copy-test/node/csv/types_50k.csv";
    auto pq = DATASET + "copy-test/node/parquet/types_50k_1.parquet";
    EXPECT_EQ(txn->copyFrom(tables[0], {csv}, whole).rowsCopied, 49999u);
    EXPECT_EQ(txn->copyFrom(tables[1], {csv}, small).rowsCopied, 49999u);
    txn->copyFrom(tables[2], {pq}, whole);
    txn->copyFrom(tables[3], {pq}, small);
    for (int pair = 0; pair < 2; pair++) {
        auto a = tables[2 * pair], b = tables[2 * pair + 1];
        std::vector<property_id_t> ca, cb;
        for (auto& p : txn->catalog().getTable(a).properties) {
            ca.push_back(p.id);
        }
        for (auto& p : txn->catalog().getTable(b).properties) {
            cb.push_back(p.id);
        }
        EXPECT_EQ(scanAll(*txn, a, ca), scanAll(*txn, b, cb)) << pair;
    }
    // Errors keep their file line numbers across blocks; SKIP spans blocks.
    TempDir dir("blocks");
    std::filesystem::create_directories(dir.path());
    auto file = dir.path() + "/bad.csv";
    {
        std::ofstream out(file);
        for (int i = 0; i < 3000; i++) {
            out << i << "," << (i % 1000 == 999 ? "oops" : std::to_string(i)) << "\n";
        }
    }
    catalog::NodeTableDefinition def;
    def.name = "bad";
    def.properties = {prop("id", TypeID::INT64), prop("v", TypeID::INT64)};
    def.primaryKey = "id";
    auto t = txn->createNodeTable(def);
    ReadOptions o;
    o.blockBytes = 2048;
    o.csv.ignoreErrors = true;
    o.csv.header = false;
    o.csv.skip = 700;
    auto r = txn->copyFrom(t, {file}, o);
    EXPECT_EQ(r.rowsCopied, 2300u - 3);
    ASSERT_EQ(r.warnings.size(), 3u);
    EXPECT_EQ(r.warnings[0].line, 1000u);
    EXPECT_EQ(r.warnings[2].line, 3000u);
    sm->rollback(*txn);
}

TEST(CopyTest, MalformedQuotesAndEscapesAreRowErrors) {
    initGpu();
    TempDir dir("copyquotes");
    std::filesystem::create_directories(dir.path());
    auto file = dir.path() + "/q.csv";
    {
        std::ofstream out(file);
        // An escape before an ordinary character; a quote still open at the end of the file.
        out << "1,\"ok\"\n2,\"a~\"b\"\n3,\"a~c\"\n4,\"open\n";
    }
    auto sm = StorageManager::open({});
    auto txn = sm->beginWrite();
    catalog::NodeTableDefinition def;
    def.name = "t";
    def.properties = {prop("id", TypeID::INT64), prop("s", TypeID::STRING)};
    def.primaryKey = "id";
    auto t = txn->createNodeTable(def);
    ReadOptions o;
    o.csv.header = false;
    o.csv.escape = '~';
    o.csv.escapeGiven = true;
    o.csv.ignoreErrors = true;
    auto r = txn->copyFrom(t, {file}, o);
    EXPECT_EQ(r.rowsCopied, 2u); // 1 and 2
    ASSERT_EQ(r.warnings.size(), 2u);
    EXPECT_EQ(r.warnings[0].line, 3u);
    EXPECT_EQ(r.warnings[1].line, 4u);
    EXPECT_EQ(r.warnings[0].record.rfind("3,", 0), 0u) << r.warnings[0].record;
    sm->rollback(*txn);
}

TEST(CopyTest, ByteOrderMarkAndSingleQuoteSniffing) {
    initGpu();
    TempDir dir("copysniff");
    std::filesystem::create_directories(dir.path());
    auto bom = dir.path() + "/bom.csv";
    {
        std::ofstream out(bom);
        out << "\xEF\xBB\xBF" << "1,a\n2,b\n";
    }
    auto sq = dir.path() + "/sq.csv";
    {
        std::ofstream out(sq);
        out << "3|'x|y'\n4|'z'\n";
    }
    auto sm = StorageManager::open({});
    auto txn = sm->beginWrite();
    catalog::NodeTableDefinition def;
    def.name = "t";
    def.properties = {prop("id", TypeID::INT64), prop("s", TypeID::STRING)};
    def.primaryKey = "id";
    auto t = txn->createNodeTable(def);
    EXPECT_EQ(txn->copyFrom(t, {bom}, ReadOptions{}).rowsCopied, 2u);
    EXPECT_EQ(txn->copyFrom(t, {sq}, ReadOptions{}).rowsCopied, 2u); // | delimits, ' quotes
    sm->rollback(*txn);
}

TEST(CopyTest, TrailingDelimiterAndNullTextAndBoolLetters) {
    initGpu();
    TempDir dir("copytrailing");
    std::filesystem::create_directories(dir.path());
    auto file = dir.path() + "/t.csv";
    {
        std::ofstream out(file);
        out << "1,T,\n2,f,\n3, nuLL ,\n";
    }
    auto sm = StorageManager::open({});
    auto txn = sm->beginWrite();
    catalog::NodeTableDefinition def;
    def.name = "t";
    def.properties = {prop("id", TypeID::INT64), prop("b", TypeID::BOOL)};
    def.primaryKey = "id";
    auto t = txn->createNodeTable(def);
    ReadOptions o;
    o.csv.header = false;
    EXPECT_EQ(txn->copyFrom(t, {file}, o).rowsCopied, 3u);
    sm->rollback(*txn);
}

TEST(CopyTest, CarriageReturnsAndQuotesInLists) {
    initGpu();
    TempDir dir("copycr");
    std::filesystem::create_directories(dir.path());
    auto file = dir.path() + "/t.csv";
    {
        std::ofstream out(file);
        // A carriage return alone ends a row; a backslash is no escape unless ESCAPE says so; a quote
        // inside a list element opens nothing unless the element starts with it.
        out << "0,\"[ab\\'c]\"\r1,\"[ca's,'q,a']\"\r\n";
    }
    auto sm = StorageManager::open({});
    auto txn = sm->beginWrite();
    catalog::NodeTableDefinition def;
    def.name = "t";
    def.properties = {prop("id", TypeID::INT64), prop("f", LogicalType::list(TypeID::STRING))};
    def.primaryKey = "id";
    auto t = txn->createNodeTable(def);
    ReadOptions o;
    o.csv.header = false;
    EXPECT_EQ(txn->copyFrom(t, {file}, o).rowsCopied, 2u);
    sm->rollback(*txn);
}

TEST(CopyTest, FilesWithoutRows) {
    // No line end anywhere used to write through a null pointer on the device.
    initGpu();
    TempDir dir("copyempty");
    std::filesystem::create_directories(dir.path());
    auto empty = dir.path() + "/empty.csv";
    std::ofstream(empty).close();
    auto bom = dir.path() + "/bom.csv";
    {
        std::ofstream out(bom);
        out << "\xEF\xBB\xBF";
    }
    auto sm = StorageManager::open({});
    auto txn = sm->beginWrite();
    catalog::NodeTableDefinition def;
    def.name = "t";
    def.properties = {prop("id", TypeID::STRING), prop("s", TypeID::STRING)};
    def.primaryKey = "id";
    auto t = txn->createNodeTable(def);
    EXPECT_EQ(txn->copyFrom(t, {empty}, ReadOptions{}).rowsCopied, 0u);
    EXPECT_EQ(txn->copyFrom(t, {bom}, ReadOptions{}).rowsCopied, 0u);
    EXPECT_NO_THROW(gpu::checkContext());
    sm->rollback(*txn);
}

TEST(CopyTest, ReferenceCsvEdgeCases) {
    CREEKDB_REQUIRE_REF_CORPUS(DATASET);
    initGpu();
    auto sm = StorageManager::open({});
    auto txn = sm->beginWrite();
    catalog::NodeTableDefinition def;
    def.name = "person";
    def.properties = {prop("ID", TypeID::STRING)};
    def.primaryKey = "ID";
    auto t = txn->createNodeTable(def);
    auto dir = DATASET + "copy-fault-tests/";
    // A blank line in a single-column file is a row with a NULL key.
    try {
        txn->copyFrom(t, {dir + "null-pk/vPerson.csv"}, ReadOptions{});
        FAIL();
    } catch (RuntimeException& e) {
        EXPECT_NE(std::string(e.what()).find("Found NULL"), std::string::npos) << e.what();
    }
    ReadOptions ignore;
    ignore.csv.ignoreErrors = true;
    EXPECT_EQ(txn->copyFrom(t, {dir + "null-pk/vPerson.csv"}, ignore).rowsCopied, 2u);
    // Invalid UTF-8 fails even with IGNORE_ERRORS.
    for (auto o : {ReadOptions{}, ignore}) {
        try {
            txn->copyFrom(t, {dir + "invalid-utf8/invalid-utf8.csv"}, o);
            FAIL();
        } catch (CopyException& e) {
            EXPECT_NE(std::string(e.what()).find("on line 1: Invalid UTF8"), std::string::npos)
                << e.what();
        }
    }
    sm->rollback(*txn);
}

TEST(CopyTest, Interrupt) {
    CREEKDB_REQUIRE_REF_CORPUS(DATASET);
    initGpu();
    auto sm = StorageManager::open({});
    auto txn = sm->beginWrite();
    catalog::NodeTableDefinition def;
    def.name = "T";
    def.properties = {prop("id", TypeID::INT64), prop("a", TypeID::INT64),
        prop("b", TypeID::DOUBLE), prop("c", TypeID::BOOL), prop("d", TypeID::DATE),
        prop("e", TypeID::TIMESTAMP), prop("f", TypeID::STRING),
        prop("g", LogicalType::list(TypeID::INT64))};
    def.primaryKey = "id";
    auto t = txn->createNodeTable(def);
    std::atomic<bool> flag{true};
    txn->setInterruptFlag(&flag);
    EXPECT_THROW(txn->copyFrom(t, {DATASET + "copy-test/node/csv/types_50k.csv"}, ReadOptions{}),
        InterruptException);
    EXPECT_EQ(txn->numRows(t), 0u);
    flag = false;
    EXPECT_EQ(txn->copyFrom(t, {DATASET + "copy-test/node/csv/types_50k.csv"}, ReadOptions{}).rowsCopied,
        49999u);
}

namespace {

// A tiny reader of the DDL subset LDBC's schema.cypher uses (test-only).
void createFromSchemaFile(Transaction& txn, const std::string& path) {
    std::ifstream in(path);
    std::string line;
    auto typeOf = [](std::string t) {
        for (auto& c : t) {
            c = static_cast<char>(std::toupper(static_cast<unsigned char>(c)));
        }
        if (t == "INT64") return LogicalType(TypeID::INT64);
        if (t == "INT32") return LogicalType(TypeID::INT32);
        if (t == "STRING") return LogicalType(TypeID::STRING);
        if (t == "DOUBLE") return LogicalType(TypeID::DOUBLE);
        if (t == "DATE") return LogicalType(TypeID::DATE);
        throw std::runtime_error("type " + t);
    };
    while (std::getline(in, line)) {
        if (line.empty()) {
            continue;
        }
        std::istringstream words(line.substr(0, line.find('(')));
        std::string create, kind, table, name;
        words >> create >> kind >> table >> name;
        auto body = line.substr(line.find('(') + 1);
        body = body.substr(0, body.rfind(')'));
        std::vector<std::string> parts;
        std::stringstream ss(body);
        for (std::string p; std::getline(ss, p, ',');) {
            auto b = p.find_first_not_of(' ');
            parts.push_back(p.substr(b));
        }
        if (kind == "node") {
            catalog::NodeTableDefinition def;
            def.name = name;
            for (auto& p : parts) {
                if (p.rfind("PRIMARY KEY", 0) == 0) {
                    def.primaryKey = p.substr(p.find('(') + 1, p.find(')') - p.find('(') - 1);
                } else {
                    std::istringstream w(p);
                    std::string n, t;
                    w >> n >> t;
                    def.properties.emplace_back(n, typeOf(t));
                }
            }
            txn.createNodeTable(def);
        } else {
            catalog::RelTableDefinition def;
            def.name = name;
            for (auto& p : parts) {
                std::istringstream w(p);
                std::string a, b, c, d;
                w >> a >> b >> c >> d;
                if (a == "FROM") {
                    def.fromTo = {{b, d}};
                } else if (a == "MANY_ONE" || a == "ONE_MANY" || a == "ONE_ONE" || a == "MANY_MANY") {
                    def.srcMultiplicity = a.substr(0, 3) == "ONE" ? catalog::Multiplicity::ONE
                                                                  : catalog::Multiplicity::MANY;
                    def.dstMultiplicity = a.substr(a.size() - 3) == "ONE" ? catalog::Multiplicity::ONE
                                                                          : catalog::Multiplicity::MANY;
                } else {
                    def.properties.emplace_back(a, typeOf(b));
                }
            }
            txn.createRelTable(def);
        }
    }
}

} // namespace

TEST(CopyTest, LdbcSf01) {
    CREEKDB_REQUIRE_REF_CORPUS(DATASET);
    initGpu();
    auto dir = DATASET + "ldbc-sf01/";
    auto sm = StorageManager::open({});
    auto txn = sm->beginWrite();
    createFromSchemaFile(*txn, dir + "schema.cypher");
    std::ifstream copies(dir + "copy.cypher");
    std::map<std::string, uint64_t> expectedRows;
    auto start = std::chrono::steady_clock::now();
    for (std::string line; std::getline(copies, line);) {
        if (line.empty()) {
            continue;
        }
        std::istringstream w(line);
        std::string copy, table;
        w >> copy >> table;
        auto file = line.substr(line.find("dataset/ldbc-sf01/") + 18);
        file = file.substr(0, file.find('"'));
        auto res = txn->copyFrom(txn->catalog().getTable(table).id, {dir + file}, ReadOptions{});
        std::ifstream f(dir + file);
        uint64_t lines = 0;
        bool header = false;
        for (std::string l; std::getline(f, l);) {
            if (lines == 0) {
                header = !l.empty() && !std::isdigit(static_cast<unsigned char>(l[0]));
            }
            lines += !l.empty();
        }
        EXPECT_EQ(res.rowsCopied, lines - header) << file; // the _1 files have no header
        expectedRows[table] += lines - header;
    }
    auto ms = std::chrono::duration<double, std::milli>(std::chrono::steady_clock::now() - start).count();
    sm->commit(*txn);
    auto r = sm->beginReadOnly();
    uint64_t total = 0;
    for (auto& [table, rows] : expectedRows) {
        auto& entry = r->catalog().getTable(table);
        auto id = entry.isNode() ? entry.id : entry.connections[0].id;
        EXPECT_EQ(r->numRows(id), rows) << table;
        total += rows;
    }
    std::printf("LDBC SF0.1: %llu rows in %.0f ms\n", static_cast<unsigned long long>(total), ms);
    auto& knows = r->catalog().getTable("knows");
    EXPECT_EQ(r->topology(knows.id)->forward.numEdges(), static_cast<int64_t>(expectedRows["knows"]));
}
