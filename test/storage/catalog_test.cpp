#include <gtest/gtest.h>
#include <limits>

#include "catalog/catalog.h"
#include "catalog/serializer.h"

using namespace creekdb;
using namespace creekdb::catalog;

namespace {

NodeTableDefinition personDef() {
    NodeTableDefinition def;
    def.name = "Person";
    def.properties.emplace_back("ID", TypeID::INT64);
    def.properties.emplace_back("name", TypeID::STRING);
    def.properties.emplace_back("scores", LogicalType::list(TypeID::INT64));
    def.properties.back().defaultExpression = "[1, 2]";
    def.primaryKey = "id";
    return def;
}

} // namespace

TEST(CatalogTest, CreateAndLookupNodeTable) {
    Catalog c;
    auto id = c.createNodeTable(personDef());
    EXPECT_EQ(id, 0);
    auto t = c.findTable("person");
    ASSERT_NE(t, nullptr);
    EXPECT_EQ(t->name, "Person");
    EXPECT_TRUE(t->isNode());
    EXPECT_EQ(t->properties.size(), 3u);
    EXPECT_EQ(t->primaryKeyProperty().name, "ID");
    EXPECT_EQ(t->propertyIndex("NAME"), 1);
    EXPECT_EQ(t->findProperty("scores")->defaultExpression, "[1, 2]");
    EXPECT_TRUE(t->findProperty("name")->defaultValue.isNull());
    EXPECT_EQ(t->findProperty("name")->defaultValue.type(), LogicalType(TypeID::STRING));
    EXPECT_THROW(c.createNodeTable(personDef()), BinderException);
    EXPECT_THROW(c.getTable("nobody"), BinderException);
}

TEST(CatalogTest, InvalidNodeTables) {
    Catalog c;
    auto def = personDef();
    def.primaryKey = "missing";
    EXPECT_THROW(c.createNodeTable(def), BinderException);
    def = personDef();
    def.primaryKey = "scores"; // LIST is not a valid key type
    EXPECT_THROW(c.createNodeTable(def), BinderException);
    def = personDef();
    def.properties.emplace_back("NAME", TypeID::INT64);
    EXPECT_THROW(c.createNodeTable(def), BinderException);
    def = personDef();
    def.properties.emplace_back("_ID", TypeID::INT64); // only these names are reserved, not every _x
    EXPECT_THROW(c.createNodeTable(def), BinderException);
    EXPECT_TRUE(c.tables().empty());
}

TEST(CatalogTest, RelTablesAndConnections) {
    Catalog c;
    auto person = c.createNodeTable(personDef());
    NodeTableDefinition org;
    org.name = "Org";
    org.properties.emplace_back("id", TypeID::STRING);
    org.primaryKey = "id";
    auto orgId = c.createNodeTable(org);

    RelTableDefinition knows;
    knows.name = "knows";
    knows.properties.emplace_back("since", TypeID::DATE);
    knows.fromTo = {{"person", "person"}};
    knows.srcMultiplicity = Multiplicity::MANY;
    knows.dstMultiplicity = Multiplicity::ONE;
    auto knowsId = c.createRelTable(knows);
    auto& k = c.getTable(knowsId);
    EXPECT_TRUE(k.isRel());
    ASSERT_EQ(k.connections.size(), 1u);
    EXPECT_EQ(k.connections[0].id, knowsId);
    EXPECT_EQ(k.connections[0].src, person);
    EXPECT_EQ(k.multiplicityString(), "MANY_ONE");
    EXPECT_TRUE(c.isRelConnection(knowsId));

    RelTableDefinition likes;
    likes.name = "likes";
    likes.fromTo = {{"Person", "Person"}, {"Person", "Org"}};
    auto likesId = c.createRelTable(likes);
    auto& l = c.getTable(likesId);
    ASSERT_EQ(l.connections.size(), 2u);
    EXPECT_EQ(l.connections[0].id, likesId);
    EXPECT_NE(l.connections[1].id, likesId);
    EXPECT_EQ(c.findRelTableOfConnection(l.connections[1].id)->name, "likes");
    EXPECT_EQ(l.findConnection(person, orgId)->id, l.connections[1].id);

    auto added = c.addConnection(likesId, orgId, orgId);
    EXPECT_EQ(c.getTable(likesId).connections.size(), 3u);
    EXPECT_EQ(c.findRelTableOfConnection(added)->id, likesId);
    c.dropConnection(likesId, orgId, orgId);
    EXPECT_FALSE(c.isRelConnection(added));

    // Node tables referenced by rel tables cannot be dropped.
    EXPECT_THROW(c.dropTable(person), BinderException);
    c.dropTable(knowsId);
    c.dropTable(likesId);
    c.dropTable(person);
    EXPECT_EQ(c.findTable("person"), nullptr);

    RelTableDefinition bad;
    bad.name = "bad";
    bad.fromTo = {{"Org", "nothing"}};
    EXPECT_THROW(c.createRelTable(bad), BinderException);
}

TEST(CatalogTest, AlterTable) {
    Catalog c;
    auto id = c.createNodeTable(personDef());
    PropertyDefinition age("age", TypeID::INT32);
    age.defaultExpression = "18";
    age.defaultValue = Value::fixed(LogicalType(TypeID::INT32), int32_t{18});
    auto ageId = c.addProperty(id, age);
    EXPECT_EQ(ageId, 3u);
    EXPECT_THROW(c.addProperty(id, PropertyDefinition("AGE", TypeID::INT64)), BinderException);
    c.renameProperty(id, ageId, "years");
    EXPECT_EQ(c.getTable(id).findProperty(ageId)->name, "years");
    EXPECT_THROW(c.dropProperty(id, c.getTable(id).primaryKey), BinderException);
    c.dropProperty(id, ageId);
    EXPECT_EQ(c.getTable(id).findProperty("years"), nullptr);
    // Property ids are never reused.
    EXPECT_EQ(c.addProperty(id, PropertyDefinition("x", TypeID::BOOL)), 4u);
    c.renameTable(id, "People");
    EXPECT_EQ(c.findTable("person"), nullptr);
    EXPECT_EQ(c.findTable("people")->id, id);
    c.setComment(id, "hello");
    EXPECT_EQ(c.getTable(id).comment, "hello");
}

TEST(CatalogTest, CopyOnWriteVersions) {
    auto base = std::make_shared<Catalog>();
    auto id = base->createNodeTable(personDef());
    auto snapshot = std::shared_ptr<const Catalog>(base);
    // A writer copies the catalog and changes the copy; the snapshot is unaffected.
    auto copy = std::make_shared<Catalog>(*snapshot);
    copy->addProperty(id, PropertyDefinition("age", TypeID::INT64));
    copy->renameTable(id, "Human");
    EXPECT_EQ(snapshot->getTable(id).properties.size(), 3u);
    EXPECT_EQ(snapshot->getTable(id).name, "Person");
    EXPECT_EQ(copy->getTable(id).properties.size(), 4u);
    EXPECT_NE(snapshot->findTable("person"), nullptr);
    EXPECT_EQ(copy->findTable("person"), nullptr);
}

TEST(CatalogTest, SequencesTypesMacros) {
    Catalog c;
    SequenceDefinition s;
    s.name = "seq";
    s.startValue = 10;
    s.minValue = 1;
    s.increment = 5;
    auto sid = c.createSequence(s);
    EXPECT_EQ(c.findSequence("SEQ")->startValue, 10);
    EXPECT_THROW(c.createSequence(s), BinderException);
    SequenceDefinition bad;
    bad.name = "bad";
    bad.startValue = 0; // below MINVALUE 1
    EXPECT_THROW(c.createSequence(bad), BinderException);
    c.createType("pt", LogicalType::structOf({StructField("x", TypeID::DOUBLE)}));
    EXPECT_EQ(c.findType("PT")->id(), TypeID::STRUCT);
    MacroDefinition m;
    m.name = "addone";
    m.parameters = {"x"};
    m.body = "x + 1";
    c.createMacro(m);
    EXPECT_EQ(c.findMacro("ADDONE")->body, "x + 1");
    c.dropSequence(sid);
    EXPECT_EQ(c.findSequence("seq"), nullptr);
}

TEST(CatalogTest, SerialAndTemporal) {
    Catalog c;
    NodeTableDefinition def;
    def.name = "Account";
    def.properties.emplace_back("id", TypeID::INT64);
    def.properties.back().serial = true;
    def.properties.emplace_back("vf", TypeID::TIMESTAMP);
    def.properties.emplace_back("vt", TypeID::TIMESTAMP);
    def.properties.emplace_back("balance", TypeID::DOUBLE);
    def.primaryKey = "id";
    def.validFromColumn = "vf";
    def.validToColumn = "vt";
    def.temporal.withoutOverlaps = true;
    def.temporal.systemVersioning = true;
    def.temporal.historyRetention = IntervalSpec{0, 90, 0};
    auto id = c.createNodeTable(def);
    auto& t = c.getTable(id);
    EXPECT_TRUE(t.temporal.hasValidTime());
    EXPECT_EQ(t.temporal.validFrom, t.findProperty("vf")->id);
    EXPECT_TRUE(t.temporal.withoutOverlaps);
    EXPECT_TRUE(t.temporal.systemVersioning);
    auto seq = c.serialSequence(id, t.findProperty("id")->id);
    EXPECT_EQ(c.findSequence(seq)->startValue, 0);
    ASSERT_EQ(c.sequences().size(), 1u); // named as in the reference
    EXPECT_EQ(c.sequences()[0]->name, "Account_id_serial");
    EXPECT_EQ(c.findSequence("account_id_serial")->id, seq);

    RelTableDefinition tr;
    tr.name = "Transfer";
    tr.properties.emplace_back("amount", TypeID::DOUBLE);
    tr.properties.emplace_back("ts", TypeID::TIMESTAMP);
    tr.fromTo = {{"Account", "Account"}};
    tr.eventTimeColumn = "ts";
    auto trId = c.createRelTable(tr);
    EXPECT_EQ(c.getTable(trId).temporal.eventTime, c.getTable(trId).findProperty("ts")->id);

    RelTableDefinition bad = tr;
    bad.name = "Bad";
    bad.eventTimeColumn = "amount"; // DOUBLE is not a time type
    EXPECT_THROW(c.createRelTable(bad), BinderException);
}

TEST(CatalogTest, SerializeRoundTrip) {
    Catalog c;
    auto def = personDef();
    def.properties.emplace_back("m", LogicalType::map(TypeID::STRING, TypeID::INT64));
    def.properties.emplace_back("d", LogicalType::decimal(12, 3));
    def.properties.emplace_back("a", LogicalType::array(TypeID::FLOAT, 4));
    def.properties.back().defaultValue = Value::nested(LogicalType::array(TypeID::FLOAT, 4),
        {Value::fixed(LogicalType(TypeID::FLOAT), 1.5f), Value::fixed(LogicalType(TypeID::FLOAT), 2.f),
            Value::fixed(LogicalType(TypeID::FLOAT), 3.f), Value::null(TypeID::FLOAT)});
    def.properties.emplace_back("s",
        LogicalType::structOf({StructField("x", TypeID::STRING), StructField("y", TypeID::UUID)}));
    def.properties.back().defaultValue = Value::null(def.properties.back().type);
    def.properties.emplace_back("big", TypeID::INT128);
    def.properties.emplace_back("ubig", TypeID::UINT128);
    def.properties.emplace_back("ns", TypeID::TIMESTAMP_NS);
    def.properties.emplace_back("tz", TypeID::TIMESTAMP_TZ);
    def.properties.emplace_back("u", LogicalType::unionOf({StructField("a", TypeID::DATE),
                                        StructField("b", TypeID::STRING)}));
    auto person = c.createNodeTable(def);
    RelTableDefinition r;
    r.name = "r";
    r.fromTo = {{"Person", "Person"}};
    r.properties.emplace_back("w", TypeID::DOUBLE);
    r.properties.back().defaultExpression = "1.0";
    r.properties.back().defaultValue = Value(1.0);
    c.createRelTable(r);
    SequenceDefinition s;
    s.name = "seq";
    c.createSequence(s);
    c.createType("t", LogicalType::list(TypeID::STRING));
    c.createMacro(MacroDefinition{"m", {"a"}, {{"b", "3"}}, "a + b"});
    c.createIndex(IndexDefinition{"idx", person, "FTS", {1}, "stemmer='porter'"});
    c.setComment(person, "people");
    c.setVersion(7);

    BinaryWriter w;
    c.serialize(w);
    BinaryReader rd(w.buffer());
    auto back = Catalog::deserialize(rd);
    EXPECT_TRUE(rd.atEnd());
    BinaryWriter w2;
    back.serialize(w2);
    EXPECT_EQ(w.buffer(), w2.buffer());
    EXPECT_EQ(back.version(), 7u);
    auto& p = back.getTable("person");
    EXPECT_EQ(p.comment, "people");
    EXPECT_EQ(p.findProperty("m")->type, LogicalType::map(TypeID::STRING, TypeID::INT64));
    EXPECT_EQ(p.findProperty("a")->defaultValue, def.properties[5].defaultValue);
    EXPECT_EQ(p.findProperty("u")->type, def.properties.back().type);
    EXPECT_EQ(p.findProperty("ns")->type, LogicalType(TypeID::TIMESTAMP_NS));
    EXPECT_EQ(back.getTable("r").findProperty("w")->defaultValue, Value(1.0));
    EXPECT_EQ(back.findMacro("m")->defaultParameters[0].second, "3");
    EXPECT_EQ(back.findIndex(person, "IDX")->options, "stemmer='porter'");
    // New ids continue after the deserialized ones.
    NodeTableDefinition n;
    n.name = "n";
    n.properties.emplace_back("k", TypeID::STRING);
    n.primaryKey = "k";
    EXPECT_EQ(back.createNodeTable(n), 2);
}

TEST(CatalogTest, Crc32c) {
    // Standard check value for CRC-32C.
    EXPECT_EQ(crc32c("123456789", 9), 0xE3069283u);
}

// D-6: `pos + size > size` wrapped for a length near 2^64: the read passed the bounds check and the
// position moved backwards (a crash or an endless loop when a WAL record was opened).
TEST(CatalogTest, ReaderLengthNearMaxIsRefused) {
    BinaryWriter w;
    w.write<uint64_t>(std::numeric_limits<uint64_t>::max() - 8); // a string length
    w.write<uint64_t>(42);
    {
        BinaryReader rd(w.buffer());
        EXPECT_THROW(rd.readString(), StorageException);
    }
    BinaryReader rd(w.buffer());
    EXPECT_EQ(rd.read<uint64_t>(), std::numeric_limits<uint64_t>::max() - 8);
    EXPECT_THROW(rd.skip(std::numeric_limits<uint64_t>::max() - 3), StorageException);
    char byte;
    EXPECT_THROW(rd.readBytes(&byte, std::numeric_limits<uint64_t>::max()), StorageException);
    EXPECT_EQ(rd.position(), 8u);
    EXPECT_EQ(rd.read<uint64_t>(), 42u);
    EXPECT_TRUE(rd.atEnd());
}

// D-13: a type nested 200,000 deep (200 KB of a WAL record) overflowed the stack at open.
TEST(CatalogTest, ReaderNestingIsBounded) {
    const std::vector<char> deep(200000, static_cast<char>(TypeID::LIST));
    {
        BinaryReader rd(deep);
        EXPECT_THROW(rd.readType(), StorageException);
    }
    {
        BinaryReader rd(deep);
        EXPECT_THROW(rd.readValue(), StorageException);
    }
    // What the engine writes still reads, and the reader is usable after a refusal.
    LogicalType nested{TypeID::INT64};
    for (int i = 0; i < 40; i++) {
        nested = LogicalType::list(std::move(nested));
    }
    BinaryWriter w;
    w.writeType(nested);
    BinaryReader rd(w.buffer());
    EXPECT_EQ(rd.readType(), nested);
    EXPECT_TRUE(rd.atEnd());
}
