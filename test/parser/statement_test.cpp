// Statements other than queries, CREATE TABLE and COPY (guide/07 sections 1.3 and 1.4).
#include "parser_test_util.h"

namespace creekdb::parser::test {
namespace {

TEST(StatementTest, CompositePrimaryKey) {
    EXPECT_EQ(canon("CREATE NODE TABLE T(a INT64, b STRING, PRIMARY KEY(a, b))"),
              "CREATE NODE TABLE T (a INT64, b STRING, PRIMARY KEY (a, b))");
    auto s = first<CreateNodeTableStatement>("CREATE NODE TABLE T(a INT64, b STRING, PRIMARY KEY(a, b))");
    EXPECT_EQ(s->compositeKey, (std::vector<std::string>{"a", "b"}));
    EXPECT_EQ(s->primaryKey, "");
    auto one = first<CreateNodeTableStatement>("CREATE NODE TABLE T(a INT64, PRIMARY KEY(a))");
    EXPECT_TRUE(one->compositeKey.empty());
    EXPECT_EQ(one->primaryKey, "a");
    EXPECT_NE(parseError("CREATE NODE TABLE T(a INT64 PRIMARY KEY, b INT64, PRIMARY KEY(a, b))").find("multiple primary keys"), std::string::npos);
}

TEST(StatementTest, Drop) {
    EXPECT_EQ(canon("DROP TABLE knows"), "DROP TABLE knows");
    EXPECT_EQ(canon("drop table if exists studyAt"), "DROP TABLE IF EXISTS studyAt");
    EXPECT_EQ(canon("DROP SEQUENCE IF EXISTS s"), "DROP SEQUENCE IF EXISTS s");
    EXPECT_EQ(canon("DROP MACRO m"), "DROP MACRO m");
    EXPECT_EQ(canon("DROP TYPE t"), "DROP TYPE t");
    auto s = first<DropStatement>("DROP SEQUENCE IF EXISTS seq");
    EXPECT_EQ(s->dropKind, DropKind::SEQUENCE);
    EXPECT_TRUE(s->ifExists);
    EXPECT_EQ(s->name, "seq");
    EXPECT_NE(parseError("DROP GRAPH g").find("expected TABLE, SEQUENCE, MACRO, TYPE, INDEX or CONSTRAINT"), std::string::npos);
    EXPECT_EQ(canon("drop index if exists by_age"), "DROP INDEX IF EXISTS by_age");
    EXPECT_EQ(canon("DROP CONSTRAINT c1"), "DROP CONSTRAINT c1");
}

// IX-10..IX-12, CN-01..CN-03.
TEST(StatementTest, IndexesAndConstraints) {
    EXPECT_EQ(canon("CREATE INDEX FOR (n:Person) ON (n.age)"), "CREATE INDEX FOR (n:Person) ON (n.age)");
    EXPECT_EQ(canon("create index by_name if not exists for (p:Person) on (p.name, p.age)"),
        "CREATE INDEX by_name IF NOT EXISTS FOR (p:Person) ON (p.name, p.age)");
    EXPECT_EQ(canon("CREATE INDEX FOR ()-[r:Knows]->() ON (r.since)"), "CREATE INDEX FOR ()-[r:Knows]-() ON (r.since)");
    EXPECT_EQ(canon("CREATE INDEX FOR ()<-[r:Knows]-() ON (r.since)"), "CREATE INDEX FOR ()-[r:Knows]-() ON (r.since)");
    EXPECT_EQ(canon("CREATE CONSTRAINT FOR (n:P) REQUIRE n.email IS UNIQUE"),
        "CREATE CONSTRAINT FOR (n:P) REQUIRE (n.email) IS UNIQUE");
    EXPECT_EQ(canon("CREATE CONSTRAINT u IF NOT EXISTS FOR (n:P) REQUIRE (n.a, n.b) IS UNIQUE"),
        "CREATE CONSTRAINT u IF NOT EXISTS FOR (n:P) REQUIRE (n.a, n.b) IS UNIQUE");
    EXPECT_EQ(canon("CREATE CONSTRAINT FOR ()-[r:R]-() REQUIRE r.w IS NOT NULL"),
        "CREATE CONSTRAINT FOR ()-[r:R]-() REQUIRE (r.w) IS NOT NULL");
    EXPECT_EQ(canon("CREATE CONSTRAINT c FOR (n:P) REQUIRE CHECK (n.age >= 0)"),
        "CREATE CONSTRAINT c FOR (n:P) REQUIRE CHECK ((n.age >= 0))");
    EXPECT_EQ(canon("CREATE CONSTRAINT c FOR (n:P) REQUIRE n.age >= 0 AND n.age < 200"),
        "CREATE CONSTRAINT c FOR (n:P) REQUIRE CHECK (((n.age >= 0) AND (n.age < 200)))");
    EXPECT_EQ(canon("CREATE NODE TABLE P(id INT64 PRIMARY KEY, e STRING UNIQUE NOT NULL, a INT64 CHECK (a > 0), "
                    "UNIQUE (e, a), CHECK (a < 9))"),
        "CREATE NODE TABLE P (id INT64, e STRING NOT NULL UNIQUE, a INT64 CHECK ((a > 0)), PRIMARY KEY (id), "
        "UNIQUE (e, a), CHECK ((a < 9)))");
    auto s = first<CreateIndexStatement>("CREATE INDEX i FOR (n:P) ON (n.a, n.b)");
    EXPECT_FALSE(s->constraint);
    EXPECT_EQ(s->name, "i");
    EXPECT_EQ(s->properties, (std::vector<std::string>{"a", "b"}));
    EXPECT_NE(parseError("CREATE INDEX FOR (n:P) ON (m.a)").find("expected `n.<property>`"), std::string::npos);
    EXPECT_NE(parseError("CREATE CONSTRAINT FOR (n:P)").find("REQUIRE"), std::string::npos);
}

TEST(StatementTest, AlterTable) {
    EXPECT_EQ(canon("ALTER TABLE person ADD random INT64 DEFAULT 8"), "ALTER TABLE person ADD random INT64 DEFAULT 8");
    EXPECT_EQ(canon("alter table Comment add IF NOT EXISTS id int64 default 1"),
              "ALTER TABLE Comment ADD IF NOT EXISTS id INT64 DEFAULT 1");
    EXPECT_EQ(canon("ALTER TABLE person ADD random STRUCT(revenue int64, ages double[]) "
                    "DEFAULT {revenue: 123, ages: [1.2, 3.4]}"),
              "ALTER TABLE person ADD random STRUCT(revenue INT64, ages DOUBLE[]) "
              "DEFAULT {revenue: 123, ages: [1.2, 3.4]}");
    EXPECT_EQ(canon("ALTER TABLE knows DROP date"), "ALTER TABLE knows DROP date");
    EXPECT_EQ(canon("ALTER TABLE knows DROP IF EXISTS date"), "ALTER TABLE knows DROP IF EXISTS date");
    EXPECT_EQ(canon("ALTER TABLE t RENAME TO t2"), "ALTER TABLE t RENAME TO t2");
    EXPECT_EQ(canon("ALTER TABLE t RENAME a TO b"), "ALTER TABLE t RENAME a TO b");
    EXPECT_EQ(canon("ALTER TABLE Follows ADD FROM User TO Celebrity"), "ALTER TABLE Follows ADD FROM User TO Celebrity");
    EXPECT_EQ(canon("ALTER TABLE Follows ADD IF NOT EXISTS FROM User TO Celebrity"),
              "ALTER TABLE Follows ADD IF NOT EXISTS FROM User TO Celebrity");
    EXPECT_EQ(canon("ALTER TABLE Follows DROP IF EXISTS FROM User TO Celebrity"),
              "ALTER TABLE Follows DROP IF EXISTS FROM User TO Celebrity");
    auto add = first<AlterTableStatement>("ALTER TABLE p ADD c STRING DEFAULT 'x'");
    EXPECT_EQ(add->action, AlterAction::ADD_COLUMN);
    EXPECT_EQ(add->column.name, "c");
    EXPECT_EQ(add->column.type.name, "STRING");
    ASSERT_NE(add->column.defaultValue, nullptr);
    auto rename = first<AlterTableStatement>("ALTER TABLE p RENAME a TO b");
    EXPECT_EQ(rename->action, AlterAction::RENAME_COLUMN);
    EXPECT_EQ(rename->name, "a");
    EXPECT_EQ(rename->newName, "b");
    auto conn = first<AlterTableStatement>("ALTER TABLE k DROP FROM a TO b");
    EXPECT_EQ(conn->action, AlterAction::DROP_CONNECTION);
    EXPECT_EQ(conn->connection.from, "a");
    EXPECT_NE(parseError("ALTER TABLE t COMMENT 'x'").find("expected ADD, DROP, RENAME"), std::string::npos);
}

TEST(StatementTest, CommentOn) {
    EXPECT_EQ(canon("COMMENT ON TABLE person IS 'A test comment'"), "COMMENT ON TABLE person IS 'A test comment'");
    auto s = first<CommentOnStatement>("comment on table knows is \"x\"");
    EXPECT_EQ(s->tableName, "knows");
    EXPECT_EQ(s->comment, "x");
}

TEST(StatementTest, CreateSequence) {
    EXPECT_EQ(canon("CREATE SEQUENCE seq"), "CREATE SEQUENCE seq");
    EXPECT_EQ(canon("create sequence seq start 0 increment 10 minvalue 0"),
              "CREATE SEQUENCE seq START 0 INCREMENT 10 MINVALUE 0");
    EXPECT_EQ(canon("CREATE SEQUENCE l START WITH 10 INCREMENT BY -5 MINVALUE -100 MAXVALUE 100 CYCLE"),
              "CREATE SEQUENCE l START 10 INCREMENT -5 MINVALUE -100 MAXVALUE 100 CYCLE");
    EXPECT_EQ(canon("CREATE SEQUENCE IF NOT EXISTS f NO MINVALUE NO MAXVALUE NO CYCLE"),
              "CREATE SEQUENCE IF NOT EXISTS f");
    auto s = first<CreateSequenceStatement>("CREATE SEQUENCE err START -9223372036854775809 INCREMENT 1");
    EXPECT_EQ(s->startWith, "-9223372036854775809");
    EXPECT_EQ(s->incrementBy, "1");
    EXPECT_TRUE(s->minValue.empty());
    EXPECT_FALSE(s->cycle);
    EXPECT_NE(parseError("CREATE SEQUENCE s START 1 START 2").find("START is given twice"), std::string::npos);
    // Several statements in one text.
    EXPECT_EQ(parse("CREATE SEQUENCE a; CREATE SEQUENCE b START 10;").size(), 2u);
}

TEST(StatementTest, CreateType) {
    EXPECT_EQ(canon("CREATE TYPE BIGINT AS INT64"), "CREATE TYPE BIGINT AS INT64");
    EXPECT_EQ(canon("CREATE TYPE DESCRIPTION AS STRUCT(age int64, name string)"),
              "CREATE TYPE DESCRIPTION AS STRUCT(age INT64, name STRING)");
    auto s = first<CreateTypeStatement>("CREATE TYPE L AS BIGINT[]");
    EXPECT_EQ(s->name, "L");
    EXPECT_EQ(s->type.kind, TypeName::Kind::LIST);
    EXPECT_EQ(s->type.children[0].name, "BIGINT");
}

TEST(StatementTest, CreateMacro) {
    EXPECT_EQ(canon("CREATE MACRO Add10(x) AS x + 10"), "CREATE MACRO Add10(x) AS (x + 10)");
    EXPECT_EQ(canon("CREATE MACRO add4(x, y:=4, z := 3) AS x + y + z"),
              "CREATE MACRO add4(x, y := 4, z := 3) AS ((x + y) + z)");
    EXPECT_EQ(canon("CREATE MACRO m() AS 1"), "CREATE MACRO m() AS 1");
    EXPECT_EQ(canon("CREATE MACRO c(x) AS CASE x WHEN 1 THEN 'a' ELSE 'b' END"),
              "CREATE MACRO c(x) AS CASE x WHEN 1 THEN 'a' ELSE 'b' END");
    auto s = first<CreateMacroStatement>("CREATE MACRO f(a, b := 3) AS a + b");
    ASSERT_EQ(s->params.size(), 2u);
    EXPECT_EQ(s->params[0].defaultValue, nullptr);
    ASSERT_NE(s->params[1].defaultValue, nullptr);
    EXPECT_NE(parseError("CREATE MACRO add4(x) AS exists match (a:person) return a.age").find("'{'"),
              std::string::npos);
}

TEST(StatementTest, Transactions) {
    EXPECT_EQ(first<TransactionStatement>("BEGIN TRANSACTION")->action, TransactionAction::BEGIN_READ_WRITE);
    EXPECT_EQ(first<TransactionStatement>("begin transaction read only")->action, TransactionAction::BEGIN_READ_ONLY);
    EXPECT_EQ(first<TransactionStatement>("COMMIT")->action, TransactionAction::COMMIT);
    EXPECT_EQ(first<TransactionStatement>("Rollback")->action, TransactionAction::ROLLBACK);
    EXPECT_EQ(first<TransactionStatement>("CHECKPOINT;")->action, TransactionAction::CHECKPOINT);
    EXPECT_EQ(canon("BEGIN TRANSACTION READ ONLY"), "BEGIN TRANSACTION READ ONLY");
    EXPECT_NE(parseError("BEGIN TRANSACTION READ WRITE").find("expected ONLY"), std::string::npos);
    EXPECT_NE(parseError("BEGIN").find("expected TRANSACTION"), std::string::npos);
}

TEST(StatementTest, Explain) {
    auto s = first<ExplainStatement>("EXPLAIN MATCH (a) RETURN a");
    EXPECT_EQ(s->explain, ExplainKind::PHYSICAL);
    ASSERT_EQ(s->statement->kind, StatementKind::QUERY);
    EXPECT_EQ(s->statement->text, "MATCH (a) RETURN a");
    EXPECT_EQ(s->statement->textOffset, 8u);
    EXPECT_EQ(canon("EXPLAIN LOGICAL CALL threads=5"), "EXPLAIN LOGICAL CALL threads = 5");
    EXPECT_EQ(canon("Profile copy t from ('a.npy', 'b.npy') BY COLUMN"),
              "PROFILE COPY t FROM ['a.npy', 'b.npy'] BY COLUMN");
    EXPECT_EQ(canon("PROFILE EXPORT DATABASE 'd' (SCHEMA_ONLY=true)"), "PROFILE EXPORT DATABASE 'd' (SCHEMA_ONLY = true)");
    EXPECT_NE(parseError("EXPLAIN").find("a statement to explain"), std::string::npos);
}

TEST(StatementTest, SetConfig) {
    auto s = first<SetConfigStatement>("CALL threads=4");
    EXPECT_EQ(s->option, "threads");
    EXPECT_EQ(canon("CALL timezone = 'Asia/Shanghai'"), "CALL timezone = 'Asia/Shanghai'");
    EXPECT_EQ(canon("CALL valid_time = TIMESTAMP '2026-01-01'"), "CALL valid_time = TIMESTAMP '2026-01-01'");
    EXPECT_EQ(canon("CALL auto_checkpoint=false"), "CALL auto_checkpoint = false");
    // A call of a table function is a query, not a setting.
    EXPECT_EQ(parse("CALL current_setting('threads') RETURN *")[0]->kind, StatementKind::QUERY);
}

TEST(StatementTest, AttachDetachUse) {
    EXPECT_EQ(canon("ATTACH '/tmp/x.db' AS db (dbtype duckdb, skip_unsupported_table = true)"),
              "ATTACH '/tmp/x.db' AS db (dbtype = duckdb, skip_unsupported_table = true)");
    auto a = first<AttachStatement>("ATTACH 'x.kuzu' AS other (dbtype kuzu)");
    EXPECT_EQ(a->path, "x.kuzu");
    EXPECT_EQ(a->alias, "other");
    ASSERT_EQ(a->options.size(), 1u);
    EXPECT_EQ(a->options[0].name, "dbtype");
    EXPECT_EQ(a->options[0].value->as<VariableExpr>().name, "kuzu");
    EXPECT_EQ(canon("DETACH db"), "DETACH db");
    EXPECT_EQ(canon("USE db"), "USE db");
    // DETACH DELETE is a clause, not DETACH <database>.
    EXPECT_EQ(parse("MATCH (a) DETACH DELETE a")[0]->kind, StatementKind::QUERY);
}

TEST(StatementTest, Extensions) {
    EXPECT_EQ(canon("INSTALL duckdb"), "INSTALL duckdb");
    EXPECT_EQ(canon("FORCE INSTALL neo4j"), "FORCE INSTALL neo4j");
    EXPECT_EQ(canon("INSTALL json FROM 'http://localhost/ext'"), "INSTALL json FROM 'http://localhost/ext'");
    EXPECT_EQ(canon("LOAD EXTENSION sqlitescanner"), "LOAD EXTENSION sqlitescanner");
    EXPECT_EQ(canon("LOAD json"), "LOAD EXTENSION json");
    EXPECT_EQ(canon("LOAD EXTENSION '/tmp/iceberg'"), "LOAD EXTENSION '/tmp/iceberg'");
    EXPECT_EQ(canon("UNINSTALL httpfs"), "UNINSTALL httpfs");
    EXPECT_EQ(canon("UPDATE json"), "UPDATE json");
    auto s = first<ExtensionStatement>("LOAD EXTENSION '/p/ext.so'");
    EXPECT_EQ(s->action, ExtensionAction::LOAD);
    EXPECT_TRUE(s->isPath);
    EXPECT_EQ(s->name, "/p/ext.so");
}

TEST(StatementTest, ExportImportDatabase) {
    EXPECT_EQ(canon("Export Database \"/tmp/demo-db2\" (format=\"csv\", header=true)"),
              "EXPORT DATABASE '/tmp/demo-db2' (format = 'csv', header = true)");
    EXPECT_EQ(canon("EXPORT DATABASE 'd'"), "EXPORT DATABASE 'd'");
    EXPECT_EQ(canon("IMPORT DATABASE '/tmp/demo-db'"), "IMPORT DATABASE '/tmp/demo-db'");
}

TEST(StatementTest, ProjectedGraphsAndAlgorithms) {
    EXPECT_EQ(canon("CALL PROJECT_GRAPH('G', ['person'], ['knows'])"), "CALL PROJECT_GRAPH('G', ['person'], ['knows'])");
    EXPECT_EQ(canon("CALL PROJECT_GRAPH_CYPHER('G', 'MATCH (n) WHERE n.age < 10 RETURN n')"),
              "CALL PROJECT_GRAPH_CYPHER('G', 'MATCH (n) WHERE n.age < 10 RETURN n')");
    EXPECT_EQ(canon("CALL page_rank('G', maxIterations := 10) RETURN node.name, rank"),
              "CALL page_rank('G', maxIterations := 10) RETURN node.name, rank");
    EXPECT_EQ(canon("CALL DROP_PROJECTED_GRAPH('G')"), "CALL DROP_PROJECTED_GRAPH('G')");
}

} // namespace
} // namespace creekdb::parser::test
