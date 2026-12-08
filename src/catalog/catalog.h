#pragma once

#include <cstdint>
#include <map>
#include <memory>
#include <optional>
#include <string>
#include <string_view>
#include <vector>

#include "creekdb/exception.h"
#include "creekdb/types.h"
#include "creekdb/value.h"

// The schema of a database: node and rel tables, sequences, user-defined types, macros, indexes,
// and the temporal metadata of each table (guide/10 TD). Host only.
//
// Versioning: a Catalog object is a plain value. The transaction layer keeps the committed catalog
// as std::shared_ptr<const Catalog>; every transaction reads the snapshot it started with. A write
// transaction that runs DDL works on its own copy (storage::Transaction::catalogForWrite()) and
// the copy replaces the committed catalog when the transaction commits. Copies are cheap: entries
// are shared between versions and copied on write.
//
// Names (tables, properties, sequences, types, macros) are matched case-insensitively and keep the
// case they were created with.
namespace creekdb::catalog {

class BinaryWriter;
class BinaryReader;

// Table ids go into the high 16 bits of internal IDs (ARCHITECTURE §5).
using table_id_t = uint16_t;
// Identifies a property within its table for the table's lifetime; never reused after DROP COLUMN.
// Storage keys columns by property id, so RENAME and reordering don't touch data.
using property_id_t = uint32_t;
using sequence_id_t = uint32_t;

constexpr table_id_t INVALID_TABLE_ID = UINT16_MAX;
// Ids from here on are history stores (storage/table_data.h): the catalog stops short of them.
constexpr table_id_t HISTORY_TABLE_IDS = 0x8000;
constexpr property_id_t INVALID_PROPERTY_ID = UINT32_MAX;
// TableEntry::primaryKey of a table whose key has several columns: equal to no property.
constexpr property_id_t COMPOSITE_PRIMARY_KEY = UINT32_MAX - 1;
constexpr sequence_id_t INVALID_SEQUENCE_ID = UINT32_MAX;

enum class TableType : uint8_t { NODE, REL };

// Rel table multiplicity, written <src side>_<dst side> in DDL. MANY_ONE: every source node has at
// most one rel of this table (forward side is ONE); ONE_MANY: every destination node has at most
// one incoming rel; ONE_ONE: both.
enum class Multiplicity : uint8_t { MANY, ONE };

struct PropertyDefinition {
    std::string name;
    LogicalType type;
    property_id_t id = INVALID_PROPERTY_ID; // assigned by the catalog
    // DEFAULT expression as written in the DDL, e.g. "5" or "nextval('seq')"; empty means no
    // DEFAULT (the default is NULL).
    std::string defaultExpression;
    // The default folded to a constant by the binder, when it is one; NULL of `type` otherwise.
    // Storage uses it to fill columns that COPY or CREATE does not provide.
    Value defaultValue;
    // SERIAL: INT64 values 0, 1, 2, ... assigned by storage on insert (never reused).
    bool serial = false;

    PropertyDefinition() = default;
    PropertyDefinition(std::string name, LogicalType type)
        : name(std::move(name)), type(std::move(type)), defaultValue(Value::null(this->type)) {}
};

// INTERVAL as stored in the catalog (history retention).
struct IntervalSpec {
    int32_t months = 0;
    int32_t days = 0;
    int64_t micros = 0;
    bool operator==(const IntervalSpec&) const = default;
};

// guide/10 TD rows. A table with none of these set behaves like a plain table.
struct TemporalDefinition {
    // EVENT TIME (col): TIMESTAMP, DATE or integer column (TD-01, TD-02).
    property_id_t eventTime = INVALID_PROPERTY_ID;
    // VALID TIME (vf, vt): [vf, vt), vt NULL means +infinity (TD-03).
    property_id_t validFrom = INVALID_PROPERTY_ID;
    property_id_t validTo = INVALID_PROPERTY_ID;
    // PRIMARY KEY (k) WITHOUT OVERLAPS: several versions per key whose valid times don't overlap
    // (TD-04). Requires VALID TIME.
    bool withoutOverlaps = false;
    // TD-05 strict mode: a rel's valid time must lie within both endpoints' valid times.
    bool enforceReferentialIntegrity = false;
    // WITH SYSTEM VERSIONING (TD-06): storage keeps hidden tx_from / tx_to and a history store.
    bool systemVersioning = false;
    // SET HISTORY RETENTION (TD-09); nullopt uses the database default.
    std::optional<IntervalSpec> historyRetention;

    bool hasEventTime() const { return eventTime != INVALID_PROPERTY_ID; }
    bool hasValidTime() const { return validFrom != INVALID_PROPERTY_ID; }
    bool isTemporal() const { return hasEventTime() || hasValidTime() || systemVersioning; }
    bool operator==(const TemporalDefinition&) const = default;
};

// One FROM-TO pair of a rel table. Each pair is stored separately and has its own storage id,
// which is the table id inside the internal IDs of its rels. connections[0].id is always the rel
// table's own id; pairs added later (multi-pair tables, ALTER ... ADD FROM a TO b) get new ids.
struct RelConnection {
    table_id_t id = INVALID_TABLE_ID;
    table_id_t src = INVALID_TABLE_ID;
    table_id_t dst = INVALID_TABLE_ID;
    bool operator==(const RelConnection&) const = default;
};

struct TableEntry {
    TableType type = TableType::NODE;
    table_id_t id = INVALID_TABLE_ID;
    std::string name;
    std::string comment;
    // In declaration order: the order of `n.*` and of columns in COPY files.
    std::vector<PropertyDefinition> properties;
    TemporalDefinition temporal;

    // NODE only. A key of several columns (CY-97): primaryKey is COMPOSITE_PRIMARY_KEY, compositeKey the
    // columns, in the order of the DDL.
    property_id_t primaryKey = INVALID_PROPERTY_ID;
    std::vector<property_id_t> compositeKey;

    // REL only.
    std::vector<RelConnection> connections;
    Multiplicity srcMultiplicity = Multiplicity::MANY;
    Multiplicity dstMultiplicity = Multiplicity::MANY;

    property_id_t nextPropertyId = 0;

    bool isNode() const { return type == TableType::NODE; }
    bool isRel() const { return type == TableType::REL; }
    // nullptr when there is no such property.
    const PropertyDefinition* findProperty(std::string_view name) const;
    const PropertyDefinition* findProperty(property_id_t id) const;
    // Position in `properties`, or -1.
    int propertyIndex(std::string_view name) const;
    int propertyIndex(property_id_t id) const;
    const PropertyDefinition& getProperty(std::string_view name) const; // throws BinderException
    // NODE only. Throws BinderException for a key of several columns: what calls it needs one.
    const PropertyDefinition& primaryKeyProperty() const;
    bool hasCompositeKey() const { return !compositeKey.empty(); }
    bool isPrimaryKeyColumn(property_id_t p) const;
    // The key's columns: one, or those of a composite key. NODE only.
    std::vector<property_id_t> keyColumns() const;
    std::vector<LogicalType> keyTypes() const;
    // REL only: nullptr when the table has no such FROM-TO pair.
    const RelConnection* findConnection(table_id_t src, table_id_t dst) const;
    const RelConnection* findConnection(table_id_t storageId) const;
    // "MANY_ONE" etc.
    std::string multiplicityString() const;
};

// Input to Catalog::createNodeTable / createRelTable; ids are assigned by the catalog.
struct NodeTableDefinition {
    std::string name;
    std::vector<PropertyDefinition> properties;
    std::string primaryKey; // property name
    std::vector<std::string> compositeKey; // instead of primaryKey: a key of several columns (CY-97)
    TemporalDefinition temporal; // properties referenced by name are resolved via temporalColumns
    // Names for temporal columns; resolved to property ids by the catalog. Empty = not used.
    std::string eventTimeColumn, validFromColumn, validToColumn;
    std::string comment;
};

struct RelTableDefinition {
    std::string name;
    std::vector<PropertyDefinition> properties;
    std::vector<std::pair<std::string, std::string>> fromTo; // node table names
    Multiplicity srcMultiplicity = Multiplicity::MANY;
    Multiplicity dstMultiplicity = Multiplicity::MANY;
    TemporalDefinition temporal;
    std::string eventTimeColumn, validFromColumn, validToColumn;
    std::string comment;
};

struct SequenceDefinition {
    std::string name;
    sequence_id_t id = INVALID_SEQUENCE_ID;
    int64_t startValue = 1;
    int64_t increment = 1;
    int64_t minValue = 1;
    int64_t maxValue = INT64_MAX;
    bool cycle = false;
    bool operator==(const SequenceDefinition&) const = default;
};

// CREATE MACRO name(p1, p2 := default, ...) AS body. Kept as text; the binder parses it.
struct MacroDefinition {
    std::string name;
    std::vector<std::string> parameters;
    std::vector<std::pair<std::string, std::string>> defaultParameters; // name, expression text
    std::string body;
    bool operator==(const MacroDefinition&) const = default;
};

// Secondary indexes: those created by extensions (FTS, HNSW vector index, ...) and the sorted property
// indexes of CREATE INDEX (IX-10..IX-12, indexType SORTED_INDEX_TYPE). Primary-key indexes are implicit and
// not listed here.
struct IndexDefinition {
    std::string name;
    table_id_t table = INVALID_TABLE_ID;
    std::string indexType; // e.g. "FTS", "HNSW"
    std::vector<property_id_t> properties;
    std::string options; // opaque to the catalog
    bool operator==(const IndexDefinition&) const = default;
};

// CREATE INDEX (IX-10..IX-12): storage keeps the live rows sorted by `properties` (rows with a NULL in any
// of them left out), maintained by every write and persisted at checkpoints. `options` holds the
// statement that recreates it (EXPORT DATABASE).
inline constexpr const char* SORTED_INDEX_TYPE = "SORTED";

// CN-01..CN-03: constraints checked at the end of every statement that writes the table.
enum class ConstraintKind : uint8_t {
    UNIQUE,   // the tuple of `properties` is unique among live rows whose values are all non-NULL
    NOT_NULL, // properties[0] is never NULL (a property that must exist: the schema is fixed)
    CHECK,    // `expression` is not FALSE for any live row (NULL passes, as in SQL)
};

struct ConstraintDefinition {
    std::string name;
    table_id_t table = INVALID_TABLE_ID;
    ConstraintKind kind = ConstraintKind::UNIQUE;
    // UNIQUE: the columns; NOT_NULL: one; CHECK: the properties the expression reads (so that renaming
    // or dropping them is refused).
    std::vector<property_id_t> properties;
    // CHECK: the expression as written, over `variable` (a node / rel variable of the table) or over the
    // bare property names.
    std::string expression;
    std::string variable;
    bool operator==(const ConstraintDefinition&) const = default;
};

class Catalog {
public:
    Catalog() = default;

    // Bumped by every committed DDL transaction (CATALOG_VERSION()).
    uint64_t version() const { return version_; }
    void setVersion(uint64_t v) { version_ = v; }

    // ---- tables
    const TableEntry* findTable(std::string_view name) const;
    const TableEntry* findTable(table_id_t id) const;
    const TableEntry& getTable(std::string_view name) const; // throws BinderException
    const TableEntry& getTable(table_id_t id) const;         // throws InternalException
    // The rel table that owns a FROM-TO pair storage id (== the table itself for connections[0]).
    const TableEntry* findRelTableOfConnection(table_id_t storageId) const;
    // Node table or rel connection with this storage id (what internal IDs carry).
    bool isNodeTable(table_id_t id) const;
    bool isRelConnection(table_id_t id) const;
    // Ordered by id.
    std::vector<const TableEntry*> tables() const;
    std::vector<const TableEntry*> nodeTables() const;
    std::vector<const TableEntry*> relTables() const;
    // Rel tables with a FROM-TO pair touching this node table.
    std::vector<const TableEntry*> relTablesReferencing(table_id_t nodeTable) const;

    // ---- sequences, types, macros, indexes
    const SequenceDefinition* findSequence(std::string_view name) const;
    const SequenceDefinition* findSequence(sequence_id_t id) const;
    std::vector<const SequenceDefinition*> sequences() const;
    const LogicalType* findType(std::string_view name) const;
    std::vector<std::pair<std::string, LogicalType>> types() const;
    const MacroDefinition* findMacro(std::string_view name) const;
    std::vector<const MacroDefinition*> macros() const;
    const IndexDefinition* findIndex(table_id_t table, std::string_view name) const;
    std::vector<const IndexDefinition*> indexes() const;
    // IX-10: sorted property indexes by name (unique over the database) / of one table.
    const IndexDefinition* findSortedIndex(std::string_view name) const;
    std::vector<const IndexDefinition*> sortedIndexes(table_id_t table) const;
    // CN-01..CN-03. Constraint names are unique over the database, and differ from index names.
    const ConstraintDefinition* findConstraint(std::string_view name) const;
    std::vector<const ConstraintDefinition*> constraints() const;
    std::vector<const ConstraintDefinition*> constraints(table_id_t table) const;

    // ---- DDL. Validate names and references and throw BinderException / CatalogException on
    // conflicts. Return the new id.
    table_id_t createNodeTable(NodeTableDefinition def);
    table_id_t createRelTable(RelTableDefinition def);
    // Fails if a rel table still references a node table being dropped, or an extension's index uses it.
    // Its sorted indexes and constraints go with it.
    void dropTable(table_id_t id);
    void renameTable(table_id_t id, const std::string& newName);
    void setComment(table_id_t id, std::string comment);
    property_id_t addProperty(table_id_t id, PropertyDefinition property);
    void dropProperty(table_id_t id, property_id_t property);
    void renameProperty(table_id_t id, property_id_t property, const std::string& newName);
    // REL: ALTER TABLE r ADD FROM a TO b / DROP FROM a TO b. Returns the new pair's storage id.
    table_id_t addConnection(table_id_t relTable, table_id_t src, table_id_t dst);
    void dropConnection(table_id_t relTable, table_id_t src, table_id_t dst);
    void setTemporal(table_id_t id, TemporalDefinition temporal);
    // CALL history_retention = ... (TD-09): tables without their own retention use this.
    const std::optional<IntervalSpec>& defaultHistoryRetention() const { return defaultHistoryRetention_; }
    void setDefaultHistoryRetention(std::optional<IntervalSpec> retention) { defaultHistoryRetention_ = retention; }

    sequence_id_t createSequence(SequenceDefinition def);
    void dropSequence(sequence_id_t id);
    void createType(const std::string& name, LogicalType type);
    void dropType(std::string_view name);
    void createMacro(MacroDefinition def);
    void dropMacro(std::string_view name);
    void createIndex(IndexDefinition def);
    void dropIndex(table_id_t table, std::string_view name);
    void createConstraint(ConstraintDefinition def);
    void dropConstraint(std::string_view name);

    // Hidden per-table sequence feeding a SERIAL property (created with the table).
    sequence_id_t serialSequence(table_id_t table, property_id_t property) const;

    void serialize(BinaryWriter& writer) const;
    static Catalog deserialize(BinaryReader& reader);

    // Case-insensitive name comparison used throughout the catalog.
    static bool namesEqual(std::string_view a, std::string_view b);

private:
    TableEntry& mutableTable(table_id_t id);
    table_id_t allocateTableId();
    void checkTableNameFree(std::string_view name) const;
    // The one rule for a property's name, whoever names it (CREATE, ALTER ADD, ALTER RENAME; G18): not
    // empty and not a name the engine reads from every row (_ID, _LABEL, _SRC, _DST, _VALID). Other names
    // starting with an underscore are ordinary names.
    static void checkPropertyName(const std::string& name);
    void checkProperties(const std::vector<PropertyDefinition>& properties) const;
    // CY-97: what reads time goes by the keys of nodes: a table with time clauses, or a rel table with them
    // between nodes, has keys of one column.
    void requireKeysForTime(const TableEntry& entry) const;
    void resolveTemporal(TableEntry& entry, const std::string& eventTime,
        const std::string& validFrom, const std::string& validTo,
        const TemporalDefinition& temporal) const;

    struct NameLess {
        using is_transparent = void;
        bool operator()(std::string_view a, std::string_view b) const;
    };

    uint64_t version_ = 0;
    std::optional<IntervalSpec> defaultHistoryRetention_;
    table_id_t nextTableId_ = 0;
    sequence_id_t nextSequenceId_ = 0;
    std::map<table_id_t, std::shared_ptr<const TableEntry>> tables_;
    std::map<std::string, table_id_t, NameLess> tableNames_;
    // Connection storage id -> owning rel table, for every FROM-TO pair.
    std::map<table_id_t, table_id_t> connectionOwner_;
    std::map<sequence_id_t, std::shared_ptr<const SequenceDefinition>> sequences_;
    std::map<std::string, sequence_id_t, NameLess> sequenceNames_;
    // (table, property) -> hidden sequence of a SERIAL property.
    std::map<std::pair<table_id_t, property_id_t>, sequence_id_t> serialSequences_;
    std::map<std::string, LogicalType, NameLess> types_;
    std::map<std::string, std::shared_ptr<const MacroDefinition>, NameLess> macros_;
    std::vector<std::shared_ptr<const IndexDefinition>> indexes_;
    std::vector<std::shared_ptr<const ConstraintDefinition>> constraints_;
};

} // namespace creekdb::catalog
