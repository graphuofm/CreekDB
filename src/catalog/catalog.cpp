#include "catalog/catalog.h"

#include <algorithm>
#include <cctype>
#include <set>

#include "catalog/serializer.h"

namespace creekdb::catalog {

namespace {

char lower(char c) {
    return static_cast<char>(std::tolower(static_cast<unsigned char>(c)));
}

bool supportedPrimaryKeyType(const LogicalType& type) {
    switch (type.id()) {
    case TypeID::INT8:
    case TypeID::INT16:
    case TypeID::INT32:
    case TypeID::INT64:
    case TypeID::UINT8:
    case TypeID::UINT16:
    case TypeID::UINT32:
    case TypeID::UINT64:
    case TypeID::FLOAT:
    case TypeID::DOUBLE:
    case TypeID::DECIMAL:
    case TypeID::STRING:
    case TypeID::BLOB:
    case TypeID::UUID:
    case TypeID::JSON:
    case TypeID::DATE:
    case TypeID::TIMESTAMP:
    case TypeID::INT128:
    case TypeID::TIMESTAMP_SEC:
    case TypeID::TIMESTAMP_MS:
    case TypeID::TIMESTAMP_NS:
    case TypeID::TIMESTAMP_TZ:
        return true;
    default:
        return false;
    }
}

bool temporalPointType(const LogicalType& type) {
    return type.id() == TypeID::TIMESTAMP || type.id() == TypeID::DATE || type.isInteger();
}

// 3: constraints (CN-01..CN-03) after the default history retention.
constexpr uint32_t CATALOG_FORMAT_VERSION = 3;

} // namespace

bool Catalog::namesEqual(std::string_view a, std::string_view b) {
    if (a.size() != b.size()) {
        return false;
    }
    for (size_t i = 0; i < a.size(); i++) {
        if (lower(a[i]) != lower(b[i])) {
            return false;
        }
    }
    return true;
}

bool Catalog::NameLess::operator()(std::string_view a, std::string_view b) const {
    auto n = std::min(a.size(), b.size());
    for (size_t i = 0; i < n; i++) {
        auto ca = lower(a[i]), cb = lower(b[i]);
        if (ca != cb) {
            return ca < cb;
        }
    }
    return a.size() < b.size();
}

// ---------------------------------------------------------------- TableEntry

const PropertyDefinition* TableEntry::findProperty(std::string_view propertyName) const {
    for (auto& p : properties) {
        if (Catalog::namesEqual(p.name, propertyName)) {
            return &p;
        }
    }
    return nullptr;
}

const PropertyDefinition* TableEntry::findProperty(property_id_t propertyId) const {
    for (auto& p : properties) {
        if (p.id == propertyId) {
            return &p;
        }
    }
    return nullptr;
}

int TableEntry::propertyIndex(std::string_view propertyName) const {
    for (size_t i = 0; i < properties.size(); i++) {
        if (Catalog::namesEqual(properties[i].name, propertyName)) {
            return static_cast<int>(i);
        }
    }
    return -1;
}

int TableEntry::propertyIndex(property_id_t propertyId) const {
    for (size_t i = 0; i < properties.size(); i++) {
        if (properties[i].id == propertyId) {
            return static_cast<int>(i);
        }
    }
    return -1;
}

const PropertyDefinition& TableEntry::getProperty(std::string_view propertyName) const {
    auto p = findProperty(propertyName);
    if (!p) {
        throw BinderException("Table " + name + " has no property " + std::string(propertyName) +
                              ".");
    }
    return *p;
}

const PropertyDefinition& TableEntry::primaryKeyProperty() const {
    if (hasCompositeKey()) {
        throw BinderException("Table " + name + " has a primary key of several columns; this needs a key of one column.");
    }
    auto p = findProperty(primaryKey);
    if (!isNode() || !p) {
        throw InternalException("Table " + name + " has no primary key.");
    }
    return *p;
}

bool TableEntry::isPrimaryKeyColumn(property_id_t p) const {
    return isNode() && (p == primaryKey || std::find(compositeKey.begin(), compositeKey.end(), p) != compositeKey.end());
}

std::vector<property_id_t> TableEntry::keyColumns() const {
    return hasCompositeKey() ? compositeKey : std::vector<property_id_t>{primaryKeyProperty().id};
}

std::vector<LogicalType> TableEntry::keyTypes() const {
    std::vector<LogicalType> types;
    for (auto c : keyColumns()) {
        types.push_back(findProperty(c)->type);
    }
    return types;
}

const RelConnection* TableEntry::findConnection(table_id_t src, table_id_t dst) const {
    for (auto& c : connections) {
        if (c.src == src && c.dst == dst) {
            return &c;
        }
    }
    return nullptr;
}

const RelConnection* TableEntry::findConnection(table_id_t storageId) const {
    for (auto& c : connections) {
        if (c.id == storageId) {
            return &c;
        }
    }
    return nullptr;
}

std::string TableEntry::multiplicityString() const {
    auto side = [](Multiplicity m) { return m == Multiplicity::ONE ? "ONE" : "MANY"; };
    return std::string(side(srcMultiplicity)) + "_" + side(dstMultiplicity);
}

// ---------------------------------------------------------------- lookups

const TableEntry* Catalog::findTable(std::string_view name) const {
    auto it = tableNames_.find(name);
    return it == tableNames_.end() ? nullptr : tables_.at(it->second).get();
}

const TableEntry* Catalog::findTable(table_id_t id) const {
    auto it = tables_.find(id);
    return it == tables_.end() ? nullptr : it->second.get();
}

const TableEntry& Catalog::getTable(std::string_view name) const {
    auto t = findTable(name);
    if (!t) {
        throw BinderException("Table " + std::string(name) + " does not exist.");
    }
    return *t;
}

const TableEntry& Catalog::getTable(table_id_t id) const {
    auto t = findTable(id);
    if (!t) {
        throw InternalException("Table id " + std::to_string(id) + " does not exist.");
    }
    return *t;
}

const TableEntry* Catalog::findRelTableOfConnection(table_id_t storageId) const {
    auto it = connectionOwner_.find(storageId);
    return it == connectionOwner_.end() ? nullptr : findTable(it->second);
}

bool Catalog::isNodeTable(table_id_t id) const {
    auto t = findTable(id);
    return t && t->isNode();
}

bool Catalog::isRelConnection(table_id_t id) const {
    return connectionOwner_.count(id) > 0;
}

std::vector<const TableEntry*> Catalog::tables() const {
    std::vector<const TableEntry*> result;
    for (auto& [id, t] : tables_) {
        result.push_back(t.get());
    }
    return result;
}

std::vector<const TableEntry*> Catalog::nodeTables() const {
    std::vector<const TableEntry*> result;
    for (auto& [id, t] : tables_) {
        if (t->isNode()) {
            result.push_back(t.get());
        }
    }
    return result;
}

std::vector<const TableEntry*> Catalog::relTables() const {
    std::vector<const TableEntry*> result;
    for (auto& [id, t] : tables_) {
        if (t->isRel()) {
            result.push_back(t.get());
        }
    }
    return result;
}

std::vector<const TableEntry*> Catalog::relTablesReferencing(table_id_t nodeTable) const {
    std::vector<const TableEntry*> result;
    for (auto& [id, t] : tables_) {
        if (!t->isRel()) {
            continue;
        }
        for (auto& c : t->connections) {
            if (c.src == nodeTable || c.dst == nodeTable) {
                result.push_back(t.get());
                break;
            }
        }
    }
    return result;
}

const SequenceDefinition* Catalog::findSequence(std::string_view name) const {
    auto it = sequenceNames_.find(name);
    return it == sequenceNames_.end() ? nullptr : sequences_.at(it->second).get();
}

const SequenceDefinition* Catalog::findSequence(sequence_id_t id) const {
    auto it = sequences_.find(id);
    return it == sequences_.end() ? nullptr : it->second.get();
}

std::vector<const SequenceDefinition*> Catalog::sequences() const {
    std::vector<const SequenceDefinition*> result;
    for (auto& [id, s] : sequences_) {
        if (!s->name.empty()) {
            result.push_back(s.get());
        }
    }
    return result;
}

const LogicalType* Catalog::findType(std::string_view name) const {
    auto it = types_.find(name);
    return it == types_.end() ? nullptr : &it->second;
}

std::vector<std::pair<std::string, LogicalType>> Catalog::types() const {
    return {types_.begin(), types_.end()};
}

const MacroDefinition* Catalog::findMacro(std::string_view name) const {
    auto it = macros_.find(name);
    return it == macros_.end() ? nullptr : it->second.get();
}

std::vector<const MacroDefinition*> Catalog::macros() const {
    std::vector<const MacroDefinition*> result;
    for (auto& [name, m] : macros_) {
        result.push_back(m.get());
    }
    return result;
}

const IndexDefinition* Catalog::findIndex(table_id_t table, std::string_view name) const {
    for (auto& i : indexes_) {
        if (i->table == table && namesEqual(i->name, name)) {
            return i.get();
        }
    }
    return nullptr;
}

std::vector<const IndexDefinition*> Catalog::indexes() const {
    std::vector<const IndexDefinition*> result;
    for (auto& i : indexes_) {
        result.push_back(i.get());
    }
    return result;
}

const IndexDefinition* Catalog::findSortedIndex(std::string_view name) const {
    for (auto& i : indexes_) {
        if (i->indexType == SORTED_INDEX_TYPE && namesEqual(i->name, name)) {
            return i.get();
        }
    }
    return nullptr;
}

std::vector<const IndexDefinition*> Catalog::sortedIndexes(table_id_t table) const {
    std::vector<const IndexDefinition*> result;
    for (auto& i : indexes_) {
        if (i->table == table && i->indexType == SORTED_INDEX_TYPE) {
            result.push_back(i.get());
        }
    }
    return result;
}

const ConstraintDefinition* Catalog::findConstraint(std::string_view name) const {
    for (auto& c : constraints_) {
        if (namesEqual(c->name, name)) {
            return c.get();
        }
    }
    return nullptr;
}

std::vector<const ConstraintDefinition*> Catalog::constraints() const {
    std::vector<const ConstraintDefinition*> result;
    for (auto& c : constraints_) {
        result.push_back(c.get());
    }
    return result;
}

std::vector<const ConstraintDefinition*> Catalog::constraints(table_id_t table) const {
    std::vector<const ConstraintDefinition*> result;
    for (auto& c : constraints_) {
        if (c->table == table) {
            result.push_back(c.get());
        }
    }
    return result;
}

sequence_id_t Catalog::serialSequence(table_id_t table, property_id_t property) const {
    auto it = serialSequences_.find({table, property});
    if (it == serialSequences_.end()) {
        throw InternalException("Property is not SERIAL.");
    }
    return it->second;
}

// ---------------------------------------------------------------- DDL

TableEntry& Catalog::mutableTable(table_id_t id) {
    auto it = tables_.find(id);
    if (it == tables_.end()) {
        throw InternalException("Table id " + std::to_string(id) + " does not exist.");
    }
    // Copy on write: other catalog versions may share the entry.
    auto copy = std::make_shared<TableEntry>(*it->second);
    auto raw = copy.get();
    it->second = std::move(copy);
    return *raw;
}

table_id_t Catalog::allocateTableId() {
    // Ids used by tables and by FROM-TO pairs come from the same counter.
    if (nextTableId_ >= HISTORY_TABLE_IDS) {
        throw CatalogException("Too many tables: table ids are exhausted.");
    }
    return nextTableId_++;
}

void Catalog::checkTableNameFree(std::string_view name) const {
    if (name.empty()) {
        throw BinderException("Table name must not be empty.");
    }
    if (tableNames_.count(name)) {
        throw BinderException(std::string(name) + " already exists in catalog.");
    }
}

void Catalog::checkPropertyName(const std::string& name) {
    if (name.empty()) {
        throw BinderException("Property name must not be empty.");
    }
    for (const char* reserved : {"_ID", "_LABEL", "_SRC", "_DST", "_VALID"}) {
        if (namesEqual(name, reserved)) {
            throw BinderException(name + " is a reserved property name.");
        }
    }
}

void Catalog::checkProperties(const std::vector<PropertyDefinition>& properties) const {
    std::set<std::string, NameLess> seen;
    for (auto& p : properties) {
        checkPropertyName(p.name);
        if (!seen.insert(p.name).second) {
            throw BinderException("Duplicated column name: " + p.name +
                                  ", column name must be unique.");
        }
        if (p.type.id() == TypeID::ANY || p.type.id() == TypeID::NODE ||
            p.type.id() == TypeID::REL || p.type.id() == TypeID::PATH ||
            p.type.id() == TypeID::INTERNAL_ID) {
            throw BinderException("Property " + p.name + " cannot have type " +
                                  p.type.toString() + ".");
        }
        if (p.serial && p.type.id() != TypeID::INT64) {
            throw InternalException("SERIAL property must have type INT64.");
        }
    }
}

void Catalog::requireKeysForTime(const TableEntry& entry) const {
    if (!entry.temporal.isTemporal()) {
        return;
    }
    const auto problem = [&](const TableEntry& t) {
        if (t.hasCompositeKey()) {
            throw BinderException("Table " + entry.name + ": time clauses need primary keys of one column, and " + t.name + " has several.");
        }
    };
    if (entry.isNode()) {
        problem(entry);
    }
    for (const auto& c : entry.connections) {
        problem(getTable(c.src));
        problem(getTable(c.dst));
    }
}

void Catalog::resolveTemporal(TableEntry& entry, const std::string& eventTime,
    const std::string& validFrom, const std::string& validTo,
    const TemporalDefinition& temporal) const {
    entry.temporal = temporal;
    auto resolve = [&](const std::string& column, const char* what) -> property_id_t {
        if (column.empty()) {
            return INVALID_PROPERTY_ID;
        }
        auto p = entry.findProperty(column);
        if (!p) {
            throw BinderException(std::string(what) + " column " + column +
                                  " is not a property of " + entry.name + ".");
        }
        if (!temporalPointType(p->type)) {
            throw BinderException(std::string(what) + " column " + column +
                                  " must be TIMESTAMP, DATE or an integer, not " +
                                  p->type.toString() + ".");
        }
        return p->id;
    };
    if (!eventTime.empty()) {
        entry.temporal.eventTime = resolve(eventTime, "EVENT TIME");
    }
    if (!validFrom.empty() || !validTo.empty()) {
        if (validFrom.empty() || validTo.empty()) {
            throw BinderException("VALID TIME needs two columns.");
        }
        entry.temporal.validFrom = resolve(validFrom, "VALID TIME");
        entry.temporal.validTo = resolve(validTo, "VALID TIME");
        if (entry.findProperty(entry.temporal.validFrom)->type !=
            entry.findProperty(entry.temporal.validTo)->type) {
            throw BinderException("VALID TIME columns must have the same type.");
        }
    }
    if (entry.temporal.withoutOverlaps && !entry.temporal.hasValidTime()) {
        throw BinderException("WITHOUT OVERLAPS requires VALID TIME.");
    }
}

table_id_t Catalog::createNodeTable(NodeTableDefinition def) {
    checkTableNameFree(def.name);
    checkProperties(def.properties);
    auto entry = std::make_shared<TableEntry>();
    entry->type = TableType::NODE;
    entry->name = def.name;
    entry->comment = std::move(def.comment);
    entry->properties = std::move(def.properties);
    for (auto& p : entry->properties) {
        p.id = entry->nextPropertyId++;
        if (p.defaultValue.type().id() == TypeID::ANY && p.defaultValue.isNull()) {
            p.defaultValue = Value::null(p.type);
        }
    }
    if (def.compositeKey.empty()) {
        auto pk = entry->findProperty(def.primaryKey);
        if (!pk) {
            throw BinderException("Primary key " + def.primaryKey +
                                  " does not match any of the predefined node properties.");
        }
        if (!supportedPrimaryKeyType(pk->type)) {
            throw BinderException("Invalid primary key column type " + pk->type.toString() +
                                  ". Primary keys must be either STRING or a numeric type.");
        }
        entry->primaryKey = pk->id;
    } else {
        // CY-97. No floats: the key's columns are compared through their text, which is not exact for them.
        entry->primaryKey = COMPOSITE_PRIMARY_KEY;
        for (const auto& name : def.compositeKey) {
            auto pk = entry->findProperty(name);
            if (!pk) {
                throw BinderException("Primary key " + name + " does not match any of the predefined node properties.");
            }
            if (!supportedPrimaryKeyType(pk->type) || pk->type.id() == TypeID::FLOAT || pk->type.id() == TypeID::DOUBLE) {
                throw BinderException("Invalid column type " + pk->type.toString() + " in a primary key of several columns.");
            }
            if (std::find(entry->compositeKey.begin(), entry->compositeKey.end(), pk->id) != entry->compositeKey.end()) {
                throw BinderException("Column " + name + " is named twice in the primary key.");
            }
            entry->compositeKey.push_back(pk->id);
        }
    }
    resolveTemporal(*entry, def.eventTimeColumn, def.validFromColumn, def.validToColumn,
        def.temporal);
    requireKeysForTime(*entry);
    entry->id = allocateTableId();
    for (auto& p : entry->properties) {
        if (p.serial) {
            // Named <table>_<property>_serial, as in the reference (currval works on it).
            SequenceDefinition seq;
            seq.name = entry->name + "_" + p.name + "_serial";
            seq.startValue = 0;
            seq.minValue = 0;
            seq.id = nextSequenceId_++;
            serialSequences_[{entry->id, p.id}] = seq.id;
            if (!sequenceNames_.count(seq.name)) {
                sequenceNames_[seq.name] = seq.id;
            }
            sequences_[seq.id] = std::make_shared<const SequenceDefinition>(seq);
        }
    }
    auto id = entry->id;
    tableNames_[entry->name] = id;
    tables_[id] = std::move(entry);
    return id;
}

table_id_t Catalog::createRelTable(RelTableDefinition def) {
    checkTableNameFree(def.name);
    checkProperties(def.properties);
    if (def.fromTo.empty()) {
        throw BinderException("Rel table " + def.name + " needs at least one FROM-TO pair.");
    }
    auto entry = std::make_shared<TableEntry>();
    entry->type = TableType::REL;
    entry->name = def.name;
    entry->comment = std::move(def.comment);
    entry->properties = std::move(def.properties);
    entry->srcMultiplicity = def.srcMultiplicity;
    entry->dstMultiplicity = def.dstMultiplicity;
    for (auto& p : entry->properties) {
        p.id = entry->nextPropertyId++;
        if (p.defaultValue.type().id() == TypeID::ANY && p.defaultValue.isNull()) {
            p.defaultValue = Value::null(p.type);
        }
    }
    std::vector<std::pair<table_id_t, table_id_t>> pairs;
    for (auto& [from, to] : def.fromTo) {
        auto src = findTable(from);
        auto dst = findTable(to);
        if (!src) {
            throw BinderException("Table " + from + " does not exist.");
        }
        if (!dst) {
            throw BinderException("Table " + to + " does not exist.");
        }
        if (!src->isNode() || !dst->isNode()) {
            throw BinderException("FROM and TO of a rel table must be node tables.");
        }
        std::pair<table_id_t, table_id_t> pair{src->id, dst->id};
        if (std::find(pairs.begin(), pairs.end(), pair) != pairs.end()) {
            throw BinderException("Found duplicate FROM-TO " + src->name + "-" + dst->name +
                                  " pairs.");
        }
        pairs.push_back(pair);
    }
    resolveTemporal(*entry, def.eventTimeColumn, def.validFromColumn, def.validToColumn,
        def.temporal);
    if (entry->temporal.withoutOverlaps) {
        throw BinderException("WITHOUT OVERLAPS applies to node table primary keys only.");
    }
    entry->id = allocateTableId();
    for (auto& p : entry->properties) {
        if (p.serial) { // as in node tables
            SequenceDefinition seq;
            seq.name = entry->name + "_" + p.name + "_serial";
            seq.startValue = 0;
            seq.minValue = 0;
            seq.id = nextSequenceId_++;
            serialSequences_[{entry->id, p.id}] = seq.id;
            if (!sequenceNames_.count(seq.name)) {
                sequenceNames_[seq.name] = seq.id;
            }
            sequences_[seq.id] = std::make_shared<const SequenceDefinition>(seq);
        }
    }
    for (size_t i = 0; i < pairs.size(); i++) {
        RelConnection c;
        c.id = i == 0 ? entry->id : allocateTableId();
        c.src = pairs[i].first;
        c.dst = pairs[i].second;
        entry->connections.push_back(c);
        connectionOwner_[c.id] = entry->id;
    }
    requireKeysForTime(*entry);
    auto id = entry->id;
    tableNames_[entry->name] = id;
    tables_[id] = std::move(entry);
    return id;
}

void Catalog::dropTable(table_id_t id) {
    auto& t = getTable(id);
    for (auto& i : indexes_) {
        if (i->table == id && i->indexType != SORTED_INDEX_TYPE) {
            throw BinderException("Cannot delete table " + t.name + " because index " + i->name +
                                  " depends on it.");
        }
    }
    // IX-10, CN-01..CN-03: they belong to the table.
    std::erase_if(indexes_, [&](const auto& i) { return i->table == id; });
    std::erase_if(constraints_, [&](const auto& c) { return c->table == id; });
    if (t.isNode()) {
        auto refs = relTablesReferencing(id);
        if (!refs.empty()) {
            throw BinderException("Cannot delete node table " + t.name +
                                  " because it is referenced by relationship table " +
                                  refs[0]->name + ".");
        }
    } else {
        for (auto& c : t.connections) {
            connectionOwner_.erase(c.id);
        }
    }
    // The SERIAL sequences of node and rel tables alike (review W14: a rel table's used to stay behind,
    // and a table of the same name bound to the old counter).
    for (auto it = serialSequences_.begin(); it != serialSequences_.end();) {
        if (it->first.first == id) {
            auto seq = sequences_.find(it->second);
            if (seq != sequences_.end()) {
                auto n = sequenceNames_.find(seq->second->name);
                if (n != sequenceNames_.end() && n->second == it->second) {
                    sequenceNames_.erase(n);
                }
                sequences_.erase(seq);
            }
            it = serialSequences_.erase(it);
        } else {
            ++it;
        }
    }
    tableNames_.erase(t.name);
    tables_.erase(id);
}

void Catalog::renameTable(table_id_t id, const std::string& newName) {
    auto& old = getTable(id);
    if (!namesEqual(old.name, newName)) {
        checkTableNameFree(newName);
    }
    tableNames_.erase(old.name);
    auto& t = mutableTable(id);
    t.name = newName;
    tableNames_[newName] = id;
}

void Catalog::setComment(table_id_t id, std::string comment) {
    mutableTable(id).comment = std::move(comment);
}

property_id_t Catalog::addProperty(table_id_t id, PropertyDefinition property) {
    auto& existing = getTable(id);
    if (existing.findProperty(property.name)) {
        throw BinderException(existing.name + " table already has property " + property.name +
                              ".");
    }
    auto props = existing.properties;
    props.push_back(property);
    checkProperties(props);
    if (property.serial) {
        throw BinderException("Cannot add a SERIAL property to an existing table.");
    }
    auto& t = mutableTable(id);
    property.id = t.nextPropertyId++;
    if (property.defaultValue.type().id() == TypeID::ANY && property.defaultValue.isNull()) {
        property.defaultValue = Value::null(property.type);
    }
    t.properties.push_back(std::move(property));
    return t.properties.back().id;
}

void Catalog::dropProperty(table_id_t id, property_id_t property) {
    auto& existing = getTable(id);
    auto p = existing.findProperty(property);
    if (!p) {
        throw InternalException("dropProperty: no such property");
    }
    if (existing.isPrimaryKeyColumn(property)) {
        throw BinderException("Cannot drop property " + p->name + " in table " + existing.name +
                              " because it is used as primary key.");
    }
    auto& tmp = existing.temporal;
    if (tmp.eventTime == property || tmp.validFrom == property || tmp.validTo == property) {
        throw BinderException("Cannot drop property " + p->name + " in table " + existing.name +
                              " because it is a time column.");
    }
    for (auto& i : indexes_) {
        if (i->table == id && std::count(i->properties.begin(), i->properties.end(), property)) {
            throw BinderException("Cannot drop property " + p->name + " in table " +
                                  existing.name + " because it is used in index " + i->name +
                                  ".");
        }
    }
    for (auto& c : constraints_) {
        if (c->table == id && std::count(c->properties.begin(), c->properties.end(), property)) {
            throw BinderException("Cannot drop property " + p->name + " in table " + existing.name +
                                  " because it is used in constraint " + c->name + ".");
        }
    }
    auto& t = mutableTable(id);
    t.properties.erase(t.properties.begin() + t.propertyIndex(property));
}

void Catalog::renameProperty(table_id_t id, property_id_t property, const std::string& newName) {
    auto& existing = getTable(id);
    auto p = existing.findProperty(property);
    if (!p) {
        throw InternalException("renameProperty: no such property");
    }
    if (auto other = existing.findProperty(newName); other && other->id != property) {
        throw BinderException(existing.name + " table already has property " + newName + ".");
    }
    checkPropertyName(newName); // G18: the rule of CREATE and ALTER ADD
    // CN-03: a CHECK names the property in its text.
    for (auto& c : constraints_) {
        if (c->table == id && c->kind == ConstraintKind::CHECK &&
            std::count(c->properties.begin(), c->properties.end(), property)) {
            throw BinderException("Cannot rename property " + p->name + " in table " + existing.name +
                                  " because constraint " + c->name + " reads it.");
        }
    }
    auto& t = mutableTable(id);
    t.properties[t.propertyIndex(property)].name = newName;
}

table_id_t Catalog::addConnection(table_id_t relTable, table_id_t src, table_id_t dst) {
    auto& existing = getTable(relTable);
    if (!existing.isRel()) {
        throw BinderException(existing.name + " is not a rel table.");
    }
    if (!isNodeTable(src) || !isNodeTable(dst)) {
        throw BinderException("FROM and TO of a rel table must be node tables.");
    }
    if (existing.findConnection(src, dst)) {
        throw BinderException(existing.name + " already has a connection from " +
                              getTable(src).name + " to " + getTable(dst).name + ".");
    }
    if (existing.temporal.isTemporal() && (getTable(src).hasCompositeKey() || getTable(dst).hasCompositeKey())) {
        throw BinderException("Table " + existing.name + ": time clauses need primary keys of one column.");
    }
    RelConnection c;
    c.id = allocateTableId();
    c.src = src;
    c.dst = dst;
    auto& t = mutableTable(relTable);
    t.connections.push_back(c);
    connectionOwner_[c.id] = relTable;
    return c.id;
}

void Catalog::dropConnection(table_id_t relTable, table_id_t src, table_id_t dst) {
    auto& existing = getTable(relTable);
    auto c = existing.isRel() ? existing.findConnection(src, dst) : nullptr;
    if (!c) {
        throw BinderException(existing.name + " has no connection from " + getTable(src).name +
                              " to " + getTable(dst).name + ".");
    }
    auto storageId = c->id;
    auto& t = mutableTable(relTable);
    t.connections.erase(std::find_if(t.connections.begin(), t.connections.end(),
        [&](const RelConnection& x) { return x.id == storageId; }));
    connectionOwner_.erase(storageId);
}

void Catalog::setTemporal(table_id_t id, TemporalDefinition temporal) {
    auto& existing = getTable(id);
    if (temporal.isTemporal()) {
        auto withTime = existing;
        withTime.temporal = temporal;
        requireKeysForTime(withTime);
    }
    auto check = [&](property_id_t p) {
        if (p != INVALID_PROPERTY_ID) {
            auto def = existing.findProperty(p);
            if (!def || !temporalPointType(def->type)) {
                throw BinderException("Invalid time column for table " + existing.name + ".");
            }
        }
    };
    check(temporal.eventTime);
    check(temporal.validFrom);
    check(temporal.validTo);
    if ((temporal.validFrom == INVALID_PROPERTY_ID) != (temporal.validTo == INVALID_PROPERTY_ID)) {
        throw BinderException("VALID TIME needs two columns.");
    }
    if (temporal.withoutOverlaps && (!existing.isNode() || !temporal.hasValidTime())) {
        throw BinderException("WITHOUT OVERLAPS requires a node table with VALID TIME.");
    }
    mutableTable(id).temporal = temporal;
}

sequence_id_t Catalog::createSequence(SequenceDefinition def) {
    if (def.name.empty()) {
        throw BinderException("Sequence name must not be empty.");
    }
    if (sequenceNames_.count(def.name)) {
        throw BinderException(def.name + " already exists in catalog.");
    }
    if (def.increment == 0) {
        throw BinderException("INCREMENT must be non-zero.");
    }
    if (def.minValue > def.maxValue) {
        throw BinderException("SEQUENCE MINVALUE should be less than or equal to MAXVALUE.");
    }
    if (def.startValue < def.minValue || def.startValue > def.maxValue) {
        throw BinderException("SEQUENCE START value should be between MINVALUE and MAXVALUE.");
    }
    def.id = nextSequenceId_++;
    sequenceNames_[def.name] = def.id;
    auto id = def.id;
    sequences_[id] = std::make_shared<const SequenceDefinition>(std::move(def));
    return id;
}

void Catalog::dropSequence(sequence_id_t id) {
    auto s = findSequence(id);
    if (!s || s->name.empty()) {
        throw InternalException("dropSequence: no such sequence");
    }
    sequenceNames_.erase(s->name);
    sequences_.erase(id);
}

void Catalog::createType(const std::string& name, LogicalType type) {
    if (types_.count(name)) {
        throw BinderException("Duplicated type name: " + name + ".");
    }
    types_.emplace(name, std::move(type));
}

void Catalog::dropType(std::string_view name) {
    auto it = types_.find(name);
    if (it == types_.end()) {
        throw BinderException("Type " + std::string(name) + " does not exist.");
    }
    types_.erase(it);
}

void Catalog::createMacro(MacroDefinition def) {
    if (macros_.count(def.name)) {
        throw BinderException("Macro " + def.name + " already exists.");
    }
    auto name = def.name;
    macros_[name] = std::make_shared<const MacroDefinition>(std::move(def));
}

void Catalog::dropMacro(std::string_view name) {
    auto it = macros_.find(name);
    if (it == macros_.end()) {
        throw BinderException("Macro " + std::string(name) + " does not exist.");
    }
    macros_.erase(it);
}

void Catalog::createIndex(IndexDefinition def) {
    if (!findTable(def.table)) {
        throw InternalException("createIndex: no such table");
    }
    if (findIndex(def.table, def.name)) {
        throw BinderException("Index " + def.name + " already exists in table " +
                              getTable(def.table).name + ".");
    }
    if (def.indexType == SORTED_INDEX_TYPE && (findSortedIndex(def.name) || findConstraint(def.name))) {
        throw BinderException("An index or constraint named " + def.name + " already exists.");
    }
    indexes_.push_back(std::make_shared<const IndexDefinition>(std::move(def)));
}

void Catalog::createConstraint(ConstraintDefinition def) {
    if (!findTable(def.table)) {
        throw InternalException("createConstraint: no such table");
    }
    if (findConstraint(def.name) || findSortedIndex(def.name)) {
        throw BinderException("An index or constraint named " + def.name + " already exists.");
    }
    constraints_.push_back(std::make_shared<const ConstraintDefinition>(std::move(def)));
}

void Catalog::dropConstraint(std::string_view name) {
    auto it = std::find_if(constraints_.begin(), constraints_.end(), [&](auto& c) { return namesEqual(c->name, name); });
    if (it == constraints_.end()) {
        throw BinderException("Constraint " + std::string(name) + " does not exist.");
    }
    constraints_.erase(it);
}

void Catalog::dropIndex(table_id_t table, std::string_view name) {
    auto it = std::find_if(indexes_.begin(), indexes_.end(),
        [&](auto& i) { return i->table == table && namesEqual(i->name, name); });
    if (it == indexes_.end()) {
        throw BinderException("Index " + std::string(name) + " does not exist.");
    }
    indexes_.erase(it);
}

// ---------------------------------------------------------------- serialization

namespace {

void writeProperty(BinaryWriter& w, const PropertyDefinition& p) {
    w.writeString(p.name);
    w.writeType(p.type);
    w.write(p.id);
    w.writeString(p.defaultExpression);
    w.writeValue(p.defaultValue);
    w.write<uint8_t>(p.serial);
}

PropertyDefinition readProperty(BinaryReader& r) {
    PropertyDefinition p;
    p.name = r.readString();
    p.type = r.readType();
    p.id = r.read<property_id_t>();
    p.defaultExpression = r.readString();
    p.defaultValue = r.readValue();
    p.serial = r.read<uint8_t>();
    return p;
}

void writeTemporal(BinaryWriter& w, const TemporalDefinition& t) {
    w.write(t.eventTime);
    w.write(t.validFrom);
    w.write(t.validTo);
    w.write<uint8_t>(t.withoutOverlaps);
    w.write<uint8_t>(t.enforceReferentialIntegrity);
    w.write<uint8_t>(t.systemVersioning);
    w.write<uint8_t>(t.historyRetention.has_value());
    if (t.historyRetention) {
        w.write(*t.historyRetention);
    }
}

TemporalDefinition readTemporal(BinaryReader& r) {
    TemporalDefinition t;
    t.eventTime = r.read<property_id_t>();
    t.validFrom = r.read<property_id_t>();
    t.validTo = r.read<property_id_t>();
    t.withoutOverlaps = r.read<uint8_t>();
    t.enforceReferentialIntegrity = r.read<uint8_t>();
    t.systemVersioning = r.read<uint8_t>();
    if (r.read<uint8_t>()) {
        t.historyRetention = r.read<IntervalSpec>();
    }
    return t;
}

} // namespace

void Catalog::serialize(BinaryWriter& w) const {
    w.write(CATALOG_FORMAT_VERSION);
    w.write(version_);
    w.write(nextTableId_);
    w.write(nextSequenceId_);
    w.write<uint64_t>(tables_.size());
    for (auto& [id, t] : tables_) {
        w.write<uint8_t>(static_cast<uint8_t>(t->type));
        w.write(t->id);
        w.writeString(t->name);
        w.writeString(t->comment);
        w.write<uint64_t>(t->properties.size());
        for (auto& p : t->properties) {
            writeProperty(w, p);
        }
        writeTemporal(w, t->temporal);
        w.write(t->primaryKey);
        if (t->primaryKey == COMPOSITE_PRIMARY_KEY) {
            w.write<uint64_t>(t->compositeKey.size());
            for (auto k : t->compositeKey) {
                w.write(k);
            }
        }
        w.write<uint64_t>(t->connections.size());
        for (auto& c : t->connections) {
            w.write(c);
        }
        w.write(t->srcMultiplicity);
        w.write(t->dstMultiplicity);
        w.write(t->nextPropertyId);
    }
    w.write<uint64_t>(sequences_.size());
    for (auto& [id, s] : sequences_) {
        w.writeString(s->name);
        w.write(s->id);
        w.write(s->startValue);
        w.write(s->increment);
        w.write(s->minValue);
        w.write(s->maxValue);
        w.write<uint8_t>(s->cycle);
    }
    w.write<uint64_t>(serialSequences_.size());
    for (auto& [key, seq] : serialSequences_) {
        w.write(key.first);
        w.write(key.second);
        w.write(seq);
    }
    w.write<uint64_t>(types_.size());
    for (auto& [name, type] : types_) {
        w.writeString(name);
        w.writeType(type);
    }
    w.write<uint64_t>(macros_.size());
    for (auto& [name, m] : macros_) {
        w.writeString(m->name);
        w.write<uint64_t>(m->parameters.size());
        for (auto& p : m->parameters) {
            w.writeString(p);
        }
        w.write<uint64_t>(m->defaultParameters.size());
        for (auto& [p, e] : m->defaultParameters) {
            w.writeString(p);
            w.writeString(e);
        }
        w.writeString(m->body);
    }
    w.write<uint64_t>(indexes_.size());
    for (auto& i : indexes_) {
        w.writeString(i->name);
        w.write(i->table);
        w.writeString(i->indexType);
        w.write<uint64_t>(i->properties.size());
        for (auto p : i->properties) {
            w.write(p);
        }
        w.writeString(i->options);
    }
    w.write<uint8_t>(defaultHistoryRetention_.has_value());
    if (defaultHistoryRetention_) {
        w.write(*defaultHistoryRetention_);
    }
    w.write<uint64_t>(constraints_.size());
    for (auto& c : constraints_) {
        w.writeString(c->name);
        w.write(c->table);
        w.write(c->kind);
        w.write<uint64_t>(c->properties.size());
        for (auto p : c->properties) {
            w.write(p);
        }
        w.writeString(c->expression);
        w.writeString(c->variable);
    }
}

Catalog Catalog::deserialize(BinaryReader& r) {
    auto format = r.read<uint32_t>();
    if (format < 1 || format > CATALOG_FORMAT_VERSION) {
        throw StorageException("Unsupported catalog format version.");
    }
    Catalog c;
    c.version_ = r.read<uint64_t>();
    c.nextTableId_ = r.read<table_id_t>();
    c.nextSequenceId_ = r.read<sequence_id_t>();
    auto numTables = r.read<uint64_t>();
    for (uint64_t i = 0; i < numTables; i++) {
        auto t = std::make_shared<TableEntry>();
        t->type = static_cast<TableType>(r.read<uint8_t>());
        t->id = r.read<table_id_t>();
        t->name = r.readString();
        t->comment = r.readString();
        auto numProps = r.read<uint64_t>();
        for (uint64_t k = 0; k < numProps; k++) {
            t->properties.push_back(readProperty(r));
        }
        t->temporal = readTemporal(r);
        t->primaryKey = r.read<property_id_t>();
        // Format 4 (CY-97): older catalogs never hold this value, so they read as they are.
        if (t->primaryKey == COMPOSITE_PRIMARY_KEY) {
            auto numKeys = r.read<uint64_t>();
            for (uint64_t k = 0; k < numKeys; k++) {
                t->compositeKey.push_back(r.read<property_id_t>());
            }
        }
        auto numConns = r.read<uint64_t>();
        for (uint64_t k = 0; k < numConns; k++) {
            t->connections.push_back(r.read<RelConnection>());
            c.connectionOwner_[t->connections.back().id] = t->id;
        }
        t->srcMultiplicity = r.read<Multiplicity>();
        t->dstMultiplicity = r.read<Multiplicity>();
        t->nextPropertyId = r.read<property_id_t>();
        c.tableNames_[t->name] = t->id;
        c.tables_[t->id] = std::move(t);
    }
    auto numSeqs = r.read<uint64_t>();
    for (uint64_t i = 0; i < numSeqs; i++) {
        auto s = std::make_shared<SequenceDefinition>();
        s->name = r.readString();
        s->id = r.read<sequence_id_t>();
        s->startValue = r.read<int64_t>();
        s->increment = r.read<int64_t>();
        s->minValue = r.read<int64_t>();
        s->maxValue = r.read<int64_t>();
        s->cycle = r.read<uint8_t>();
        if (!s->name.empty()) {
            c.sequenceNames_[s->name] = s->id;
        }
        c.sequences_[s->id] = std::move(s);
    }
    auto numSerial = r.read<uint64_t>();
    for (uint64_t i = 0; i < numSerial; i++) {
        auto table = r.read<table_id_t>();
        auto prop = r.read<property_id_t>();
        c.serialSequences_[{table, prop}] = r.read<sequence_id_t>();
    }
    auto numTypes = r.read<uint64_t>();
    for (uint64_t i = 0; i < numTypes; i++) {
        auto name = r.readString();
        c.types_.emplace(name, r.readType());
    }
    auto numMacros = r.read<uint64_t>();
    for (uint64_t i = 0; i < numMacros; i++) {
        auto m = std::make_shared<MacroDefinition>();
        m->name = r.readString();
        auto np = r.read<uint64_t>();
        for (uint64_t k = 0; k < np; k++) {
            m->parameters.push_back(r.readString());
        }
        auto nd = r.read<uint64_t>();
        for (uint64_t k = 0; k < nd; k++) {
            auto p = r.readString();
            auto e = r.readString();
            m->defaultParameters.emplace_back(std::move(p), std::move(e));
        }
        m->body = r.readString();
        auto name = m->name;
        c.macros_[name] = std::move(m);
    }
    auto numIndexes = r.read<uint64_t>();
    for (uint64_t i = 0; i < numIndexes; i++) {
        auto idx = std::make_shared<IndexDefinition>();
        idx->name = r.readString();
        idx->table = r.read<table_id_t>();
        idx->indexType = r.readString();
        auto np = r.read<uint64_t>();
        for (uint64_t k = 0; k < np; k++) {
            idx->properties.push_back(r.read<property_id_t>());
        }
        idx->options = r.readString();
        c.indexes_.push_back(std::move(idx));
    }
    if (format >= 2 && r.read<uint8_t>()) {
        c.defaultHistoryRetention_ = r.read<IntervalSpec>();
    }
    if (format >= 3) {
        auto numConstraints = r.read<uint64_t>();
        for (uint64_t i = 0; i < numConstraints; i++) {
            auto k = std::make_shared<ConstraintDefinition>();
            k->name = r.readString();
            k->table = r.read<table_id_t>();
            k->kind = r.read<ConstraintKind>();
            auto np = r.read<uint64_t>();
            for (uint64_t j = 0; j < np; j++) {
                k->properties.push_back(r.read<property_id_t>());
            }
            k->expression = r.readString();
            k->variable = r.readString();
            c.constraints_.push_back(std::move(k));
        }
    }
    return c;
}

} // namespace creekdb::catalog
