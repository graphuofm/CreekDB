#include <algorithm>
#include <cctype>
#include <charconv>

#include "binder/binder.h"
#include "expression/function_registry.h"
#include "expression/evaluator.h"
#include "creekdb/exception.h"
#include "storage/transaction.h"

namespace creekdb::binder {

// DEFAULT nextval('name') (spaces and case ignored): storage fills such columns on insert and on
// ALTER ADD from the sequence, so the binder must not evaluate it a second time.
static bool isNextvalDefault(const std::string& text) {
    std::string t;
    for (auto c : text) {
        if (!std::isspace(static_cast<unsigned char>(c))) {
            t += static_cast<char>(std::tolower(static_cast<unsigned char>(c)));
        }
    }
    if (t.rfind("nextval(", 0) != 0 || t.size() < 12 || t.back() != ')') {
        return false;
    }
    auto inner = t.substr(8, t.size() - 9);
    return inner.size() >= 2 && (inner.front() == '\'' || inner.front() == '"') && inner.back() == inner.front();
}

// The sequence a DEFAULT nextval('name') reads, lower-cased (names are case-insensitive); "" when it is
// not such a default.
static std::string nextvalSequence(const std::string& text) {
    if (!isNextvalDefault(text)) {
        return "";
    }
    std::string t;
    for (auto c : text) {
        if (!std::isspace(static_cast<unsigned char>(c))) {
            t += static_cast<char>(std::tolower(static_cast<unsigned char>(c)));
        }
    }
    return t.substr(9, t.size() - 11);
}

namespace {

std::string upper(std::string s) {
    std::transform(s.begin(), s.end(), s.begin(), [](unsigned char c) { return std::toupper(c); });
    return s;
}

int64_t parseInt(const std::string& text, const char* what) {
    int64_t v = 0;
    auto [ptr, ec] = std::from_chars(text.data(), text.data() + text.size(), v);
    if (ec != std::errc() || ptr != text.data() + text.size()) {
        throw BinderException(std::string("Invalid ") + what + ": " + text + ".");
    }
    return v;
}

} // namespace

LogicalType Binder::bindType(const parser::TypeName& t) const {
    using K = parser::TypeName::Kind;
    switch (t.kind) {
    case K::LIST: return LogicalType::list(bindType(t.children.at(0)));
    case K::ARRAY:
        if (t.arraySize <= 0) {
            throw BinderException("The number of elements in an array must be greater than 0. Given: " +
                                  std::to_string(t.arraySize) + ".");
        }
        return LogicalType::array(bindType(t.children.at(0)), static_cast<uint32_t>(t.arraySize));
    case K::MAP: return LogicalType::map(bindType(t.children.at(0)), bindType(t.children.at(1)));
    case K::STRUCT: {
        std::vector<StructField> fields;
        for (size_t i = 0; i < t.children.size(); i++) {
            for (size_t j = 0; j < i; j++) {
                if (catalog::Catalog::namesEqual(t.fieldNames[i], t.fieldNames[j])) {
                    throw BinderException("Duplicate field '" + t.fieldNames[i] + "' in STRUCT definition.");
                }
            }
            fields.emplace_back(t.fieldNames[i], bindType(t.children[i]));
        }
        return LogicalType::structOf(std::move(fields));
    }
    case K::UNION: {
        std::vector<StructField> members;
        for (size_t i = 0; i < t.children.size(); i++) {
            for (size_t j = 0; j < i; j++) {
                if (catalog::Catalog::namesEqual(t.fieldNames[i], t.fieldNames[j])) {
                    throw BinderException("Duplicate field '" + t.fieldNames[i] + "' in UNION definition.");
                }
            }
            members.emplace_back(t.fieldNames[i], bindType(t.children[i]));
        }
        return LogicalType::unionOf(std::move(members));
    }
    case K::NAMED: break;
    }
    // A user-defined type may shadow a built-in name (CREATE TYPE SMALLINT AS INT32).
    if (const auto* udt = catalog_.findType(t.name)) {
        return *udt;
    }
    auto n = upper(t.name);
    static const std::vector<std::pair<std::vector<std::string>, TypeID>> names = {
        {{"INT8", "TINYINT"}, TypeID::INT8},
        {{"INT16", "SMALLINT", "SHORT"}, TypeID::INT16},
        {{"INT32", "INT", "INTEGER"}, TypeID::INT32},
        {{"INT64", "BIGINT", "LONG", "SERIAL"}, TypeID::INT64},
        {{"UINT8", "UTINYINT"}, TypeID::UINT8},
        {{"UINT16", "USMALLINT"}, TypeID::UINT16},
        {{"UINT32", "UINTEGER"}, TypeID::UINT32},
        {{"UINT64", "UBIGINT"}, TypeID::UINT64},
        {{"FLOAT", "FLOAT4", "REAL"}, TypeID::FLOAT},
        {{"DOUBLE", "FLOAT8"}, TypeID::DOUBLE},
        {{"BOOL", "BOOLEAN"}, TypeID::BOOL},
        {{"STRING", "VARCHAR", "TEXT"}, TypeID::STRING},
        {{"BLOB", "BYTEA"}, TypeID::BLOB},
        {{"UUID"}, TypeID::UUID},
        {{"JSON"}, TypeID::JSON},
        {{"DATE"}, TypeID::DATE},
        {{"TIMESTAMP"}, TypeID::TIMESTAMP},
        {{"TIMESTAMP_SEC", "TIMESTAMP_S"}, TypeID::TIMESTAMP_SEC},
        {{"TIMESTAMP_MS"}, TypeID::TIMESTAMP_MS},
        {{"TIMESTAMP_NS"}, TypeID::TIMESTAMP_NS},
        {{"TIMESTAMP_TZ", "TIMESTAMPTZ"}, TypeID::TIMESTAMP_TZ},
        {{"INT128", "HUGEINT"}, TypeID::INT128},
        {{"UINT128", "UHUGEINT"}, TypeID::UINT128},
        {{"INTERVAL", "DURATION"}, TypeID::INTERVAL},
    };
    for (const auto& [aliases, id] : names) {
        if (std::find(aliases.begin(), aliases.end(), n) != aliases.end()) {
            return LogicalType(id);
        }
    }
    if (n == "DECIMAL" || n == "NUMERIC") {
        if (t.params.empty()) {
            return LogicalType::decimal(18, 3);
        }
        // Checked before the narrowing cast: DECIMAL(257, 0) is not DECIMAL(1, 0).
        const int64_t precision = t.params.at(0);
        const int64_t scale = t.params.size() > 1 ? t.params[1] : 0;
        if (precision < 1 || precision > 38 || scale < 0 || scale > precision) {
            throw BinderException("DECIMAL(" + std::to_string(precision) + ", " + std::to_string(scale) +
                                  ") is not a valid decimal type: precision 1 to 38, scale 0 to the precision.");
        }
        return LogicalType::decimal(static_cast<uint8_t>(precision), static_cast<uint8_t>(scale));
    }
    if (n == "PERIOD") { // PERIOD, PERIOD(TIMESTAMP), PERIOD(DATE), PERIOD(INT64) (TT-01)
        if (t.children.empty()) {
            return LogicalType(TypeID::PERIOD);
        }
        const auto point = bindType(t.children.at(0));
        if (point.id() != TypeID::TIMESTAMP && point.id() != TypeID::DATE && point.id() != TypeID::INT64) {
            throw BinderException("PERIOD bounds must be TIMESTAMP, DATE or INT64, not " + point.toString() + ".");
        }
        return LogicalType::period(point.id());
    }
    throw BinderException("Cannot parse dataType: " + t.name);
}

catalog::PropertyDefinition Binder::bindColumn(const parser::ColumnDefinition& c) {
    catalog::PropertyDefinition def(c.name, bindType(c.type));
    def.serial = c.type.kind == parser::TypeName::Kind::NAMED && upper(c.type.name) == "SERIAL";
    if (c.defaultValue) {
        def.defaultExpression = std::string(statement_->sourceOf(*c.defaultValue));
        Scope empty;
        auto e = bindExpr(*c.defaultValue, empty);
        auto typed = expr::castIfNeeded(e, def.type);
        if (typed->isConstant()) {
            // A constant default that cannot become the column's type fails here, not on insert.
            try {
                EvalContext ctx;
                def.defaultValue = evaluateConstant(*typed, ctx);
            } catch (const Exception& error) {
                throw BinderException("Default value " + def.defaultExpression + " of column " + c.name +
                                      " is not a valid " + def.type.toString() + ": " + error.what());
            }
        } else {
            auto folded = foldConstants(typed);
            if (folded->kind == ExprKind::LITERAL) {
                def.defaultValue = folded->value;
            }
        }
    }
    return def;
}

std::shared_ptr<BoundStatement> Binder::bindCreateNodeTable(const parser::CreateNodeTableStatement& s) {
    if (s.asQuery) {
        auto bound = std::make_shared<BoundCreateTableAs>();
        if (catalog_.findTable(s.tableName)) {
            if (!s.ifNotExists) {
                throw BinderException(s.tableName + " already exists in catalog.");
            }
            bound->exists = true;
            bound->nodeDef.name = s.tableName;
            return bound;
        }
        auto saved = statement_;
        bound->query = bindQuery(*s.asQuery);
        statement_ = saved;
        bound->node = true;
        bound->nodeDef.name = s.tableName;
        for (size_t i = 0; i < bound->query->outputNames.size(); i++) {
            auto type = bound->query->outputTypes[i];
            if (type.id() == TypeID::NODE || type.id() == TypeID::REL || type.id() == TypeID::PATH) {
                throw BinderException("Cannot store column " + bound->query->outputNames[i] + " of type " +
                                      type.toString() + " in a table.");
            }
            bound->nodeDef.properties.emplace_back(bound->query->outputNames[i], type);
        }
        if (bound->nodeDef.properties.empty()) {
            throw BinderException("CREATE NODE TABLE ... AS needs a query that returns columns.");
        }
        bound->nodeDef.primaryKey = bound->nodeDef.properties[0].name;
        return bound;
    }
    catalog::NodeTableDefinition def;
    def.name = s.tableName;
    for (const auto& c : s.columns) {
        def.properties.push_back(bindColumn(c));
    }
    def.primaryKey = s.primaryKey;
    def.compositeKey = s.compositeKey;
    if (!s.compositeKey.empty() && s.temporal.withoutOverlaps) {
        throw BinderException("WITHOUT OVERLAPS needs a primary key of one column.");
    }
    def.eventTimeColumn = s.temporal.eventTimeColumn;
    def.validFromColumn = s.temporal.validFromColumn;
    def.validToColumn = s.temporal.validToColumn;
    def.temporal.withoutOverlaps = s.temporal.withoutOverlaps;
    def.temporal.systemVersioning = s.temporal.systemVersioning;
    if (s.temporal.historyRetention) {
        def.temporal.historyRetention = bindRetention(*s.temporal.historyRetention); // TD-09
    }
    auto bound = std::make_shared<BoundDdl>();
    bound->description = "CREATE NODE TABLE " + s.tableName;
    bool ifNotExists = s.ifNotExists;
    if (catalog_.findTable(s.tableName)) {
        if (!ifNotExists) {
            throw BinderException(s.tableName + " already exists in catalog.");
        }
        auto name = s.tableName;
        bound->apply = [name](storage::Transaction&) { return "Table " + name + " already exists."; };
        return bound;
    }
    // CN-01..CN-03: NOT NULL, UNIQUE, CHECK of the columns and elements.
    auto constraints = bindTableConstraints(s.tableName, false, def.properties, s.columns, s.constraints,
        s.compositeKey.empty() ? std::vector<std::string>{s.primaryKey} : s.compositeKey);
    bound->apply = [def, constraints](storage::Transaction& t) {
        auto id = t.createNodeTable(def);
        if (constraints) {
            constraints(t, id);
        }
        return "Table " + def.name + " has been created.";
    };
    return bound;
}

std::shared_ptr<BoundStatement> Binder::bindCreateRelTable(const parser::CreateRelTableStatement& s) {
    // WITH (storage_direction = ...): checked; both directions are always stored (SPEC_DECISIONS S17).
    for (const auto& o : s.options) {
        if (catalog::Catalog::namesEqual(o.name, "storage_direction")) {
            Scope none;
            auto v = constantValue(*o.value, none, "storage_direction");
            auto text = upper(v.toString());
            if (text != "FWD" && text != "BWD" && text != "BOTH") {
                throw RuntimeException("Cannot parse " + v.toString() + " as storage_direction.");
            }
        }
    }
    std::shared_ptr<BoundCreateTableAs> as;
    if (s.asQuery) {
        as = std::make_shared<BoundCreateTableAs>();
        if (catalog_.findTable(s.tableName)) {
            if (!s.ifNotExists) {
                throw BinderException(s.tableName + " already exists in catalog.");
            }
            as->exists = true;
            as->node = false;
            as->relDef.name = s.tableName;
            return as;
        }
        auto saved = statement_;
        as->query = bindQuery(*s.asQuery);
        statement_ = saved;
        if (as->query->outputNames.size() < 2) {
            throw BinderException("CREATE REL TABLE ... AS needs a query returning the FROM and TO keys first.");
        }
    }
    catalog::RelTableDefinition def;
    def.name = s.tableName;
    for (const auto& c : s.columns) {
        def.properties.push_back(bindColumn(c));
    }
    for (const auto& c : s.connections) {
        for (const auto* name : {&c.from, &c.to}) {
            const auto* t = catalog_.findTable(*name);
            if (!t) {
                throw BinderException("Table " + *name + " does not exist.");
            }
            if (!t->isNode()) {
                throw BinderException(*name + " is not a node table.");
            }
        }
        def.fromTo.emplace_back(c.from, c.to);
    }
    const auto& m = s.multiplicity; // upper case as written; "" = MANY_MANY
    if (m == "MANY_ONE") {
        def.dstMultiplicity = catalog::Multiplicity::ONE;
    } else if (m == "ONE_MANY") {
        def.srcMultiplicity = catalog::Multiplicity::ONE;
    } else if (m == "ONE_ONE") {
        def.srcMultiplicity = catalog::Multiplicity::ONE;
        def.dstMultiplicity = catalog::Multiplicity::ONE;
    } else if (!m.empty() && m != "MANY_MANY") {
        throw BinderException("Cannot bind " + m + " as relationship multiplicity.");
    }
    def.eventTimeColumn = s.temporal.eventTimeColumn;
    def.validFromColumn = s.temporal.validFromColumn;
    def.validToColumn = s.temporal.validToColumn;
    def.temporal.systemVersioning = s.temporal.systemVersioning;
    if (s.temporal.historyRetention) {
        def.temporal.historyRetention = bindRetention(*s.temporal.historyRetention); // TD-09
    }
    // tstorage hook (TD-05): WITH (temporal_integrity = true) checks a rel's valid time against its
    // end nodes on write.
    for (const auto& o : s.options) {
        if (upper(o.name) == "TEMPORAL_INTEGRITY") {
            Scope empty;
            auto v = constantValue(*o.value, empty, "TEMPORAL_INTEGRITY");
            if (v.isNull() || v.type().id() != TypeID::BOOL) {
                throw BinderException("TEMPORAL_INTEGRITY must be true or false.");
            }
            def.temporal.enforceReferentialIntegrity = v.get<uint8_t>() != 0;
            if (def.temporal.enforceReferentialIntegrity && s.temporal.validFromColumn.empty()) {
                throw BinderException("TEMPORAL_INTEGRITY needs VALID TIME on " + s.tableName + ".");
            }
        }
    }
    if (as) {
        if (!s.constraints.empty() || std::any_of(s.columns.begin(), s.columns.end(), [](const parser::ColumnDefinition& c) {
                return c.notNull || c.unique || c.check;
            })) {
            throw BinderException("CREATE REL TABLE ... AS takes no constraints: add them with CREATE CONSTRAINT.");
        }
        // FROM key and TO key first, of as many columns as they have (CY-97).
        size_t keyColumns = 2;
        if (s.connections.size() == 1) {
            keyColumns = catalog_.getTable(s.connections[0].from).keyColumns().size() + catalog_.getTable(s.connections[0].to).keyColumns().size();
        }
        if (as->query->outputNames.size() < keyColumns) {
            throw BinderException("CREATE REL TABLE ... AS needs a query returning the FROM and TO keys first.");
        }
        for (size_t i = keyColumns; i < as->query->outputNames.size(); i++) {
            def.properties.emplace_back(as->query->outputNames[i], as->query->outputTypes[i]);
        }
        as->node = false;
        as->relDef = def;
        return as;
    }
    auto bound = std::make_shared<BoundDdl>();
    bound->description = "CREATE REL TABLE " + s.tableName;
    if (catalog_.findTable(s.tableName)) {
        if (!s.ifNotExists) {
            throw BinderException(s.tableName + " already exists in catalog.");
        }
        auto name = s.tableName;
        bound->apply = [name](storage::Transaction&) { return "Table " + name + " already exists."; };
        return bound;
    }
    // CN-02, CN-03: NOT NULL and CHECK of the columns and elements.
    auto constraints = bindTableConstraints(s.tableName, true, def.properties, s.columns, s.constraints, {});
    bound->apply = [def, constraints](storage::Transaction& t) {
        auto id = t.createRelTable(def);
        if (constraints) {
            constraints(t, id);
        }
        return "Table " + def.name + " has been created.";
    };
    return bound;
}

std::shared_ptr<BoundStatement> Binder::bindDrop(const parser::DropStatement& s) {
    auto bound = std::make_shared<BoundDdl>();
    auto name = s.name;
    auto missing = [&](const std::string& what) {
        if (!s.ifExists) {
            throw BinderException(what + " " + name + " does not exist.");
        }
        bound->apply = [what, name](storage::Transaction&) {
            return what + " " + name + " does not exist.";
        };
        return bound;
    };
    switch (s.dropKind) {
    case parser::DropKind::INDEX:
    case parser::DropKind::CONSTRAINT: return bindDropIndexOrConstraint(s);
    case parser::DropKind::TABLE: {
        const auto* t = catalog_.findTable(name);
        if (!t) {
            return missing("Table");
        }
        auto id = t->id;
        auto tname = t->name;
        bound->description = "DROP TABLE " + tname;
        bound->apply = [id, tname](storage::Transaction& txn) {
            txn.dropTable(id);
            return "Table " + tname + " has been dropped.";
        };
        return bound;
    }
    case parser::DropKind::SEQUENCE: {
        const auto* q = catalog_.findSequence(name);
        if (!q) {
            return missing("Sequence");
        }
        // Review M2: a column's DEFAULT nextval('s') would fail at the next insert.
        for (const auto* t : catalog_.tables()) {
            for (const auto& p : t->properties) {
                if (catalog::Catalog::namesEqual(nextvalSequence(p.defaultExpression), q->name)) {
                    throw BinderException("Cannot drop sequence " + q->name + ": " + t->name + "." + p.name +
                                          " has DEFAULT " + p.defaultExpression + ".");
                }
            }
        }
        auto id = q->id;
        bound->apply = [id, name](storage::Transaction& txn) {
            txn.catalogForWrite().dropSequence(id);
            return "Sequence " + name + " has been dropped.";
        };
        return bound;
    }
    case parser::DropKind::MACRO: {
        if (!catalog_.findMacro(name)) {
            return missing("Macro");
        }
        bound->apply = [name](storage::Transaction& txn) {
            txn.catalogForWrite().dropMacro(name);
            return "Macro " + name + " has been dropped.";
        };
        return bound;
    }
    case parser::DropKind::TYPE: {
        if (!catalog_.findType(name)) {
            return missing("Type");
        }
        bound->apply = [name](storage::Transaction& txn) {
            txn.catalogForWrite().dropType(name);
            return "Type " + name + " has been dropped.";
        };
        return bound;
    }
    }
    throw InternalException("unknown DROP");
}

std::shared_ptr<BoundStatement> Binder::bindAlter(const parser::AlterTableStatement& s) {
    const auto& table = catalog_.getTable(s.tableName);
    auto id = table.id;
    auto tname = table.name;
    auto bound = std::make_shared<BoundDdl>();
    bound->description = "ALTER TABLE " + tname;
    using A = parser::AlterAction;
    switch (s.action) {
    case A::ADD_COLUMN: {
        if (table.findProperty(s.column.name)) {
            if (s.ifNotExists) {
                bound->apply = [](storage::Transaction&) { return std::string("Property already exists."); };
                return bound;
            }
            throw BinderException(tname + " table already has property " + s.column.name + ".");
        }
        if (s.column.notNull || s.column.unique || s.column.check) {
            throw BinderException("ALTER TABLE ... ADD takes no constraints: add them with CREATE CONSTRAINT.");
        }
        auto def = bindColumn(s.column);
        if (!def.defaultExpression.empty() && def.defaultValue.isNull() &&
            !isNextvalDefault(def.defaultExpression)) {
            // A non-constant default is evaluated for every existing row after the column exists
            // (storage fills DEFAULT nextval('s') itself, TR-18).
            if (table.isRel()) {
                throw BinderException("Cannot set a non-constant default value when adding columns on REL tables.");
            }
            bound->fillDefault = bindDefault(def);
            bound->fillTable = id;
            bound->fillProperty = def.name;
        }
        bound->apply = [id, tname, def](storage::Transaction& t) {
            t.addProperty(id, def);
            return "Table " + tname + " altered.";
        };
        return bound;
    }
    case A::DROP_COLUMN: {
        const auto* p = table.findProperty(s.name);
        if (!p) {
            if (s.ifExists) {
                bound->apply = [](storage::Transaction&) { return std::string("Property does not exist."); };
                return bound;
            }
            throw BinderException(tname + " table does not have property " + s.name + ".");
        }
        if (table.isPrimaryKeyColumn(p->id)) {
            throw BinderException("Cannot drop primary key of a node table.");
        }
        auto pid = p->id;
        bound->apply = [id, tname, pid](storage::Transaction& t) {
            t.dropProperty(id, pid);
            return "Table " + tname + " altered.";
        };
        return bound;
    }
    case A::RENAME_TABLE: {
        auto newName = s.newName;
        bound->apply = [id, newName](storage::Transaction& t) {
            t.catalogForWrite().renameTable(id, newName);
            return std::string("Table renamed.");
        };
        return bound;
    }
    case A::RENAME_COLUMN: {
        const auto& p = table.getProperty(s.name);
        auto pid = p.id;
        auto newName = s.newName;
        bound->apply = [id, pid, newName](storage::Transaction& t) {
            t.catalogForWrite().renameProperty(id, pid, newName);
            return std::string("Property renamed.");
        };
        return bound;
    }
    case A::ADD_CONNECTION:
    case A::DROP_CONNECTION: {
        if (!table.isRel()) {
            throw BinderException(tname + " is not a rel table.");
        }
        auto src = catalog_.getTable(s.connection.from).id;
        auto dst = catalog_.getTable(s.connection.to).id;
        bool exists = table.findConnection(src, dst) != nullptr;
        bool add = s.action == A::ADD_CONNECTION;
        if (add && exists) {
            if (s.ifNotExists) {
                bound->apply = [](storage::Transaction&) { return std::string("Connection already exists."); };
                return bound;
            }
            throw BinderException(tname + " already has a connection from " + s.connection.from +
                                  " to " + s.connection.to + ".");
        }
        if (!add && !exists) {
            if (s.ifExists) {
                bound->apply = [](storage::Transaction&) { return std::string("Connection does not exist."); };
                return bound;
            }
            throw BinderException(tname + " has no connection from " + s.connection.from + " to " +
                                  s.connection.to + ".");
        }
        bound->apply = [id, tname, src, dst, add](storage::Transaction& t) {
            if (add) {
                t.addConnection(id, src, dst);
            } else {
                t.dropConnection(id, src, dst);
            }
            return "Table " + tname + " altered.";
        };
        return bound;
    }
    default:
        return bindTemporalAlter(s, table); // tstorage hook (TD-06..TD-09)
    }
}

std::shared_ptr<BoundStatement> Binder::bindCreateSequence(const parser::CreateSequenceStatement& s) {
    auto bound = std::make_shared<BoundDdl>();
    if (catalog_.findSequence(s.name)) {
        if (!s.ifNotExists) {
            throw BinderException(s.name + " already exists in catalog.");
        }
        auto name = s.name;
        bound->apply = [name](storage::Transaction&) { return "Sequence " + name + " already exists."; };
        return bound;
    }
    catalog::SequenceDefinition def;
    def.name = s.name;
    if (!s.incrementBy.empty()) {
        def.increment = parseInt(s.incrementBy, "INCREMENT");
        if (def.increment == 0) {
            throw BinderException("INCREMENT must be non-zero.");
        }
    }
    if (def.increment < 0) {
        def.minValue = INT64_MIN;
        def.maxValue = -1;
    }
    if (!s.minValue.empty()) {
        def.minValue = parseInt(s.minValue, "MINVALUE");
    }
    if (!s.maxValue.empty()) {
        def.maxValue = parseInt(s.maxValue, "MAXVALUE");
    }
    def.startValue = s.startWith.empty() ? (def.increment > 0 ? def.minValue : def.maxValue)
                                         : parseInt(s.startWith, "START");
    if (def.minValue > def.maxValue) {
        throw BinderException("SEQUENCE MINVALUE should be less than or equal to MAXVALUE.");
    }
    if (def.startValue < def.minValue || def.startValue > def.maxValue) {
        throw BinderException("SEQUENCE START value should be between MINVALUE and MAXVALUE.");
    }
    def.cycle = s.cycle;
    bound->description = "CREATE SEQUENCE " + s.name;
    bound->apply = [def](storage::Transaction& t) {
        t.catalogForWrite().createSequence(def);
        return "Sequence " + def.name + " has been created.";
    };
    return bound;
}

std::shared_ptr<BoundStatement> Binder::bindCreateMacro(const parser::CreateMacroStatement& s) {
    if (catalog_.findMacro(s.name)) {
        throw BinderException("Macro " + s.name + " already exists.");
    }
    // Review M1: macros are looked up before functions, so one named count would break every count(*).
    if (FunctionRegistry::instance().hasScalar(s.name) || FunctionRegistry::instance().hasAggregate(s.name)) {
        throw BinderException("Cannot create macro " + s.name + ": a built-in function has this name.");
    }
    catalog::MacroDefinition def;
    def.name = s.name;
    for (const auto& p : s.params) {
        if (p.defaultValue) {
            def.defaultParameters.emplace_back(p.name, std::string(statement_->sourceOf(*p.defaultValue)));
        } else {
            def.parameters.push_back(p.name);
        }
    }
    def.body = std::string(statement_->sourceOf(*s.body));
    auto bound = std::make_shared<BoundDdl>();
    bound->description = "CREATE MACRO " + s.name;
    bound->apply = [def](storage::Transaction& t) {
        t.catalogForWrite().createMacro(def);
        return "Macro: " + def.name + " has been created.";
    };
    return bound;
}

} // namespace creekdb::binder
