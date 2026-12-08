#include "main/export_database.h"

#include "binder/binder.h"

#include "creekdb/exception.h"
#include "storage/transaction.h"

namespace creekdb::main {

namespace {

std::string quoted(const std::string& name) {
    std::string out = "`";
    for (char c : name) {
        out += c;
        if (c == '`') {
            out += '`';
        }
    }
    return out + "`";
}

// The key column names of a node table, each after `var.` when it is given.
std::string keyColumnNames(const catalog::TableEntry& t, const std::string& var = "") {
    std::string out;
    for (auto column : t.keyColumns()) {
        out += (out.empty() ? "" : ", ") + (var.empty() ? "" : var + ".") + quoted(t.findProperty(column)->name);
    }
    return out;
}

std::string stringLiteral(const std::string& s) {
    std::string out = "'";
    for (char c : s) {
        if (c == '\'' || c == '\\') {
            out += '\\';
        }
        out += c;
    }
    return out + "'";
}

std::string optionsText(const std::vector<std::pair<std::string, Value>>& options, std::string prefix = "") {
    std::string text = std::move(prefix);
    for (const auto& [name, value] : options) {
        text += (text.empty() ? "" : ", ") + name + "=" +
                (value.type().id() == TypeID::STRING ? stringLiteral(value.str()) : value.toString());
    }
    return text.empty() ? "" : " (" + text + ")";
}

std::string columnDefinition(const catalog::PropertyDefinition& p) {
    std::string s = quoted(p.name) + " " + (p.serial ? std::string("SERIAL") : p.type.toString());
    if (!p.defaultExpression.empty()) {
        s += " DEFAULT " + p.defaultExpression;
    }
    return s;
}

// EVENT TIME (ts), VALID TIME (vf, vt) inside the parentheses of CREATE TABLE.
std::string temporalColumns(const catalog::TableEntry& t) {
    std::string s;
    const auto& d = t.temporal;
    if (d.hasEventTime()) {
        s += ", EVENT TIME (" + quoted(t.findProperty(d.eventTime)->name) + ")";
    }
    if (d.hasValidTime()) {
        s += ", VALID TIME (" + quoted(t.findProperty(d.validFrom)->name) + ", " +
             quoted(t.findProperty(d.validTo)->name) + ")";
    }
    return s;
}

std::string systemVersioning(const catalog::TableEntry& t) {
    if (!t.temporal.systemVersioning) {
        return "";
    }
    std::string s = " WITH SYSTEM VERSIONING";
    if (t.temporal.historyRetention) {
        const auto& r = *t.temporal.historyRetention;
        s += " HISTORY RETENTION INTERVAL('" + std::to_string(r.months) + " months " + std::to_string(r.days) +
             " days " + std::to_string(r.micros) + " microseconds')";
    }
    return s;
}

// Reads every version of a table with valid time (a plain MATCH reads them all, too, when no
// qualifier is in force; the qualifier says so explicitly).
std::string versionsClause(const catalog::TableEntry& t) {
    return t.temporal.hasValidTime() ? " FOR ALL VERSIONS" : "";
}

// TEMPORAL='plain' (TD-13): a name for a new column of `t`.
std::string freeColumnName(const catalog::TableEntry& t, std::string name) {
    while (t.findProperty(name)) {
        name += "_";
    }
    return name;
}

// What identifies a row of a WITHOUT OVERLAPS table: key and start of its version.
std::string versionKeyOf(const catalog::TableEntry& t, const std::string& var) {
    return "concat(CAST(" + var + "." + quoted(t.primaryKeyProperty().name) + " AS STRING), '@', coalesce(CAST(" + var +
           "." + quoted(t.findProperty(t.temporal.validFrom)->name) + " AS STRING), ''))";
}

// Column definitions, column list and RETURN items of the transaction period as plain columns.
struct PlainTxColumns {
    std::string definitions, columns, returned;
};

PlainTxColumns plainTxColumns(const catalog::TableEntry& t, const std::string& var) {
    PlainTxColumns out;
    if (!t.temporal.systemVersioning) {
        return out;
    }
    const auto from = freeColumnName(t, "tx_from");
    const auto to = freeColumnName(t, "tx_to");
    out.definitions = quoted(from) + " TIMESTAMP, " + quoted(to) + " TIMESTAMP";
    out.columns = quoted(from) + ", " + quoted(to);
    out.returned = "TX_FROM(" + var + ") AS " + quoted(from) + ", TX_TO(" + var + ") AS " + quoted(to);
    return out;
}

} // namespace

ExportPlan planExport(const storage::Transaction& txn, const std::string& directory,
    const std::string& extension, const std::vector<std::pair<std::string, Value>>& options,
    const std::vector<std::pair<std::string, Value>>& writeOptions, bool plainTemporal) {
    const auto& catalog = txn.catalog();
    ExportPlan plan;
    auto& schema = plan.schemaScript;
    // Internal sequences of SERIAL columns come with their tables; their positions after the data.
    std::vector<const catalog::SequenceDefinition*> serial;
    auto isSerial = [&](const catalog::SequenceDefinition* q) {
        for (const auto* t : catalog.tables()) {
            for (const auto& p : t->properties) {
                if (p.serial && catalog.serialSequence(t->id, p.id) == q->id) {
                    return true;
                }
            }
        }
        return false;
    };
    auto current = [&](const catalog::SequenceDefinition* q, std::string& out) {
        try {
            out = "CALL _SET_SEQUENCE_VALUE(" + stringLiteral(q->name) + ", " +
                  std::to_string(txn.currentValue(q->id)) + ");\n";
        } catch (const RuntimeException&) {
            // Not used yet: nothing to restore.
        }
    };
    for (const auto* q : catalog.sequences()) {
        if (isSerial(q)) {
            serial.push_back(q);
            continue;
        }
        std::string restore;
        current(q, restore);
        int64_t start = q->startValue;
        if (plainTemporal && !restore.empty()) {
            // TD-13: the reference cannot set a position: start at the next value instead.
            const int64_t next = txn.currentValue(q->id) + q->increment;
            start = next >= q->minValue && next <= q->maxValue ? next : start;
            restore.clear();
        }
        schema += "CREATE SEQUENCE " + quoted(q->name) + " START " + std::to_string(start) +
                  " INCREMENT " + std::to_string(q->increment) + " MINVALUE " + std::to_string(q->minValue) +
                  " MAXVALUE " + std::to_string(q->maxValue) + (q->cycle ? " CYCLE" : " NO CYCLE") + ";\n";
        schema += restore;
    }
    for (const auto& [name, type] : catalog.types()) {
        schema += "CREATE TYPE " + quoted(name) + " AS " + type.toString() + ";\n";
    }
    for (const auto* t : catalog.nodeTables()) {
        schema += "CREATE NODE TABLE " + quoted(t->name) + " (";
        for (const auto& p : t->properties) {
            schema += columnDefinition(p) + ", ";
        }
        if (plainTemporal) {
            auto tx = plainTxColumns(*t, "a");
            if (!tx.definitions.empty()) {
                schema += tx.definitions + ", ";
            }
            if (t->temporal.withoutOverlaps) {
                const auto key = freeColumnName(*t, "version_key");
                schema += quoted(key) + " STRING, PRIMARY KEY(" + quoted(key) + "));\n";
            } else {
                schema += "PRIMARY KEY(" + keyColumnNames(*t) + "));\n";
            }
            continue;
        }
        schema += "PRIMARY KEY(" + keyColumnNames(*t) + ")";
        if (t->temporal.withoutOverlaps) {
            schema += " WITHOUT OVERLAPS";
        }
        schema += temporalColumns(*t) + ")" + systemVersioning(*t) + ";\n";
    }
    for (const auto* t : catalog.relTables()) {
        schema += "CREATE REL TABLE " + quoted(t->name) + " (";
        bool first = true;
        for (const auto& c : t->connections) {
            schema += std::string(first ? "" : ", ") + "FROM " + quoted(catalog.getTable(c.src).name) + " TO " +
                      quoted(catalog.getTable(c.dst).name);
            first = false;
        }
        for (const auto& p : t->properties) {
            schema += ", " + columnDefinition(p);
        }
        if (plainTemporal) {
            auto tx = plainTxColumns(*t, "r");
            if (!tx.definitions.empty()) {
                schema += ", " + tx.definitions;
            }
            schema += ", " + t->multiplicityString() + ");\n";
            continue;
        }
        schema += ", " + t->multiplicityString() + temporalColumns(*t) + ")" + systemVersioning(*t) + ";\n";
    }
    for (const auto* t : catalog.tables()) {
        if (!t->comment.empty()) {
            schema += "COMMENT ON TABLE " + quoted(t->name) + " IS " + stringLiteral(t->comment) + ";\n";
        }
    }
    for (const auto* m : catalog.macros()) {
        schema += "CREATE MACRO " + quoted(m->name) + "(";
        bool first = true;
        for (const auto& p : m->parameters) {
            schema += (first ? "" : ", ") + p;
            first = false;
        }
        for (const auto& [p, d] : m->defaultParameters) {
            schema += (first ? "" : ", ") + p + " := " + d;
            first = false;
        }
        schema += ") AS " + m->body + ";\n";
    }
    // Data files.
    auto toText = optionsText([&] {
        auto all = options;
        all.insert(all.end(), writeOptions.begin(), writeOptions.end());
        return all;
    }());
    for (const auto* t : catalog.nodeTables()) {
        std::string columns, returned;
        for (const auto& p : t->properties) {
            columns += (columns.empty() ? "" : ", ") + quoted(p.name);
            returned += (returned.empty() ? "" : ", ") + ("a." + quoted(p.name));
        }
        if (plainTemporal) {
            auto tx = plainTxColumns(*t, "a");
            if (!tx.columns.empty()) {
                columns += ", " + tx.columns;
                returned += ", " + tx.returned;
            }
            if (t->temporal.withoutOverlaps) {
                const auto key = freeColumnName(*t, "version_key");
                columns += ", " + quoted(key);
                returned += ", " + versionKeyOf(*t, "a") + " AS " + quoted(key);
            }
        }
        const auto file = t->name + "." + extension;
        plan.copyStatements.push_back("COPY (MATCH (a:" + quoted(t->name) + ")" + versionsClause(*t) + " RETURN " + returned +
                                      ") TO " + stringLiteral(directory + "/" + file) + toText + ";");
        plan.copyScript += "COPY " + quoted(t->name) + " (" + columns + ") FROM " + stringLiteral(file) +
                           optionsText(options) + ";\n";
    }
    for (const auto* t : catalog.relTables()) {
        for (const auto& c : t->connections) {
            const auto& src = catalog.getTable(c.src);
            const auto& dst = catalog.getTable(c.dst);
            // TD-13: rels of a WITHOUT OVERLAPS table end at the row they are stored on.
            auto endOf = [&](const catalog::TableEntry& end, const std::string& var, const char* alias) {
                return plainTemporal && end.temporal.withoutOverlaps
                           ? versionKeyOf(end, var) + " AS " + alias
                           : keyColumnNames(end, var);
            };
            std::string columns, returned = endOf(src, "a", "_from") + ", " + endOf(dst, "b", "_to");
            for (const auto& p : t->properties) {
                columns += (columns.empty() ? "" : ", ") + quoted(p.name);
                returned += ", r." + quoted(p.name);
            }
            if (plainTemporal) {
                auto tx = plainTxColumns(*t, "r");
                if (!tx.columns.empty()) {
                    columns += (columns.empty() ? "" : ", ") + tx.columns;
                    returned += ", " + tx.returned;
                }
            }
            const auto file = t->name + "_" + src.name + "_" + dst.name + "." + extension;
            // Every version of a rel and of its ends, whatever valid time the session has set.
            const bool anyVersions = t->temporal.hasValidTime() || src.temporal.hasValidTime() || dst.temporal.hasValidTime();
            plan.copyStatements.push_back("COPY (MATCH (a:" + quoted(src.name) + ")-[r:" + quoted(t->name) + "]->(b:" +
                                          quoted(dst.name) + ")" + (anyVersions ? " FOR ALL VERSIONS" : "") + " RETURN " + returned + ") TO " +
                                          stringLiteral(directory + "/" + file) + toText + ";");
            plan.copyScript += "COPY " + quoted(t->name) + " (" + columns + ") FROM " + stringLiteral(file) +
                               optionsText(options, "from=" + stringLiteral(src.name) + ", to=" +
                                                        stringLiteral(dst.name)) +
                               ";\n";
        }
    }
    for (const auto* q : serial) {
        std::string restore;
        current(q, restore);
        plan.copyScript += plainTemporal ? "" : restore;
    }
    for (const auto* ix : catalog.indexes()) {
        if (ix->indexType == catalog::SORTED_INDEX_TYPE) {
            plan.indexScript += binder::indexStatement(catalog, *ix) + ";\n"; // W13: current names
        } else if (!ix->options.empty()) {
            plan.indexScript += ix->options + ";\n";
        }
    }
    // CN-01..CN-03: after the data, which they then check.
    for (const auto* c : catalog.constraints()) {
        plan.indexScript += binder::constraintStatement(catalog, *c) + ";\n";
    }
    return plan;
}

} // namespace creekdb::main
