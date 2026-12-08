// Temporal DDL (guide/10 TD-06..TD-09, guide/07 CY-T4; owner: tstorage): ALTER TABLE ADD / DROP EVENT
// TIME, VALID TIME, SYSTEM VERSIONING, SET HISTORY RETENTION, and the HISTORY RETENTION value.
#include <algorithm>
#include <cctype>
#include <map>

#include "binder/binder.h"
#include "expression/evaluator.h"
#include "expression/expr.h"
#include "creekdb/exception.h"
#include "processor/operator/file_scan.h"
#include "storage/file_reader.h"
#include "storage/transaction.h"

namespace creekdb::binder {

catalog::IntervalSpec Binder::bindRetention(const parser::Expr& e) {
    Scope empty;
    const Value v = constantValue(e, empty, "HISTORY RETENTION");
    if (v.isNull()) {
        throw BinderException("HISTORY RETENTION must not be NULL.");
    }
    EvalContext ctx;
    auto interval = evaluateConstant(*expr::cast(expr::literal(v), LogicalType(TypeID::INTERVAL)), ctx);
    catalog::IntervalSpec spec;
    spec.months = interval.children()[0].get<int32_t>();
    spec.days = interval.children()[1].get<int32_t>();
    spec.micros = interval.children()[2].get<int64_t>();
    if (spec.months < 0 || spec.days < 0 || spec.micros < 0) {
        throw BinderException("HISTORY RETENTION must not be negative.");
    }
    return spec;
}

std::shared_ptr<BoundStatement> Binder::bindTemporalAlter(const parser::AlterTableStatement& s,
    const catalog::TableEntry& table) {
    auto id = table.id;
    auto done = "Table " + table.name + " altered.";
    auto bound = std::make_shared<BoundDdl>();
    bound->description = "ALTER TABLE " + table.name;
    using A = parser::AlterAction;
    switch (s.action) {
    case A::ADD_EVENT_TIME: {
        auto column = s.columns.at(0);
        if (table.temporal.hasEventTime()) {
            throw BinderException(table.name + " already has EVENT TIME.");
        }
        if (!table.findProperty(column)) {
            throw BinderException(table.name + " table does not have property " + column + ".");
        }
        bound->apply = [id, column, done](storage::Transaction& t) {
            t.setEventTime(id, column);
            return done;
        };
        return bound;
    }
    case A::DROP_EVENT_TIME:
        if (!table.temporal.hasEventTime()) {
            throw BinderException(table.name + " has no EVENT TIME.");
        }
        bound->apply = [id, done](storage::Transaction& t) {
            t.dropEventTime(id);
            return done;
        };
        return bound;
    case A::ADD_VALID_TIME: {
        auto from = s.columns.at(0);
        auto to = s.columns.at(1);
        if (table.temporal.hasValidTime()) {
            throw BinderException(table.name + " already has VALID TIME.");
        }
        bound->apply = [id, from, to, done](storage::Transaction& t) {
            t.addValidTime(id, from, to);
            return done;
        };
        return bound;
    }
    case A::DROP_VALID_TIME:
        if (!table.temporal.hasValidTime()) {
            throw BinderException(table.name + " has no VALID TIME.");
        }
        bound->apply = [id, done](storage::Transaction& t) {
            t.dropValidTime(id);
            return done;
        };
        return bound;
    case A::ADD_SYSTEM_VERSIONING:
        bound->apply = [id, done](storage::Transaction& t) {
            t.addSystemVersioning(id);
            return done;
        };
        return bound;
    case A::DROP_SYSTEM_VERSIONING:
        bound->apply = [id, done](storage::Transaction& t) {
            t.dropSystemVersioning(id);
            return done;
        };
        return bound;
    case A::SET_HISTORY_RETENTION: {
        auto spec = bindRetention(*s.retention);
        bound->apply = [id, spec, done](storage::Transaction& t) {
            t.setHistoryRetention(id, spec);
            return done;
        };
        return bound;
    }
    default:
        throw NotImplementedException("This ALTER TABLE action is not supported yet.");
    }
}

// CREATE ... VALID FROM a [TO b] (TU-01): every element the clause creates in a table with VALID TIME
// gets [a, b); b defaults to +infinity (NULL).
void Binder::bindCreateValidTime(const parser::CreateClause& create, BoundCreate& bound, Scope& scope) {
    if (!create.validFrom) {
        if (create.validTo) {
            throw BinderException("CREATE ... VALID needs FROM.");
        }
        return;
    }
    auto from = bindExpr(*create.validFrom, scope);
    ExprPtr to = create.validTo ? bindExpr(*create.validTo, scope) : nullptr;
    bool any = false;
    auto apply = [&](const catalog::TableEntry& t, auto& values) {
        if (!t.temporal.hasValidTime()) {
            return;
        }
        any = true;
        auto set = [&](property_id_t p, const ExprPtr& value) {
            const auto& type = t.findProperty(p)->type;
            auto cast = value ? expr::castIfNeeded(value, type) : expr::literal(Value::null(type));
            auto it = std::find_if(values.begin(), values.end(), [&](const auto& v) { return v.first == p; });
            if (it != values.end()) {
                throw BinderException("CREATE ... VALID FROM also sets " + t.findProperty(p)->name +
                                      ", which the pattern gives a value.");
            }
            values.emplace_back(p, std::move(cast));
        };
        set(t.temporal.validFrom, from);
        set(t.temporal.validTo, to);
    };
    for (auto& n : bound.nodes) {
        apply(catalog_.getTable(n.table), n.properties);
    }
    for (auto& r : bound.rels) {
        apply(*catalog_.findRelTableOfConnection(r.connection), r.properties);
    }
    if (!any) {
        throw BinderException("CREATE ... VALID FROM: nothing the clause creates has VALID TIME.");
    }
}

void Binder::bindTemporalCopyOptions(BoundCopyFrom& copy) {
    const auto& table = catalog_.getTable(copy.table);
    std::map<std::string, std::string> renamed; // file column -> property
    std::vector<std::pair<std::string, Value>> rest;
    for (auto& [name, value] : copy.options) {
        std::string upper = name;
        std::transform(upper.begin(), upper.end(), upper.begin(), [](unsigned char c) { return std::toupper(c); });
        const auto& t = table.temporal;
        auto target = [&](property_id_t p, const char* what) {
            if (p == catalog::INVALID_PROPERTY_ID) {
                throw BinderException("COPY option " + upper + ": " + table.name + " has no " + what + ".");
            }
            if (value.isNull() || value.type().id() != TypeID::STRING) {
                throw BinderException("COPY option " + upper + " names a column of the file.");
            }
            renamed[value.str()] = table.findProperty(p)->name;
        };
        if (upper == "VALID_FROM") {
            target(t.validFrom, "VALID TIME");
        } else if (upper == "VALID_TO") {
            target(t.validTo, "VALID TIME");
        } else if (upper == "EVENT_TIME") {
            target(t.eventTime, "EVENT TIME");
        } else if (upper == "CHANGELOG") {
            if (value.isNull() || value.type().id() != TypeID::BOOL) {
                throw BinderException("COPY option CHANGELOG must be true or false.");
            }
            copy.changelog = value.get<uint8_t>() != 0;
            if (copy.changelog && !t.systemVersioning) {
                throw BinderException("COPY ... (CHANGELOG = true) needs a table WITH SYSTEM VERSIONING; " + table.name +
                                      " has none.");
            }
        } else {
            rest.emplace_back(name, value);
        }
    }
    copy.options = std::move(rest);
    if (renamed.empty()) {
        return;
    }
    if (copy.files.empty() || !copy.columns.empty()) {
        throw BinderException("COPY options VALID_FROM, VALID_TO and EVENT_TIME name columns of a file with a "
                              "header, without a column list.");
    }
    // The file's own order, by name: its time columns under their table names.
    auto schema = storage::sniffFile(copy.files.at(0), processor::readOptions(copy.options));
    size_t skip = table.isRel() ? 2 : 0; // FROM and TO keys
    for (size_t i = skip; i < schema.names.size(); i++) {
        auto it = renamed.find(schema.names[i]);
        copy.columns.push_back(it != renamed.end() ? it->second : schema.names[i]);
        if (it != renamed.end()) {
            renamed.erase(it);
        }
    }
    if (!renamed.empty()) {
        throw BinderException("COPY: the file has no column " + renamed.begin()->first + ".");
    }
}

} // namespace creekdb::binder
