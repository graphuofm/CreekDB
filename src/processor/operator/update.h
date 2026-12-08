#pragma once

#include <optional>
#include <utility>

#include "catalog/catalog.h"
#include "processor/physical_expr.h"
#include "processor/physical_operator.h"

namespace creekdb::processor {

// Writes (CREATE / SET / DELETE through storage::Transaction). Each drains its input in open()
// and writes before returning, so every operator opened above it reads the new state; the input
// rows (with the new columns) are emitted afterwards.
class UpdateOperator : public PhysicalOperator {
public:
    using PhysicalOperator::PhysicalOperator;
    bool containsWrites() const override { return true; }

protected:
    void openImpl(ExecContext& ctx) override;
    std::optional<Chunk> nextImpl(ExecContext& ctx) override;
    void closeImpl() override;
    // Writes for the rows of input and returns the output rows.
    virtual Chunk apply(Chunk input, ExecContext& ctx) = 0;
    static storage::Transaction& writer(ExecContext& ctx);

private:
    std::optional<Chunk> result_;
};

// CREATE (:T {props}): one node per input row; appends its INTERNAL_ID as idName.
class CreateNodes final : public UpdateOperator {
public:
    CreateNodes(OperatorPtr child, catalog::table_id_t table,
        std::vector<catalog::property_id_t> properties, std::vector<ExprPtr> values,
        std::string idName, std::string label);
    std::string name() const override { return "CreateNodes"; }
    std::string details() const override { return label_; }

protected:
    Chunk apply(Chunk input, ExecContext& ctx) override;

private:
    catalog::table_id_t table_;
    std::vector<catalog::property_id_t> properties_;
    std::vector<ExprPtr> values_;
    std::string label_;
};

// CREATE (a)-[:R {props}]->(b): one rel per input row from the node in srcColumn to the node in
// dstColumn; appends its INTERNAL_ID as idName.
// With several FROM-TO pairs (end nodes of several tables) every row uses the pair of its nodes'
// tables.
struct RelPair {
    catalog::table_id_t connection, src, dst;
};

class CreateRels final : public UpdateOperator {
public:
    CreateRels(OperatorPtr child, std::vector<RelPair> pairs, std::string srcColumn,
        std::string dstColumn, std::vector<catalog::property_id_t> properties,
        std::vector<ExprPtr> values, std::string idName, std::string label);
    std::string name() const override { return "CreateRels"; }
    std::string details() const override { return label_; }

protected:
    Chunk apply(Chunk input, ExecContext& ctx) override;

private:
    std::vector<RelPair> pairs_;
    std::string src_, dst_;
    std::vector<catalog::property_id_t> properties_;
    std::vector<ExprPtr> values_;
    std::string label_;
};

// MERGE (n:T {keys}): every input row is bound to the nodes of `table` whose key properties equal
// its key values (several rows when several nodes match), or to a node created with those values
// (one per distinct key among the rows without a match). `defaults` are properties set on the created
// nodes only (non-constant DEFAULTs), evaluated on the first row of each key. Appends idName
// (INTERNAL_ID) and createdName (BOOL: this row created the node; later rows with the same key match
// it, as if rows ran one after the other).
class MergeNodes final : public UpdateOperator {
public:
    MergeNodes(OperatorPtr child, catalog::table_id_t table, std::vector<catalog::property_id_t> keys,
        std::vector<ExprPtr> values, std::vector<catalog::property_id_t> defaults, std::vector<ExprPtr> defaultValues,
        bool keyIsPrimaryKey, std::string idName, std::string createdName, std::string label);
    std::string name() const override { return "MergeNodes"; }
    std::string details() const override { return label_; }

protected:
    Chunk apply(Chunk input, ExecContext& ctx) override;

private:
    catalog::table_id_t table_;
    std::vector<catalog::property_id_t> keys_, defaults_;
    std::vector<ExprPtr> values_, defaultValues_;
    bool primaryKey_;
    std::string label_;
};

// MERGE (a)-[r:R {keys}]->(b) between bound nodes: every input row is bound to the rels of the
// FROM-TO pair from its srcColumn node to its dstColumn node whose key properties equal its values
// (several rows when several match), or to a rel created once per distinct (src, dst, keys).
// Appends idName (INTERNAL_ID) and createdName (BOOL).
class MergeRels final : public UpdateOperator {
public:
    MergeRels(OperatorPtr child, catalog::table_id_t connection, std::string srcColumn, std::string dstColumn,
        std::vector<catalog::property_id_t> keys, std::vector<ExprPtr> values,
        std::vector<catalog::property_id_t> defaults, std::vector<ExprPtr> defaultValues, std::string idName,
        std::string createdName, std::string label);
    std::string name() const override { return "MergeRels"; }
    std::string details() const override { return label_; }

protected:
    Chunk apply(Chunk input, ExecContext& ctx) override;

private:
    catalog::table_id_t connection_;
    std::string src_, dst_;
    std::vector<catalog::property_id_t> keys_, defaults_;
    std::vector<ExprPtr> values_, defaultValues_;
    std::string label_;
};

// MERGE of any other pattern (CY-31). The input has one row per match of the whole pattern, and a
// row with NULL in the id columns of the new variables for each input row without a match. Those
// rows create the pattern's new nodes and rels, once per distinct (bound end nodes, values). The
// id columns are filled in; appends createdName (BOOL).
struct MergeNewNode {
    catalog::table_id_t table;
    std::vector<catalog::property_id_t> properties;
    std::vector<ExprPtr> values;
    std::string idColumn;
};
struct MergeNewRel {
    std::vector<RelPair> pairs;
    std::string srcColumn, dstColumn;
    std::vector<catalog::property_id_t> properties;
    std::vector<ExprPtr> values;
    std::string idColumn;
};
class MergePattern final : public UpdateOperator {
public:
    MergePattern(OperatorPtr child, std::vector<MergeNewNode> nodes, std::vector<MergeNewRel> rels,
        std::string rowColumn, std::string createdName, std::string label);
    std::string name() const override { return "MergePattern"; }
    std::string details() const override { return label_; }

protected:
    Chunk apply(Chunk input, ExecContext& ctx) override;

private:
    std::vector<MergeNewNode> nodes_;
    std::vector<MergeNewRel> rels_;
    std::string rowColumn_; // the input row's number: rows are handled in this order
    std::string label_;
};

// SET x.p = value for the node / rel whose INTERNAL_ID is in idColumn (rows of each table of the
// variable write that table's property); the property column in the rows takes the new values.
struct SetItem {
    std::string idColumn;
    std::vector<catalog::table_id_t> tables;
    std::vector<catalog::property_id_t> perTable;
    ExprPtr value;
    std::string column; // replaced in the output when present
    std::string condition; // BOOL column: only rows where it is TRUE are written (empty: all)
    // FOR PORTION OF VALID TIME FROM a TO b (temporal hook): storage splits the versions (TU-02).
    std::optional<std::pair<Value, Value>> portion;
};

class SetProperties final : public UpdateOperator {
public:
    SetProperties(OperatorPtr child, std::vector<SetItem> items);
    std::string name() const override { return "SetProperties"; }
    std::string details() const override;

protected:
    Chunk apply(Chunk input, ExecContext& ctx) override;

private:
    std::vector<SetItem> items_;
};

// [DETACH] DELETE of the nodes / rels whose INTERNAL_IDs are in the given columns.
struct DeleteItem {
    std::string idColumn;
    std::vector<catalog::table_id_t> tables; // node tables or rel connections
    bool node = true;
    // FOR PORTION OF VALID TIME FROM a TO b (temporal hook): only that part is deleted (TU-03).
    std::optional<std::pair<Value, Value>> portion;
};

class DeleteRows final : public UpdateOperator {
public:
    DeleteRows(OperatorPtr child, std::vector<DeleteItem> items, bool detach);
    std::string name() const override { return "Delete"; }
    std::string details() const override;

protected:
    Chunk apply(Chunk input, ExecContext& ctx) override;

private:
    std::vector<DeleteItem> items_;
    bool detach_;
};

// OP-32 DUMMY_SINK: runs its input to completion and returns no rows (queries that end with an
// updating clause).
class Sink final : public PhysicalOperator {
public:
    explicit Sink(OperatorPtr child);
    std::string name() const override { return "Sink"; }

protected:
    std::optional<Chunk> nextImpl(ExecContext& ctx) override;
};

// CY-92, CY-91: child 1 (a plan of writes that ends in a Sink) runs to its end first, then the rows of
// child 0 pass through. Both usually read one SharedTable.
class SideEffect final : public PhysicalOperator {
public:
    SideEffect(OperatorPtr rows, OperatorPtr effects);
    std::string name() const override { return "SideEffect"; }
    bool drainsChild(size_t i) const override { return i == 1; }

protected:
    void openImpl(ExecContext& ctx) override;
    std::optional<Chunk> nextImpl(ExecContext& ctx) override;

private:
    bool ran_ = false;
};

} // namespace creekdb::processor
