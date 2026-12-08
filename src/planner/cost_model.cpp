#include "planner/cost_model.h"

#include <algorithm>
#include <cmath>

namespace creekdb::planner {

using processor::PhysicalOperator;
using processor::Schema;

double typeWidth(const LogicalType& type) {
    switch (type.id()) {
    case TypeID::BOOL:
    case TypeID::INT8:
    case TypeID::UINT8: return 1;
    case TypeID::INT16:
    case TypeID::UINT16: return 2;
    case TypeID::INT32:
    case TypeID::UINT32:
    case TypeID::FLOAT:
    case TypeID::DATE: return 4;
    case TypeID::INT128:
    case TypeID::UINT128:
    case TypeID::INTERVAL: return 16;
    case TypeID::STRING: return 4 + 16; // offset + average length
    case TypeID::LIST:
    case TypeID::MAP: {
        return 4 + 4 * 8; // offset + average elements
    }
    case TypeID::NODE:
    case TypeID::REL:
    case TypeID::STRUCT:
    case TypeID::UNION: {
        double w = 0;
        for (const auto& f : type.fields()) {
            w += typeWidth(*f.type);
        }
        return std::max(w, 8.0);
    }
    case TypeID::PATH: return 256;
    default: return 8;
    }
}

double rowWidth(const Schema& s) {
    double w = 0;
    for (const auto& t : s.types) {
        w += typeWidth(t);
    }
    return std::max(w, 1.0);
}

static double rowsOf(const PhysicalOperator& op) {
    return std::max(op.estimatedRows(), 0.0);
}

// Columns of `op` its first child does not have.
static double newWidth(const PhysicalOperator& op) {
    double w = 0;
    const auto& in = op.child(0).schema();
    for (size_t i = 0; i < op.schema().size(); i++) {
        if (!in.contains(op.schema().names[i])) {
            w += typeWidth(op.schema().types[i]);
        }
    }
    return w;
}

OperatorUnits operatorUnits(const PhysicalOperator& op) {
    const auto name = op.name();
    const double out = rowsOf(op);
    const double width = rowWidth(op.schema());
    const double rowsIn = op.numChildren() > 0 ? rowsOf(op.child(0)) : out;
    const double widthIn = op.numChildren() > 0 ? rowWidth(op.child(0).schema()) : width;
    const double pieces = std::max(1.0, std::ceil(std::max(rowsIn, out) / static_cast<double>(1 << 20)));
    OperatorUnits u;
    if (name == "ScanTable") {
        u.bytes = out * width;
        u.kernels = pieces * static_cast<double>(op.schema().size());
    } else if (name == "GatherProperties") {
        u.bytes = rowsIn * (8 + newWidth(op));
        u.kernels = pieces * std::max<double>(1, static_cast<double>(op.schema().size() - op.child(0).schema().size()));
    } else if (name == "PrimaryKeyLookup") {
        u.bytes = rowsIn * 16;
        u.kernels = pieces * 2;
    } else if (name == "IndexLookup") { // IX-10: two binary searches per probe, then the matches
        u.bytes = rowsIn * 16 + out * (8 + width);
        u.kernels = pieces * 6;
    } else if (name == "Extend") {
        // A new level: only its own id columns (EE-03); the input stays where it is.
        u.bytes = rowsIn * 8 + out * newWidth(op);
        u.kernels = pieces * 3;
    } else if (name == "Flatten") {
        u.bytes = out * width;
        u.kernels = pieces * static_cast<double>(op.schema().size());
    } else if (name == "SemiMasker") {
        u.bytes = rowsIn * 8;
        u.kernels = pieces;
    } else if (name == "Filter") {
        u.bytes = rowsIn * widthIn;
        u.kernels = pieces * 2;
    } else if (name == "Projection") {
        u.bytes = rowsIn * newWidth(op);
        u.kernels = u.bytes > 0 ? pieces : 0;
    } else if (name == "HashJoin") {
        const double buildRows = rowsOf(op.child(1));
        const double buildWidth = rowWidth(op.child(1).schema());
        u.bytes = buildRows * buildWidth + rowsIn * 8 + out * width;
        u.kernels = 2 + pieces * 3;
    } else if (name == "RangeJoin") {
        const double sorted = op.numChildren() > 1 ? rowsOf(op.child(1)) : 0;
        u.bytes = (sorted + rowsIn) * 16 + out * width;
        u.kernels = 2 + pieces * 3;
    } else if (name == "HashAggregate" || name == "Distinct") {
        u.bytes = rowsIn * widthIn;
        u.kernels = pieces * 3;
    } else if (name == "SetOperation") {
        // Both sides sorted together.
        const double rows = rowsOf(op.child(0)) + rowsOf(op.child(1));
        const double levels = std::max(1.0, std::log2(std::max(rows, 2.0)) / 16);
        u.bytes = rows * widthIn * levels;
        u.kernels = 6;
    } else if (name == "OrderBy" || name == "TopK") {
        const double levels = std::max(1.0, std::log2(std::max(rowsIn, 2.0)) / 16);
        u.bytes = rowsIn * widthIn * levels;
        u.kernels = pieces * 3;
    } else if (name == "Window") {
        // A sort, then each function reads its columns and writes its result over all rows.
        const double levels = std::max(1.0, std::log2(std::max(rowsIn, 2.0)) / 16);
        u.bytes = rowsIn * widthIn * levels + rowsIn * newWidth(op);
        u.kernels = 3 + 4 * (out > 0 ? 1 : 0);
    } else if (name == "Limit" || name == "SharedScan" || name == "SingleRow" || name == "EmptyResult") {
        u.bytes = 0;
        u.kernels = 0;
    } else if (name == "RecursiveExtend") {
        u.bytes = rowsIn * 8 + out * width;
        u.kernels = 16;
    } else {
        u.bytes = out * width;
        u.kernels = pieces;
    }
    return u;
}

double operatorMs(const std::string& name, double bytes, double kernels, double transferBytes,
    const CostCoefficients& c) {
    auto it = c.perOperator.find(name);
    const auto& k = it == c.perOperator.end() ? c.other : it->second;
    return (bytes * k.nsPerByte + transferBytes * c.transferNsPerByte) / 1e6 + kernels * k.usPerKernel / 1e3;
}

static double annotate(PhysicalOperator& op, const CostCoefficients& c) {
    double total = 0;
    if (auto* sub = op.printedSubplan()) {
        total += annotate(*sub, c);
    }
    for (size_t i = 0; i < op.numChildren(); i++) {
        total += annotate(op.child(i), c);
    }
    auto u = operatorUnits(op);
    auto e = op.estimate(); // keeps the planned transfer
    e.bytes = u.bytes;
    e.kernels = u.kernels;
    e.ms = operatorMs(op.name(), u.bytes, u.kernels, std::max(e.transferBytes, 0.0), c);
    op.setEstimate(e);
    return total + e.ms;
}

double annotateCosts(PhysicalOperator& root, const CostCoefficients& coefficients) {
    return annotate(root, coefficients);
}

} // namespace creekdb::planner
