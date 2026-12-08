#include "planner/statement_plan.h"

#include <cstdio>
#include <filesystem>

#include "planner/cost_model.h"
#include "storage/file_reader.h"

namespace creekdb::planner {

namespace {

std::string bytesText(double bytes) {
    char buf[32];
    if (bytes < 1024) {
        std::snprintf(buf, sizeof(buf), "%.0fB", bytes);
    } else if (bytes < 1024 * 1024) {
        std::snprintf(buf, sizeof(buf), "%.1fKB", bytes / 1024);
    } else {
        std::snprintf(buf, sizeof(buf), "%.1fMB", bytes / (1024 * 1024));
    }
    return buf;
}

std::string indent(const std::string& text) {
    std::string out;
    size_t start = 0;
    while (start < text.size()) {
        auto end = text.find('\n', start);
        end = end == std::string::npos ? text.size() : end;
        out += "  " + text.substr(start, end - start) + "\n";
        start = end + 1;
    }
    return out;
}

std::string statsText(double ms, uint64_t rows, uint64_t moved) {
    char buf[96];
    std::snprintf(buf, sizeof(buf), " rows=%llu time=%.3fms moved=%s", static_cast<unsigned long long>(rows), ms,
        bytesText(static_cast<double>(moved)).c_str());
    return buf;
}

std::string costText(double rows, double bytes, double kernels, double transfer, const std::string& op) {
    char buf[120];
    std::snprintf(buf, sizeof(buf), " est=%lld bytes=%s kernels=%.0f xfer=%s cost=%.3fms", static_cast<long long>(rows),
        bytesText(bytes).c_str(), kernels, bytesText(transfer).c_str(), operatorMs(op, bytes, kernels, transfer));
    return buf;
}

} // namespace

std::string copyPlanText(const binder::BoundCopyFrom& copy, const catalog::Catalog& catalog, bool logical,
    const std::string& queryPlan, const StatementProfile* profile) {
    const auto& table = catalog.getTable(copy.table);
    double width = 0;
    if (table.isRel()) {
        width += 16; // the two keys
    }
    for (const auto& p : table.properties) {
        width += typeWidth(p.type) + 1;
    }
    double fileBytes = 0;
    std::string files;
    for (const auto& f : copy.files) {
        files += (files.empty() ? "'" : ", '") + f + "'";
        try {
            for (const auto& path : storage::expandFilePattern(f)) {
                std::error_code ignored;
                auto size = std::filesystem::file_size(path, ignored);
                fileBytes += ignored ? 0 : static_cast<double>(size);
            }
        } catch (const std::exception&) {
            // The statement reports this when it runs.
        }
    }
    const double rows = fileBytes / std::max(width, 1.0);
    const std::string target = copy.query ? "query" : files;
    std::string copyLine;
    if (logical) {
        copyLine = "COPY [" + table.name + " FROM " + target + "]";
    } else {
        copyLine = std::string(copy.query ? "CopyRows" : "CopyFromFiles") + " [" + table.name + " FROM " + target + "] {GPU}" +
                   costText(rows, rows * width, 2, fileBytes, "CopyFromFiles");
    }
    if (profile) {
        copyLine += statsText(profile->ms, profile->rows, profile->moved);
    }
    copyLine += "\n";
    if (copy.query) {
        copyLine += indent(queryPlan);
    }
    if (!table.isRel()) {
        return copyLine;
    }
    // COPY of rels: grouped by each end's node, both directions.
    std::string line;
    if (logical) {
        line = "PARTITIONER [" + table.name + " by FROM and TO node]";
    } else {
        line = "Partitioner [" + table.name + " by FROM and TO node: CSR and CSC] {GPU}" +
               costText(rows, rows * 32, 6, 0, "Partitioner");
    }
    if (profile) {
        line += statsText(profile->partitionMs, profile->rows, 0);
    }
    return line + "\n" + indent(copyLine);
}

std::string statementPlanText(const std::string& name, const std::string& details, const char* device, bool logical,
    const std::string& queryPlan, const StatementProfile* profile) {
    std::string line = name;
    if (!details.empty()) {
        line += " [" + details + "]";
    }
    if (!logical) {
        line += std::string(" {") + device + "}";
    }
    if (profile) {
        line += statsText(profile->ms, profile->rows, profile->moved);
    }
    line += "\n";
    return queryPlan.empty() ? line : line + indent(queryPlan);
}

} // namespace creekdb::planner
