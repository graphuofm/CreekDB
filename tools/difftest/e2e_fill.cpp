// e2e_fill: fills the expected rows of .e2e files from the reference shell (Kuzu 0.11.3), so the
// answers in our end-to-end tests are LadybugDB's semantics rather than hand-typed values.
//
//   e2e_fill [--in-place] [--kuzu PATH] [--ladybug DIR] <file.e2e>...
//
// For every query / batch block that has a '----' line, the rows after it are replaced by the
// reference's answer (parameters are substituted into the query text as literals; a batch gets one
// row group per parameter set with the leading column q). Blocks whose statement fails in the
// reference get a comment line instead. Without --in-place the result goes to stdout.
#include <filesystem>
#include <iostream>
#include <map>
#include <sstream>

#include "e2e_file.h"
#include "kuzu_shell.h"
#include "process.h"
#include "ref_corpus.h"

namespace fs = std::filesystem;
using namespace creekdb;
using namespace creekdb::check;

namespace {

std::string literal(const Value& v) {
    if (v.isNull()) {
        return "NULL";
    }
    switch (v.type().id()) {
    case TypeID::STRING: {
        std::string s = "'";
        for (char c : v.str()) {
            if (c == '\'' || c == '\\') {
                s += '\\';
            }
            s += c;
        }
        return s + "'";
    }
    case TypeID::DATE: return "date('" + v.toString() + "')";
    case TypeID::TIMESTAMP: return "timestamp('" + v.toString() + "')";
    case TypeID::LIST: {
        std::string s = "[";
        for (size_t i = 0; i < v.children().size(); i++) {
            s += (i ? ", " : "") + literal(v.children()[i]);
        }
        return s + "]";
    }
    default: return v.toString();
    }
}

std::string substitute(const std::string& text, const ParameterMap& params) {
    std::string out;
    for (size_t i = 0; i < text.size(); i++) {
        if (text[i] == '$') {
            size_t j = i + 1;
            while (j < text.size() && (std::isalnum(static_cast<unsigned char>(text[j])) || text[j] == '_')) {
                j++;
            }
            auto it = params.find(text.substr(i + 1, j - i - 1));
            if (it != params.end()) {
                out += literal(it->second);
                i = j - 1;
                continue;
            }
        }
        out += text[i];
    }
    return out;
}

std::string rowText(const Row& row) {
    std::string s;
    for (size_t i = 0; i < row.size(); i++) {
        s += (i ? "|" : "") + row[i].raw;
    }
    // A single empty cell would end the block: write NULL.
    return s.empty() ? "NULL" : s;
}

} // namespace

int main(int argc, char** argv) {
    std::string kuzu = creekdb::refcorpus::kuzuShell(), ladybug = creekdb::refcorpus::ladybugRoot();
    bool inPlace = false;
    std::vector<std::string> files;
    for (int i = 1; i < argc; i++) {
        std::string a = argv[i];
        if (a == "--in-place") {
            inPlace = true;
        } else if (a == "--kuzu" && i + 1 < argc) {
            kuzu = argv[++i];
        } else if (a == "--ladybug" && i + 1 < argc) {
            ladybug = argv[++i];
        } else if (!a.empty() && a[0] == '-') {
            std::cerr << "usage: e2e_fill [--in-place] [--kuzu PATH] [--ladybug DIR] <file.e2e>...\n";
            return 2;
        } else {
            files.push_back(a);
        }
    }
    std::string scratch = uniquePath(fs::temp_directory_path().string(), "e2e_fill_", "");
    KuzuShell shell(kuzu, scratch);
    int rc = 0;
    for (const auto& path : files) {
        std::string datasets = fs::path(path).parent_path().parent_path().string() + "/datasets";
        E2EFile file = parseE2EFile(path, datasets, ladybug);
        std::vector<std::string> lines;
        {
            std::istringstream in(readFile(path));
            std::string l;
            while (std::getline(in, l)) {
                lines.push_back(l);
            }
        }
        // Replacement rows per header line (1-based).
        std::map<int, std::vector<std::string>> fills;
        for (const auto& c : file.cases) {
            std::vector<std::string> statements;
            for (const auto& d : file.datasetDirs) {
                for (auto& s : datasetStatements(d, ladybug)) {
                    statements.push_back(s);
                }
            }
            statements.insert(statements.end(), file.setup.begin(), file.setup.end());
            size_t setupCount = statements.size();
            struct Ref {
                const E2EStep* step;
                size_t first, count;
            };
            std::vector<Ref> refs;
            for (const auto& step : c.steps) {
                if (step.kind == E2EStep::Kind::RELOAD) {
                    continue; // in-memory reference: a reload changes nothing for reads
                }
                Ref r{&step, statements.size(), 0};
                if (step.kind == E2EStep::Kind::BATCH) {
                    for (const auto& set : step.parameterSets) {
                        statements.push_back(substitute(step.text, set));
                        r.count++;
                    }
                } else {
                    statements.push_back(substitute(step.text, step.parameters));
                    r.count = 1;
                }
                refs.push_back(r);
            }
            ShellRun run = shell.run("", statements, 600);
            for (size_t i = 0; i < setupCount && i < run.results.size(); i++) {
                if (!run.results[i].ok) {
                    std::cerr << path << ": case " << c.name << ": setup fails in the reference: "
                              << statements[i] << ": " << run.results[i].errorMessage << "\n";
                    rc = 1;
                }
            }
            for (const auto& r : refs) {
                if (r.step->kind == E2EStep::Kind::STATEMENT || !r.step->hasExpected) {
                    continue;
                }
                std::vector<std::string> rows;
                if (r.step->checkColumnNames && r.first < run.results.size()) {
                    std::string names;
                    for (const auto& n : run.results[r.first].columns) {
                        names += (names.empty() ? "" : "|") + n;
                    }
                    rows.push_back(names);
                }
                for (size_t k = 0; k < r.count; k++) {
                    size_t idx = r.first + k;
                    if (idx >= run.results.size()) {
                        rows = {"# reference gave no result: " + run.problem};
                        rc = 1;
                        break;
                    }
                    const auto& res = run.results[idx];
                    if (!res.ok) {
                        rows = {"# reference fails: " + res.errorMessage.substr(0, res.errorMessage.find('\n'))};
                        rc = 1;
                        break;
                    }
                    for (const auto& row : res.rows) {
                        std::string t = rowText(row);
                        rows.push_back(r.step->kind == E2EStep::Kind::BATCH ?
                                           std::to_string(k) + "|" + t : t);
                    }
                }
                fills[r.step->line] = rows;
            }
        }
        // Rewrite: after each filled block's '----' line, replace rows up to the blank line.
        std::string out;
        for (size_t i = 0; i < lines.size(); i++) {
            out += lines[i] + "\n";
            auto it = fills.find(static_cast<int>(i + 1));
            if (it == fills.end()) {
                continue;
            }
            for (i++; i < lines.size(); i++) {
                out += lines[i] + "\n";
                if (lines[i].find_first_not_of(" \t") != std::string::npos &&
                    lines[i].substr(lines[i].find_first_not_of(" \t")) == "----") {
                    break;
                }
            }
            for (const auto& r : it->second) {
                out += r + "\n";
            }
            while (i + 1 < lines.size() && lines[i + 1].find_first_not_of(" \t") != std::string::npos) {
                i++;
            }
        }
        if (inPlace) {
            writeFile(path, out);
        } else {
            std::cout << out;
        }
    }
    removeAll(scratch);
    return rc;
}
