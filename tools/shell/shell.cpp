#include "shell.h"

#include <algorithm>
#include <atomic>
#include <cctype>
#include <csignal>
#include <fstream>
#include <map>
#include <sstream>

#include "statement_splitter.h"

namespace creekdb::shell {

namespace {

std::atomic<Connection*> runningQuery{nullptr};

void onInterrupt(int) {
    if (Connection* c = runningQuery.load()) {
        c->interrupt();
    }
    LineEditor::notifyInterrupt();
}

std::string trim(std::string_view s) {
    const auto b = s.find_first_not_of(" \t\r\n");
    if (b == std::string_view::npos) {
        return "";
    }
    const auto e = s.find_last_not_of(" \t\r\n");
    return std::string(s.substr(b, e - b + 1));
}

std::string lower(std::string s) {
    for (char& c : s) {
        c = static_cast<char>(std::tolower(static_cast<unsigned char>(c)));
    }
    return s;
}

std::string formatMs(double ms) {
    std::ostringstream o;
    o.setf(std::ios::fixed);
    o.precision(ms < 10 ? 2 : 1);
    o << ms << " ms";
    return o.str();
}

// A string literal for generated queries.
std::string quoted(const std::string& s) {
    std::string out = "'";
    for (char c : s) {
        if (c == '\\' || c == '\'') {
            out += '\\';
        }
        out += c;
    }
    return out + "'";
}

// Index of a column by name, or -1.
int columnIndex(const QueryResult& r, const std::string& name) {
    const auto& names = r.getColumnNames();
    for (size_t i = 0; i < names.size(); ++i) {
        if (names[i] == name) {
            return static_cast<int>(i);
        }
    }
    return -1;
}

const char* HELP =
    "Statements end with ';' and may span several lines. Commands:\n"
    "  :help                 this list\n"
    "  :quit, :exit          leave (also Ctrl-D)\n"
    "  :mode [name]          output mode: box, csv, tsv, json, jsonl, markdown\n"
    "  :max_rows [n]         rows printed per result (0 = all)\n"
    "  :max_width [n]        longest cell in box and markdown mode\n"
    "  :timer [on|off]       show compile and execution time\n"
    "  :read <file>          run the statements of a file\n"
    "  :schema [table]       node and rel tables with their columns\n"
    "Ctrl-C interrupts a running query or clears the current input.\n";

} // namespace

Shell::Shell(Database& database, std::ostream& out, std::ostream& err, ShellSettings settings)
    : connection_(&database), out_(out), err_(err), settings_(std::move(settings)) {
    // CFG-07: CALL progress_bar = true.
    connection_.setProgressCallback([this](uint64_t finished, uint64_t total) {
        constexpr uint64_t WIDTH = 30;
        const uint64_t filled = total == 0 ? WIDTH : finished * WIDTH / total;
        err_ << "\r[" << std::string(filled, '=') << std::string(WIDTH - filled, ' ') << "] " << finished << "/"
             << total << " operators" << (finished == total ? "\n" : "") << std::flush;
    });
}

void Shell::installInterruptHandler() {
    struct sigaction action = {};
    action.sa_handler = onInterrupt;
    sigemptyset(&action.sa_mask);
    action.sa_flags = 0; // no SA_RESTART: a blocked read returns EINTR
    sigaction(SIGINT, &action, nullptr);
}

void Shell::printError(const std::string& raw) {
    // A-7: an error quotes stored values and identifiers.
    const std::string message = escapeControls(raw, true);
    if (settings_.color) {
        err_ << "\033[1;31m" << message << "\033[0m\n";
    } else {
        err_ << message << "\n";
    }
}

bool Shell::executeStatements(std::string_view text) {
    // Without the blank lines in front, error positions count from the statement's first line.
    const size_t start = text.find_first_not_of(" \t\r\n");
    text = start == std::string_view::npos ? std::string_view() : text.substr(start);
    runningQuery = &connection_;
    std::unique_ptr<QueryResult> result = connection_.query(text);
    runningQuery = nullptr;
    const bool tabular = settings_.print.mode == OutputMode::BOX || settings_.print.mode == OutputMode::MARKDOWN;
    std::ostream& info = tabular ? out_ : err_;
    bool ok = true;
    for (QueryResult* r = result.get(); r != nullptr; r = r->getNextResult()) {
        if (!r->isSuccess()) {
            printError(r->getErrorMessage());
            ok = false;
            continue;
        }
        try {
            printTable(out_, tableOf(*r), settings_.print);
        } catch (const std::exception& e) {
            printError(e.what());
            ok = false;
            continue;
        }
        const uint64_t rows = r->getNumRows();
        if (!tabular && settings_.print.maxRows != 0 && rows > settings_.print.maxRows) {
            err_ << "(" << rows - settings_.print.maxRows << " more rows not shown)\n";
        }
        if (settings_.timer) {
            info << "Compiled in " << formatMs(r->getCompileTimeMs()) << ", executed in "
                 << formatMs(r->getExecutionTimeMs()) << "\n";
        }
    }
    out_.flush();
    return ok;
}

bool Shell::runScript(std::string_view text) {
    bool ok = true;
    std::string buffer;
    size_t pos = 0;
    while (pos <= text.size() && !quit_) {
        size_t end = text.find('\n', pos);
        if (end == std::string_view::npos) {
            end = text.size();
        }
        const std::string_view line = text.substr(pos, end - pos);
        pos = end + 1;
        const std::string trimmed = trim(line);
        if (isBlank(buffer) && !trimmed.empty() && trimmed[0] == ':') {
            buffer.clear();
            ok = runCommand(trimmed) && ok;
            continue;
        }
        buffer.append(line);
        buffer += '\n';
        SplitResult split = splitStatements(buffer);
        for (const std::string& statement : split.statements) {
            ok = executeStatements(statement) && ok;
        }
        buffer = std::move(split.rest);
        // `RETURN 1; :mode csv` on one line: the rest is a command.
        const std::string rest = trim(buffer);
        if (!split.statements.empty() && !rest.empty() && rest[0] == ':' && rest.find('\n') == std::string::npos) {
            buffer.clear();
            ok = runCommand(rest) && ok;
        }
    }
    if (!quit_ && !isBlank(buffer)) {
        ok = executeStatements(buffer) && ok; // the last statement may omit ';'
    }
    return ok;
}

bool Shell::runFile(const std::string& path) {
    std::ifstream in(path);
    if (!in) {
        printError("Cannot read file " + path);
        return false;
    }
    if (readDepth_ >= 16) {
        printError(":read is nested too deeply");
        return false;
    }
    std::stringstream content;
    content << in.rdbuf();
    ++readDepth_;
    const bool ok = runScript(content.str());
    --readDepth_;
    return ok;
}

bool Shell::printSchema(const std::string& onlyTable) {
    auto tables = connection_.query("CALL SHOW_TABLES() RETURN *");
    if (!tables->isSuccess()) {
        printError(tables->getErrorMessage());
        return false;
    }
    const int nameCol = columnIndex(*tables, "name");
    const int typeCol = columnIndex(*tables, "type");
    if (nameCol < 0 || typeCol < 0) {
        printError("SHOW_TABLES returned an unexpected shape");
        return false;
    }
    std::vector<std::pair<std::string, std::string>> list; // (type, name)
    for (uint64_t r = 0; r < tables->getNumRows(); ++r) {
        list.emplace_back(tables->getValue(r, static_cast<uint64_t>(typeCol)).toString(),
                          tables->getValue(r, static_cast<uint64_t>(nameCol)).toString());
    }
    std::sort(list.begin(), list.end(), [](const auto& a, const auto& b) {
        return a.first != b.first ? a.first == "NODE" : a.second < b.second;
    });
    bool found = false;
    for (const auto& [type, name] : list) {
        if (!onlyTable.empty() && lower(name) != lower(onlyTable)) {
            continue;
        }
        found = true;
        std::vector<std::string> parts;
        if (type == "REL") {
            auto conns = connection_.query("CALL SHOW_CONNECTION(" + quoted(name) + ") RETURN *");
            if (conns->isSuccess() && conns->getNumColumns() >= 2) {
                for (uint64_t r = 0; r < conns->getNumRows(); ++r) {
                    parts.push_back("FROM " + conns->getValue(r, 0).toString() + " TO " +
                                    conns->getValue(r, 1).toString());
                }
            }
        }
        auto info = connection_.query("CALL TABLE_INFO(" + quoted(name) + ") RETURN *");
        if (!info->isSuccess()) {
            printError(info->getErrorMessage());
            return false;
        }
        const int colName = columnIndex(*info, "name");
        const int colType = columnIndex(*info, "type");
        const int colPk = columnIndex(*info, "primary key");
        const int colDefault = columnIndex(*info, "default expression");
        for (uint64_t r = 0; r < info->getNumRows() && colName >= 0 && colType >= 0; ++r) {
            std::string part = info->getValue(r, static_cast<uint64_t>(colName)).toString() + " " +
                               info->getValue(r, static_cast<uint64_t>(colType)).toString();
            if (colDefault >= 0) {
                const std::string d = info->getValue(r, static_cast<uint64_t>(colDefault)).toString();
                if (!d.empty() && d != "NULL") {
                    part += " DEFAULT " + d;
                }
            }
            if (colPk >= 0) {
                const Value pk = info->getValue(r, static_cast<uint64_t>(colPk));
                if (!pk.isNull() && pk.type().id() == TypeID::BOOL && pk.get<uint8_t>()) {
                    part += " PRIMARY KEY";
                }
            }
            parts.push_back(part);
        }
        out_ << type << " TABLE " << escapeControls(name, false) << " (";
        for (size_t i = 0; i < parts.size(); ++i) {
            out_ << (i ? ", " : "") << escapeControls(parts[i], false);
        }
        out_ << ")\n";
    }
    if (!onlyTable.empty() && !found) {
        printError("No table named " + onlyTable);
        return false;
    }
    if (onlyTable.empty() && list.empty()) {
        out_ << "(no tables)\n";
    }
    return true;
}

bool Shell::runCommand(std::string_view line) {
    std::istringstream in{std::string(line)};
    std::string command;
    in >> command;
    command = lower(command);
    std::string argument;
    std::getline(in, argument);
    argument = trim(argument);
    if (command == ":help" || command == ":h" || command == ":?") {
        out_ << HELP;
        return true;
    }
    if (command == ":quit" || command == ":exit" || command == ":q") {
        quit_ = true;
        return true;
    }
    if (command == ":timer") {
        if (argument.empty()) {
            settings_.timer = !settings_.timer;
        } else if (lower(argument) == "on" || lower(argument) == "off") {
            settings_.timer = lower(argument) == "on";
        } else {
            printError("Usage: :timer [on|off]");
            return false;
        }
        out_ << "Timer " << (settings_.timer ? "on" : "off") << "\n";
        return true;
    }
    if (command == ":mode") {
        if (argument.empty()) {
            out_ << "Output mode: " << outputModeName(settings_.print.mode) << "\n";
            return true;
        }
        if (!parseOutputMode(argument, settings_.print.mode)) {
            printError("Unknown output mode " + argument + "; use box, csv, tsv, json, jsonl or markdown");
            return false;
        }
        return true;
    }
    if (command == ":max_rows" || command == ":max_width") {
        uint64_t* target = nullptr;
        uint64_t width = settings_.print.maxColumnWidth;
        target = command == ":max_rows" ? &settings_.print.maxRows : &width;
        if (argument.empty()) {
            out_ << command.substr(1) << ": " << *target << "\n";
            return true;
        }
        try {
            size_t used = 0;
            const unsigned long long v = std::stoull(argument, &used);
            if (used != argument.size()) {
                throw std::invalid_argument(argument);
            }
            *target = v;
        } catch (const std::exception&) {
            printError("Usage: " + command + " <number>");
            return false;
        }
        settings_.print.maxColumnWidth = static_cast<size_t>(width);
        return true;
    }
    if (command == ":read") {
        if (argument.empty()) {
            printError("Usage: :read <file>");
            return false;
        }
        return runFile(argument);
    }
    if (command == ":schema") {
        return printSchema(argument);
    }
    printError("Unknown command " + command + "; type :help for the list");
    return false;
}

void Shell::runInteractive(LineEditor& editor) {
    out_ << "creekdb " << SHELL_VERSION << " - " << settings_.databaseName << "\n"
         << "Enter :help for help. End statements with ';'.\n";
    std::string buffer;
    while (!quit_) {
        std::string line;
        const char* prompt = isBlank(buffer) ? "creekdb> " : " ...> ";
        const LineEditor::Status status = editor.readLine(prompt, line);
        if (status == LineEditor::Status::END_OF_INPUT) {
            out_ << "\n";
            break;
        }
        if (status == LineEditor::Status::INTERRUPTED) {
            buffer.clear();
            continue;
        }
        const std::string trimmed = trim(line);
        if (isBlank(buffer) && !trimmed.empty() && trimmed[0] == ':') {
            buffer.clear();
            editor.addHistory(trimmed);
            runCommand(trimmed);
            continue;
        }
        buffer += line;
        buffer += '\n';
        SplitResult split = splitStatements(buffer);
        for (const std::string& statement : split.statements) {
            std::string entry = trim(statement);
            std::replace(entry.begin(), entry.end(), '\n', ' ');
            editor.addHistory(entry);
            executeStatements(statement);
        }
        buffer = isBlank(split.rest) ? std::string() : std::move(split.rest);
    }
}

} // namespace creekdb::shell
