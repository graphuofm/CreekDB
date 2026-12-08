#pragma once

#include <ostream>
#include <string>
#include <string_view>

#include "byte_size.h"
#include "creekdb/creekdb.h"
#include "creekdb/version.h"
#include "line_editor.h"
#include "result_printer.h"

namespace creekdb::shell {

constexpr const char* SHELL_VERSION = CREEKDB_VERSION;

struct ShellSettings {
    PrintOptions print;
    bool timer = false;        // print compile / execute times after each result
    bool color = false;        // ANSI colours for errors (interactive terminals)
    std::string databaseName;  // shown in the banner
};

// The `creekdb` command-line client: runs Cypher statements and `:commands` on one connection and
// prints the results. Statements end with ';' (a script's last statement may omit it).
//
// Commands (at the start of a line, outside a statement):
//   :help                  this list
//   :quit, :exit           leave
//   :mode [box|csv|tsv|json|jsonl|markdown]
//   :max_rows [n]          rows printed per result, 0 = all
//   :max_width [n]         longest cell in box / markdown mode
//   :timer [on|off]        show compile and execution time
//   :read <file>           run the statements of a file
//   :schema [table]        node and rel tables with their columns
class Shell {
public:
    Shell(Database& database, std::ostream& out, std::ostream& err, ShellSettings settings);

    // Runs a script: statements and command lines. Returns false if anything failed (it keeps
    // going after an error).
    bool runScript(std::string_view text);
    // Runs statements (one query call); prints every result or the error.
    bool executeStatements(std::string_view text);
    // Runs one ":command" line.
    bool runCommand(std::string_view line);
    // The interactive loop: prompts until :quit or end of input.
    void runInteractive(LineEditor& editor);

    bool quitRequested() const { return quit_; }
    const ShellSettings& settings() const { return settings_; }
    Connection& connection() { return connection_; }

    // Installs a SIGINT handler: Ctrl-C interrupts the running query, or abandons the line being
    // edited.
    static void installInterruptHandler();

private:
    void printError(const std::string& message);
    bool runFile(const std::string& path);
    bool printSchema(const std::string& onlyTable);

    Connection connection_;
    std::ostream& out_;
    std::ostream& err_;
    ShellSettings settings_;
    bool quit_ = false;
    int readDepth_ = 0;
};

} // namespace creekdb::shell
