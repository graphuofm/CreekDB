// creekdb: interactive shell and script runner.
//
//   creekdb [options] [database]          interactive, or runs stdin when it is not a terminal
//   creekdb db -c "MATCH (n) RETURN n"   runs the statements and exits
//   creekdb db < script.cypher            scriptable; exit status 1 if a statement failed
#include <clocale>
#include <cstdio>
#include <cstdlib>
#include <fstream>
#include <iostream>
#include <sstream>
#include <string>
#include <vector>

#include <unistd.h>

#include "creekdb/diagnostics.h"
#include "creekdb/creekdb.h"
#include "line_editor.h"
#include "shell.h"

namespace {

const char* USAGE =
    "Usage: creekdb [options] [database]\n"
    "Opens the database directory (or an in-memory database when none is given) and runs\n"
    "Cypher statements: interactively, from -c / -f, or from stdin when it is not a terminal.\n"
    "\n"
    "Options:\n"
    "  -c, --command <text>      run these statements and exit (may be repeated)\n"
    "  -f, --file <path>         run the statements of a file and exit (may be repeated)\n"
    "  -m, --mode <mode>         box (default), csv, tsv, json, jsonl, markdown\n"
    "      --max-rows <n>        rows printed per result, 0 = all (default: 40 interactive, all otherwise)\n"
    "      --timer, --no-timer   show compile and execution times (default: on when interactive)\n"
    "      --gpu-memory <size>   device memory limit, e.g. 1GiB or 512M (default: 80% of free, less 256 MiB)\n"
    "      --host-memory <size>  host cache limit (default: 25% of physical memory)\n"
    "      --gpu-device <n>      CUDA device to use (default 0)\n"
    "      --read-only           open the database read-only\n"
    "      --upgrade-storage     upgrade a database of an older storage format; cannot be undone\n"
    "      --safe-csv            csv, tsv: a leading ' on cells a spreadsheet would run as a formula\n"
    "      --history <file>      history file (default ~/.creekdb_history; empty: none)\n"
    "      --log-level <level>   trace, debug, info, warn (default), error, off; logs go to stderr\n"
    "  -v, --version             print the version\n"
    "  -h, --help                this text\n";

int usageError(const std::string& message) {
    std::cerr << "creekdb: " << message << "\nTry 'creekdb --help'.\n";
    return 2;
}

} // namespace

int main(int argc, char** argv) {
    using namespace creekdb::shell;
    std::setlocale(LC_ALL, "");
    // Every hardware queue the driver opens for a new CUDA context costs startup time, about 20 ms
    // each and more on a busy GPU (a trivial process: 188 ms by default, 106 ms with 2). A shell has
    // one connection and starts often. Queues are shared by streams beyond that: set the variable
    // to run many at once. Embedders of the library keep the driver's default.
    setenv("CUDA_DEVICE_MAX_CONNECTIONS", "2", 0);

    std::string path;
    std::vector<std::pair<char, std::string>> scripts; // ('c', text) or ('f', path)
    ShellSettings settings;
    bool modeGiven = false, maxRowsGiven = false, timerGiven = false;
    creekdb::SystemConfig config;
    std::string history;
    bool historyGiven = false;

    for (int i = 1; i < argc; ++i) {
        const std::string arg = argv[i];
        auto value = [&](const char* what) -> std::string {
            if (i + 1 >= argc) {
                throw std::invalid_argument(std::string(what) + " needs a value");
            }
            return argv[++i];
        };
        try {
            if (arg == "-h" || arg == "--help") {
                std::cout << USAGE;
                return 0;
            } else if (arg == "-v" || arg == "--version") {
                std::cout << "creekdb " << SHELL_VERSION << "\n";
                return 0;
            } else if (arg == "-c" || arg == "--command") {
                scripts.emplace_back('c', value("-c"));
            } else if (arg == "-f" || arg == "--file") {
                scripts.emplace_back('f', value("-f"));
            } else if (arg == "-m" || arg == "--mode") {
                const std::string mode = value("--mode");
                if (!parseOutputMode(mode, settings.print.mode)) {
                    return usageError("unknown output mode " + mode);
                }
                modeGiven = true;
            } else if (arg == "--max-rows") {
                settings.print.maxRows = std::stoull(value("--max-rows"));
                maxRowsGiven = true;
            } else if (arg == "--timer" || arg == "--no-timer") {
                settings.timer = arg == "--timer";
                timerGiven = true;
            } else if (arg == "--gpu-memory" || arg == "--host-memory") {
                uint64_t bytes = 0;
                const std::string size = value(arg.c_str());
                if (!parseByteSize(size, bytes)) {
                    return usageError("not a size: " + size);
                }
                (arg == "--gpu-memory" ? config.gpuMemoryLimit : config.hostMemoryLimit) = bytes;
            } else if (arg == "--gpu-device") {
                config.gpuDevice = std::stoi(value("--gpu-device"));
            } else if (arg == "--read-only") {
                config.readOnly = true;
            } else if (arg == "--upgrade-storage") {
                config.upgradeStorage = true;
            } else if (arg == "--log-level") {
                const std::string level = value("--log-level");
                creekdb::LogLevel parsed;
                if (!creekdb::parseLogLevel(level, parsed)) {
                    return usageError("unknown log level " + level);
                }
                creekdb::setLogLevel(parsed);
            } else if (arg == "--safe-csv") {
                settings.print.guardFormulas = true;
            } else if (arg == "--history") {
                history = value("--history");
                historyGiven = true;
            } else if (!arg.empty() && arg[0] == '-' && arg != "-") {
                return usageError("unknown option " + arg);
            } else if (path.empty()) {
                path = arg;
            } else {
                return usageError("more than one database path given");
            }
        } catch (const std::exception& e) {
            return usageError(std::string("bad value for ") + arg + ": " + e.what());
        }
    }

    const bool interactive = scripts.empty() && isatty(STDIN_FILENO);
    if (!maxRowsGiven) {
        settings.print.maxRows = interactive ? 40 : 0;
    }
    if (!timerGiven) {
        settings.timer = interactive;
    }
    (void)modeGiven;
    settings.color = interactive && isatty(STDERR_FILENO);
    // A-7: stored text must not drive the terminal; a pipe or file gets csv / tsv as they are.
    settings.print.escapeControls = isatty(STDOUT_FILENO);
    settings.databaseName = path.empty() || path == ":memory:" ? "in-memory database" : path;

    std::unique_ptr<creekdb::Database> database;
    try {
        database = std::make_unique<creekdb::Database>(path, config);
    } catch (const std::exception& e) {
        std::cerr << "creekdb: cannot open " << settings.databaseName << ": " << e.what() << "\n";
        return 2;
    }
    int status = 0;
    {
        Shell shell(*database, std::cout, std::cerr, settings);
        Shell::installInterruptHandler();

        if (interactive) {
            if (!historyGiven) {
                const char* home = std::getenv("HOME");
                history = home ? std::string(home) + "/.creekdb_history" : std::string();
            }
            LineEditor editor(history);
            shell.runInteractive(editor);
        } else {
            bool ok = true;
            if (scripts.empty()) {
                std::stringstream input;
                input << std::cin.rdbuf();
                ok = shell.runScript(input.str());
            }
            for (const auto& [kind, text] : scripts) {
                if (shell.quitRequested()) {
                    break;
                }
                if (kind == 'c') {
                    ok = shell.runScript(text) && ok;
                } else {
                    ok = shell.runCommand(":read " + text) && ok;
                }
            }
            status = ok ? 0 : 1;
        }
    }
    // The database is closed and saved. Skip the destructors of the GPU libraries' globals, about
    // 100 ms of work whose results the process exit throws away.
    database.reset();
    std::cout.flush();
    std::cerr.flush();
    std::fflush(nullptr);
    _exit(status);
}
