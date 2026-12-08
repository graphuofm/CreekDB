#pragma once

#include <memory>
#include <string>

namespace creekdb::shell {

// Interactive line input with editing and persistent history (libedit when the build found it,
// otherwise plain reading without editing). Ctrl-C while editing abandons the current line.
class LineEditor {
public:
    enum class Status { LINE, INTERRUPTED, END_OF_INPUT };

    // historyFile may be empty (no persistent history).
    explicit LineEditor(std::string historyFile);
    ~LineEditor(); // saves the history
    LineEditor(const LineEditor&) = delete;
    LineEditor& operator=(const LineEditor&) = delete;

    // Reads one line (without the newline).
    Status readLine(const std::string& prompt, std::string& line);
    void addHistory(const std::string& entry);

    // Set by the SIGINT handler: Ctrl-C was pressed.
    static void notifyInterrupt();

    struct State; // implementation detail (libedit handles)

private:
    std::unique_ptr<State> state_;
};

} // namespace creekdb::shell
