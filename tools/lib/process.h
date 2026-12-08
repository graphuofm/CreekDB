#pragma once

#include <string>
#include <vector>

namespace creekdb::check {

struct ProcessResult {
    int exitCode = -1; // valid when signal == 0 and !timedOut
    int signal = 0;    // terminating signal, if any
    bool timedOut = false;
    bool startFailed = false;
    double seconds = 0;
    // Peak resident set size of the child in KiB (from wait4), 0 if unknown.
    long maxRssKiB = 0;

    bool succeeded() const { return !startFailed && !timedOut && signal == 0 && exitCode == 0; }
    std::string describe() const;
};

// Runs argv[0] (a path) with stdin read from `stdinPath` (empty: /dev/null) and stdout / stderr
// written to the given files (empty: /dev/null; the same path for both merges them). The child is
// killed after `timeoutSeconds` (<= 0: no limit). `cwd` empty keeps the current directory.
ProcessResult runProcess(const std::vector<std::string>& argv, const std::string& stdinPath,
    const std::string& stdoutPath, const std::string& stderrPath, double timeoutSeconds,
    const std::string& cwd = "");

std::string readFile(const std::string& path);
void writeFile(const std::string& path, const std::string& content);
// A new unique path below `dir` (not created) with the given suffix.
std::string uniquePath(const std::string& dir, const std::string& prefix, const std::string& suffix);
// mkdir -p
void makeDirectories(const std::string& path);
// rm -rf
void removeAll(const std::string& path);
bool fileExists(const std::string& path);

} // namespace creekdb::check
