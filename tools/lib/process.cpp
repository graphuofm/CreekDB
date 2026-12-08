#include "process.h"

#include <atomic>
#include <cerrno>
#include <chrono>
#include <cstring>
#include <fcntl.h>
#include <filesystem>
#include <fstream>
#include <signal.h>
#include <sstream>
#include <stdexcept>
#include <sys/resource.h>
#include <sys/wait.h>
#include <thread>
#include <unistd.h>

namespace creekdb::check {

std::string ProcessResult::describe() const {
    if (startFailed) {
        return "could not start";
    }
    if (timedOut) {
        return "timed out after " + std::to_string(static_cast<int>(seconds)) + " s";
    }
    if (signal) {
        return std::string("killed by signal ") + std::to_string(signal) + " (" + strsignal(signal) + ")";
    }
    return "exit code " + std::to_string(exitCode);
}

ProcessResult runProcess(const std::vector<std::string>& argv, const std::string& stdinPath,
    const std::string& stdoutPath, const std::string& stderrPath, double timeoutSeconds,
    const std::string& cwd) {
    ProcessResult result;
    // Everything the child needs is prepared before fork(): only async-signal-safe calls after.
    std::vector<char*> args;
    for (const auto& a : argv) {
        args.push_back(const_cast<char*>(a.c_str()));
    }
    args.push_back(nullptr);
    const char* in = stdinPath.empty() ? "/dev/null" : stdinPath.c_str();
    const char* out = stdoutPath.empty() ? "/dev/null" : stdoutPath.c_str();
    const char* err = stderrPath.empty() ? "/dev/null" : stderrPath.c_str();
    const bool merge = !stdoutPath.empty() && stdoutPath == stderrPath;
    const char* dir = cwd.empty() ? nullptr : cwd.c_str();

    auto start = std::chrono::steady_clock::now();
    pid_t pid = fork();
    if (pid < 0) {
        result.startFailed = true;
        return result;
    }
    if (pid == 0) {
        setpgid(0, 0);
        int fin = open(in, O_RDONLY);
        int fout = open(out, O_WRONLY | O_CREAT | O_TRUNC, 0644);
        int ferr = merge ? fout : open(err, O_WRONLY | O_CREAT | O_TRUNC, 0644);
        if (fin < 0 || fout < 0 || ferr < 0) {
            _exit(127);
        }
        dup2(fin, 0);
        dup2(fout, 1);
        dup2(ferr, 2);
        if (dir && chdir(dir) != 0) {
            _exit(127);
        }
        unsetenv("LD_PRELOAD"); // a preload for our engine (snapshots of difftest) is not for other programs
        execv(args[0], args.data());
        _exit(127);
    }
    int status = 0;
    struct rusage usage {};
    auto sleepFor = std::chrono::microseconds(100);
    while (true) {
        pid_t r = wait4(pid, &status, WNOHANG, &usage);
        if (r == pid) {
            break;
        }
        if (r < 0 && errno != EINTR) {
            result.startFailed = true;
            return result;
        }
        double elapsed =
            std::chrono::duration<double>(std::chrono::steady_clock::now() - start).count();
        if (timeoutSeconds > 0 && elapsed > timeoutSeconds) {
            kill(-pid, SIGKILL);
            kill(pid, SIGKILL);
            wait4(pid, &status, 0, &usage);
            result.timedOut = true;
            result.seconds = elapsed;
            return result;
        }
        std::this_thread::sleep_for(sleepFor);
        sleepFor = std::min(sleepFor * 2, std::chrono::microseconds(20'000));
    }
    result.seconds =
        std::chrono::duration<double>(std::chrono::steady_clock::now() - start).count();
    result.maxRssKiB = usage.ru_maxrss;
    if (WIFSIGNALED(status)) {
        result.signal = WTERMSIG(status);
    } else if (WIFEXITED(status)) {
        result.exitCode = WEXITSTATUS(status);
        result.startFailed = result.exitCode == 127 && result.seconds < 0.05;
    }
    return result;
}

std::string readFile(const std::string& path) {
    std::ifstream f(path, std::ios::binary);
    if (!f) {
        throw std::runtime_error("cannot read " + path);
    }
    std::ostringstream ss;
    ss << f.rdbuf();
    return ss.str();
}

void writeFile(const std::string& path, const std::string& content) {
    std::ofstream f(path, std::ios::binary | std::ios::trunc);
    if (!f) {
        throw std::runtime_error("cannot write " + path);
    }
    f << content;
}

std::string uniquePath(const std::string& dir, const std::string& prefix,
    const std::string& suffix) {
    static std::atomic<uint64_t> counter{0};
    return dir + "/" + prefix + std::to_string(getpid()) + "_" + std::to_string(counter++) + suffix;
}

void makeDirectories(const std::string& path) {
    std::filesystem::create_directories(path);
}

void removeAll(const std::string& path) {
    std::error_code ec;
    std::filesystem::remove_all(path, ec);
}

bool fileExists(const std::string& path) {
    std::error_code ec;
    return std::filesystem::exists(path, ec);
}

} // namespace creekdb::check
