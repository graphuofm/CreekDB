// Audit C-3 and m-5: the NVML watch thread when its wait call fails at once, against a stand-in NVML
// (fake_nvml.c: two normal timeouts, then every wait fails immediately, as a driver call does once the device
// state is bad). The loop used to spin at 100% CPU in driver calls for the life of the process.
// The check runs in a child process: the stand-in has to be on the library path before NVML is opened. No GPU is
// used: gpu::startGpuWatch needs none.
#include <dirent.h>
#include <sys/resource.h>
#include <sys/wait.h>
#include <unistd.h>

#include <chrono>
#include <cstdlib>
#include <fstream>
#include <string>
#include <thread>
#include <vector>

#include <gtest/gtest.h>

#include "common/gpu.h"

namespace {

// Names of the threads of this process (m-5).
std::vector<std::string> threadNames() {
    std::vector<std::string> names;
    if (DIR* dir = opendir("/proc/self/task")) {
        while (auto* e = readdir(dir)) {
            if (std::atoi(e->d_name) > 0) {
                std::ifstream in("/proc/self/task/" + std::string(e->d_name) + "/comm");
                std::string name;
                std::getline(in, name);
                names.push_back(name);
            }
        }
        closedir(dir);
    }
    return names;
}

bool watching() {
    for (const auto& name : threadNames()) {
        if (name == "creek-gpuwatch") {
            return true;
        }
    }
    return false;
}

double cpuSeconds() {
    rusage usage{};
    getrusage(RUSAGE_SELF, &usage);
    const auto seconds = [](const timeval& t) { return static_cast<double>(t.tv_sec) + static_cast<double>(t.tv_usec) / 1e6; };
    return seconds(usage.ru_utime) + seconds(usage.ru_stime);
}

void sleepMs(int ms) {
    std::this_thread::sleep_for(std::chrono::milliseconds(ms));
}

} // namespace

// The child: exit code 0 = backed off and stopped.
TEST(GpuWatchChild, Run) {
    if (!std::getenv("CREEKDB_WATCH_CHILD")) {
        GTEST_SKIP() << "runs as the child of GpuWatch.BacksOffAndStopsWhenNvmlFails";
    }
    creekdb::gpu::startGpuWatch(0);
    sleepMs(300);
    if (!watching()) {
        std::_Exit(3); // no thread of that name: the stand-in was not loaded, or the thread is not named
    }
    sleepMs(2000); // the two normal waits are over, every wait fails from here on
    const double before = cpuSeconds();
    sleepMs(2000);
    const double busy = (cpuSeconds() - before) / 2.0;
    std::printf("watch thread while NVML fails: %.1f%% of a core\n", busy * 100);
    std::fflush(stdout);
    if (busy > 0.05) {
        std::_Exit(1);
    }
    // After a few failures in a row the watch ends.
    for (int i = 0; i < 80 && watching(); i++) {
        sleepMs(100);
    }
    std::_Exit(watching() ? 2 : 0);
}

TEST(GpuWatch, BacksOffAndStopsWhenNvmlFails) {
    const std::string self = "/proc/self/exe";
    const pid_t child = fork();
    ASSERT_GE(child, 0);
    if (child == 0) {
        setenv("LD_LIBRARY_PATH", CREEKDB_FAKE_NVML_DIR, 1);
        setenv("CREEKDB_WATCH_CHILD", "1", 1);
        execl(self.c_str(), self.c_str(), "--gtest_filter=GpuWatchChild.Run", static_cast<char*>(nullptr));
        std::_Exit(127);
    }
    int status = 0;
    ASSERT_EQ(waitpid(child, &status, 0), child);
    ASSERT_TRUE(WIFEXITED(status)) << "status " << status;
    EXPECT_EQ(WEXITSTATUS(status), 0) << "1: the watch thread spins while NVML fails; 2: it never stops; 3: no thread named creek-gpuwatch";
}
