// AP-26: on a machine without a usable NVIDIA GPU, opening a database says so. Two ways to get such a
// machine without having one: no device visible to CUDA, and the driver library gone. The second runs
// the programs in a private mount namespace with libcuda.so.1 replaced by an empty file, so no NVIDIA
// library can load, as on a machine without the driver.
#include <gtest/gtest.h>

#include <optional>

#include "common/gpu.h"
#include "test_util.h"

using apitest::contains;
using apitest::run;
using apitest::RunResult;

namespace {

const std::string NO_DEVICE = "CUDA_VISIBLE_DEVICES= ";

std::string libcudaPath() {
    return run("ldconfig -p | awk '/libcuda\\.so\\.1 .*x86-64/ {print $NF; exit}'").output;
}

// `command` with the driver library hidden. Empty result when this machine does not allow it.
std::optional<RunResult> withoutDriver(const std::string& command) {
    std::string lib = libcudaPath();
    while (!lib.empty() && (lib.back() == '\n' || lib.back() == ' ')) {
        lib.pop_back();
    }
    if (lib.empty()) {
        return run(command); // there is none to hide
    }
    if (run("unshare -rm mount --bind /dev/null " + lib).exitCode != 0) {
        return std::nullopt;
    }
    return run("unshare -rm sh -c 'mount --bind /dev/null " + lib + " && exec " + command + "'");
}

void expectClearMessage(const std::string& text) {
    EXPECT_TRUE(contains(text, "No usable NVIDIA GPU")) << text;
    EXPECT_TRUE(contains(text, "no CPU mode")) << text;
    EXPECT_TRUE(contains(text, "or newer")) << text;
    // Nothing of the plumbing: no CUDA call, no source line.
    EXPECT_FALSE(contains(text, "cudaSetDevice")) << text;
    EXPECT_FALSE(contains(text, ".cpp")) << text;
}

} // namespace

TEST(ApiNoGpu, NoDeviceVisible) {
    auto shell = run(NO_DEVICE + CREEKDB_SHELL_PATH " -c 'RETURN 1'");
    EXPECT_EQ(shell.exitCode, 2) << shell.output;
    expectClearMessage(shell.output);
    EXPECT_TRUE(contains(shell.output, "CUDA_VISIBLE_DEVICES")) << shell.output;

    auto client = run(NO_DEVICE + CREEKDB_CLIENT_PATH);
    EXPECT_EQ(client.exitCode, 0) << client.output; // opened no database
    EXPECT_TRUE(contains(client.output, "C++: ")) << client.output;
    EXPECT_TRUE(contains(client.output, "C: ")) << client.output;
    expectClearMessage(client.output);
}

TEST(ApiNoGpu, DriverLibraryGone) {
    auto shell = withoutDriver(std::string(CREEKDB_SHELL_PATH) + " -c \"RETURN 1\"");
    if (!shell) {
        GTEST_SKIP() << "user namespaces are not available";
    }
    EXPECT_EQ(shell->exitCode, 2) << shell->output;
    expectClearMessage(shell->output);
    EXPECT_TRUE(contains(shell->output, "driver")) << shell->output;
    EXPECT_FALSE(contains(shell->output, "error while loading shared libraries")) << shell->output;

    auto client = withoutDriver(CREEKDB_CLIENT_PATH);
    ASSERT_TRUE(client.has_value());
    EXPECT_EQ(client->exitCode, 0) << client->output;
    EXPECT_TRUE(contains(client->output, "loaded ")) << client->output;
    expectClearMessage(client->output);

    // What needs no database still works.
    auto version = withoutDriver(std::string(CREEKDB_SHELL_PATH) + " --version");
    ASSERT_TRUE(version.has_value());
    EXPECT_EQ(version->exitCode, 0) << version->output;
    EXPECT_TRUE(contains(version->output, CREEKDB_VERSION)) << version->output;
}

// The reason a machine without the driver can load the library at all.
TEST(ApiNoGpu, LibraryDoesNotNeedTheDriverToLoad) {
    auto needed = run(std::string("readelf -d ") + CREEKDB_LIBRARY_PATH + " | grep NEEDED");
    ASSERT_EQ(needed.exitCode, 0) << needed.output;
    EXPECT_FALSE(needed.output.empty());
    EXPECT_FALSE(contains(needed.output, "libcuda.so")) << needed.output;
}

TEST(ApiNoGpu, GpuThatDoesNotExist) {
    auto shell = run(std::string(CREEKDB_SHELL_PATH) + " --gpu-device 99 -c 'RETURN 1'");
    EXPECT_EQ(shell.exitCode, 2) << shell.output;
    EXPECT_TRUE(contains(shell.output, "There is no GPU 99")) << shell.output;
    EXPECT_TRUE(contains(shell.output, "this machine has")) << shell.output;
}

// A GPU too old to run the kernels. There is none here, so this checks the decision and its message.
TEST(ApiNoGpu, GpuTooOld) {
    using creekdb::gpu::unsupportedDeviceMessage;
    const auto tooOld = unsupportedDeviceMessage(1, "Tesla K80", 3, 7);
    EXPECT_TRUE(contains(tooOld, "GPU 1 (Tesla K80)")) << tooOld;
    EXPECT_TRUE(contains(tooOld, "sm_37")) << tooOld;
    EXPECT_TRUE(contains(tooOld, "Volta (sm_70) or newer")) << tooOld;
    // D10: the floor is sm_70 whatever the build; Pascal is refused even by a build with sm_60 code.
    const auto pascal = unsupportedDeviceMessage(0, "Tesla P100", 6, 0, 60);
    EXPECT_TRUE(contains(pascal, "RAPIDS does not support Pascal")) << pascal;
    // A release build (oldest architecture sm_70) accepts V100, T4, A100, L4 and H100.
    EXPECT_EQ(unsupportedDeviceMessage(0, "Tesla V100", 7, 0, 70), "");
    EXPECT_EQ(unsupportedDeviceMessage(0, "Tesla T4", 7, 5, 70), "");
    EXPECT_EQ(unsupportedDeviceMessage(0, "A100", 8, 0, 70), "");
    EXPECT_EQ(unsupportedDeviceMessage(0, "L4", 8, 9, 70), "");
    EXPECT_EQ(unsupportedDeviceMessage(0, "H100", 9, 0, 70), "");
    // A development build for sm_86 only refuses what it has no code for, and says how to get it.
    const auto devBuild = unsupportedDeviceMessage(0, "Tesla T4", 7, 5, 86);
    EXPECT_TRUE(contains(devBuild, "this build of creekdb needs sm_86 or newer")) << devBuild;
    EXPECT_TRUE(contains(devBuild, "CUDA_ARCH=release")) << devBuild;
    EXPECT_EQ(unsupportedDeviceMessage(0, "RTX A5000", 8, 6), "");
    EXPECT_EQ(unsupportedDeviceMessage(0, "H100", 9, 0), "");
}

TEST(ApiNoGpu, MessagesForEachCause) {
    using creekdb::gpu::noGpuMessage;
    EXPECT_TRUE(contains(noGpuMessage(cudaErrorNoDevice, nullptr), "No CUDA device was found")) << noGpuMessage(cudaErrorNoDevice, nullptr);
    EXPECT_TRUE(contains(noGpuMessage(cudaErrorNoDevice, "3"), "CUDA_VISIBLE_DEVICES=\"3\""));
    EXPECT_TRUE(contains(noGpuMessage(cudaErrorInsufficientDriver, nullptr), "driver"));
    EXPECT_TRUE(contains(noGpuMessage(cudaErrorInitializationError, nullptr), "cudaErrorInitializationError"));
}
