// Review 3, C-H1 (SPEC_DECISIONS CW15): how a host thread that used the GPU can end. A standalone CUDA program, not
// part of the build (it holds the GPU for a few seconds a round; nothing in it faults the GPU):
//   nvcc -O2 -arch=sm_86 -std=c++17 -o threadexit_probe threadexit_probe.cu -lpthread
//   timeout -s KILL 12 ./threadexit_probe <plain|dtor-log|dtor-sync|raw-exit> [kernel seconds] [rounds] [free]
// A thread launches a kernel on its per-thread default stream and returns without waiting; with `free` it also
// leaves a stream-ordered free (cudaFreeAsync, what every RMM deallocation is) behind the kernel. Measured
// 2026-11-10 on the RTX A5000, CUDA 12.6, healthy context, 2 s kernel:
//   plain            join returns at once, the kernel completes later, the result is right
//   plain free       the thread never finishes exiting (join had not returned after 12 s; the kernel takes 1.8 s)
//   dtor-log free    the same; the thread_local destructor ran first, so it runs before the runtime's clean-up
//   dtor-sync        join returns when the kernel is done (what gpu::drainThreadStream does on a healthy context)
//   raw-exit free    the thread_local destructor ends the thread with syscall(SYS_exit): join returns at once, the
//                    kernel completes with the right result, the process goes on using CUDA and exits with 0
// A context that is really lost was not tried: that needs a fault on the shared GPU.
#include <atomic>
#include <chrono>
#include <cstdio>
#include <cstdlib>
#include <cstring>
#include <string>
#include <thread>
#include <ctime>
#include <sys/syscall.h>
#include <unistd.h>
#include <cuda_runtime_api.h>

namespace {
__global__ void spin(unsigned long long iterations, unsigned long long* out) {
    unsigned long long x = threadIdx.x + 1;
    for (unsigned long long i = 0; i < iterations; i++) {
        x = x * 6364136223846793005ULL + 1442695040888963407ULL;
    }
    atomicAdd(out, x != 0 ? 1ULL : 0ULL);
}
double now() {
    return std::chrono::duration<double>(std::chrono::steady_clock::now().time_since_epoch()).count();
}
double cpu() {
    timespec t;
    clock_gettime(CLOCK_PROCESS_CPUTIME_ID, &t);
    return t.tv_sec + t.tv_nsec * 1e-9;
}
void check(cudaError_t e, const char* what) {
    if (e != cudaSuccess) {
        std::printf("CUDA error in %s: %s\n", what, cudaGetErrorName(e));
        std::fflush(stdout);
        std::_Exit(3);
    }
}
std::string mode;
std::atomic<double> returned{0}, dtorAt{0};
struct AtExit {
    ~AtExit() {
        dtorAt = now();
        if (mode == "dtor-sync") {
            (void)cudaStreamSynchronize(cudaStreamPerThread);
        } else if (mode == "raw-exit") {
            ::syscall(SYS_exit, 0);
        }
    }
};
} // namespace

int main(int argc, char** argv) {
    mode = argc > 1 ? argv[1] : "plain";
    const double seconds = argc > 2 ? std::atof(argv[2]) : 2.0;
    const int rounds = argc > 3 ? std::atoi(argv[3]) : 2;
    const bool withFree = argc > 4 && std::string(argv[4]) == "free";
    std::setvbuf(stdout, nullptr, _IOLBF, 0);
    check(cudaSetDevice(0), "cudaSetDevice");
    unsigned long long* out = nullptr;
    check(cudaMalloc(&out, sizeof(*out)), "cudaMalloc");
    // Calibrate: iterations for `seconds`.
    unsigned long long iterations = 200000000ULL;
    {
        const double t = now();
        spin<<<1, 32>>>(iterations, out);
        check(cudaDeviceSynchronize(), "calibrate");
        const double took = now() - t;
        iterations = static_cast<unsigned long long>(iterations * seconds / took);
        std::printf("calibration: %.2f s for 2e8 iterations; using %llu\n", took, iterations);
    }
    for (int round = 0; round < rounds; round++) {
        check(cudaMemset(out, 0, sizeof(*out)), "memset");
        const double start = now();
        std::thread t([&] {
            check(cudaSetDevice(0), "cudaSetDevice");
            if (mode != "plain") {
                thread_local AtExit atExit;
                (void)&atExit;
            }
            void* b = nullptr;
            if (withFree) {
                check(cudaMallocAsync(&b, 64 << 20, cudaStreamPerThread), "thread allocate");
                check(cudaMemsetAsync(b, 0, 64 << 20, cudaStreamPerThread), "thread memset");
            }
            spin<<<1, 32, 0, cudaStreamPerThread>>>(iterations, out);
            if (withFree) {
                check(cudaFreeAsync(b, cudaStreamPerThread), "thread free");
            }
            returned = now();
        });
        const double c0 = cpu();
        t.join();
        const double joined = now();
        const double c1 = cpu();
        check(cudaDeviceSynchronize(), "device sync");
        const double synced = now();
        unsigned long long sum = 0;
        check(cudaMemcpy(&sum, out, sizeof(sum), cudaMemcpyDeviceToHost), "memcpy");
        std::printf("round %d %s: body returned at %.3f s, destructor at %.3f s, join returned at %.3f s (cpu %.3f s meanwhile), "
                    "kernel done at %.3f s, result %s\n",
            round, mode.c_str(), returned - start, mode == "plain" ? -1.0 : dtorAt - start, joined - start, c1 - c0, synced - start,
            sum == 32 ? "right" : "WRONG");
    }
    check(cudaFree(out), "cudaFree");
    std::printf("leaving main\n");
    return 0;
}
