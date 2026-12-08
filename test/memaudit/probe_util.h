// memaudit: shared helpers of the GPU memory probes (test/memaudit). Not part of the engine.
#pragma once

#include <dlfcn.h>
#include <unistd.h>

#include <atomic>
#include <chrono>
#include <cstdint>
#include <cstdio>
#include <cstring>
#include <fstream>
#include <functional>
#include <iostream>
#include <memory>
#include <sstream>
#include <string>
#include <thread>
#include <vector>

#include <cuda_runtime_api.h>

#include "common/gpu.h"
#include "creekdb/creekdb.h"

namespace probe {

using Clock = std::chrono::steady_clock;
inline double msSince(Clock::time_point t) {
    return std::chrono::duration<double, std::milli>(Clock::now() - t).count();
}
inline double mib(uint64_t bytes) {
    return static_cast<double>(bytes) / (1 << 20);
}

// Device memory of this process as nvidia-smi reports it (NVML, per process).
class Nvml {
public:
    Nvml() {
        lib_ = dlopen("libnvidia-ml.so.1", RTLD_NOW);
        if (!lib_) {
            return;
        }
        auto init = sym<int (*)()>("nvmlInit_v2");
        auto handle = sym<int (*)(unsigned, void**)>("nvmlDeviceGetHandleByIndex_v2");
        running_ = sym<int (*)(void*, unsigned*, ProcessInfo*)>("nvmlDeviceGetComputeRunningProcesses_v3");
        if (!init || !handle || init() != 0 || handle(0, &device_) != 0) {
            device_ = nullptr;
        }
    }
    bool ok() const { return device_ && running_; }
    // Bytes; 0 when the process has no context yet.
    uint64_t processBytes(unsigned pid = static_cast<unsigned>(getpid())) const {
        if (!ok()) {
            return 0;
        }
        unsigned count = 64;
        ProcessInfo list[64];
        if (running_(device_, &count, list) != 0) {
            return 0;
        }
        for (unsigned i = 0; i < count && i < 64; i++) {
            if (list[i].pid == pid) {
                return list[i].usedGpuMemory;
            }
        }
        return 0;
    }

private:
    struct ProcessInfo {
        unsigned int pid;
        unsigned long long usedGpuMemory;
        unsigned int gpuInstanceId;
        unsigned int computeInstanceId;
    };
    template <typename F>
    F sym(const char* name) {
        return reinterpret_cast<F>(dlsym(lib_, name));
    }
    void* lib_ = nullptr;
    void* device_ = nullptr;
    int (*running_)(void*, unsigned*, ProcessInfo*) = nullptr;
};

// Samples the process's device memory (NVML) in a thread; peak() is the most seen since reset().
class Sampler {
public:
    explicit Sampler(int intervalMicros = 500) : interval_(intervalMicros) {
        thread_ = std::thread([this] {
            while (!stop_) {
                auto now = nvml_.processBytes();
                last_ = now;
                auto p = peak_.load();
                while (now > p && !peak_.compare_exchange_weak(p, now)) {
                }
                samples_++;
                std::this_thread::sleep_for(std::chrono::microseconds(interval_));
            }
        });
    }
    ~Sampler() {
        stop_ = true;
        thread_.join();
    }
    uint64_t now() const { return nvml_.processBytes(); }
    uint64_t peak() const { return peak_; }
    uint64_t samples() const { return samples_; }
    void reset() { peak_ = nvml_.processBytes(); }

private:
    Nvml nvml_;
    int interval_;
    std::atomic<bool> stop_{false};
    std::atomic<uint64_t> peak_{0}, last_{0}, samples_{0};
    std::thread thread_;
};

inline std::string readFile(const std::string& path) {
    std::ifstream in(path);
    std::stringstream s;
    s << in.rdbuf();
    return s.str();
}

// schema.cypher + copy.cypher of a benchmark/datagen directory.
inline std::vector<std::string> loadStatements(const std::string& dir) {
    std::vector<std::string> out;
    for (const char* file : {"schema.cypher", "copy.cypher"}) {
        std::string text = readFile(dir + "/" + file);
        const std::string key = "${DATASET_DIR}";
        for (auto at = text.find(key); at != std::string::npos; at = text.find(key, at + dir.size())) {
            text.replace(at, key.size(), dir);
        }
        std::stringstream lines(text);
        std::string statement;
        for (std::string line; std::getline(lines, line);) {
            if (line.empty() || line.rfind("//", 0) == 0) {
                continue;
            }
            statement += line + " ";
            if (line.find(';') != std::string::npos) {
                out.push_back(statement.substr(0, statement.find_last_of(';')));
                statement.clear();
            }
        }
    }
    return out;
}

struct Out {
    bool ok = false;
    std::string text; // rows, or the error
    uint64_t rows = 0;
};

inline Out run(creekdb::Connection& c, const std::string& q, bool fetch = true) {
    Out o;
    try {
        auto r = c.query(q);
        o.ok = r->isSuccess();
        if (!o.ok) {
            o.text = r->getErrorMessage();
        } else {
            o.rows = r->getNumRows();
            if (fetch) {
                o.text = r->toString();
            }
        }
    } catch (const std::exception& e) {
        o.ok = false;
        o.text = std::string("EXCEPTION: ") + e.what();
    }
    return o;
}

inline void must(creekdb::Connection& c, const std::string& q) {
    auto o = run(c, q);
    if (!o.ok) {
        std::cerr << "FAILED: " << q.substr(0, 200) << "\n  " << o.text << "\n";
        std::exit(3);
    }
}

inline std::string arg(int argc, char** argv, const char* name, const std::string& fallback = "") {
    for (int i = 2; i + 1 < argc; i++) {
        if (std::strcmp(argv[i], name) == 0) {
            return argv[i + 1];
        }
    }
    return fallback;
}

// A 2-D float32 or 1-D int64 .npy file.
inline void writeNpy(const std::string& path, const std::string& descr, const std::string& shape, const void* data, size_t bytes) {
    std::string header = "{'descr': '" + descr + "', 'fortran_order': False, 'shape': " + shape + ", }";
    size_t total = 10 + header.size() + 1;
    header += std::string((64 - total % 64) % 64, ' ');
    header += '\n';
    std::ofstream out(path, std::ios::binary);
    const char magic[] = {'\x93', 'N', 'U', 'M', 'P', 'Y', 1, 0};
    out.write(magic, 8);
    uint16_t len = static_cast<uint16_t>(header.size());
    out.write(reinterpret_cast<const char*>(&len), 2);
    out.write(header.data(), static_cast<std::streamsize>(header.size()));
    out.write(static_cast<const char*>(data), static_cast<std::streamsize>(bytes));
}


} // namespace probe
