#include "main/database_impl.h"

#include <unistd.h>
#ifdef __APPLE__
#include <pthread/qos.h>
#endif

#include <thread>

#include "expression/function_registry.h"

#include "common/gpu.h"
#include "common/log.h"
#include "main/host_threads.h"
#include "processor/admission.h"
#include "storage/transfer.h"

namespace creekdb {

namespace main {

DatabaseImpl::DatabaseImpl(std::string path, SystemConfig config)
    : path_(std::move(path)), config_(config) {
    gpu::initialize(config_.gpuDevice, config_.gpuMemoryLimit);
    if (config_.hostMemoryLimit > 0) {
        gpu::setHostOverflowLimit(config_.hostMemoryLimit);
    }
#ifdef __APPLE__
    if (config_.threadQos != 0) { // CFG-23
        pthread_set_qos_class_self_np(static_cast<qos_class_t>(config_.threadQos), 0);
    }
#endif
    if (config_.maxNumThreads == 0) { // CFG-20
        config_.maxNumThreads = std::max(1u, std::thread::hardware_concurrency());
    }
    setHostThreads(config_.maxNumThreads);
    storage::StorageConfig sc;
    sc.path = inMemory() ? "" : path_;
    sc.readOnly = config_.readOnly;
    sc.upgradeStorage = config_.upgradeStorage;
    sc.gpuCacheBytes = config_.gpuCacheLimit;
    storage::TransferEngine::instance().setDirectStorage(config_.gpuDirectStorage);
    if (config_.segmentSizeLog2) {
        sc.segmentSizeLog2 = config_.segmentSizeLog2;
    }
    if (config_.hostMemoryLimit > 0) { // bufferPoolSize
        sc.hostCacheBytes = config_.hostMemoryLimit;
    } else {
        sc.hostCacheBytes = static_cast<uint64_t>(sysconf(_SC_PHYS_PAGES)) *
                            static_cast<uint64_t>(sysconf(_SC_PAGESIZE)) / 4;
    }
    sc.compression = config_.enableCompression;
    sc.maxDbBytes = config_.maxDBSize;
    sc.autoCheckpoint = config_.autoCheckpoint;
    if (config_.checkpointThreshold > 0) {
        sc.checkpointWalBytes = config_.checkpointThreshold;
    }
    sc.checkpointOnClose = config_.forceCheckpointOnClose;
    sc.throwOnWalReplayFailure = config_.throwOnWalReplayFailure;
    sc.walChecksums = config_.enableChecksums;
    storage_ = storage::StorageManager::open(sc);
    // What the database settings start as: this database's configuration and what the process has now.
    Settings initial(settings_);
    initial.set("threads", Value(static_cast<int64_t>(config_.maxNumThreads)));
    initial.set("auto_checkpoint", Value(storage_->config().autoCheckpoint));
    initial.set("checkpoint_threshold", Value(static_cast<int64_t>(storage_->config().checkpointWalBytes)));
    initial.set("force_checkpoint_on_close", Value(storage_->config().checkpointOnClose));
    initial.set("log_level", Value(std::string(logLevelName(getLogLevel()))));
    initial.set("gpu_max_concurrent_queries",
        Value(static_cast<int64_t>(processor::QueryAdmission::instance().maxConcurrent())));
    CREEKDB_LOG(Info, "database",
        "opened " + (inMemory() ? std::string(":memory:") : path_) + (config_.readOnly ? " read-only" : "") + " on GPU " +
            std::to_string(config_.gpuDevice) + ", device memory limit " + std::to_string(gpu::memoryLimit()) +
            " bytes, storage version " + std::to_string(storage_->storageVersion()));
}

DatabaseImpl::~DatabaseImpl() {
    FunctionRegistry::instance().dropUserFunctions(this); // expression hook: FN-UDF
}

} // namespace main

Database::Database(const std::string& path, SystemConfig config)
    : impl_(std::make_unique<main::DatabaseImpl>(path, config)) {}

Database::~Database() {
    impl_.reset();
    // Audit L-2: what the database held on the device goes back to the driver now, not after the idle delay; a
    // process that closed its database keeps its CUDA context and nothing else.
    gpu::trimMemoryPool(0);
}

const char* libraryVersion() {
    return CREEKDB_VERSION;
}

uint32_t storageVersion() {
    return CREEKDB_STORAGE_VERSION;
}

uint32_t minStorageVersion() {
    return CREEKDB_MIN_STORAGE_VERSION;
}

} // namespace creekdb
