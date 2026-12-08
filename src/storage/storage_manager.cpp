#include "storage/storage_manager.h"
#include "processor/exec_context.h"

#include "common/log.h"
#include "common/thread_name.h"

#include <fcntl.h>
#include <sys/stat.h>
#include <sys/file.h>
#include <unistd.h>

#include <csignal>
#include <cstdlib>
#include <cerrno>
#include <chrono>
#include <condition_variable>
#include <cstring>
#include <filesystem>
#include <fstream>
#include <set>

#include <cudf/io/parquet.hpp>
#include <cudf/io/parquet_metadata.hpp>
#include <cudf/table/table_view.hpp>
#include <cudf/unary.hpp>

#include "catalog/serializer.h"
#include "common/datetime.h"
#include "common/gpu.h"
#include "storage/buffer_manager.h"
#include "storage/column_util.h"
#include "storage/delta_store.h"
#include "storage/memory_governor.h"
#include "storage/secondary_index.h"
#include "storage/table_data.h"
#include "storage/table_ops.h"
#include "storage/temporal_codec.h"
#include "storage/temporal_store.h"
#include "storage/wal.h"

namespace fs = std::filesystem;

namespace creekdb::storage {

namespace {

constexpr uint32_t MANIFEST_MAGIC = 0x464D4747; // "GGMF"
// 5: the sorted property indexes on pages (IX-10) after the primary-key indexes. 4 still reads.
constexpr uint32_t MANIFEST_VERSION = 5;

// Failure injection for tests: storageFailAt(point) makes the next arrival at that point throw
// std::bad_alloc, as a host allocation failing there would; storagePauseAt(point) holds the next
// arrival until storageResume(). Every crash point is such a point too.
std::mutex failPointMutex;
std::condition_variable failPointCv;
std::string failPointWanted;
std::string pausePointWanted;
bool pausePointReached = false;

void failPoint(const char* point) {
    std::unique_lock lock(failPointMutex);
    if (!failPointWanted.empty() && failPointWanted == point) {
        failPointWanted.clear();
        throw std::bad_alloc();
    }
    if (!pausePointWanted.empty() && pausePointWanted == point) {
        pausePointReached = true;
        failPointCv.notify_all();
        failPointCv.wait(lock, [] { return pausePointWanted.empty(); });
    }
}

// Crash injection for tests (TR-15): CREEKDB_STORAGE_CRASH_AT=<point> kills the process with SIGKILL
// when execution reaches that point.
// CREEKDB_STORAGE_CRASH_SKIP=<n> lets the point pass n times first.
// D-26: only in builds with the tests (CREEKDB_CRASH_INJECTION, off in packaged builds): an environment
// variable must not be able to kill a production process in the middle of a commit.
void crashPoint(const char* point) {
#ifdef CREEKDB_CRASH_INJECTION
    static const char* wanted = std::getenv("CREEKDB_STORAGE_CRASH_AT");
    static std::atomic<int> remaining{std::getenv("CREEKDB_STORAGE_CRASH_SKIP")
                                          ? std::atoi(std::getenv("CREEKDB_STORAGE_CRASH_SKIP"))
                                          : 0};
    if (wanted && std::strcmp(wanted, point) == 0 && remaining-- <= 0) {
        ::kill(::getpid(), SIGKILL);
    }
#endif
    failPoint(point);
}

int64_t nowMicros() {
    return std::chrono::duration_cast<std::chrono::microseconds>(
        std::chrono::system_clock::now().time_since_epoch())
        .count();
}

// Writes a file atomically: temp file, fsync, rename, fsync directory. Every write, fsync and close
// is checked (KERN-A2): a short CURRENT or manifest must never be renamed into place.
void writeFileAtomic(const std::string& dir, const std::string& name,
    const std::vector<char>& bytes, bool* directorySynced = nullptr) {
    writeFileDurably(dir, name, bytes, directorySynced);
}

// KERN-A3: a data file written by a checkpoint must read back before a manifest names it: the footer
// parses (a truncated file has none) and holds the rows and columns that were written.
void verifyParquetFile(const std::string& path, cudf::size_type rows, int columns) {
    cudf::io::parquet_metadata meta = [&] {
        try {
            return cudf::io::read_parquet_metadata(cudf::io::source_info{path});
        } catch (const std::exception& e) {
            throw StorageException("The checkpoint's data file " + path + " does not read back: " + e.what());
        }
    }();
    if (meta.num_rows() != rows) {
        throw StorageException("The checkpoint's data file " + path + " reads back with " +
                               std::to_string(meta.num_rows()) + " rows instead of " + std::to_string(rows) + ".");
    }
    const auto found = static_cast<int>(meta.schema().root().num_children());
    if (found != columns) {
        throw StorageException("The checkpoint's data file " + path + " reads back with " + std::to_string(found) +
                               " columns instead of " + std::to_string(columns) + ".");
    }
}

constexpr uint64_t MAX_MANIFEST_BYTES = uint64_t{1} << 30;

// D-17: `limit` is far above what the file can honestly hold; a damaged (or sparse) file is refused
// instead of being read whole into memory.
std::vector<char> readFile(const std::string& path, uint64_t limit) {
    std::error_code ec;
    if (!fs::is_regular_file(path, ec)) {
        throw StorageException("Cannot read " + path + ": it is not a regular file.");
    }
    const auto size = fs::file_size(path, ec);
    if (ec || size > limit) {
        throw StorageException("Cannot read " + path + ": it has " + (ec ? "an unknown number of" : std::to_string(size)) +
                               " bytes, more than the " + std::to_string(limit) + " such a file can have. It is damaged.");
    }
    std::ifstream in(path, std::ios::binary);
    if (!in) {
        throw StorageException("Cannot read " + path + ".");
    }
    std::vector<char> bytes(size);
    in.read(bytes.data(), static_cast<std::streamsize>(size));
    bytes.resize(static_cast<size_t>(in.gcount()));
    return bytes;
}

// Review M4 (2026-11-10): a log truncated after a corrupted record (throwOnWalReplayFailure = false)
// keeps, in <log>.lost, the commit time of its last good record. The commits between that and the next
// record are lost, so AS OF in there has no known state once the log is archived as a complete delta.
// The marker follows the log when it is archived and goes when the log is emptied or removed.
std::string lostMarker(const std::string& walPath) {
    return walPath + ".lost";
}

std::optional<int64_t> readLostMarker(const std::string& walPath) {
    if (!fs::exists(lostMarker(walPath))) {
        return std::nullopt;
    }
    auto text = readFile(lostMarker(walPath), 4096);
    return std::stoll(std::string(text.begin(), text.end()));
}

void moveLostMarker(const std::string& from, const std::string& to) {
    std::error_code ec;
    if (fs::exists(lostMarker(from), ec)) {
        fs::rename(lostMarker(from), lostMarker(to));
    }
}

void removeLostMarker(const std::string& walPath) {
    std::error_code ec;
    fs::remove(lostMarker(walPath), ec);
}

// A column as it goes into a data file. Parquet has no seconds: the writer multiplies TIMESTAMP_SEC to
// milliseconds, which overflows on the -infinity of a valid-time column. Stored as its plain INT64
// (conformToType takes it back), any value comes back exactly.
cudf::column_view fileView(const cudf::column_view& column) {
    if (column.type().id() == cudf::type_id::TIMESTAMP_SECONDS) {
        return cudf::bit_cast(column, cudf::data_type{cudf::type_id::INT64});
    }
    if (column.num_children() == 0 || column.type().id() == cudf::type_id::STRING) {
        return column;
    }
    std::vector<cudf::column_view> children;
    for (int i = 0; i < column.num_children(); i++) {
        children.push_back(fileView(column.child(i)));
    }
    return cudf::column_view(column.type(), column.size(), column.head(), column.null_mask(),
        column.null_count(), column.offset(), children);
}

void writeStats(catalog::BinaryWriter& w, const ColumnStats& s) {
    w.writeValue(s.min);
    w.writeValue(s.max);
    w.write(s.nullCount);
    w.write(s.distinctCount);
}

ColumnStats readStats(catalog::BinaryReader& r) {
    ColumnStats s;
    s.min = r.readValue();
    s.max = r.readValue();
    s.nullCount = r.read<uint64_t>();
    s.distinctCount = r.read<uint64_t>();
    return s;
}

} // namespace

void storageCrashPoint(const char* point) {
    crashPoint(point);
}

void storageFailAt(const std::string& point) {
    std::lock_guard lock(failPointMutex);
    failPointWanted = point;
}

void storagePauseAt(const std::string& point) {
    std::lock_guard lock(failPointMutex);
    pausePointWanted = point;
    pausePointReached = false;
}

bool storagePaused(std::chrono::milliseconds wait) {
    std::unique_lock lock(failPointMutex);
    return failPointCv.wait_for(lock, wait, [] { return pausePointReached; });
}

void storageResume() {
    std::lock_guard lock(failPointMutex);
    pausePointWanted.clear();
    failPointCv.notify_all();
}

// ---------------------------------------------------------------- open / close

StorageManager::StorageManager(const StorageConfig& config) : config_(config) {
    inMemory_ = config_.path.empty() || config_.path == ":memory:";
}

void StorageManager::setCheckpointPolicy(bool autoCheckpoint, uint64_t walBytes, bool onClose) {
    std::lock_guard lock(mutex_);
    config_.autoCheckpoint = autoCheckpoint;
    config_.checkpointWalBytes = walBytes;
    config_.checkpointOnClose = onClose;
}

uint64_t StorageManager::bytesOnDisk() const {
    if (inMemory_) {
        return 0;
    }
    uint64_t total = 0;
    std::error_code ec;
    for (const auto& f : fs::recursive_directory_iterator(config_.path, ec)) {
        if (f.is_regular_file(ec)) {
            total += f.file_size(ec);
        }
    }
    return total;
}

namespace {

// How long a reader, writer or checkpoint waits for another thread's merge (normally milliseconds).
constexpr auto MERGE_WAIT = std::chrono::seconds(60);
// How long closing waits for the merge thread before it asks whether the GPU context is lost.
constexpr auto ABANDON_AFTER = std::chrono::seconds(2);

// Managers whose merge thread is running, for the exit handler (see StorageManager::stopMergeThread).
std::mutex& liveMutex() {
    static std::mutex m;
    return m;
}
std::set<StorageManager*>& liveManagers() {
    static std::set<StorageManager*> s;
    return s;
}
void stopAllMergeThreads() {
    std::vector<StorageManager*> live;
    {
        std::lock_guard lock(liveMutex());
        live.assign(liveManagers().begin(), liveManagers().end());
    }
    for (auto* m : live) {
        m->stopMergeThreadForExit();
    }
}

} // namespace

void StorageManager::stopMergeThreadForExit() {
    stopCheckpointThread();
    stopMergeThread();
}

void StorageManager::stopCheckpointThread() {
    if (!checkpointThread_.joinable()) {
        return;
    }
    if (::getpid() != process_) {
        checkpointThread_.join(); // a forked child: the thread is not here (gpu::Thread::join detaches)
        return;
    }
    {
        std::lock_guard lock(ckpt_->mutex);
        ckpt_->stop = true;
    }
    ckpt_->cv.notify_all();
    // A checkpoint already running finishes first (it cannot be cut short without leaving files behind).
    if (checkpointThread_.join() == gpu::Thread::Ended::ABANDONED) {
        checkpointThreadAbandoned_ = true;
        CREEKDB_LOG(Error, "storage", "The GPU context is lost and the automatic checkpoint thread is stuck in a GPU "
                                   "call: the database closes without it. Its commits are in the WAL.");
    }
}

void StorageManager::requestAutoCheckpoint() {
    {
        std::lock_guard lock(ckpt_->mutex);
        if (ckpt_->stop) {
            return;
        }
        ckpt_->pending = true;
    }
    ckpt_->cv.notify_all();
}

StorageManager::AutoCheckpointStats StorageManager::autoCheckpointStats() const {
    std::lock_guard lock(ckpt_->mutex);
    return ckpt_->stats;
}

bool StorageManager::waitForAutoCheckpoint(std::chrono::milliseconds timeout) {
    std::unique_lock lock(ckpt_->mutex);
    return ckpt_->idleCv.wait_for(lock, timeout, [&] {
        return ckpt_->stop || !ckpt_->started || (!ckpt_->pending && !ckpt_->running && !ckpt_->retryBusy);
    });
}

void StorageManager::setAutoCheckpointHookForTests(std::function<void()> hook) {
    std::lock_guard lock(ckpt_->mutex);
    ckpt_->hook = std::move(hook);
}

void StorageManager::noteCheckpointSucceeded() {
    std::lock_guard lock(ckpt_->mutex);
    ckpt_->stats.failuresInARow = 0;
}

void StorageManager::checkpointLoop(std::shared_ptr<CheckpointControl> control) {
    auto& c = *control;
    constexpr auto BUSY_RETRY = std::chrono::milliseconds(50);
    // Busy this long (the slot always taken when the thread looked): new writers then wait behind the checkpoint.
    constexpr auto WANT_AFTER = std::chrono::seconds(1);
    constexpr auto WANT_WAIT = std::chrono::milliseconds(200); // a slice of the wait for the slot, then `stop` again
    constexpr uint64_t MAX_STEP = 8; // backoff of at most 2^8 = 256 s
    // Stops asking for the slot ahead of new writers.
    const auto unwant = [&] {
        std::lock_guard l(mutex_);
        if (checkpointWanted_) {
            checkpointWanted_ = false;
            writerDone_.notify_all();
        }
    };
    std::unique_lock lock(c.mutex);
    for (;;) {
        if (c.retryBusy && !c.pending) {
            c.cv.wait_for(lock, BUSY_RETRY, [&] { return c.stop || c.pending; });
        } else {
            c.cv.wait(lock, [&] { return c.stop || c.pending; });
        }
        if (c.stop) {
            break;
        }
        c.pending = false;
        c.retryBusy = false;
        c.running = true;
        const auto hook = c.hook;
        const uint64_t inARow = c.stats.failuresInARow;
        const auto retryAt = c.retryAt;
        const uint64_t retryWal = c.retryWalBytes;
        const auto busySince = c.busySince;
        lock.unlock();
        bool busy = false, ran = false, backedOff = false, wanted = false;
        std::string error;
        uint64_t walBytes = 0, threshold = 0;
        if (!gpu::contextLost()) {
            bool past = false;
            {
                std::lock_guard l(mutex_);
                walBytes = wal_ ? wal_->size() : 0;
                threshold = config_.checkpointWalBytes;
                past = wal_ && config_.autoCheckpoint && walBytes > threshold;
            }
            if (past && inARow > 0 && std::chrono::steady_clock::now() < retryAt && walBytes < retryWal) {
                backedOff = true;
            } else if (past) {
                ran = true;
                try {
                    if (hook) {
                        hook();
                    }
                    gpu::bindThread();
                    // KERN-B9 review P1: the checkpoint builds Parquet and index data on the device, so it holds an
                    // admission ticket like a statement: a statement retried alone after running out of memory
                    // waits for it. Ticket first, then the writer slot without blocking (or for short slices
                    // once wanted): a statement holding a ticket and waiting for the slot is never waited for
                    // while this thread holds the slot.
                    auto ticket = MemoryGovernor::instance().admit([&] {
                        std::lock_guard l(c.mutex);
                        if (c.stop) {
                            throw RuntimeException("The database is closing.");
                        }
                    });
                    const bool want = busySince != std::chrono::steady_clock::time_point{} &&
                                      std::chrono::steady_clock::now() - busySince >= WANT_AFTER;
                    if (want) {
                        std::lock_guard l(mutex_);
                        checkpointWanted_ = true; // review P2: new writers wait behind this checkpoint
                        wanted = true;
                    }
                    busy = !checkpointImpl(want ? WANT_WAIT : std::chrono::milliseconds(0), true);
                } catch (const std::exception& e) {
                    error = e.what();
                    if (error.empty()) {
                        error = "unknown error";
                    }
                }
                if (gpu::Thread::thisThreadAbandoned()) {
                    return; // review C1: the manager may be gone; touch nothing of it
                }
            }
        }
        if (!busy) {
            unwant(); // taken by the checkpoint, or no longer needed
        }
        lock.lock();
        if (c.stop && busy) {
            lock.unlock();
            unwant();
            lock.lock();
        }
        if (backedOff) {
            c.stats.backoffSkips++;
        }
        if (ran && busy) {
            c.stats.busySkips++;
            c.retryBusy = true;
            if (c.busySince == std::chrono::steady_clock::time_point{}) {
                c.busySince = std::chrono::steady_clock::now();
            }
        } else {
            c.busySince = {};
            if (ran) {
                c.stats.runs++;
                c.stats.wantedRuns += wanted && error.empty() ? 1 : 0;
            }
        }
        if (ran && !error.empty() && !c.stop) {
            c.stats.failures++;
            const uint64_t k = ++c.stats.failuresInARow;
            const uint64_t step = std::min<uint64_t>(k - 1, MAX_STEP);
            const auto delay = std::chrono::seconds(uint64_t{1} << step);
            c.retryAt = std::chrono::steady_clock::now() + delay;
            {
                std::lock_guard l(mutex_);
                walBytes = wal_ ? wal_->size() : walBytes;
            }
            c.retryWalBytes = walBytes > UINT64_MAX / 4 ? UINT64_MAX : 2 * walBytes + threshold;
            // G-16: said, once per backoff step, not swallowed: while checkpoints fail the log grows.
            CREEKDB_LOG(Warn, "storage", "Automatic checkpoint of " + config_.path + " failed (" + error +
                                          "); the commits are durable in the WAL, which is now " +
                                          std::to_string(walBytes) + " bytes and keeps growing until a checkpoint "
                                          "succeeds. Failure " + std::to_string(k) + " in a row: the next automatic "
                                          "attempt in " + std::to_string(delay.count()) + " s or once the WAL "
                                          "reaches " + std::to_string(c.retryWalBytes) + " bytes; CHECKPOINT runs "
                                          "at once.");
        }
        c.running = false;
        c.idleCv.notify_all();
    }
    c.running = false;
    c.idleCv.notify_all();
    lock.unlock();
    unwant();
}

void StorageManager::stopMergeThread() {
    if (::getpid() != process_) {
        // A forked child (review 3, C-H2) that leaves through exit(), or destroys its copy of the database: the
        // merge thread does not exist here, and its mutex may have been held at the fork by a thread that is not
        // here to release it. Nothing to stop, nothing to wait for (gpu::Thread::join detaches at once).
        if (mergeThread_.joinable()) {
            mergeThread_.join();
        }
        return;
    }
    if (mergeThread_.joinable()) {
        {
            std::lock_guard lock(merge_->mutex);
            merge_->stop = true;
        }
        merge_->cv.notify_all();
        // EE-35 (gpu::Thread): on a lost context the thread does not end (its stream can never drain, and a thread
        // that returns with work queued never finishes exiting: this join once waited the 900 s of a test timeout).
        // It parks, or is abandoned when it is stuck in a CUDA call; either way the manager goes on without it. The
        // thread keeps its own state (MergeControl) and touches nothing of the manager afterwards.
        if (mergeThread_.join() == gpu::Thread::Ended::ABANDONED) {
            CREEKDB_LOG(Error, "storage", "The GPU context is lost and the thread merging CPU writes is stuck in a GPU "
                                       "call: the database closes without it. Its commits are in the WAL.");
        }
    }
    std::lock_guard lock(liveMutex());
    liveManagers().erase(this);
}

void StorageManager::setMergeHookForTests(std::function<void()> hook) {
    std::lock_guard lock(merge_->mutex);
    merge_->hook = std::move(hook);
}

std::unique_ptr<StorageManager> StorageManager::open(const StorageConfig& config) {
    if (!gpu::isInitialized()) {
        gpu::initialize(0, 0);
    }
    if (config.segmentSizeLog2 > 30) {
        // cudf::size_type counts a segment's rows, and row versions are one array per segment.
        throw StorageException("Segments of 2^" + std::to_string(config.segmentSizeLog2) +
                               " rows are not supported: at most 2^30.");
    }
    std::unique_ptr<StorageManager> manager(new StorageManager(config));
    auto deviceLimit = config.gpuCacheBytes ? config.gpuCacheBytes : gpu::memoryLimit() / 2;
    auto hostLimit = config.hostCacheBytes
                         ? config.hostCacheBytes
                         : static_cast<uint64_t>(::sysconf(_SC_PHYS_PAGES)) *
                               static_cast<uint64_t>(::sysconf(_SC_PAGESIZE)) / 4;
    auto& path = manager->config_.path;
    manager->bufferManager_ = std::make_unique<BufferManager>(
        manager->inMemory_ || config.readOnly ? std::string() : path, deviceLimit, hostLimit,
        config.compression);
    if (!manager->inMemory_) {
        manager->bufferManager_->setDataDirectory(path);
    }
    // GM-11: where the GPU addresses host memory coherently, the host tier needs no uploads.
    int coherent = 0;
    auto device = 0;
    if (cudaGetDevice(&device) == cudaSuccess &&
        cudaDeviceGetAttribute(&coherent, cudaDevAttrPageableMemoryAccessUsesHostPageTables, device) ==
            cudaSuccess &&
        coherent) {
        manager->bufferManager_->setDirectHostAccess(true);
    }
    if (auto force = std::getenv("CREEKDB_DIRECT_HOST_ACCESS")) {
        manager->bufferManager_->setDirectHostAccess(std::strcmp(force, "1") == 0);
    }
    manager->recover();
    if (!config.readOnly) {
        manager->delta_ = std::make_unique<DeltaStore>(*manager, manager->committed_->commitTs);
        manager->merge_->intervalMs = config.deltaMergeIntervalMs;
        {
            // Registered after CUDA initialized (gpu::initialize above): atexit handlers run last-in first-out,
            // so this one runs before the runtime's own teardown. Both statics exist before the registration:
            // objects constructed after it would be destroyed before the handler runs.
            auto& live = liveManagers();
            std::lock_guard lock(liveMutex());
            static const bool registered = (std::atexit(stopAllMergeThreads), true);
            (void)registered;
            live.insert(manager.get());
        }
        manager->mergeThread_ = gpu::Thread("creek-merge", [m = manager.get(), c = manager->merge_] { m->mergeLoop(c); });
        if (!manager->inMemory_) {
            manager->ckpt_->started = true;
            manager->checkpointThread_ =
                gpu::Thread("creek-ckpt", [m = manager.get(), c = manager->ckpt_] { m->checkpointLoop(c); });
        }
    }
    return manager;
}

StorageManager::~StorageManager() {
    stopCheckpointThread(); // waits for a running automatic checkpoint (KERN-B9)
    stopMergeThread();
    if (::getpid() != process_) {
        // A forked child destroys its copy (C-H2). The database is the parent's: no checkpoint, no unlock (the lock
        // belongs to the open file both processes share), no wait for threads that are not here.
        if (prefetchThread_.joinable()) {
            prefetchThread_.join();
        }
        if (lockFd_ >= 0) {
            ::close(lockFd_);
        }
        return;
    }
    {
        std::lock_guard lock(prefetchMutex_);
        prefetchStop_ = true;
        prefetchQueue_.clear();
    }
    prefetchCv_.notify_all();
    if (prefetchThread_.joinable()) {
        prefetchThread_.join(); // not waited for on a lost context (gpu::Thread)
    }
    try {
        // Review C1b: not on a lost context (the checkpoint could only fail, after waiting for the writer slot).
        if (!inMemory_ && !config_.readOnly && config_.checkpointOnClose && wal_ && wal_->size() > 0 &&
            !checkpointThreadAbandoned_ && !gpu::contextLost()) {
            checkpoint();
        }
    } catch (...) {
        // Nothing is lost: the WAL is replayed on the next open.
    }
    {
        std::lock_guard lock(mutex_);
        committed_.reset();
        history_.clear();
    }
    wal_.reset();
    if (lockFd_ >= 0) {
        ::flock(lockFd_, LOCK_UN);
        ::close(lockFd_);
    }
}

// ST-01: checks the path is a database of a supported version (or creates one) and takes the lock.
void StorageManager::openDirectory() {
    auto& dir = config_.path;
    if (fs::exists(dir) && !fs::is_directory(dir)) {
        throw StorageException("Cannot open " + dir +
                               ": it is not a CreekDB database (a database is a directory).");
    }
    if (!fs::exists(dir)) {
        if (config_.readOnly) {
            throw StorageException("Cannot open database " + dir +
                                   " in read-only mode: it does not exist.");
        }
        fs::create_directories(dir);
        // D-23: a new database is its owner's; the files in it are 0600 (data files get the umask's
        // mode from libcudf, behind this directory). An existing directory keeps the mode it has.
        fs::permissions(dir, fs::perms::owner_all);
    }
    lockFd_ = ::open((dir + "/lock").c_str(), O_RDWR | O_CREAT | O_CLOEXEC, 0600);
    if (lockFd_ < 0 || ::flock(lockFd_, (config_.readOnly ? LOCK_SH : LOCK_EX) | LOCK_NB) != 0) {
        throw TransactionException(
            "Could not set lock on file " + dir +
            "/lock: another process has the database open. Several processes can open a database at the same "
            "time only if all of them open it read-only.");
    }
    DatabaseHeader header;
    if (fs::exists(dir + "/" + HEADER_FILE)) {
        header = DatabaseHeader::read(dir);
        if (!config_.readOnly && upgradeDatabase(dir, header, config_.upgradeStorage)) { // AP-20
            headerToWrite_ = header;
        }
    } else {
        // Only a directory with nothing of anyone else's becomes a new database.
        for (auto& entry : fs::directory_iterator(dir)) {
            auto name = entry.path().filename().string();
            if (name != "lock" && name != std::string(HEADER_FILE) + ".tmp") {
                throw StorageException("Cannot open " + dir + ": it is not empty and is not a CreekDB "
                                       "database (no " + HEADER_FILE + ").");
            }
        }
        if (config_.readOnly) {
            throw StorageException("Cannot open database " + dir +
                                   " in read-only mode: it is not a database yet.");
        }
        header.id = DatabaseId::random();
        header.createdMicros = nowMicros();
        header.segmentSizeLog2 = config_.segmentSizeLog2;
        header.createdBy = CREEKDB_VERSION;
        header.writtenBy = CREEKDB_VERSION;
        header.write(dir);
    }
    storageVersion_ = header.storageVersion;
    createdBy_ = header.createdBy;
    writtenBy_ = header.writtenBy;
    databaseId_ = header.id;
    config_.segmentSizeLog2 = header.segmentSizeLog2;
    if (!fs::exists(dir + "/data")) {
        fs::create_directories(dir + "/data");
        fs::permissions(dir + "/data", fs::perms::owner_all);
    }
    pageFile_ = std::make_shared<PageFile>(dir + "/pages", config_.readOnly);
}

void StorageManager::recover() {
    auto state = std::make_shared<DatabaseState>();
    state->catalog = std::make_shared<catalog::Catalog>();
    if (inMemory_) {
        databaseId_ = DatabaseId::random();
    } else {
        openDirectory();
        auto& dir = config_.path;
        if (!config_.readOnly) {
            // Left by a crash; nothing refers to it. Before the replay, which may spill.
            std::error_code ec;
            fs::remove_all(dir + "/spill", ec);
        }
        if (fs::exists(dir + "/CURRENT")) {
            auto current = readFile(dir + "/CURRENT", 4096);
            std::string name(current.begin(), current.end());
            while (!name.empty() && (name.back() == '\n' || name.back() == ' ')) {
                name.pop_back();
            }
            loadManifest(name, *state);
        } else if (pageFile_->numPages() > 0 && !config_.readOnly) {
            pageFile_->restore(0, FreeSpaceMap{}); // a first checkpoint that did not complete
        }
        uint64_t validBytes = 0;
        bool corrupted = false;
        auto records = WalFile::readAll(dir + "/wal", validBytes, databaseId_, &corrupted, config_.walChecksums);
        if (corrupted && config_.throwOnWalReplayFailure) {
            throw StorageException("WAL replay failed: corrupted record in " + dir +
                                   "/wal (open with throwOnWalReplayFailure = false to keep what "
                                   "was committed before it).");
        }
        if (corrupted) {
            CREEKDB_LOG(Warn, "storage", "Corrupted record in " + dir + "/wal: replay stops there, what was committed "
                                      "after it is lost (throwOnWalReplayFailure = false).");
        }
        // Nothing in the log is newer than the manifest: a checkpoint was cut off before it dealt
        // with the log.
        const bool logIsOld = records.empty() || records.back().commitTs <= state->commitTs;
        for (auto& r : records) {
            if (r.commitTs <= state->commitTs) {
                continue; // already in the manifest
            }
            auto catalogBefore = state->catalog;
            applyWal(*state, r.payload);
            state->commitTs = r.commitTs;
            if (state->catalog != catalogBefore) {
                DatabaseState previous;
                previous.catalog = catalogBefore;
                noteCatalog(*state, &previous);
            }
        }
        if (!config_.readOnly) {
            if (fs::exists(dir + "/wal") && validBytes > 0 &&
                fs::file_size(dir + "/wal") != validBytes) {
                const auto dropped = fs::file_size(dir + "/wal") - validBytes;
                if (dropped > (uint64_t{1} << 20)) {
                    // A crash tears at most the record being written; this much is worth a line.
                    CREEKDB_LOG(Warn, "storage", "Dropping " + std::to_string(dropped) + " bytes behind the last complete "
                                              "record of " + dir + "/wal (an unfinished write).");
                }
                fs::resize_file(dir + "/wal", validBytes); // drop a torn tail
            }
            if (corrupted) {
                const auto text = std::to_string(state->commitTs);
                writeFileAtomic(dir, lostMarker("wal"), std::vector<char>(text.begin(), text.end()));
            }
            // With history, that log is the delta up to the current manifest: AS OF needs it archived.
            bool history = config_.keepHistory;
            for (auto t : state->catalog->tables()) {
                history = history || t->temporal.systemVersioning;
            }
            auto archive = dir + "/wal-" + std::to_string(manifestNumber_.load());
            // An empty one says no commit went through the log since the manifest before. A checkpoint without
            // history drops its log, so history turned on later must not read those commits as none: then AS OF
            // in there is not available. It does say so when history was on at the manifest before, which left
            // its log (a bulk commit writes none), or when the two manifests are of one commit.
            const auto noCommitsBefore = [&] {
                const auto number = manifestNumber_.load();
                if (number <= 1) {
                    return state->commitTs == 0;
                }
                if (fs::exists(dir + "/wal-" + std::to_string(number - 1))) {
                    return true;
                }
                std::ifstream in(dir + "/manifest-" + std::to_string(number - 1), std::ios::binary);
                char header[24];
                if (!in || !in.read(header, sizeof(header))) {
                    return false;
                }
                int64_t previous;
                std::memcpy(&previous, header + 16, 8);
                return previous == state->commitTs;
            };
            if (logIsOld && history && manifestNumber_.load() > 0 && fs::exists(dir + "/wal") &&
                !fs::exists(archive) && (!records.empty() || noCommitsBefore())) {
                fs::rename(dir + "/wal", archive);
                moveLostMarker(dir + "/wal", archive);
                syncPath(dir, true);
            }
            wal_ = std::make_unique<WalFile>(dir + "/wal", databaseId_);
        }
        if (headerToWrite_) {
            // The manifest and the log loaded: only now is the database this build's (M5). Before, a
            // replay that failed left a header no older build could open.
            headerToWrite_->write(dir);
            headerToWrite_.reset();
        }
        dataBytes_ = directoryBytes(dir) - (wal_ ? wal_->size() : 0);
    }
    committed_ = std::move(state);
    retierTimePartitions(*committed_);
}

std::shared_ptr<const DatabaseState> StorageManager::state() const {
    std::lock_guard lock(mutex_);
    return committed_;
}

// ---------------------------------------------------------------- transactions

std::unique_ptr<Transaction> StorageManager::beginReadOnly() {
    // CW-04: a GPU reader sees every acknowledged commit, so CPU commits not merged yet are merged first
    // (one batch for all of them; concurrent readers share it).
    if (delta_ && delta_->durableTs() > state()->commitTs) {
        mergeDelta();
    }
    std::lock_guard lock(mutex_);
    return std::unique_ptr<Transaction>(
        new Transaction(*this, nextTransactionId_++, TransactionMode::READ_ONLY, committed_));
}

std::unique_ptr<Transaction> StorageManager::beginReadOnlyAsOf(int64_t ts) {
    if (delta_ && delta_->durableTs() > state()->commitTs) {
        mergeDelta();
    }
    auto open = [&](std::shared_ptr<const DatabaseState> state) {
        return std::unique_ptr<Transaction>(new Transaction(*this, nextTransactionId_++,
            TransactionMode::READ_ONLY, std::move(state)));
    };
    {
        std::lock_guard lock(mutex_);
        if (ts >= committed_->commitTs) {
            return open(committed_);
        }
        // Kept committed states form a contiguous run: each holds until the next one.
        auto it = history_.upper_bound(ts);
        if (it != history_.begin()) {
            return open(std::prev(it)->second);
        }
        // States rebuilt earlier, each with the interval of commit times it holds for.
        auto c = asOfCache_.upper_bound(ts);
        if (c != asOfCache_.begin() && ts < std::prev(c)->second.first) {
            return open(std::prev(c)->second.second);
        }
    }
    auto state = reconstructAsOf(ts);
    if (!state) {
        return nullptr;
    }
    std::lock_guard lock(mutex_);
    return open(std::move(state));
}

bool StorageManager::keepsHistory() const {
    if (inMemory_) {
        return false;
    }
    if (config_.keepHistory) {
        return true;
    }
    for (auto t : catalog()->tables()) {
        if (t->temporal.systemVersioning) {
            return true;
        }
    }
    return false;
}

void StorageManager::noteCatalog(DatabaseState& state, const DatabaseState* previous) {
    if (previous && previous->catalog == state.catalog) {
        return;
    }
    bool wanted = config_.keepHistory;
    for (auto t : state.catalog->tables()) {
        wanted = wanted || t->temporal.systemVersioning;
    }
    if (!wanted) {
        return;
    }
    auto log = state.catalogLog ? std::make_shared<CatalogLog>(*state.catalogLog) : std::make_shared<CatalogLog>();
    log->emplace_back(state.commitTs, state.catalog);
    state.catalogLog = std::move(log);
}

void StorageManager::noteAsOf(const AsOfStats& s) {
    std::lock_guard lock(asOfStatsMutex_);
    asOfStats_.tablesCurrent += s.tablesCurrent;
    asOfStats_.tablesRebuilt += s.tablesRebuilt;
    asOfStats_.segmentsShared += s.segmentsShared;
    asOfStats_.segmentsRebuilt += s.segmentsRebuilt;
    asOfStats_.entitiesFromHistory += s.entitiesFromHistory;
}

StorageManager::AsOfStats StorageManager::asOfStats() const {
    std::lock_guard lock(asOfStatsMutex_);
    return asOfStats_;
}

std::shared_ptr<const DatabaseState> StorageManager::reconstructAsOf(int64_t ts) {
    std::shared_ptr<const DatabaseState> now;
    {
        std::lock_guard lock(mutex_);
        now = committed_;
    }
    bool replayable = !inMemory_ && keepsHistory();
    // The schema at ts.
    std::shared_ptr<const catalog::Catalog> schema;
    if (now->catalogLog) {
        auto it = std::upper_bound(now->catalogLog->begin(), now->catalogLog->end(), ts,
            [](int64_t t, const auto& e) { return t < e.first; });
        if (it != now->catalogLog->begin()) {
            schema = std::prev(it)->second;
        }
    }
    // TU-08: a changelog import gives a table versions from before it was created: the schema at
    // such a time is the first one that has the table.
    auto hasVersionsAt = [&](const catalog::TableEntry& t) {
        std::vector<table_id_t> ids;
        if (t.isNode()) {
            ids.push_back(t.id);
        } else {
            for (auto& c : t.connections) {
                ids.push_back(c.id);
            }
        }
        for (auto id : ids) {
            for (auto sid : {id, historyId(id)}) {
                auto it = now->tables.find(sid);
                if (it == now->tables.end()) {
                    continue;
                }
                for (auto& seg : it->second->segments) {
                    auto c = seg->columns.find(TX_FROM_COLUMN);
                    if (c != seg->columns.end()) {
                        auto stats = c->second->stats();
                        if (!stats.min.isNull() && stats.min.get<int64_t>() != INT64_MIN &&
                            stats.min.get<int64_t>() <= ts) {
                            return true;
                        }
                    }
                }
            }
        }
        return false;
    };
    if (now->catalogLog) {
        for (auto t : now->catalog->tables()) {
            if (t->temporal.systemVersioning && (!schema || !schema->findTable(t->id)) && hasVersionsAt(*t)) {
                for (auto& [when, c] : *now->catalogLog) {
                    if (c->findTable(t->id)) {
                        schema = c;
                        break;
                    }
                }
            }
        }
    }
    if (!schema) {
        return replayable ? replayAsOf(ts, nullptr) : nullptr;
    }
    auto state = std::make_shared<DatabaseState>();
    state->commitTs = ts;
    state->catalog = schema;
    state->historyCutoff = now->historyCutoff;
    // System-versioned tables come from their history stores; other tables have no history of their
    // own: they come from the database-level one, or as they are now.
    std::set<table_id_t> others;
    bool anyVersioned = false;
    for (auto entry : schema->tables()) {
        std::vector<table_id_t> ids;
        if (entry->isNode()) {
            ids.push_back(entry->id);
        } else {
            for (auto& c : entry->connections) {
                ids.push_back(c.id);
            }
        }
        const auto* current = now->catalog->findTable(entry->id);
        bool rebuildable = entry->temporal.systemVersioning && current &&
                           current->temporal.systemVersioning && current->name == entry->name;
        if (rebuildable) {
            for (auto& p : entry->properties) {
                rebuildable = rebuildable && current->findProperty(p.id);
            }
        }
        for (auto id : ids) {
            auto main = now->tables.find(id);
            auto hist = now->tables.find(historyId(id));
            if (rebuildable && main != now->tables.end() && hist != now->tables.end()) {
                if (ts <= now->historyCutoff) {
                    return nullptr; // removed by retention (TS-V09)
                }
                // TO-02: nothing in the table changed after ts: the current store is its state at ts.
                if (lastChangeOfTable(*main->second, *hist->second) <= ts) {
                    state->tables[id] = main->second;
                    AsOfStats current;
                    current.tablesCurrent = 1;
                    current.segmentsShared = main->second->segments.size();
                    noteAsOf(current);
                } else {
                    state->tables[id] = rebuildTableAsOf(*this, *entry, *main->second, *hist->second, ts);
                }
                anyVersioned = true;
            } else {
                others.insert(id);
            }
        }
    }
    gpu::stream().sync();
    if (!others.empty()) {
        if (replayable) {
            auto past = replayAsOf(ts, &others);
            if (!past) {
                return nullptr;
            }
            state->commitTs = past->commitTs; // the commit whose state holds at ts
            for (auto id : others) {
                auto it = past->tables.find(id);
                if (it == past->tables.end()) {
                    if (!anyVersioned) {
                        return nullptr;
                    }
                    // Not created yet at ts, in a schema from a later time (changelog import).
                    auto empty = std::make_shared<TableData>();
                    empty->id = id;
                    empty->isRel = schema->isRelConnection(id);
                    state->tables[id] = empty;
                    continue;
                }
                state->tables[id] = it->second;
            }
        } else {
            if (!anyVersioned) {
                return nullptr;
            }
            for (auto id : others) {
                auto it = now->tables.find(id);
                if (it == now->tables.end()) {
                    return nullptr; // dropped since, and no database-level history
                }
                state->tables[id] = it->second;
            }
        }
    }
    std::shared_ptr<const DatabaseState> result = state;
    std::lock_guard lock(mutex_);
    asOfCache_[ts] = {ts + 1, result};
    while (asOfCache_.size() > 16) {
        asOfCache_.erase(asOfCache_.begin());
    }
    return result;
}

std::shared_ptr<const DatabaseState> StorageManager::replayAsOf(int64_t ts, const std::set<table_id_t>* only) {
    // The manifests and logs stay what manifestNumber_ says while they are read.
    std::unique_lock logFiles(logFilesMutex_);
    uint64_t lastManifest = manifestNumber_.load();
    // Anchor: the newest manifest committed at or before ts (0 = the empty database).
    uint64_t anchor = 0;
    int64_t anchorTs = INT64_MIN;
    for (uint64_t k = 1; k <= lastManifest; k++) {
        auto path = config_.path + "/manifest-" + std::to_string(k);
        if (!fs::exists(path)) {
            continue;
        }
        std::ifstream in(path, std::ios::binary);
        char header[24];
        if (!in.read(header, sizeof(header))) {
            continue;
        }
        int64_t commitTs;
        std::memcpy(&commitTs, header + 16, 8);
        if (commitTs <= ts && commitTs >= anchorTs) {
            anchor = k;
            anchorTs = commitTs;
        }
    }
    auto state = std::make_shared<DatabaseState>();
    state->catalog = std::make_shared<catalog::Catalog>();
    if (anchor > 0) {
        loadManifest("manifest-" + std::to_string(anchor), *state, false);
    } else if (lastManifest > 0 && !fs::exists(config_.path + "/wal-1")) {
        return nullptr; // history started after the first checkpoint
    }
    // Deltas: the archived WAL after the anchor (or the live WAL if the anchor is the latest).
    auto walPath = anchor == lastManifest ? config_.path + "/wal"
                                          : config_.path + "/wal-" + std::to_string(anchor + 1);
    if (anchor != lastManifest && !fs::exists(walPath)) {
        return nullptr; // the delta is gone: the anchor's state would be a wrong answer
    }
    // The rebuilt state holds until the next commit after ts.
    int64_t until = INT64_MIN;
    uint64_t validBytes = 0;
    bool corrupted = false;
    const auto lost = readLostMarker(walPath); // M4: commits after this time were lost to a corrupted record
    int64_t firstAfterLoss = INT64_MIN;        // the first record written after the loss
    for (auto& r : WalFile::readAll(walPath, validBytes, databaseId_, &corrupted)) {
        if (lost && r.commitTs > *lost && firstAfterLoss == INT64_MIN) {
            firstAfterLoss = r.commitTs;
        }
        if (r.commitTs > ts) {
            until = r.commitTs;
            break;
        }
        if (r.commitTs <= state->commitTs) {
            continue;
        }
        applyWal(*state, r.payload, false, only);
        state->commitTs = r.commitTs;
    }
    if (lost && ts > *lost && (firstAfterLoss == INT64_MIN || ts < firstAfterLoss)) {
        throw StorageException("Cannot answer AS OF " + std::to_string(ts) + ": " + walPath +
                               " lost the commits after commit time " + std::to_string(*lost) +
                               " to a corrupted record.");
    }
    // A log was whole when it was archived, so anything cut off there is damage; only the live log can end
    // in a torn write. Records up to a later commit are still a sound answer; past them the state is not known.
    const bool archived = anchor != lastManifest;
    if (until == INT64_MIN && (corrupted || (archived && validBytes != fs::file_size(walPath)))) {
        throw StorageException("Cannot answer AS OF " + std::to_string(ts) + ": " + walPath +
                               " is damaged after commit time " + std::to_string(state->commitTs) + ".");
    }
    logFiles.unlock();
    std::shared_ptr<const DatabaseState> result = state;
    if (only) {
        return result;
    }
    std::lock_guard lock(mutex_);
    if (until == INT64_MIN) {
        until = committed_->commitTs;
    }
    asOfCache_[result->commitTs] = {until, result};
    while (asOfCache_.size() > 16) {
        asOfCache_.erase(asOfCache_.begin());
    }
    return result;
}

namespace {

// cv.wait_for(lock, wait, ready) that also ends when the statement running on this thread is
// interrupted or passes its deadline (G-8): it then throws InterruptException / TimeoutException.
// `wait` of milliseconds::max() means no limit of its own.
template<typename Ready>
bool waitForStatement(std::condition_variable& cv, std::unique_lock<std::mutex>& lock, std::chrono::milliseconds wait,
    Ready ready) {
    const auto start = std::chrono::steady_clock::now();
    while (!ready()) {
        processor::checkStatement();
        auto slice = std::chrono::milliseconds(20);
        if (wait != std::chrono::milliseconds::max()) {
            const auto left = wait - std::chrono::duration_cast<std::chrono::milliseconds>(
                                         std::chrono::steady_clock::now() - start);
            if (left <= std::chrono::milliseconds(0)) {
                return false;
            }
            slice = std::min(slice, left);
        }
        cv.wait_for(lock, slice);
    }
    return true;
}

} // namespace

std::unique_ptr<Transaction> StorageManager::beginWrite(std::chrono::milliseconds wait) {
    if (config_.readOnly) {
        throw TransactionException("Cannot execute write operations in a read-only database!");
    }
    std::unique_lock lock(mutex_);
    // A running checkpoint is waited for; another write transaction fails the call after `wait`
    // (0: at once, as in Kuzu).
    // G-8: every wait here ends with the statement's timeout or interrupt, whatever `wait` is.
    waitForStatement(writerDone_, lock, std::chrono::milliseconds::max(), [&] { return !checkpointing_; });
    // KERN-B8: an explicit transaction idle past idle_in_transaction_timeout is rolled back on the way.
    // KERN-B9 review P2: while the automatic checkpoint has waited too long for the slot it goes next, before
    // writers that wait. A writer that does not wait (wait 0: fail at once) still takes a free slot: refusing it
    // would fail it although nothing holds the slot.
    const bool yield = wait.count() > 0;
    bool ok = waitForWriterSlot(lock, wait,
        [&] { return !writerActive_ && !checkpointing_ && !(yield && checkpointWanted_); });
    if (!ok) {
        throw TransactionException("Cannot start a new write transaction in the system. Only one "
                                   "write transaction at a time is allowed in the system.");
    }
    writerActive_ = true;
    if (delta_) {
        // CW-01: CPU write transactions finish, their commits move into the GPU columns, and none start
        // until this one ends: the GPU writer works on the whole committed state.
        lock.unlock();
        try {
            delta_->closeGate(false);
            mergeDeltaImpl(true);
        } catch (...) {
            std::lock_guard relock(mutex_);
            endWriter();
            throw;
        }
        lock.lock();
        gateDrained_ = true;
    }
    return std::unique_ptr<Transaction>(
        new Transaction(*this, nextTransactionId_++, TransactionMode::READ_WRITE, committed_));
}

namespace {

int64_t steadyNs() {
    return std::chrono::duration_cast<std::chrono::nanoseconds>(std::chrono::steady_clock::now().time_since_epoch())
        .count();
}

bool idleExpired(const IdleWatch& w, int64_t timeoutMs) {
    // In milliseconds: timeoutMs may be as large as INT64_MAX ("never" in effect).
    return timeoutMs > 0 && !w.busy.load() && (steadyNs() - w.idleSinceNs.load()) / 1000000 > timeoutMs;
}

std::string idleMessage(int64_t timeoutMs) {
    return "The transaction was rolled back: it ran no statement for longer than idle_in_transaction_timeout (" +
           std::to_string(timeoutMs) + " ms).";
}

} // namespace

bool StorageManager::waitForWriterSlot(std::unique_lock<std::mutex>& lock, std::chrono::milliseconds wait,
    const std::function<bool()>& free) {
    const auto start = std::chrono::steady_clock::now();
    for (;;) {
        auto left = wait;
        if (wait != std::chrono::milliseconds::max()) {
            left = std::max(std::chrono::milliseconds(0),
                wait - std::chrono::duration_cast<std::chrono::milliseconds>(std::chrono::steady_clock::now() - start));
        }
        if (!waitForStatement(writerDone_, lock, left, [&] { return free() || idleWriterExpiredLocked(); })) {
            return false;
        }
        if (free()) {
            return true;
        }
        lock.unlock();
        reapIdleWriter();
        lock.lock();
        if (!free()) {
            writerDone_.wait_for(lock, std::chrono::milliseconds(1)); // its owner may be ending it right now
        }
    }
}

bool StorageManager::idleWriterExpiredLocked() const {
    return writerIdle_ && idleExpired(*writerIdle_, idleTimeoutMs_.load());
}

void StorageManager::reapIdleWriter() {
    std::shared_ptr<IdleWatch> w;
    {
        std::lock_guard lock(mutex_);
        w = writerIdle_;
    }
    if (!w) {
        return;
    }
    std::lock_guard guard(w->mutex);
    const auto timeout = idleTimeoutMs_.load();
    // busy first: while its connection runs a statement the transaction is the owner's alone (commit writes
    // active_). It cannot become busy while this holds w->mutex.
    if (!w->rolledBack && idleExpired(*w, timeout) && w->txn && w->txn->active_) {
        gpu::bindThread(); // the waiter may be a thread that never ran a statement (a background writer)
        CREEKDB_LOG(Warn, "transaction", "rolled back a write transaction idle for longer than " +
                                          std::to_string(timeout) + " ms: another writer was waiting");
        w->rolledBack = true;
        w->timeoutMs = timeout;
        rollbackImpl(*w->txn);
    }
}

void StorageManager::watchIdle(Transaction& txn) {
    if (txn.isReadOnly() || txn.idle_) {
        return;
    }
    auto w = std::make_shared<IdleWatch>();
    w->txn = &txn;
    w->idleSinceNs = steadyNs();
    txn.idle_ = w;
    std::lock_guard lock(mutex_);
    if (writerActive_ && txn.active_) {
        writerIdle_ = w;
    }
}

void StorageManager::claimIdle(Transaction& txn) {
    auto w = txn.idle_;
    if (!w) {
        return;
    }
    std::lock_guard guard(w->mutex);
    const auto timeout = idleTimeoutMs_.load();
    if (!w->rolledBack && idleExpired(*w, timeout) && txn.active_) {
        w->rolledBack = true;
        w->timeoutMs = timeout;
        gpu::bindThread(); // before the statement's own bindThread in runOnce
        rollbackImpl(txn);
    }
    if (w->rolledBack) {
        throw TransactionException(idleMessage(w->timeoutMs));
    }
    w->busy = true;
}

void StorageManager::releaseIdle(Transaction& txn) {
    auto w = txn.idle_;
    if (!w) {
        return;
    }
    std::lock_guard guard(w->mutex);
    w->idleSinceNs = steadyNs();
    w->busy = false;
}

void StorageManager::endWriter() {
    writerIdle_.reset();
    writerActive_ = false;
    gateDrained_ = false;
    if (delta_) {
        delta_->openGate(false);
    }
    writerDone_.notify_all();
}

std::unique_ptr<CpuTransaction> StorageManager::beginCpuWrite(std::shared_ptr<const catalog::Catalog> catalog,
    std::function<void()> interruptCheck) {
    if (!delta_ || keepsHistory() || config_.keepCommittedStates > 0) {
        return nullptr;
    }
    if (delta_->atUnmergedLimit()) {
        // A-L3: the delta is at its limit (merges are off, or keep failing). The writer merges before it adds to
        // it; when that fails too, begin() below refuses and the statement takes the GPU path, which reports why.
        try {
            mergeDeltaImpl(false);
        } catch (const std::exception&) {
        }
    }
    auto txn = delta_->begin(catalog, std::move(interruptCheck));
    if (txn && this->catalog() != catalog) {
        return nullptr; // DDL committed since the statement was bound: the GPU path binds it again
    }
    return txn;
}

void StorageManager::mergeDelta() {
    mergeDeltaImpl(false);
}

void StorageManager::setDeltaMergeInterval(uint32_t ms) {
    merge_->intervalMs = ms;
    merge_->cv.notify_all();
}

int64_t StorageManager::nextCommitTs() {
    if (delta_) {
        return delta_->nextTs();
    }
    std::lock_guard lock(mutex_);
    return std::max(nowMicros(), committed_->commitTs + 1);
}

void StorageManager::appendWalRecords(const std::vector<std::pair<int64_t, const std::vector<char>*>>& records) {
    std::lock_guard lock(walMutex_);
    if (!wal_) {
        return;
    }
    crashPoint("commit_before_wal");
    uint64_t bytes = 0;
    for (const auto& [ts, payload] : records) {
        bytes += payload->size();
    }
    if (config_.maxDbBytes > 0 && dataBytes_ + wal_->size() + bytes > config_.maxDbBytes) {
        throw StorageException("The database would exceed maxDBSize (" + std::to_string(config_.maxDbBytes) +
                               " bytes).");
    }
    wal_->appendCommits(records, config_.syncOnCommit, config_.walChecksums);
    crashPoint("commit_after_wal");
}

bool StorageManager::walPastCheckpointThreshold() const {
    std::lock_guard lock(mutex_);
    return wal_ && config_.autoCheckpoint && wal_->size() > config_.checkpointWalBytes;
}

uint64_t StorageManager::walSyncs() const {
    std::lock_guard lock(mutex_);
    return wal_ ? wal_->syncs() : 0;
}

void StorageManager::mergeDeltaImpl(bool holdingWriter) {
    if (!delta_) {
        return;
    }
    // EE-35: on a lost context nothing can be merged; the commits stay in the WAL for the next process.
    const auto refuseLostContext = [] {
        if (gpu::contextLost()) {
            throw RuntimeException(gpu::contextLostReason());
        }
    };
    refuseLostContext();
    const auto control = merge_; // outlives the manager if this thread is abandoned in a GPU call (stopMergeThread)
    std::unique_lock merging(control->merging, std::defer_lock);
    const auto deadline = std::chrono::steady_clock::now() + MERGE_WAIT;
    while (!merging.try_lock_for(std::chrono::milliseconds(50))) {
        refuseLostContext();
        if (std::chrono::steady_clock::now() > deadline) {
            throw RuntimeException("Timeout waiting for a merge of CPU writes into the GPU columns that another "
                                   "thread is running.");
        }
    }
    refuseLostContext();
    {
        std::function<void()> hook;
        {
            std::lock_guard lock(control->mutex);
            hook = control->hook;
        }
        if (hook) {
            hook();
        }
    }
    // After anything that may have blocked for long: the manager may be gone.
    const auto refuseAbandoned = [&] {
        if (gpu::Thread::thisThreadAbandoned()) {
            throw RuntimeException("The database was closed while its GPU context was lost.");
        }
    };
    refuseAbandoned();
    // A merge is thrown away when the committed state changed under it; only a writer or checkpoint that has
    // drained the gate changes it, and then nothing is left to merge. Tried again all the same: a reader must
    // never go on without a commit acknowledged before it began (A-W2).
    for (int attempt = 0; attempt < 3; attempt++) {
        std::shared_ptr<const DatabaseState> base;
        {
            std::lock_guard lock(mutex_);
            if (!holdingWriter && (writerActive_ || checkpointing_) && gateDrained_) {
                // The writer (or checkpoint) closed the gate and merged: the delta is empty until it ends. Before
                // that, while it waits at the gate, commits keep being acknowledged and this caller merges them
                // (the writer's own merge then finds what is left).
                return;
            }
            base = committed_;
        }
        const int64_t target = delta_->durableTs();
        if (target <= base->commitTs) {
            return;
        }
        gpu::bindThread();
        auto batch = delta_->collect(base->commitTs, target);
        Transaction txn(*this, 0, TransactionMode::READ_WRITE, base);
        struct Finish {
            Transaction& txn;
            ~Finish() {
                txn.active_ = false; // not a writer of the slot: nothing to release
                txn.state_.reset();
                txn.snapshot_.reset();
            }
        } finish{txn};
        auto versions = txn.applyDelta(batch);
        gpu::stream().sync(); // readers on other threads use the new chunks next
        refuseAbandoned();
        bool published = false;
        delta_->finishMerge(batch,
            [&] {
                std::lock_guard lock(mutex_);
                if (committed_ != base) {
                    return false;
                }
                auto next = std::make_shared<DatabaseState>(*txn.state_);
                next->commitTs = target;
                committed_ = std::move(next);
                published = true;
                return true;
            },
            versions);
        if (published) {
            notifyCommit(base->commitTs, target);
            return;
        }
    }
    throw RuntimeException("The CPU write delta could not be merged into the GPU columns: the committed state kept "
                           "changing under the merge.");
}

void StorageManager::mergeLoop(std::shared_ptr<MergeControl> control) {
    // Only `c` may be touched once the thread is abandoned (gpu::Thread): the manager is being destroyed, or gone.
    auto& c = *control;
    nameThisThread("creek-merge");
    uint64_t failures = 0;
    auto retryAfter = std::chrono::steady_clock::now();
    std::unique_lock lock(c.mutex);
    while (!c.stop) {
        const auto interval = c.intervalMs.load();
        if (interval == 0) {
            c.cv.wait(lock);
        } else {
            c.cv.wait_for(lock, std::chrono::milliseconds(interval));
        }
        if (c.stop) {
            break;
        }
        lock.unlock();
        // EE-35: once the context is lost this thread makes no more CUDA calls. After any other failure it waits
        // before the next attempt (a reader that needs the merge runs it itself and reports the error): a merge
        // failing every few milliseconds would flood the log and the GPU with calls.
        if (!gpu::contextLost() && std::chrono::steady_clock::now() >= retryAfter) {
            try {
                if (c.intervalMs.load() > 0 && delta_->durableTs() > state()->commitTs) {
                    mergeDeltaImpl(false);
                }
                failures = 0;
            } catch (const std::exception& e) {
                if (gpu::Thread::thisThreadAbandoned()) {
                    return;
                }
                failures++;
                retryAfter = std::chrono::steady_clock::now() + std::chrono::seconds(std::min<uint64_t>(failures, 30));
                bool lost = false;
                try {
                    lost = gpu::checkContext();
                } catch (...) {
                }
                if (!lost && (failures & (failures - 1)) == 0) { // 1st, 2nd, 4th, 8th, ... failure
                    CREEKDB_LOG(Warn, "storage", std::string("Background merge of the CPU write delta failed (") +
                                                  std::to_string(failures) + " in a row): " + e.what());
                }
            }
        }
        if (gpu::Thread::thisThreadAbandoned()) {
            return;
        }
        lock.lock();
    }
}

uint64_t StorageManager::addCommitListener(CommitListener listener) {
    std::lock_guard lock(listenerMutex_);
    auto id = nextListener_++;
    commitListeners_[id] = std::make_shared<CommitListener>(std::move(listener));
    return id;
}

void StorageManager::removeCommitListener(uint64_t id) {
    std::lock_guard lock(listenerMutex_);
    commitListeners_.erase(id);
}

void StorageManager::notifyCommit(int64_t previous, int64_t committed) {
    std::vector<std::shared_ptr<CommitListener>> listeners;
    {
        std::lock_guard lock(listenerMutex_);
        for (auto& [id, l] : commitListeners_) {
            listeners.push_back(l);
        }
    }
    for (auto& l : listeners) {
        try {
            (*l)(previous, committed);
        } catch (...) {
        }
    }
}

void StorageManager::commit(Transaction& txn) {
    if (!txn.active_) {
        throw TransactionException("The transaction has already ended.");
    }
    if (txn.isReadOnly()) {
        txn.active_ = false;
        return;
    }
    // The commit time, then what depends on it: temporal constraints (TV-06), history rows and
    // TX_FROM (TU-06). Only this transaction can commit until the writer slot is released. A
    // violated constraint ends the transaction here.
    int64_t ts;
    int64_t previousTs;
    {
        std::lock_guard lock(mutex_);
        previousTs = committed_->commitTs;
    }
    ts = nextCommitTs(); // CW-02: one clock with the CPU path's commits
    try {
        txn.prepareCommit(ts);
    } catch (...) {
        rollback(txn);
        throw;
    }
    crashPoint("commit_after_versions");
    txn.logCatalogIfChanged();
    // Readers on other threads use the new columns and marks next: this thread's GPU work is done.
    gpu::stream().sync();
    if (wal_ && txn.wal_->overflowed()) {
        // Bulk commit: write the new state as a checkpoint, then publish it. The writer slot is
        // still held, so nothing else commits meanwhile; readers are not blocked.
        std::shared_ptr<DatabaseState> next;
        {
            std::lock_guard lock(mutex_);
            next = std::make_shared<DatabaseState>(*txn.state_);
            next->commitTs = ts;
            noteCatalog(*next, committed_.get());
        }
        try {
            checkpointState(next);
        } catch (...) {
            std::lock_guard lock(mutex_);
            txn.undoVersionMarks(0);
            txn.active_ = false;
            txn.state_.reset();
            txn.snapshot_.reset();
            endWriter();
            throw;
        }
        {
            std::lock_guard lock(mutex_);
            publishLocked(txn, std::move(next), ts);
        }
        afterCommit(previousTs, ts);
        return;
    }
    if (txn.state_ == txn.snapshot_ && txn.wal_->empty()) {
        // Nothing written.
        std::lock_guard lock(mutex_);
        txn.active_ = false;
        endWriter();
        return;
    }
    // The state to publish is built before the log is written: once the record is durable nothing
    // may fail the commit, or the client would be told of a failure that reappears after a restart,
    // with the writer slot never released (review C1, 2026-11-10). The log is written and synced
    // without mutex_ (review M1): readers open transactions and read the catalog meanwhile; the writer
    // slot serializes commits and walMutex_ the appends, and committed_ cannot change under a writer
    // (merges and checkpoints wait for it).
    std::shared_ptr<DatabaseState> next;
    try {
        failPoint("commit_build_state");
        next = std::make_shared<DatabaseState>(*txn.state_);
        next->commitTs = ts;
        noteCatalog(*next, state().get());
        if (wal_ && !txn.wal_->empty()) {
            crashPoint("commit_before_wal");
            if (config_.maxDbBytes > 0 &&
                dataBytes_ + wal_->size() + txn.wal_->size() > config_.maxDbBytes) {
                throw StorageException("The database would exceed maxDBSize (" +
                                       std::to_string(config_.maxDbBytes) + " bytes).");
            }
            std::lock_guard walLock(walMutex_);
            wal_->appendCommit(ts, txn.wal_->bytes(), config_.syncOnCommit, config_.walChecksums);
            crashPoint("commit_after_wal");
        }
    } catch (...) {
        std::lock_guard lock(mutex_);
        txn.undoVersionMarks(0);
        txn.active_ = false;
        endWriter();
        throw;
    }
    bool checkpointNow = false;
    {
        std::lock_guard lock(mutex_);
        publishLocked(txn, std::move(next), ts);
        checkpointNow = wal_ && config_.autoCheckpoint && wal_->size() > config_.checkpointWalBytes;
    }
    afterCommit(previousTs, ts);
    if (checkpointNow) {
        // KERN-B9: on the background thread; this commit returns now. The commit is durable in the WAL
        // whatever happens to the checkpoint, which logs its own failures and backs off after them.
        requestAutoCheckpoint();
    }
}

// Called with mutex_ held once the commit is durable (in the log or in a checkpoint): makes `next` the
// committed state and releases the writer. Nothing in here may fail (review C1); the kept states are
// a cache for AS OF reads that must stay contiguous, so without memory for one more entry they go,
// and AS OF rebuilds from the manifests and the log.
void StorageManager::publishLocked(Transaction& txn, std::shared_ptr<DatabaseState> next, int64_t ts) noexcept {
    if (config_.keepCommittedStates > 0) {
        try {
            history_[committed_->commitTs] = committed_;
            while (history_.size() > config_.keepCommittedStates) {
                history_.erase(history_.begin());
            }
        } catch (...) {
            history_.clear();
        }
    }
    committed_ = std::move(next);
    if (delta_) {
        delta_->noteGpuCommit(ts);
    }
    txn.active_ = false;
    txn.state_.reset();
    txn.snapshot_.reset();
    endWriter();
}

void StorageManager::afterCommit(int64_t previous, int64_t committed) {
    try {
        retierTimePartitions(*state()); // may load statistics: a failure is not the commit's
    } catch (const std::exception&) {
    }
    if (delta_) {
        try {
            delta_->forgetDroppedTables(); // A-L1: the host state (key index, cached rows) of tables dropped
        } catch (const std::exception&) {
        }
    }
    notifyCommit(previous, committed);
}

void StorageManager::rollback(Transaction& txn) {
    if (auto w = txn.idle_) {
        std::lock_guard guard(w->mutex); // not at the same time as a timeout rollback (KERN-B8)
        rollbackImpl(txn);
    } else {
        rollbackImpl(txn);
    }
}

void StorageManager::rollbackImpl(Transaction& txn) {
    if (!txn.active_) {
        return;
    }
    txn.undoVersionMarks(0);
    txn.active_ = false;
    txn.state_.reset();
    txn.snapshot_.reset();
    if (!txn.isReadOnly()) {
        std::lock_guard lock(mutex_);
        endWriter();
    }
}

std::shared_ptr<const catalog::Catalog> StorageManager::catalog() const {
    std::lock_guard lock(mutex_);
    return committed_->catalog;
}

int64_t StorageManager::lastCommitTs() const {
    std::lock_guard lock(mutex_);
    return std::max(committed_->commitTs, delta_ ? delta_->durableTs() : int64_t{0});
}

uint64_t StorageManager::walBytes() const {
    std::lock_guard lock(mutex_);
    return wal_ ? wal_->size() : 0;
}

void StorageManager::releaseCachedMemory() {
    std::shared_ptr<const DatabaseState> state;
    {
        std::lock_guard lock(mutex_);
        state = committed_;
    }
    for (auto& [id, table] : state->tables) {
        std::lock_guard lock(table->cacheMutex);
        table->pkIndex.reset();
        table->secondaryIndexes.clear();
        table->topologies.clear();
        table->incidence.reset();
        table->incidenceCovered = 0;
        table->temporalGraphs.clear();
        table->temporalGraphBases.clear();
        table->snapshotTopologies.clear();
        table->temporalShortcuts.reset();
        table->temporalShortcutBase.reset();
        table->versionRepresentatives.reset();
    }
    bufferManager_->shrinkTo(0);
}

std::vector<PageRange> StorageManager::freePageRanges() const {
    std::lock_guard lock(pageMutex_);
    return pageFile_ ? pageFile_->freeSpace().ranges() : std::vector<PageRange>{};
}

uint64_t StorageManager::numPages() const {
    std::lock_guard lock(pageMutex_);
    return pageFile_ ? pageFile_->numPages() : 0;
}

uint64_t StorageManager::pkIndexPagesInUse() const {
    std::lock_guard lock(pageMutex_);
    uint64_t pages = 0;
    for (auto& [table, index] : pkIndexes_) {
        for (auto ref : {index->keys, index->chars, index->offsets, index->validFrom, index->validFromValid}) {
            for (auto& r : DiskArray::pages(*pageFile_, ref)) {
                pages += r.count;
            }
        }
    }
    return pages;
}

uint64_t StorageManager::secondaryIndexesOnPages() const {
    std::lock_guard lock(pageMutex_);
    return secondaryIndexes_.size();
}

uint64_t StorageManager::diskBytes() const {
    return dataBytes_.load() + walBytes();
}

uint64_t StorageManager::allocateChunkVersion() {
    return nextChunkVersion_++;
}

void StorageManager::noteChunk(uint64_t version, table_id_t table, property_id_t column,
    uint64_t bytes) {
    std::lock_guard lock(chunkMutex_);
    candidateChunks_[version] = {table, column, bytes};
}

// ---------------------------------------------------------------- prefetch

void StorageManager::prefetch(std::vector<std::shared_ptr<const ColumnChunk>> chunks) {
    if (chunks.empty()) {
        return;
    }
    std::lock_guard lock(prefetchMutex_);
    for (auto& c : chunks) {
        prefetchQueue_.push_back(std::move(c));
    }
    if (!prefetchThread_.joinable()) {
        prefetchThread_ = gpu::Thread("creek-prefetch", [this] {
            gpu::bindThread(); // the database's device, not the default one
            std::unique_lock lock(prefetchMutex_);
            while (true) {
                prefetchCv_.wait(lock, [&] { return prefetchStop_ || !prefetchQueue_.empty(); });
                if (prefetchStop_) {
                    return;
                }
                if (gpu::contextLost()) { // EE-35: no CUDA call any more; the scans fail with the reason
                    prefetchQueue_.clear();
                    prefetchCv_.notify_all();
                    continue;
                }
                auto chunk = std::move(prefetchQueue_.front());
                prefetchQueue_.erase(prefetchQueue_.begin());
                prefetchBusy_++;
                lock.unlock();
                try {
                    chunk->prefetch(); // loads and leaves it resident (unpinned)
                    gpu::stream().sync();
                } catch (...) {
                    // A failed prefetch only means the scan loads it itself.
                }
                if (gpu::Thread::thisThreadAbandoned()) {
                    gpu::parkThread(); // the manager closed without this thread: touch nothing of it
                }
                chunk.reset();
                lock.lock();
                prefetchBusy_--;
                prefetchCv_.notify_all();
            }
        });
    }
    prefetchCv_.notify_all();
}

void StorageManager::waitForPrefetch() {
    std::unique_lock lock(prefetchMutex_);
    // EE-35: a load stuck on a lost context never ends, and nobody waits for it.
    while (!prefetchCv_.wait_for(lock, std::chrono::milliseconds(20), [&] { return prefetchQueue_.empty() && prefetchBusy_ == 0; })) {
        if (gpu::contextLost()) {
            throw RuntimeException(gpu::contextLostReason());
        }
    }
}

// ---------------------------------------------------------------- sequences

int64_t StorageManager::sequenceNext(catalog::sequence_id_t id,
    const catalog::SequenceDefinition& def, uint64_t count, std::vector<int64_t>& values) {
    std::lock_guard lock(sequenceMutex_);
    values.clear();
    auto& counter = sequences_[id];
    if (count == 0) {
        return counter.used ? counter.current : def.startValue;
    }
    __int128 first = counter.used ? static_cast<__int128>(counter.current) + def.increment
                                  : static_cast<__int128>(def.startValue);
    __int128 last = first + static_cast<__int128>(count - 1) * def.increment;
    auto inRange = [&](__int128 v) { return v >= def.minValue && v <= def.maxValue; };
    if (inRange(first) && inRange(last)) {
        counter.used = true;
        counter.current = static_cast<int64_t>(last);
        return static_cast<int64_t>(first);
    }
    if (!def.cycle) {
        throw RuntimeException("nextval: reached " +
                               std::string(def.increment > 0 ? "maximum" : "minimum") +
                               " value of sequence \"" + def.name + "\" " +
                               std::to_string(def.increment > 0 ? def.maxValue : def.minValue));
    }
    // Cycling: wrap to the other end each time the bound is passed.
    __int128 v = first;
    for (uint64_t i = 0; i < count; i++) {
        if (!inRange(v)) {
            v = def.increment > 0 ? def.minValue : def.maxValue;
        }
        values.push_back(static_cast<int64_t>(v));
        v += def.increment;
    }
    counter.used = true;
    counter.current = values.back();
    return values.front();
}

void StorageManager::sequenceRestore(catalog::sequence_id_t id, int64_t current) {
    std::lock_guard lock(sequenceMutex_);
    sequences_[id] = {true, current};
}

int64_t StorageManager::sequenceCurrent(catalog::sequence_id_t id) const {
    std::lock_guard lock(sequenceMutex_);
    auto it = sequences_.find(id);
    if (it == sequences_.end() || !it->second.used) {
        throw RuntimeException("currval: sequence is not yet defined. To define the sequence, "
                               "call nextval first.");
    }
    return it->second.current;
}

// ---------------------------------------------------------------- WAL replay

void StorageManager::applyWal(DatabaseState& state, const std::vector<char>& payload, bool live,
    const std::set<table_id_t>* only) {
    catalog::BinaryReader r(payload);
    auto wanted = [&](table_id_t id) { return !only || only->count(id) > 0; };
    auto table = [&](table_id_t id) -> const TableData& {
        auto it = state.tables.find(id);
        if (it == state.tables.end()) {
            throw StorageException("WAL replay: table " + std::to_string(id) + " has no data.");
        }
        return *it->second;
    };
    while (!r.atEnd()) {
        auto op = r.read<WalOp>();
        switch (op) {
        case WalOp::CATALOG: {
            auto n = r.read<uint64_t>();
            auto p = r.skip(n);
            catalog::BinaryReader inner(p, n);
            state.catalog = std::make_shared<catalog::Catalog>(catalog::Catalog::deserialize(inner));
            break;
        }
        case WalOp::CREATE_TABLE: {
            auto id = r.read<table_id_t>();
            auto data = std::make_shared<TableData>();
            data->id = id;
            data->isRel = r.read<uint8_t>();
            if (wanted(id)) {
                state.tables[id] = data;
            }
            break;
        }
        case WalOp::DROP_TABLE:
            state.tables.erase(r.read<table_id_t>());
            break;
        case WalOp::ADD_COLUMN: {
            auto id = r.read<table_id_t>();
            auto column = r.read<property_id_t>();
            auto type = r.readType();
            auto value = r.readValue();
            if (wanted(id)) {
                state.tables[id] = addColumn(*this, table(id), StoredColumn{column, type}, value);
            }
            break;
        }
        case WalOp::DROP_COLUMN: {
            auto id = r.read<table_id_t>();
            auto column = r.read<property_id_t>();
            if (wanted(id)) {
                state.tables[id] = dropColumn(table(id), column);
            }
            break;
        }
        case WalOp::APPEND: {
            auto id = r.read<table_id_t>();
            auto start = r.read<uint64_t>();
            auto read = PackedTable::read(r);
            if (!wanted(id)) {
                break;
            }
            auto packed = read.toDevice();
            auto& data = table(id);
            if (data.numOffsets != start) {
                throw StorageException("WAL replay: append to table " + std::to_string(id) +
                                       " at offset " + std::to_string(start) + ", expected " +
                                       std::to_string(data.numOffsets) + ".");
            }
            state.tables[id] =
                appendRows(*this, data, storedColumns(*state.catalog, id), packed.view, nullptr, true);
            break;
        }
        case WalOp::UPDATE: {
            auto id = r.read<table_id_t>();
            auto column = r.read<property_id_t>();
            auto read = PackedTable::read(r);
            if (!wanted(id)) {
                break;
            }
            auto packed = read.toDevice();
            auto type = columnType(entryOf(*state.catalog, id), column);
            state.tables[id] = scatterColumn(*this, table(id), StoredColumn{column, type},
                packed.view.column(0), packed.view.column(1), nullptr, true);
            break;
        }
        case WalOp::DELETE: {
            auto id = r.read<table_id_t>();
            auto read = PackedTable::read(r);
            if (!wanted(id)) {
                break;
            }
            auto packed = read.toDevice();
            state.tables[id] = markDeleted(*this, table(id), packed.view.column(0));
            break;
        }
        case WalOp::SEQUENCE: {
            auto id = r.read<catalog::sequence_id_t>();
            auto value = r.read<int64_t>();
            if (live) {
                sequenceRestore(id, value);
            }
            break;
        }
        default:
            throw StorageException("WAL replay: unknown record type " +
                                   std::to_string(static_cast<int>(op)) + ".");
        }
    }
    gpu::stream().sync();
}

// ---------------------------------------------------------------- manifest

void StorageManager::writeManifest(const DatabaseState& state, uint64_t number,
    const FreeSpaceMap& freeSpace,
    const std::map<table_id_t, std::shared_ptr<const PersistedPkIndex>>& pkIndexes,
    const PersistedSecondaryIndexes& secondaryIndexes) {
    catalog::BinaryWriter w;
    w.write(MANIFEST_MAGIC);
    w.write(MANIFEST_VERSION);
    w.write(number);
    w.write(state.commitTs);
    w.write(databaseId_);
    catalog::BinaryWriter cat;
    state.catalog->serialize(cat);
    w.write<uint64_t>(cat.buffer().size());
    w.writeBytes(cat.buffer().data(), cat.buffer().size());
    {
        std::lock_guard lock(sequenceMutex_);
        w.write<uint64_t>(sequences_.size());
        for (auto& [id, c] : sequences_) {
            w.write(id);
            w.write<uint8_t>(c.used);
            w.write(c.current);
        }
    }
    w.write<uint64_t>(nextChunkVersion_.load());
    w.write<uint64_t>(freedPages_.load());
    w.write(state.historyCutoff);
    w.write<uint64_t>(state.catalogLog ? state.catalogLog->size() : 0);
    if (state.catalogLog) {
        for (auto& [ts, c] : *state.catalogLog) {
            catalog::BinaryWriter one;
            c->serialize(one);
            w.write(ts);
            w.write<uint64_t>(one.buffer().size());
            w.writeBytes(one.buffer().data(), one.buffer().size());
        }
    }
    auto writeChunk = [&](const ColumnChunk& c) {
        w.write(c.version());
        w.writeType(c.type());
        w.write<int32_t>(c.numRows());
        writeStats(w, c.exactStats()); // files hold the data's statistics, not bounds folded by writes
        auto file = c.file();
        if (file.empty()) {
            throw InternalException("Checkpoint: chunk " + std::to_string(c.version()) +
                                    " is not in a file");
        }
        w.writeString(file.path);
        w.writeString(file.column);
    };
    w.write<uint64_t>(state.tables.size());
    for (auto& [id, t] : state.tables) {
        w.write(id);
        w.write<uint8_t>(t->isRel);
        w.write(t->numOffsets);
        w.write(t->numRows);
        w.write<uint32_t>(static_cast<uint32_t>(t->segments.size()));
        for (auto& seg : t->segments) {
            w.write(seg->startOffset);
            w.write<int32_t>(seg->numOffsets);
            w.write<int32_t>(seg->numRows);
            w.write<uint8_t>(seg->liveChunk != nullptr);
            if (seg->liveChunk) {
                writeChunk(*seg->liveChunk);
            }
            w.write<uint32_t>(static_cast<uint32_t>(seg->columns.size()));
            for (auto& [pid, chunk] : seg->columns) {
                w.write(pid);
                writeChunk(*chunk);
            }
        }
    }
    // ST-02, IX-01: the page file as this manifest sees it.
    w.write<uint64_t>(pageFile_->numPages());
    freeSpace.serialize(w);
    w.write<uint64_t>(pkIndexes.size());
    for (auto& [table, index] : pkIndexes) {
        w.write(table);
        w.write(index->keyType.id());
        w.write<int32_t>(index->keyType.scale());
        w.write(index->numKeys);
        index->keys.serialize(w);
        index->chars.serialize(w);
        index->offsets.serialize(w);
        w.write<uint8_t>(index->hasValidFrom);
        if (index->hasValidFrom) {
            w.write(index->validFromType.id());
            index->validFrom.serialize(w);
            index->validFromValid.serialize(w);
        }
    }
    w.write<uint64_t>(secondaryIndexes.size());
    for (auto& [key, index] : secondaryIndexes) {
        w.write(key.first);
        index->serialize(w);
    }
    auto crc = catalog::crc32c(w.buffer().data(), w.buffer().size());
    w.write(crc);
    writeFileAtomic(config_.path, "manifest-" + std::to_string(number), w.buffer());
}

void StorageManager::loadManifest(const std::string& name, DatabaseState& state, bool live) {
    auto bytes = readFile(config_.path + "/" + name, MAX_MANIFEST_BYTES);
    if (bytes.size() < 4) {
        throw StorageException("Corrupted manifest " + name + ".");
    }
    uint32_t crc;
    std::memcpy(&crc, bytes.data() + bytes.size() - 4, 4);
    if (catalog::crc32c(bytes.data(), bytes.size() - 4) != crc) {
        throw StorageException("Corrupted manifest " + name + ": checksum mismatch.");
    }
    catalog::BinaryReader r(bytes.data(), bytes.size() - 4);
    if (r.read<uint32_t>() != MANIFEST_MAGIC) {
        throw StorageException("Unsupported manifest " + name + ".");
    }
    auto manifestVersion = r.read<uint32_t>();
    if (manifestVersion != 4 && manifestVersion != MANIFEST_VERSION) {
        throw StorageException("Unsupported manifest " + name + ".");
    }
    auto number = r.read<uint64_t>();
    if (live) {
        manifestNumber_ = number;
    }
    state.commitTs = r.read<int64_t>();
    if (r.read<DatabaseId>() != databaseId_) {
        throw StorageException("Manifest " + name + " belongs to another database.");
    }
    auto catSize = r.read<uint64_t>();
    catalog::BinaryReader catReader(r.skip(catSize), catSize);
    state.catalog = std::make_shared<catalog::Catalog>(catalog::Catalog::deserialize(catReader));
    auto numSeq = r.read<uint64_t>();
    for (uint64_t i = 0; i < numSeq; i++) {
        auto id = r.read<catalog::sequence_id_t>();
        SequenceCounter c;
        c.used = r.read<uint8_t>();
        c.current = r.read<int64_t>();
        if (live) {
            sequences_[id] = c;
        }
    }
    auto nextVersion = r.read<uint64_t>();
    auto freed = r.read<uint64_t>();
    if (live) {
        nextChunkVersion_ = nextVersion;
        freedPages_ = freed;
    }
    {
        state.historyCutoff = r.read<int64_t>();
        auto logSize = r.read<uint64_t>();
        if (logSize > 0) {
            auto log = std::make_shared<CatalogLog>();
            for (uint64_t i = 0; i < logSize; i++) {
                auto ts = r.read<int64_t>();
                auto n = r.read<uint64_t>();
                catalog::BinaryReader one(r.skip(n), n);
                log->emplace_back(ts, std::make_shared<catalog::Catalog>(catalog::Catalog::deserialize(one)));
            }
            state.catalogLog = std::move(log);
        }
    }
    table_id_t currentTable = 0;
    property_id_t currentColumn = 0;
    auto readChunk = [&]() {
        auto version = r.read<uint64_t>();
        auto type = r.readType();
        auto rows = r.read<int32_t>();
        auto stats = readStats(r);
        FileRef file;
        file.path = r.readString();
        file.column = r.readString();
        if (live) {
            noteChunk(version, currentTable, currentColumn, static_cast<uint64_t>(rows) * 8);
        }
        return std::make_shared<const ColumnChunk>(*bufferManager_, version, std::move(type), rows,
            std::move(stats), std::move(file));
    };
    auto numTables = r.read<uint64_t>();
    for (uint64_t i = 0; i < numTables; i++) {
        auto t = std::make_shared<TableData>();
        t->id = r.read<table_id_t>();
        t->isRel = r.read<uint8_t>();
        t->numOffsets = r.read<uint64_t>();
        t->numRows = r.read<uint64_t>();
        auto numSegs = r.read<uint32_t>();
        for (uint32_t s = 0; s < numSegs; s++) {
            auto seg = std::make_shared<Segment>();
            seg->startOffset = r.read<uint64_t>();
            seg->numOffsets = r.read<int32_t>();
            seg->numRows = r.read<int32_t>();
            currentTable = t->id;
            if (r.read<uint8_t>()) {
                currentColumn = LIVE_COLUMN;
                seg->liveChunk = readChunk();
            }
            auto numCols = r.read<uint32_t>();
            for (uint32_t c = 0; c < numCols; c++) {
                auto pid = r.read<property_id_t>();
                currentColumn = pid;
                seg->columns[pid] = readChunk();
            }
            t->segments.push_back(std::move(seg));
        }
        state.tables[t->id] = std::move(t);
    }
    auto numPages = r.read<uint64_t>();
    auto freeSpace = FreeSpaceMap::deserialize(r);
    auto numIndexes = r.read<uint64_t>();
    std::map<table_id_t, std::shared_ptr<const PersistedPkIndex>> indexes;
    for (uint64_t i = 0; i < numIndexes; i++) {
        auto index = std::make_shared<PersistedPkIndex>();
        auto table = r.read<table_id_t>();
        auto type = r.read<cudf::type_id>();
        auto scale = r.read<int32_t>();
        index->keyType = cudf::is_fixed_point(cudf::data_type{type}) ? cudf::data_type{type, scale}
                                                                     : cudf::data_type{type};
        index->numKeys = r.read<uint64_t>();
        index->keys = DiskArray::Ref::deserialize(r);
        index->chars = DiskArray::Ref::deserialize(r);
        index->offsets = DiskArray::Ref::deserialize(r);
        index->hasValidFrom = r.read<uint8_t>();
        if (index->hasValidFrom) {
            index->validFromType = cudf::data_type{r.read<cudf::type_id>()};
            index->validFrom = DiskArray::Ref::deserialize(r);
            index->validFromValid = DiskArray::Ref::deserialize(r);
        }
        index->file = pageFile_;
        indexes[table] = std::move(index);
    }
    PersistedSecondaryIndexes secondary;
    if (manifestVersion >= 5) {
        auto numSecondary = r.read<uint64_t>();
        for (uint64_t i = 0; i < numSecondary; i++) {
            auto table = r.read<table_id_t>();
            auto index = std::make_shared<PersistedSecondaryIndex>(PersistedSecondaryIndex::deserialize(r));
            index->file = pageFile_;
            if (auto it = state.tables.find(table); it != state.tables.end()) {
                index->version = it->second->version; // the state it indexes is this one
            }
            secondary[{table, index->columns}] = std::move(index);
        }
    }
    // Only the current manifest's pages are valid: an old manifest's may have been reused.
    if (live) {
        pageFile_->restore(numPages, std::move(freeSpace));
        pkIndexes_ = indexes;
        for (auto& [table, index] : indexes) {
            auto it = state.tables.find(table);
            if (it != state.tables.end()) {
                it->second->persistedPk = index;
            }
        }
        secondaryIndexes_ = secondary;
        for (auto& [key, index] : secondary) {
            if (auto it = state.tables.find(key.first); it != state.tables.end()) {
                it->second->persistedSecondary[key.second] = index;
            }
        }
    }
}

// ---------------------------------------------------------------- checkpoint

void StorageManager::checkpoint() {
    checkpoint(std::chrono::milliseconds(10000));
}

bool StorageManager::checkpoint(std::chrono::milliseconds waitForWriter) {
    return checkpointImpl(waitForWriter, waitForWriter.count() == 0);
}

bool StorageManager::checkpointImpl(std::chrono::milliseconds waitForWriter, bool falseOnTimeout) {
    if (config_.readOnly) {
        return true;
    }
    {
        std::unique_lock lock(mutex_);
        auto free = [&] { return !writerActive_ && !checkpointing_; };
        if (!waitForWriterSlot(lock, waitForWriter, free)) { // G-8, KERN-B8
            if (falseOnTimeout) {
                return false;
            }
            throw TransactionException("Timeout waiting for the active write transaction to end "
                                       "before checkpointing.");
        }
        checkpointing_ = true; // keeps writers out; readers continue (TR-14)
    }
    bool gateClosed = false;
    auto done = [&] {
        if (gateClosed) {
            delta_->openGate(true);
        }
        std::lock_guard lock(mutex_);
        checkpointing_ = false;
        gateDrained_ = false;
        writerDone_.notify_all();
    };
    try {
        if (delta_) {
            // CW-03: the log is truncated below: every CPU commit must be in the checkpointed state.
            gateClosed = true; // before the wait: closeGate counts the closer first, a timeout must reopen
            delta_->closeGate(true);
            mergeDeltaImpl(true);
            std::lock_guard lock(mutex_);
            gateDrained_ = true;
        }
        checkpointHoldingWriter();
    } catch (...) {
        done();
        throw;
    }
    done();
    return true;
}

std::shared_ptr<const DatabaseState> StorageManager::purgeHistory() {
    auto retention = historyRetention();
    if (retention <= 0) {
        return nullptr;
    }
    std::shared_ptr<const DatabaseState> state;
    {
        std::lock_guard lock(mutex_);
        state = committed_;
    }
    auto cutoff = state->commitTs - retention;
    if (cutoff <= state->historyCutoff) {
        return nullptr;
    }
    auto next = std::make_shared<DatabaseState>(*state);
    next->historyCutoff = cutoff;
    for (auto& [id, table] : state->tables) {
        if (!isHistoryId(id)) {
            continue;
        }
        auto& entry = entryOf(*state->catalog, id);
        if (auto purged = purgeHistoryBefore(*this, entry, *table, *state->catalog, id, cutoff)) {
            next->tables[id] = std::move(purged);
        }
    }
    // The catalogs older than the cutoff, except the one in force at it.
    if (state->catalogLog && state->catalogLog->size() > 1) {
        auto log = std::make_shared<CatalogLog>();
        auto& old = *state->catalogLog;
        for (size_t i = 0; i < old.size(); i++) {
            if (i + 1 == old.size() || old[i + 1].first > cutoff) {
                log->push_back(old[i]);
            }
        }
        next->catalogLog = std::move(log);
    }
    return next;
}

void StorageManager::setDeviceCacheLimit(uint64_t bytes) {
    bufferManager_->setDeviceLimit(bytes);
    retierTimePartitions(*state());
}

void StorageManager::evictEventsOlderThan(const DatabaseState& state, table_id_t table, int64_t time) {
    {
        std::lock_guard lock(windowMutex_);
        auto [it, inserted] = eventWindowFloor_.emplace(table, time);
        if (!inserted) {
            it->second = std::max(it->second, time);
        }
    }
    evictSegmentsOlderThan(state, table, time);
}

void StorageManager::evictSegmentsOlderThan(const DatabaseState& state, table_id_t table, int64_t time,
    const std::set<const Segment*>* only) {
    auto found = state.tables.find(table);
    if (found == state.tables.end()) {
        return; // dropped since
    }
    auto& entry = entryOf(*state.catalog, table);
    auto column = entry.temporal.eventTime;
    if (column == catalog::INVALID_PROPERTY_ID) {
        return;
    }
    auto bits = [](const Value& v) -> int64_t {
        switch (v.type().id()) {
        case TypeID::INT8: return v.get<int8_t>();
        case TypeID::INT16: return v.get<int16_t>();
        case TypeID::INT32:
        case TypeID::DATE: return v.get<int32_t>();
        case TypeID::UINT8: return v.get<uint8_t>();
        case TypeID::UINT16: return v.get<uint16_t>();
        case TypeID::UINT32: return v.get<uint32_t>();
        default: return v.get<int64_t>();
        }
    };
    for (auto& seg : found->second->segments) {
        if (only && !only->count(seg.get())) {
            continue;
        }
        auto it = seg->columns.find(column);
        if (it == seg->columns.end()) {
            continue;
        }
        auto stats = it->second->stats();
        if (stats.max.isNull() || bits(stats.max) >= time) {
            continue;
        }
        for (auto& [id, chunk] : seg->columns) {
            bufferManager_->evictChunk(chunk.get());
        }
        if (auto live = std::atomic_load(&seg->liveChunk)) {
            bufferManager_->evictChunk(live.get());
        }
    }
}

void StorageManager::retierTimePartitions(const DatabaseState& state) {
    const uint64_t budget = bufferManager_->stats().deviceLimit / 2;
    auto bits = [](const Value& v) -> int64_t {
        switch (v.type().id()) {
        case TypeID::INT8: return v.get<int8_t>();
        case TypeID::INT16: return v.get<int16_t>();
        case TypeID::INT32:
        case TypeID::DATE: return v.get<int32_t>();
        case TypeID::UINT8: return v.get<uint8_t>();
        case TypeID::UINT16: return v.get<uint16_t>();
        case TypeID::UINT32: return v.get<uint32_t>();
        default: return v.get<int64_t>();
        }
    };
    for (auto& [id, table] : state.tables) {
        if (isHistoryId(id) || table->segments.size() < 2) {
            continue;
        }
        const auto& t = entryOf(*state.catalog, id).temporal;
        auto time = t.hasEventTime() ? t.eventTime : t.validFrom;
        if (time == catalog::INVALID_PROPERTY_ID) {
            continue;
        }
        // Segments by their latest time, newest first.
        std::vector<std::pair<int64_t, const Segment*>> order;
        for (auto& seg : table->segments) {
            auto it = seg->columns.find(time);
            if (it == seg->columns.end()) {
                continue;
            }
            auto stats = it->second->stats();
            order.emplace_back(stats.max.isNull() ? INT64_MIN : bits(stats.max), seg.get());
        }
        std::stable_sort(order.begin(), order.end(), [](const auto& a, const auto& b) { return a.first > b.first; });
        uint64_t used = 0;
        for (size_t i = 0; i < order.size(); i++) {
            auto& seg = *order[i].second;
            uint64_t bytes = 0;
            for (auto& [column, chunk] : seg.columns) {
                bytes += chunk->isResident() ? chunk->deviceBytes() : static_cast<uint64_t>(chunk->numRows()) * 8;
            }
            // Always at least the newest segment; then while the budget lasts.
            bool cold = i > 0 && used + bytes > budget;
            used += bytes;
            for (auto& [column, chunk] : seg.columns) {
                chunk->setColdTier(cold);
            }
            if (auto live = std::atomic_load(&seg.liveChunk)) {
                live->setColdTier(cold);
            }
        }
    }
}

void StorageManager::compressIdleTemporalGraphs() {
    std::shared_ptr<const DatabaseState> state;
    {
        std::lock_guard lock(mutex_);
        state = committed_;
    }
    for (auto& [id, table] : state->tables) {
        std::lock_guard lock(table->cacheMutex);
        for (auto& [key, cached] : table->temporalGraphs) {
            if (!cached.graph || cached.graph.use_count() > 1) {
                continue;
            }
            auto compressed = std::make_shared<CompressedTemporalGraph>();
            compressed->out = compressTemporalCsr(cached.graph->out);
            compressed->in = compressTemporalCsr(cached.graph->in);
            if (compressed->bytes() < cached.graph->deviceBytes()) {
                cached.compressed = std::move(compressed);
                cached.graph.reset();
            }
        }
    }
}

void StorageManager::checkpointHoldingWriter() {
    CREEKDB_LOG(Debug, "storage", "checkpoint of " + config_.path);
    // OPS-06, audit X-4: a checkpoint works for the database (also when a commit or the WAL size starts it), and what
    // it builds (live masks, compressed graphs) stays: none of it is the memory of the statement it runs under.
    gpu::QueryMemoryScope shared(nullptr);
    // Published only once it is durable: the log written after a failed checkpoint must still replay
    // on the last manifest, with the history rows that one has.
    auto purged = purgeHistory();
    compressIdleTemporalGraphs();
    auto publish = [&] {
        if (purged) {
            std::lock_guard lock(mutex_);
            committed_ = purged;
            asOfCache_.clear();
        }
    };
    if (inMemory_) {
        publish();
        return;
    }
    std::shared_ptr<const DatabaseState> state = purged;
    if (!state) {
        std::lock_guard lock(mutex_);
        state = committed_;
    }
    checkpointState(std::move(state));
    publish();
}

void StorageManager::checkpointState(std::shared_ptr<const DatabaseState> state) {
    checkpointStateImpl(std::move(state));
    noteCheckpointSucceeded(); // KERN-B9: any checkpoint written (CHECKPOINT, automatic, bulk commit) ends the backoff
}

void StorageManager::checkpointStateImpl(std::shared_ptr<const DatabaseState> state) {
    gpu::QueryMemoryScope shared(nullptr); // as in checkpointHoldingWriter; a bulk commit comes here directly
    auto number = manifestNumber_.load() + 1;
    // 1. Every chunk not yet in a file goes into one Parquet file per segment. The chunks learn
    // their files only when all of them are written: a checkpoint that fails leaves no trace.
    std::vector<std::pair<const ColumnChunk*, FileRef>> written;
    // NEW-7: chunks this checkpoint brought to the GPU only to write them; evicted again once written.
    std::vector<const ColumnChunk*> loadedHere;
    std::set<const Segment*> writtenSegments;
    std::vector<std::string> newFiles;
    auto discardNewFiles = [&] {
        std::error_code ec;
        for (auto& f : newFiles) {
            fs::remove(f, ec);
        }
    };
    try {
    for (auto& [id, table] : state->tables) {
        for (size_t s = 0; s < table->segments.size(); s++) {
            auto& seg = *table->segments[s];
            std::vector<const ColumnChunk*> dirty;
            // GM-06: the file holds the rows live in this version as a plain column.
            if (seg.numRows < seg.numOffsets && !seg.liveChunk) {
                std::atomic_store(&seg.liveChunk,
                    makeChunk(*this, seg.versions->visibleMask(seg.numOffsets, seg.visibleVersion),
                        TypeID::BOOL, id, LIVE_COLUMN));
            }
            if (seg.liveChunk && seg.liveChunk->file().empty()) {
                dirty.push_back(seg.liveChunk.get());
            }
            for (auto& [pid, chunk] : seg.columns) {
                if (chunk->file().empty()) {
                    dirty.push_back(chunk.get());
                }
            }
            if (dirty.empty()) {
                continue;
            }
            writtenSegments.insert(&seg);
            std::vector<std::shared_ptr<const cudf::column>> pins;
            std::vector<cudf::column_view> views;
            for (auto c : dirty) {
                if (!c->isResident()) {
                    loadedHere.push_back(c);
                }
                pins.push_back(c->device());
                views.push_back(fileView(pins.back()->view()));
            }
            cudf::table_view tv(views);
            cudf::io::table_input_metadata meta(tv);
            for (size_t i = 0; i < dirty.size(); i++) {
                meta.column_metadata[i].set_name("c" + std::to_string(dirty[i]->version()));
            }
            // The first chunk's version keeps the name unique among attempts at this checkpoint: one
            // that failed after writing its files leaves chunks pointing at them.
            auto rel = "data/t" + std::to_string(id) + "-s" + std::to_string(s) + "-k" +
                       std::to_string(number) + "-v" + std::to_string(dirty[0]->version()) + ".parquet";
            auto path = config_.path + "/" + rel;
            auto options = cudf::io::parquet_writer_options::builder(cudf::io::sink_info{path}, tv)
                               .metadata(meta)
                               .compression(config_.compression ? cudf::io::compression_type::ZSTD
                                                                : cudf::io::compression_type::NONE)
                               .write_arrow_schema(true)
                               .build();
            newFiles.push_back(path);
            cudf::io::write_parquet(options, gpu::stream());
            if (storageWriteFaultFor("parquet")) {
                fs::resize_file(path, fs::file_size(path) / 2); // test: a final flush that was lost
            }
            syncPath(path, false);
            // KERN-A3: whether cuDF's file sink reports a failed final flush (ENOSPC) is not documented.
            // The file is referenced (and the WAL dropped) only once its footer reads back with every row.
            verifyParquetFile(path, tv.num_rows(), static_cast<int>(dirty.size()));
            for (auto c : dirty) {
                written.emplace_back(c, FileRef{rel, "c" + std::to_string(c->version())});
            }
        }
    }
    if (config_.maxDbBytes) {
        // ST-01: what the directory will hold after this checkpoint's garbage collection.
        std::set<std::string> files;
        for (auto& [c, f] : written) {
            files.insert(f.path);
        }
        for (auto& [id, table] : state->tables) {
            for (auto& seg : table->segments) {
                if (seg->liveChunk && !seg->liveChunk->file().empty()) {
                    files.insert(seg->liveChunk->file().path);
                }
                for (auto& [pid, chunk] : seg->columns) {
                    if (!chunk->file().empty()) {
                        files.insert(chunk->file().path);
                    }
                }
            }
        }
        uint64_t total = 0;
        for (auto& f : files) {
            total += fs::file_size(config_.path + "/" + f);
        }
        if (total > config_.maxDbBytes) {
            throw StorageException("The database would exceed maxDBSize (" +
                                   std::to_string(config_.maxDbBytes) + " bytes).");
        }
    }
    } catch (...) {
        discardNewFiles();
        throw;
    }
    for (auto& [c, f] : written) {
        c->setFile(std::move(f));
    }
    syncPath(config_.path + "/data", true);
    crashPoint("checkpoint_after_data");
    // Primary-key indexes (IX-01): tables whose index is already on pages keep it, built ones are
    // written, the pages of indexes that changed or went away are freed with this checkpoint.
    OptimisticAllocator allocator(*pageFile_);
    std::map<table_id_t, std::shared_ptr<const PersistedPkIndex>> indexes;
    {
        std::lock_guard lock(pageMutex_);
        for (auto& [id, table] : state->tables) {
            if (table->isRel) {
                continue;
            }
            std::lock_guard tableLock(table->cacheMutex);
            if (table->persistedPk) {
                indexes[id] = table->persistedPk;
            } else if (table->pkIndex) {
                indexes[id] = std::make_shared<PersistedPkIndex>(
                    writePkIndex(allocator, pageFile_, *table->pkIndex));
            }
        }
        for (auto& [id, index] : pkIndexes_) {
            auto it = indexes.find(id);
            if (it == indexes.end() || it->second != index) {
                for (auto ref : {index->keys, index->chars, index->offsets, index->validFrom, index->validFromValid}) {
                    for (auto& r : DiskArray::pages(*pageFile_, ref)) {
                        allocator.free(r);
                    }
                }
            }
        }
    }
    // IX-10: the sorted indexes the catalog defines (CREATE INDEX, UNIQUE constraints), each for the
    // version being checkpointed: kept when the pages already hold that version, written otherwise.
    PersistedSecondaryIndexes secondary;
    for (auto& [id, table] : state->tables) {
        if (isHistoryId(id)) {
            continue;
        }
        const auto& entry = entryOf(*state->catalog, id);
        std::set<std::vector<property_id_t>> keys;
        for (const auto* ix : state->catalog->sortedIndexes(entry.id)) {
            keys.insert(ix->properties);
        }
        for (const auto* c : state->catalog->constraints(entry.id)) {
            if (c->kind == catalog::ConstraintKind::UNIQUE) {
                keys.insert(c->properties);
            }
        }
        for (const auto& key : keys) {
            std::shared_ptr<const PersistedSecondaryIndex> onPages;
            {
                std::lock_guard tableLock(table->cacheMutex);
                if (auto it = table->persistedSecondary.find(key); it != table->persistedSecondary.end() &&
                                                                    it->second->version == table->version &&
                                                                    !it->second->pagesFreed->load()) {
                    onPages = it->second;
                }
            }
            if (!onPages) {
                auto index = secondaryIndexOf(entry, *table, key, config_.segmentSizeLog2);
                std::lock_guard lock(pageMutex_);
                onPages = std::make_shared<PersistedSecondaryIndex>(writeSecondaryIndex(allocator, pageFile_, *index));
            }
            secondary[{id, key}] = onPages;
        }
    }
    {
        std::lock_guard lock(pageMutex_);
        for (auto& [key, index] : secondaryIndexes_) {
            auto it = secondary.find(key);
            if (it == secondary.end() || it->second != index) {
                std::vector<DiskArray::Ref> refs{index->offsets};
                for (auto& c : index->keys) {
                    refs.push_back(c.data);
                    refs.push_back(c.chars);
                }
                for (auto& ref : refs) {
                    for (auto& r : DiskArray::pages(*pageFile_, ref)) {
                        allocator.free(r);
                    }
                }
            }
        }
    }
    pageFile_->sync();
    crashPoint("checkpoint_after_index");
    // Space accounting (FSM_INFO): data of tables and columns that no longer exist was freed.
    // (Superseded versions of live columns are not counted: they correspond to in-place updates
    // in a page-based store.) The state's chunks are the candidates of the next checkpoint.
    {
        std::unordered_map<uint64_t, ChunkOwner> kept;
        std::set<std::pair<table_id_t, property_id_t>> columns;
        for (auto& [id, table] : state->tables) {
            for (auto& seg : table->segments) {
                auto keep = [&](property_id_t column, const ColumnChunk& c) {
                    kept[c.version()] = {id, column,
                        c.deviceBytes() ? c.deviceBytes() : static_cast<uint64_t>(c.numRows()) * 8};
                    columns.insert({id, column});
                };
                if (seg->liveChunk) {
                    keep(LIVE_COLUMN, *seg->liveChunk);
                }
                for (auto& [pid, chunk] : seg->columns) {
                    keep(pid, *chunk);
                }
            }
        }
        std::lock_guard lock(chunkMutex_);
        uint64_t freedBytes = 0;
        for (auto& [version, owner] : candidateChunks_) {
            if (!kept.count(version) && !columns.count({owner.table, owner.column}) &&
                owner.column != LIVE_COLUMN) {
                freedBytes += owner.bytes;
            }
        }
        freedPages_ += (freedBytes + 4095) / 4096;
        candidateChunks_ = std::move(kept);
    }
    // 2. The manifest, then CURRENT: the checkpoint is atomic at this rename.
    writeManifest(*state, number, allocator.afterCommit(), indexes, secondary);
    // NEW-7: writing a segment (its file, the manifest's exact statistics) must not leave it on the GPU: what
    // was not resident goes back out, and so do written segments outside the event stream's window (TC-03),
    // also when the stream's eviction ran while this checkpoint was holding them. Only a cache decision: a
    // failure here is not the checkpoint's.
    try {
        for (auto c : loadedHere) {
            bufferManager_->evictChunk(c);
        }
        std::map<table_id_t, int64_t> floors;
        {
            std::lock_guard lock(windowMutex_);
            floors = eventWindowFloor_;
        }
        for (auto& [table, time] : floors) {
            evictSegmentsOlderThan(*state, table, time, &writtenSegments);
        }
    } catch (const std::exception&) {
    }
    crashPoint("checkpoint_after_manifest");
    auto current = "manifest-" + std::to_string(number) + "\n";
    // From the rename on, the checkpoint is what a reopen may find: nothing after it may fail the
    // checkpoint (a bulk commit would be reported failed and undone, then reappear after a crash). A
    // directory fsync that keeps failing leaves the rename's durability unknown: the log and the older
    // manifests stay (step 3 and 4 are skipped), so a crash that loses the rename still recovers.
    bool currentSynced = true;
    writeFileAtomic(config_.path, "CURRENT", std::vector<char>(current.begin(), current.end()), &currentSynced);
    if (!currentSynced) {
        CREEKDB_LOG(Error, "storage", "Checkpoint " + std::to_string(number) + ": the directory " + config_.path +
                                   " could not be synced after CURRENT was renamed; the WAL and older manifests are "
                                   "kept until a later checkpoint syncs.");
    }
    std::lock_guard logFiles(logFilesMutex_); // AS OF reads these files: until the end of this function
    manifestNumber_ = number;
    {
        std::lock_guard lock(pageMutex_);
        allocator.commit();
        for (auto& [id, index] : pkIndexes_) {
            auto it = indexes.find(id);
            if (it == indexes.end() || it->second != index) {
                index->pagesFreed->store(true);
            }
        }
        pkIndexes_ = indexes;
        for (auto& [id, index] : indexes) {
            auto& table = state->tables.at(id);
            std::lock_guard tableLock(table->cacheMutex);
            table->persistedPk = index;
        }
        for (auto& [key, index] : secondaryIndexes_) {
            auto it = secondary.find(key);
            if (it == secondary.end() || it->second != index) {
                index->pagesFreed->store(true);
            }
        }
        secondaryIndexes_ = secondary;
        for (auto& [key, index] : secondary) {
            auto& table = state->tables.at(key.first);
            std::lock_guard tableLock(table->cacheMutex);
            table->persistedSecondary[key.second] = index;
        }
    }
    // GM-06: this state's live columns are in files now; version arrays stay only as long as older
    // snapshots use them.
    for (auto& [id, table] : state->tables) {
        for (auto& seg : table->segments) {
            if (seg->liveChunk) {
                std::atomic_store(&seg->versions, std::shared_ptr<RowVersions>{});
            }
        }
    }
    crashPoint("checkpoint_after_current");
    // The checkpoint took effect with CURRENT. A failure from here on does not undo it: the log stays
    // valid (recovery skips what the manifest holds) and the next checkpoint collects the garbage. It
    // must not be reported as a failed checkpoint: a bulk commit would undo a durable transaction.
    try {
        if (!currentSynced) {
            throw StorageException("CURRENT not known to be durable");
        }
        // 3. The WAL holds nothing newer than the manifest (no writer can have committed). With
        // history it is archived as the delta from the previous manifest to this one.
        if (keepsHistory()) {
            // The new log exists before the old one moves: at every moment wal_ is the file named wal.
            auto log = config_.path + "/wal";
            auto archive = log + "-" + std::to_string(number);
            auto next = std::make_unique<WalFile>(log + ".new", databaseId_);
            // The marker moves first: whatever throws below must leave wal_ writing the file named wal
            // (a log appended to after it became wal-N is never replayed).
            moveLostMarker(log, archive);
            try {
                fs::rename(log, archive);
            } catch (...) {
                moveLostMarker(archive, log);
                throw;
            }
            try {
                fs::rename(log + ".new", log);
            } catch (...) {
                fs::rename(archive, log);
                moveLostMarker(archive, log);
                throw;
            }
            next->renamedTo(log);
            {
                std::lock_guard lock(mutex_); // walBytes() reads it from other threads
                wal_ = std::move(next);
            }
            syncPath(config_.path, true);
        } else {
            std::lock_guard walLock(walMutex_);
            wal_->reset();
            removeLostMarker(config_.path + "/wal");
            // Recovery reads this log as saying history was on at the last checkpoint.
            std::error_code ec;
            fs::remove(config_.path + "/wal-" + std::to_string(number - 1), ec);
            removeLostMarker(config_.path + "/wal-" + std::to_string(number - 1));
        }
        // 4. Old manifests beyond the retention, and data files no retained manifest uses.
        if (keepsHistory()) {
            auto retention = historyRetention();
            if (retention > 0) {
                // Keep the newest anchor at or before the cutoff (it serves AS OF the cutoff) and
                // everything after it.
                auto cutoff = state->commitTs - retention;
                uint64_t anchor = 0;
                for (uint64_t k = 1; k <= number; k++) {
                    auto path = config_.path + "/manifest-" + std::to_string(k);
                    std::ifstream in(path, std::ios::binary);
                    char header[24];
                    if (!in || !in.read(header, sizeof(header))) {
                        continue;
                    }
                    int64_t ts;
                    std::memcpy(&ts, header + 16, 8);
                    if (ts <= cutoff) {
                        anchor = k;
                    }
                }
                if (anchor > 1 || (anchor == 1 && fs::exists(config_.path + "/wal-1"))) {
                    for (uint64_t k = 1; k <= anchor; k++) {
                        if (k < anchor) {
                            fs::remove(config_.path + "/manifest-" + std::to_string(k));
                        }
                        fs::remove(config_.path + "/wal-" + std::to_string(k));
                        removeLostMarker(config_.path + "/wal-" + std::to_string(k));
                    }
                    collectGarbage(anchor, number);
                    std::lock_guard lock(mutex_);
                    asOfCache_.clear();
                }
            }
        } else if (config_.manifestsToKeep > 0 && number > config_.manifestsToKeep) {
            for (uint64_t k = 1; k + config_.manifestsToKeep <= number; k++) {
                fs::remove(config_.path + "/manifest-" + std::to_string(k));
            }
            collectGarbage(number - config_.manifestsToKeep + 1, number);
        }
    } catch (const std::exception&) {
    }
    dataBytes_ = directoryBytes(config_.path) - directoryBytes(config_.path + "/spill") - wal_->size();
}

int64_t StorageManager::historyRetention() const {
    int64_t retention = config_.historyRetentionMicros;
    bool unbounded = false;
    auto current = catalog();
    if (auto d = current->defaultHistoryRetention()) {
        retention = std::max(retention, (static_cast<int64_t>(d->months) * 30 + d->days) * datetime::MICROS_PER_DAY + d->micros);
    }
    for (auto t : current->tables()) {
        if (!t->temporal.systemVersioning) {
            continue;
        }
        if (!t->temporal.historyRetention) {
            unbounded = unbounded || retention == 0;
            continue;
        }
        auto& r = *t->temporal.historyRetention;
        // Months as 30 days: retention is a lower bound on what is kept.
        auto micros = (static_cast<int64_t>(r.months) * 30 + r.days) * datetime::MICROS_PER_DAY +
                      r.micros;
        retention = std::max(retention, micros);
    }
    return unbounded ? 0 : retention;
}

void StorageManager::collectGarbage(uint64_t oldestManifest, uint64_t newestManifest) {
    std::set<std::string> used;
    for (uint64_t k = oldestManifest; k <= newestManifest; k++) {
        auto name = "manifest-" + std::to_string(k);
        if (!fs::exists(config_.path + "/" + name)) {
            continue;
        }
        DatabaseState tmp;
        loadManifest(name, tmp, false);
        for (auto& [tid, t] : tmp.tables) {
            for (auto& seg : t->segments) {
                if (seg->liveChunk) {
                    used.insert(seg->liveChunk->file().path);
                }
                for (auto& [pid, c] : seg->columns) {
                    used.insert(c->file().path);
                }
            }
        }
    }
    for (auto& entry : fs::directory_iterator(config_.path + "/data")) {
        auto rel = "data/" + entry.path().filename().string();
        if (!used.count(rel)) {
            bufferManager_->removeFileWhenUnused(rel);
        }
    }
}

} // namespace creekdb::storage
