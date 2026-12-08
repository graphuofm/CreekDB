#include "storage/temp_files.h"

#include <dirent.h>
#include <fcntl.h>
#include <signal.h>
#include <sys/file.h>
#include <sys/stat.h>
#include <unistd.h>

#include <cerrno>
#include <cstring>
#include <ctime>
#include <filesystem>
#include <system_error>
#include <vector>

#include "creekdb/exception.h"

namespace fs = std::filesystem;

namespace creekdb::storage {

std::string temporaryRoot() {
    std::error_code ec;
    auto root = fs::temp_directory_path(ec); // TMPDIR, TMP, TEMP, TEMPDIR, else /tmp
    return ec ? std::string("/tmp") : root.string();
}

std::string makePrivateDirectory(const std::string& root, const std::string& prefix) {
    std::string pattern = root + "/" + prefix + "-" + std::to_string(::getpid()) + "-XXXXXX";
    std::vector<char> name(pattern.begin(), pattern.end());
    name.push_back('\0');
    if (!::mkdtemp(name.data())) {
        throw StorageException("Cannot create a temporary directory in " + root + ": " + std::strerror(errno) + ".");
    }
    return std::string(name.data());
}

int createPrivateFile(const std::string& path) {
    return ::open(path.c_str(), O_WRONLY | O_CREAT | O_EXCL | O_NOFOLLOW | O_CLOEXEC, 0600);
}

PrivateDirectoryLock::PrivateDirectoryLock(const std::string& directory) {
    fd_ = ::open(directory.c_str(), O_RDONLY | O_DIRECTORY | O_NOFOLLOW | O_CLOEXEC);
    if (fd_ >= 0) {
        ::flock(fd_, LOCK_EX | LOCK_NB);
    }
}

PrivateDirectoryLock::~PrivateDirectoryLock() {
    if (fd_ >= 0) {
        ::close(fd_);
    }
}

namespace {

constexpr time_t STALE_AFTER_SECONDS = 3600;

// The pid of "<prefix>-<pid>-<anything>", or 0.
pid_t pidOf(const std::string& name, const std::string& prefix) {
    if (name.size() <= prefix.size() + 1 || name.compare(0, prefix.size(), prefix) != 0 ||
        name[prefix.size()] != '-') {
        return 0;
    }
    size_t i = prefix.size() + 1;
    uint64_t pid = 0;
    size_t digits = 0;
    while (i < name.size() && name[i] >= '0' && name[i] <= '9' && digits < 10) {
        pid = pid * 10 + static_cast<uint64_t>(name[i] - '0');
        i++;
        digits++;
    }
    if (digits == 0 || i >= name.size() || name[i] != '-' || pid == 0 || pid > INT32_MAX) {
        return 0;
    }
    return static_cast<pid_t>(pid);
}

} // namespace

size_t removeStaleDirectories(const std::string& root, const std::string& prefix) {
    DIR* dir = ::opendir(root.c_str());
    if (!dir) {
        return 0;
    }
    std::vector<std::string> stale;
    const uid_t self = ::geteuid();
    while (auto entry = ::readdir(dir)) {
        std::string name = entry->d_name;
        pid_t pid = pidOf(name, prefix);
        if (pid == 0 || pid == ::getpid()) {
            continue;
        }
        std::string path = root + "/" + name;
        struct stat st;
        if (::lstat(path.c_str(), &st) != 0 || !S_ISDIR(st.st_mode) || st.st_uid != self) {
            continue; // a symlink, a file, or someone else's: not ours to remove
        }
        // Changed in the last hour: perhaps a process in another pid namespace that does not hold the flock (a
        // binary from before it, with the old name form creekdb-spill-<pid>-<n>); left for a later run.
        if (st.st_mtime > ::time(nullptr) - STALE_AFTER_SECONDS) {
            continue;
        }
        if (::kill(pid, 0) == 0 || errno != ESRCH) {
            continue; // alive (or not ours to signal: alive too)
        }
        int fd = ::open(path.c_str(), O_RDONLY | O_DIRECTORY | O_NOFOLLOW | O_CLOEXEC);
        if (fd < 0) {
            continue;
        }
        struct stat held;
        bool ours = ::fstat(fd, &held) == 0 && held.st_uid == self && held.st_dev == st.st_dev &&
                    held.st_ino == st.st_ino;
        bool free = ours && ::flock(fd, LOCK_EX | LOCK_NB) == 0; // a live owner in another pid namespace holds it
        ::close(fd);
        if (free) {
            stale.push_back(std::move(path));
        }
    }
    ::closedir(dir);
    size_t removed = 0;
    for (const auto& path : stale) {
        std::error_code ec;
        fs::remove_all(path, ec); // does not follow symlinks inside
        removed += ec ? 0 : 1;
    }
    return removed;
}

} // namespace creekdb::storage
