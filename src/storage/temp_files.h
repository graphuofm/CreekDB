#pragma once

// F-18, D-20, G-14: temporary directories and files of the engine (spill files of in-memory and read-only
// databases, local copies of uploads). Names are not predictable, directories are 0700 and the process's own,
// files are created new (never an existing file or a symlink someone put there), and directories a crashed
// process left behind are removed by the next one.

#include <string>

namespace creekdb::storage {

// The temporary directory: TMPDIR (or TMP, TEMP, TEMPDIR) if set, else /tmp.
std::string temporaryRoot();

// A new directory <root>/<prefix>-<pid>-XXXXXX made by mkdtemp (mode 0700, owned by this user). Throws
// StorageException when it cannot be made.
std::string makePrivateDirectory(const std::string& root, const std::string& prefix);

// A new file for writing: O_CREAT | O_EXCL | O_NOFOLLOW, mode 0600. Returns the descriptor, or -1 with errno.
int createPrivateFile(const std::string& path);

// A directory made by makePrivateDirectory, held with flock while this object lives: another process does not
// take it for stale while its owner runs, whatever pid namespace either is in.
class PrivateDirectoryLock {
public:
    PrivateDirectoryLock() = default;
    explicit PrivateDirectoryLock(const std::string& directory);
    ~PrivateDirectoryLock();
    PrivateDirectoryLock(const PrivateDirectoryLock&) = delete;
    PrivateDirectoryLock& operator=(const PrivateDirectoryLock&) = delete;

private:
    int fd_ = -1;
};

// Removes the directories <root>/<prefix>-<pid>-* that belong to this user (a real directory, not a symlink,
// owner = effective uid), not changed for an hour, whose process is gone (kill(pid, 0) says ESRCH) and whose lock
// nobody holds. The hour protects owners that hold no lock (old binaries) and run in another pid namespace, where
// their pid looks dead; one idle for longer is still at risk. Never touches anything of another user. Returns how
// many it removed.
size_t removeStaleDirectories(const std::string& root, const std::string& prefix);

} // namespace creekdb::storage
