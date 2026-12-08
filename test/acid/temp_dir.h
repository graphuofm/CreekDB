// `--dir TEMP`: a fresh directory under the system's temporary directory, removed when the check passes and
// left for inspection when it does not.
#pragma once

#include <cstdlib>
#include <filesystem>
#include <iostream>
#include <string>

#include <unistd.h>

namespace acid {

class TempDir {
public:
    // Replaces "TEMP" in `dir` by the path of a new directory; any other value is left alone.
    explicit TempDir(std::string& dir) {
        if (dir != "TEMP") {
            return;
        }
        std::string pattern = (std::filesystem::temp_directory_path() / "creekdb_acid_XXXXXX").string();
        if (::mkdtemp(pattern.data()) == nullptr) {
            std::cerr << "cannot create a temporary directory\n";
            std::exit(2);
        }
        root_ = pattern;
        dir = root_ + "/db";
    }
    // Call with the program's exit status just before returning it.
    int finish(int status) {
        if (!root_.empty() && status == 0) {
            std::error_code ignored;
            std::filesystem::remove_all(root_, ignored);
        } else if (!root_.empty()) {
            std::cout << "the database is left in " << root_ << std::endl;
        }
        return status;
    }

private:
    std::string root_;
};

} // namespace acid
