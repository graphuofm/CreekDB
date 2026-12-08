// PL-54: replays a workload log and prints its latency distribution (BM-40).
//   replay <database directory> <log> [--window ms] [--connections n] [--speed x]
// See creekdb/workload_replay.h for the log format.

#include <cstdio>
#include <string>

#include "creekdb/workload_replay.h"

int main(int argc, char** argv) {
    if (argc < 3) {
        std::fprintf(stderr, "usage: replay <database directory> <log> [--window ms] [--connections n] [--speed x]\n");
        return 2;
    }
    creekdb::ReplayOptions options;
    for (int i = 3; i + 1 < argc; i += 2) {
        const std::string flag = argv[i];
        if (flag == "--window") {
            options.batchWindowMs = std::stoll(argv[i + 1]);
        } else if (flag == "--connections") {
            options.connections = std::stoull(argv[i + 1]);
        } else if (flag == "--speed") {
            options.speed = std::stod(argv[i + 1]);
        } else {
            std::fprintf(stderr, "unknown option %s\n", flag.c_str());
            return 2;
        }
    }
    creekdb::Database database(argv[1]);
    auto report = creekdb::replayWorkload(database, creekdb::readWorkloadLog(argv[2]), options);
    std::printf("%s\n", report.toString().c_str());
    return report.failed == 0 ? 0 : 1;
}
