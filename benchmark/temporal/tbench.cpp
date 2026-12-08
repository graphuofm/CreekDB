// tbench: the temporal benchmarks (guide/06 BM-20..BM-22, guide/10 BM-T01..BM-T09).
//
//   tbench [--phase smoke|final] [--out DIR] [--gpu-memory BYTES] [--external-gpu-memory BYTES] [--budget SECONDS] [--filter S] [--quick] <row>...
//
// Rows: bm20 bm21 bm22 t01 t02 t03 t05 t06 t07 t08 t09. Results: <out>/<row>.tsv, one line per system
// and case; every line carries the phase and the GPU / CPU load around the measurement. Answers are
// verified before anything is timed; a line's verdict says how. Phase smoke is for testing the
// harness on a busy GPU: its timings are not results.
#include <filesystem>
#include <iostream>
#include <unistd.h>

#include "bm.h"

int main(int argc, char** argv) {
    tbench::Options opt;
    opt.tools = std::filesystem::canonical("/proc/self/exe").parent_path().string();
    std::vector<std::string> rows;
    for (int i = 1; i < argc; i++) {
        std::string a = argv[i];
        auto value = [&]() -> std::string {
            if (i + 1 >= argc) {
                std::cerr << "missing value for " << a << "\n";
                std::exit(2);
            }
            return argv[++i];
        };
        if (a == "--phase") {
            opt.phase = value();
        } else if (a == "--out") {
            opt.out = value();
        } else if (a == "--gpu-memory") {
            opt.gpuMemory = std::stoull(value());
        } else if (a == "--external-gpu-memory") {
            opt.externalGpuMemory = std::stoull(value());
        } else if (a == "--budget") {
            opt.budgetSeconds = std::stod(value());
        } else if (a == "--filter") {
            opt.filter = value();
        } else if (a == "--quick") {
            opt.quick = true;
        } else if (a == "--no-ledger") {
            opt.ledger = false;
        } else if (a == "--data") {
            opt.data = value();
        } else if (a == "--kuzu") {
            opt.kuzu = value();
        } else if (a.rfind("--", 0) == 0) {
            std::cerr << "unknown option " << a << "\n";
            return 2;
        } else {
            rows.push_back(a);
        }
    }
    if (opt.out.empty()) {
        opt.out = opt.data + "/runs/" + opt.phase;
    }
    if (opt.phase != "smoke" && opt.phase != "final") {
        std::cerr << "--phase must be smoke or final\n";
        return 2;
    }
    if (opt.ledger) {
        setenv("CREEKDB_ISSUE_LEDGER", CREEKDB_ISSUE_LEDGER_PATH, 1);
    } else {
        unsetenv("CREEKDB_ISSUE_LEDGER");
    }
    creekdb::check::makeDirectories(opt.data + "/dbs/scratch");
    int rc = 0;
    for (const auto& r : rows) {
        std::string data = "tbench " + r;
        setenv("CREEKDB_LEDGER_SOURCE", data.c_str(), 1);
        try {
            int mismatches = 0;
            if (r == "bm20") mismatches = tbench::bm20(opt);
            else if (r == "bm21") mismatches = tbench::bm21(opt);
            else if (r == "t01") mismatches = tbench::bmT01(opt);
            else if (r == "t02") mismatches = tbench::bmT02(opt);
            else if (r == "t03") mismatches = tbench::bmT03(opt);
            else if (r == "t08") mismatches = tbench::bmT08(opt);
            else if (r == "bm22") mismatches = tbench::bm22(opt);
            else if (r == "t05") mismatches = tbench::bmT05(opt);
            else if (r == "t06") mismatches = tbench::bmT06(opt);
            else if (r == "t07") mismatches = tbench::bmT07(opt);
            else if (r == "t09") mismatches = tbench::bmT09(opt);
            else {
                std::cerr << "unknown row " << r << "\n";
                rc = 2;
                continue;
            }
            // The largest thing on the shared disk, and reproducible.
            creekdb::check::removeAll(opt.data + "/dbs/t02_ours");
            std::cerr << r << ": " << mismatches << " mismatching lines\n";
            rc |= mismatches ? 1 : 0;
        } catch (const std::exception& e) {
            std::cerr << r << " failed: " << e.what() << "\n";
            rc = 1;
        }
    }
    return rc;
}
