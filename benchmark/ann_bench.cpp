// BM-08: vector search, recall against throughput, on an ANN dataset in .npy files (benchmark/
// prepare_data.sh sift): base.npy, ids.npy, queries.npy, groundtruth.npy. Ours against the reference's
// vector extension (Kuzu 0.11.3, HNSW, default build options) on the same vectors and queries.
//
//   ann_bench --data DIR --out DIR [--work-dir DIR] [--gpu-memory BYTES] [--queries N] [--k N]
//             [--efs 10,20,...] [--ref-concurrency 32x1,1x32] [--reference-only] [--ours-only]
//
// One row per system, ef setting and mode: recall@k against the dataset's exact ground truth, queries
// per second, build time and memory. Queries per second of the reference: read-only shell processes,
// compile + execute (start-up and printing excluded), best of the configurations, second pass over the
// queries. Ours: the same statement one at a time (literal vector, as a client without batching would),
// through executeBatch with a parameter when the engine accepts it, and graph::VectorIndex::search with
// all queries at once, which is the GPU batch the engine does not reach from Cypher yet (mode
// library-batch, a separate index built by the same options: information, not what a client gets).
#include <algorithm>
#include <chrono>
#include <cstdio>
#include <filesystem>
#include <fstream>
#include <iostream>
#include <map>
#include <set>
#include <sstream>
#include <thread>

#include <cuda_runtime.h>
#include <cudf/column/column_factories.hpp>
#include <cudf/lists/lists_column_view.hpp>
#include <cudf/null_mask.hpp>

#include "common/gpu.h"
#include "common/issue_ledger.h"
#include "creekdb/creekdb.h"
#include "graph/vector_index.h"
#include "main/query_result_impl.h"
#include "kuzu_shell.h"

using namespace creekdb;
using namespace creekdb::check;
namespace fs = std::filesystem;

namespace {

double nowMs() {
    return std::chrono::duration<double, std::milli>(std::chrono::steady_clock::now().time_since_epoch()).count();
}

// A 2-dimensional .npy file: shape and raw little-endian data.
struct Npy {
    size_t rows = 0, cols = 0;
    size_t wordSize = 4;
    std::vector<char> data;
};

Npy readNpy(const std::string& path) {
    std::ifstream in(path, std::ios::binary);
    if (!in) {
        throw std::runtime_error("cannot read " + path);
    }
    char magic[8];
    in.read(magic, 8);
    uint16_t headerLen = 0;
    in.read(reinterpret_cast<char*>(&headerLen), 2);
    std::string header(headerLen, 0);
    in.read(header.data(), headerLen);
    Npy n;
    auto shape = header.find("'shape': (");
    std::sscanf(header.c_str() + shape + 10, "%zu, %zu", &n.rows, &n.cols);
    if (header.find("<i8") != std::string::npos || header.find("<f8") != std::string::npos) {
        n.wordSize = 8;
    }
    n.data.resize(n.rows * std::max<size_t>(n.cols, 1) * n.wordSize);
    in.read(n.data.data(), static_cast<std::streamsize>(n.data.size()));
    return n;
}

std::string shortFloat(float f) {
    char buf[32];
    std::snprintf(buf, sizeof(buf), "%.6g", f);
    return buf;
}

std::string vectorLiteral(const Npy& q, size_t i) {
    std::string s = "[";
    const auto* v = reinterpret_cast<const float*>(q.data.data()) + i * q.cols;
    for (size_t c = 0; c < q.cols; c++) {
        s += (c ? "," : "") + shortFloat(v[c]);
    }
    return s + "]";
}

// Each system gets the literal it handles best, both legal and with the same answers: the reference is
// much faster with an integer list cast to the column's type (about 6 ms against 100 ms a query on 100k
// vectors), ours with a plain list of decimals (about 2 ms against 8 ms).
std::string statementFor(const Npy& q, size_t i, int64_t k, int64_t efs, const std::string& dim) {
    return "CALL QUERY_VECTOR_INDEX('vec', 'ix', CAST(" + vectorLiteral(q, i) + " AS FLOAT[" + dim + "]), " +
           std::to_string(k) + ", efs := " + std::to_string(efs) + ") RETURN node.id AS id, distance ORDER BY distance";
}

std::string oursStatementFor(const Npy& q, size_t i, int64_t k, int64_t efs) {
    std::string literal = "[";
    const auto* v = reinterpret_cast<const float*>(q.data.data()) + i * q.cols;
    char buf[32];
    for (size_t c = 0; c < q.cols; c++) {
        std::snprintf(buf, sizeof(buf), "%s%.1f", c ? "," : "", static_cast<double>(v[c]));
        literal += buf;
    }
    return "CALL QUERY_VECTOR_INDEX('vec', 'ix', " + literal + "], " + std::to_string(k) + ", efs := " + std::to_string(efs) +
           ") RETURN node.id AS id, distance ORDER BY distance";
}

double recallOf(const std::vector<std::vector<int64_t>>& answers, const Npy& truth, size_t k) {
    const auto* t = reinterpret_cast<const int32_t*>(truth.data.data());
    size_t hit = 0, total = 0;
    for (size_t q = 0; q < answers.size(); q++) {
        std::set<int64_t> exact(t + q * truth.cols, t + q * truth.cols + k);
        for (auto id : answers[q]) {
            hit += exact.count(id);
        }
        total += k;
    }
    return total ? static_cast<double>(hit) / static_cast<double>(total) : 0;
}

// Host floats to a LIST<FLOAT32> device column, one row per vector.
std::unique_ptr<cudf::column> listsColumn(const float* data, size_t rows, size_t dim) {
    auto child = cudf::make_numeric_column(cudf::data_type{cudf::type_id::FLOAT32}, static_cast<cudf::size_type>(rows * dim));
    GG_CUDA_CHECK(cudaMemcpyAsync(child->mutable_view().data<float>(), data, rows * dim * sizeof(float), cudaMemcpyHostToDevice, gpu::stream().get()));
    auto offsets = cudf::make_numeric_column(cudf::data_type{cudf::type_id::INT32}, static_cast<cudf::size_type>(rows + 1));
    std::vector<int32_t> host(rows + 1);
    for (size_t i = 0; i <= rows; i++) {
        host[i] = static_cast<int32_t>(i * dim);
    }
    GG_CUDA_CHECK(cudaMemcpyAsync(offsets->mutable_view().data<int32_t>(), host.data(), host.size() * sizeof(int32_t), cudaMemcpyHostToDevice, gpu::stream().get()));
    gpu::stream().sync();
    return cudf::make_lists_column(static_cast<cudf::size_type>(rows), std::move(offsets), std::move(child), 0, rmm::device_buffer{});
}

std::string command(const std::string& cmd) {
    std::string out;
    FILE* p = popen((cmd + " 2>/dev/null").c_str(), "r");
    if (!p) {
        return "";
    }
    char buf[512];
    while (std::fgets(buf, sizeof(buf), p)) {
        out += buf;
    }
    pclose(p);
    while (!out.empty() && (out.back() == '\n' || out.back() == ' ')) {
        out.pop_back();
    }
    return out;
}

std::string gpuState() {
    return command("nvidia-smi --query-gpu=utilization.gpu,memory.used --format=csv,noheader,nounits | tr -d ' ' | tr ',' '/'") + " " +
           command("nvidia-smi --query-compute-apps=pid --format=csv,noheader | wc -l") + "p load " +
           command("cut -d' ' -f1 /proc/loadavg");
}

} // namespace

int main(int argc, char** argv) {
    std::string data, out, work, kuzu = CREEKDB_KUZU_SHELL;
    uint64_t gpuMemory = uint64_t{2} << 30;
    size_t numQueries = 1000, k = 10;
    std::vector<int64_t> efsList = {10, 20, 40, 80, 160, 320, 640};
    std::vector<std::pair<int, int>> concurrency = {{32, 1}, {1, 32}};
    bool ref = true, ours = true;
    for (int i = 1; i < argc; i++) {
        std::string a = argv[i];
        auto value = [&]() { return std::string(argv[++i]); };
        if (a == "--data") data = value();
        else if (a == "--out") out = value();
        else if (a == "--work-dir") work = value();
        else if (a == "--gpu-memory") gpuMemory = std::stoull(value());
        else if (a == "--queries") numQueries = std::stoull(value());
        else if (a == "--k") k = std::stoull(value());
        else if (a == "--efs") {
            efsList.clear();
            std::stringstream ss(value());
            for (std::string w; std::getline(ss, w, ',');) efsList.push_back(std::stoll(w));
        } else if (a == "--ref-concurrency") {
            concurrency.clear();
            std::stringstream ss(value());
            for (std::string w; std::getline(ss, w, ',');) {
                auto x = w.find('x');
                concurrency.emplace_back(std::stoi(w.substr(0, x)), std::stoi(w.substr(x + 1)));
            }
        } else if (a == "--reference-only") ours = false;
        else if (a == "--ours-only") ref = false;
        else {
            std::cerr << "unknown option " << a << "\n";
            return 2;
        }
    }
    if (data.empty() || out.empty()) {
        std::cerr << "usage: ann_bench --data DIR --out DIR ...\n";
        return 2;
    }
    if (work.empty()) work = out;
    fs::create_directories(out);
    fs::create_directories(work);
    Npy queries = readNpy(data + "/queries.npy");
    Npy truth = readNpy(data + "/groundtruth.npy");
    Npy base = readNpy(data + "/base.npy");
    numQueries = std::min(numQueries, queries.rows);
    const std::string dim = std::to_string(queries.cols);
    const std::string dbTag = fs::path(data).filename().string();
    std::ofstream tsv(out + "/ann.tsv", std::ios::app);
    tsv << "# dataset " << dbTag << ", " << base.rows << " vectors, " << numQueries << " queries, k=" << k << "\n";
    tsv << "system\tmode\tefs\trecall\tqps\tms_total\tgpu_before\tgpu_after\tnote\n";
    auto schema = [&](std::vector<std::string>& s) {
        s.push_back("CREATE NODE TABLE vec(id INT64 PRIMARY KEY, emb FLOAT[" + dim + "])");
        s.push_back("COPY vec FROM ('" + data + "/ids.npy', '" + data + "/base.npy') BY COLUMN");
    };
    const std::string createIndex = "CALL CREATE_VECTOR_INDEX('vec', 'ix', 'emb', metric := 'l2')";

    double refBestAt90 = -1, oursBestAt90 = -1;
    if (ref) {
        KuzuShell shell(kuzu, work + "/scratch");
        const std::string db = work + "/ref_" + dbTag + "_" + std::to_string(base.rows) + "/db";
        if (!fs::exists(db)) {
            fs::create_directories(fs::path(db).parent_path());
            std::vector<std::string> load;
            schema(load);
            load.push_back(createIndex);
            std::cerr << "reference: load and build\n";
            auto r = shell.run(db, load, 7200);
            std::ofstream b(work + "/ref_" + dbTag + "_" + std::to_string(base.rows) + "/build.txt");
            for (size_t i = 0; i < load.size() && i < r.results.size(); i++) {
                const auto& res = r.results[i];
                if (!res.ok) {
                    std::cerr << "reference: " << load[i] << ": " << res.errorMessage << "\n";
                    return 1;
                }
                b << load[i] << "\t" << res.compileMs + res.executeMs << " ms\n";
            }
            b << "peak RSS " << r.process.maxRssKiB / 1024 << " MiB\n";
            b.close();
        }
        tsv << "# reference build:\n";
        {
            std::ifstream b(work + "/ref_" + dbTag + "_" + std::to_string(base.rows) + "/build.txt");
            for (std::string line; std::getline(b, line);) {
                tsv << "#   " << line << "\n";
            }
        }
        for (int64_t efs : efsList) {
            for (auto [processes, threads] : concurrency) {
                std::string before = gpuState();
                const size_t procs = static_cast<size_t>(processes);
                std::vector<std::vector<std::string>> shares(procs);
                std::vector<std::vector<size_t>> ids(procs);
                for (size_t q = 0; q < numQueries; q++) {
                    shares[q % procs].push_back(statementFor(queries, q, static_cast<int64_t>(k), efs, dim));
                    ids[q % procs].push_back(q);
                }
                // Two passes in each process: the first warms the buffer pool.
                for (auto& s : shares) {
                    auto copy = s;
                    s.insert(s.end(), copy.begin(), copy.end());
                }
                std::string init = work + "/scratch/init_" + std::to_string(threads) + ".cypher";
                writeFile(init, "CALL threads=" + std::to_string(threads) + ";\n");
                std::vector<std::string> args{"-i", init, "-d", std::to_string(40960 / procs)};
                std::vector<ShellRun> runs(procs);
                std::vector<std::thread> workers;
                for (size_t p = 0; p < procs; p++) {
                    workers.emplace_back([&, p] { runs[p] = shell.run(db, shares[p], 7200, true, args); });
                }
                for (auto& w : workers) {
                    w.join();
                }
                std::vector<std::vector<int64_t>> answers(numQueries);
                double makespan = 0;
                std::string note;
                for (size_t p = 0; p < procs; p++) {
                    const size_t n = ids[p].size();
                    double sum = 0;
                    for (size_t j = 0; j < n; j++) {
                        const size_t idx = n + j;
                        if (idx >= runs[p].results.size() || !runs[p].results[idx].ok) {
                            note = idx < runs[p].results.size() ? runs[p].results[idx].errorMessage.substr(0, 200) : runs[p].problem;
                            continue;
                        }
                        const auto& res = runs[p].results[idx];
                        sum += res.compileMs + res.executeMs;
                        for (const auto& row : res.rows) {
                            answers[ids[p][j]].push_back(std::stoll(row[0].raw));
                        }
                    }
                    makespan = std::max(makespan, sum);
                }
                const double recall = recallOf(answers, truth, k);
                const double qps = makespan > 0 ? static_cast<double>(numQueries) * 1000 / makespan : -1;
                if (recall >= 0.9) {
                    refBestAt90 = std::max(refBestAt90, qps);
                }
                tsv << "reference\t" << processes << "x" << threads << "\t" << efs << "\t" << recall << "\t"
                    << qps << "\t" << makespan << "\t" << before << "\t"
                    << gpuState() << "\t" << note << "\n";
                tsv.flush();
            }
        }
        removeAll(work + "/scratch");
    }
    if (ours) {
        SystemConfig config;
        config.gpuMemoryLimit = gpuMemory;
        Database database(":memory:", config);
        Connection conn(&database);
        std::vector<std::string> load;
        schema(load);
        double t0 = nowMs();
        for (const auto& s : load) {
            auto r = conn.query(s);
            if (!r->isSuccess()) {
                std::cerr << "ours: " << s << ": " << r->getErrorMessage() << "\n";
                return 1;
            }
        }
        const double copyMs = nowMs() - t0;
        t0 = nowMs();
        auto c = conn.query(createIndex);
        if (!c->isSuccess()) {
            std::cerr << "ours: " << createIndex << ": " << c->getErrorMessage() << "\n";
            return 1;
        }
        // The index is built on the first query that needs it if CREATE only records it.
        auto first = conn.query(oursStatementFor(queries, 0, static_cast<int64_t>(k), 64));
        if (!first->isSuccess()) {
            std::cerr << "ours: first query: " << first->getErrorMessage() << "\n";
            return 1;
        }
        const double buildMs = nowMs() - t0;
        tsv << "# ours build: COPY " << copyMs << " ms, CREATE_VECTOR_INDEX + first query " << buildMs << " ms (limit " << (gpuMemory >> 20) << " MiB)\n";
        tsv.flush();
        for (int64_t efs : efsList) {
            // One at a time, literal vector, like the reference.
            {
                std::string before = gpuState(), note;
                std::vector<std::string> statements;
                for (size_t q = 0; q < numQueries; q++) {
                    statements.push_back(oursStatementFor(queries, q, static_cast<int64_t>(k), efs));
                }
                std::vector<std::vector<int64_t>> answers(numQueries);
                double ms = 0;
                for (int pass = 0; pass < 2; pass++) {
                    double start = nowMs();
                    // The first pass only warms up: the index and the plan path, a few queries.
                    const size_t count = pass == 0 ? std::min<size_t>(20, numQueries) : numQueries;
                    for (size_t q = 0; q < count; q++) {
                        auto r = conn.query(statements[q]);
                        if (!r->isSuccess()) {
                            note = r->getErrorMessage().substr(0, 200);
                            continue;
                        }
                        answers[q].clear();
                        for (uint64_t row = 0; row < r->getNumRows(); row++) {
                            answers[q].push_back(r->getValue(row, 0).get<int64_t>());
                        }
                    }
                    ms = nowMs() - start;
                }
                const double recall = recallOf(answers, truth, k);
                const double qps = static_cast<double>(numQueries) * 1000 / ms;
                if (recall >= 0.9) {
                    oursBestAt90 = std::max(oursBestAt90, qps);
                }
                tsv << "ours\tsingle\t" << efs << "\t" << recall << "\t" << qps << "\t"
                    << ms << "\t" << before << "\t" << gpuState() << "\t" << note << "\n";
                tsv.flush();
            }
            // executeBatch with the vector as a parameter.
            {
                std::string before = gpuState(), note;
                auto prepared = conn.prepare("CALL QUERY_VECTOR_INDEX('vec', 'ix', $q, " + std::to_string(k) + ", efs := " + std::to_string(efs) +
                                             ") RETURN node.id AS id, distance ORDER BY distance");
                if (!prepared->isSuccess()) {
                    tsv << "ours\tbatch\t" << efs << "\t\t\t\t" << before << "\t\tnot available: " << prepared->getErrorMessage().substr(0, 200) << "\n";
                    continue;
                }
                std::vector<Parameters> sets;
                for (size_t q = 0; q < numQueries; q++) {
                    const auto* v = reinterpret_cast<const float*>(queries.data.data()) + q * queries.cols;
                    std::vector<Value> elements;
                    for (size_t col = 0; col < queries.cols; col++) {
                        elements.emplace_back(static_cast<double>(v[col]));
                    }
                    Parameters p;
                    p.emplace("q", Value::nested(LogicalType::list(TypeID::DOUBLE), elements));
                    sets.push_back(std::move(p));
                }
                std::vector<std::vector<int64_t>> answers(numQueries);
                double ms = 0;
                bool ok = true;
                for (int pass = 0; pass < 2 && ok; pass++) {
                    double start = nowMs();
                    auto r = conn.executeBatch(prepared.get(), sets);
                    if (!r->isSuccess()) {
                        note = r->getErrorMessage().substr(0, 200);
                        ok = false;
                        break;
                    }
                    for (auto& a : answers) {
                        a.clear();
                    }
                    for (uint64_t row = 0; row < r->getNumRows(); row++) {
                        answers[static_cast<size_t>(r->getValue(row, 0).get<int64_t>())].push_back(r->getValue(row, 1).get<int64_t>());
                    }
                    ms = nowMs() - start;
                }
                if (!ok) {
                    tsv << "ours\tbatch\t" << efs << "\t\t\t\t" << before << "\t\tnot available: " << note << "\n";
                } else {
                    tsv << "ours\tbatch\t" << efs << "\t" << recallOf(answers, truth, k) << "\t" << static_cast<double>(numQueries) * 1000 / ms << "\t"
                        << ms << "\t" << before << "\t" << gpuState() << "\t" << note << "\n";
                }
                tsv.flush();
            }
        }
        // All queries at once on the library's batch path.
        {
            auto baseColumn = listsColumn(reinterpret_cast<const float*>(base.data.data()), base.rows, base.cols);
            auto queryColumn = listsColumn(reinterpret_cast<const float*>(queries.data.data()), numQueries, queries.cols);
            graph::VectorIndexOptions options;
            options.metric = graph::VectorMetric::L2;
            double t1 = nowMs();
            auto index = graph::VectorIndex::build(baseColumn->view(), options);
            gpu::stream().sync();
            tsv << "# library index build " << nowMs() - t1 << " ms (exact=" << index.exact() << ")\n";
            for (int64_t efs : efsList) {
                std::string before = gpuState();
                std::vector<std::vector<int64_t>> answers(numQueries);
                double ms = 0;
                for (int pass = 0; pass < 2; pass++) {
                    double start = nowMs();
                    auto hits = index.search(queryColumn->view(), static_cast<int64_t>(k), {}, -1, efs);
                    const auto rows = static_cast<size_t>(hits->num_rows());
                    std::vector<int32_t> q(rows);
                    std::vector<int64_t> node(rows);
                    GG_CUDA_CHECK(cudaMemcpyAsync(q.data(), hits->view().column(0).data<int32_t>(), rows * sizeof(int32_t), cudaMemcpyDeviceToHost, gpu::stream().get()));
                    GG_CUDA_CHECK(cudaMemcpyAsync(node.data(), hits->view().column(1).data<int64_t>(), rows * sizeof(int64_t), cudaMemcpyDeviceToHost, gpu::stream().get()));
                    gpu::stream().sync();
                    ms = nowMs() - start;
                    for (auto& a : answers) {
                        a.clear();
                    }
                    for (size_t r = 0; r < rows; r++) {
                        answers[static_cast<size_t>(q[r])].push_back(node[r]);
                    }
                }
                tsv << "ours\tlibrary-batch\t" << efs << "\t" << recallOf(answers, truth, k) << "\t" << static_cast<double>(numQueries) * 1000 / ms << "\t"
                    << ms << "\t" << before << "\t" << gpuState() << "\t" << "graph::VectorIndex::search, not reachable from Cypher" << "\n";
                tsv.flush();
            }
        }
    }
    if (refBestAt90 > 0 && oursBestAt90 > 0) {
        tsv << "# best QPS at recall >= 0.9, through Cypher: reference " << refBestAt90 << ", ours " << oursBestAt90 << "\n";
        if (oursBestAt90 < refBestAt90) {
            ledger::Issue issue;
            issue.kind = ledger::IssueKind::GPU_SLOWER;
            issue.where = "ann_bench " + dbTag;
            issue.reason = "ours " + std::to_string(oursBestAt90) + " QPS vs LadybugDB " + std::to_string(refBestAt90) + " QPS at recall >= 0.9";
            issue.query = "CALL QUERY_VECTOR_INDEX('vec', 'ix', <vector>, " + std::to_string(k) + ", efs := ...)";
            issue.data = data;
            ledger::record(issue);
        }
    }
    return 0;
}
