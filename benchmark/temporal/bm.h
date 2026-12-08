#pragma once
// The benchmark rows and what they share.
#include "cost.h"
#include "tb_common.h"

namespace tbench {

std::string dataDir(const Options& o, const std::string& name);
std::string synthGraph(const Options& o, const std::string& name, const std::string& tgenArgs);
// SNAP temporal network as node.csv + edge.csv (raw gz under <data>/snap).
std::string snapGraph(const Options& o, const std::string& name);
std::vector<cost::Seed> sampleSeeds(const cost::EdgeList& e, size_t n, uint64_t seed, int64_t window);
std::string writeSeeds(const std::string& path, const std::vector<cost::Seed>& seeds, const std::string& paramName);
// (q, count, sum time, sum hops, sum node) per query from a result table.
std::vector<cost::Check> checksOf(const ResultTable& t, size_t n);
bool compareChecks(const std::vector<cost::Check>& want, const std::vector<cost::Check>& got, bool hops, std::string* diff);
int64_t totalRows(const std::vector<cost::Check>& c);

// A query in its native form (ours) and in plain Cypher (ref), from benchmark/queries/temporal/*.tq.
struct PairQuery {
    std::string name, tag, ours, ref;
    bool ordered = false;
};
struct PairOutcome {
    std::string verdict;
    double oursMs = -1, refMs = -1;
};
std::vector<PairQuery> loadTq(const std::string& path);
// Verifies against the reference, then times both, warm; adds two lines to the report.
PairOutcome runPair(const Options& o, Report& rep, const std::string& row, const std::string& dataset, const PairQuery& q,
    Engine& e, const std::string& refDb, int warm, int runs);
std::vector<std::string> statementsOf(const std::string& path);
std::string timestampLiteral(int64_t secs);
int64_t epochOfDate(const std::string& date);

int bm20(const Options& o);
int bm21(const Options& o);
int bm22(const Options& o);
int bmT01(const Options& o);
int bmT02(const Options& o);
int bmT03(const Options& o);
int bmT05(const Options& o);
int bmT06(const Options& o);
int bmT07(const Options& o);
int bmT08(const Options& o);
int bmT09(const Options& o);

} // namespace tbench
