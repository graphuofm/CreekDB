// memaudit: reproduction of audit C-1 (fixed: TopologyResidency::pin, src/storage/table_ops.cpp, used to move a
// host-resident topology to the device while other readers held pins on it). Compares pointers only. The unit test
// is TableTest.PinnedTopologyDoesNotMove; this runs the same on a database made by `memprobe load`.
//   repro_topology_pin topo --db DB200k [--limit-mib 96]     exit 0 = the pinned topology stayed, 1 = it moved
#include "catalog/catalog.h"
#include "graph/csr.h"
#include "main/database_impl.h"
#include "storage/storage_manager.h"
#include "storage/transaction.h"

#include "probe_util.h"

using namespace creekdb;
using namespace probe;

namespace {

uint64_t limitOf(int argc, char** argv, const char* fallback) {
    const double m = std::stod(arg(argc, argv, "--limit-mib", fallback));
    if (m > 4096) {
        std::cerr << "limit above 4 GiB refused\n";
        std::exit(2);
    }
    return static_cast<uint64_t>(m * (1 << 20));
}

// Item 7: does a pinned topology stay where it is? Two topologies of which only one fits the device share (3/4 of the
// limit): the second is built on the host while the first is pinned; the first is then released and the second
// pinned once more while its first pin is still held. Only pointers are compared, nothing is read through them.
//   memprobe topo --db DB200k --limit-mib 96
int topoMode(int argc, char** argv) {
    SystemConfig config;
    config.gpuMemoryLimit = limitOf(argc, argv, "96");
    Database db(arg(argc, argv, "--db"), config);
    auto txn = db.impl().storage().beginReadOnly();
    const auto knows = txn->catalog().getTable("Knows").connections[0].id;
    const auto likes = txn->catalog().getTable("Likes").connections[0].id;
    auto first = txn->topology(knows);
    std::printf("Knows: %.1f MiB, on host: %d (device share %.1f MiB)\n", mib(first->deviceBytes()), gpu::isHostMemory(first->forward.indices().data()),
        mib(gpu::memoryLimit() / 4 * 3));
    auto held = txn->topology(likes);
    const void* before = held->forward.indices().data();
    const bool hostBefore = gpu::isHostMemory(before);
    std::printf("Likes: %.1f MiB, built while Knows is pinned, on host: %d, indices at %p\n", mib(held->deviceBytes()), hostBefore, before);
    first.reset();
    auto again = txn->topology(likes); // a second reader of the same topology
    const void* after = held->forward.indices().data();
    std::printf("Likes pinned a second time (first pin still held): indices at %p, on host: %d -> %s\n", after, gpu::isHostMemory(after),
        after == before ? "unchanged: a pinned topology does not move"
                        : "MOVED UNDER A PIN: views taken by the first reader point at freed memory");
    return after == before ? 0 : 1;
}

} // namespace

int main(int argc, char** argv) {
    try {
        return topoMode(argc, argv);
    } catch (const std::exception& e) {
        std::cerr << "repro_topology_pin: " << e.what() << "\n";
        return 2;
    }
}
