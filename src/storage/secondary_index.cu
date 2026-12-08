// IX-10..IX-12: sorted property indexes (see secondary_index.h).
#include "storage/secondary_index.h"

#include <algorithm>
#include <mutex>
#include <numeric>

#include <cudf/column/column_factories.hpp>
#include <cudf/concatenate.hpp>
#include <cudf/copying.hpp>
#include <cudf/merge.hpp>
#include <cudf/null_mask.hpp>
#include <cudf/search.hpp>
#include <cudf/sorting.hpp>
#include <cudf/stream_compaction.hpp>
#include <cudf/strings/strings_column_view.hpp>
#include <cudf/unary.hpp>
#include <cudf/utilities/bit.hpp>
#include <rmm/device_uvector.hpp>
#include <rmm/exec_policy.hpp>
#include <thrust/binary_search.h>
#include <thrust/find.h>
#include <thrust/for_each.h>
#include <thrust/iterator/counting_iterator.h>
#include <thrust/scan.h>
#include <thrust/transform.h>

#include "common/cudf_types.h"
#include "common/gpu.h"
#include "storage/column_util.h"
#include "storage/table_data.h"
#include "storage/table_ops.h"
#include "storage/transfer.h"

namespace creekdb::storage {

using cudf::size_type;

namespace {

rmm::device_async_resource_ref mr() {
    return gpu::memoryResource();
}

std::vector<cudf::order> ascending(size_t n) {
    return std::vector<cudf::order>(n, cudf::order::ASCENDING);
}

std::vector<cudf::null_order> nullsAfter(size_t n) {
    return std::vector<cudf::null_order>(n, cudf::null_order::AFTER);
}

// rows: the key columns, then INT64 offsets. Rows with a NULL key are left out; the rest sorted by
// (keys, offset), so that the order does not depend on how the rows came.
std::shared_ptr<SecondaryIndex> fromRows(const std::vector<property_id_t>& columns, const cudf::table_view& rows,
    uint64_t version) {
    const auto k = columns.size();
    std::vector<size_type> keyColumns(k);
    std::iota(keyColumns.begin(), keyColumns.end(), 0);
    auto kept = cudf::drop_nulls(rows, keyColumns, gpu::stream(), mr());
    auto sorted = cudf::sort(kept->view(), ascending(k + 1), nullsAfter(k + 1), gpu::stream(), mr());
    auto cols = sorted->release();
    auto index = std::make_shared<SecondaryIndex>();
    index->columns = columns;
    index->version = version;
    for (size_t i = 0; i < k; i++) {
        index->keys.push_back(std::move(cols[i]));
    }
    index->offsets = std::move(cols[k]);
    return index;
}

std::shared_ptr<SecondaryIndex> build(const catalog::TableEntry& entry, const TableData& table,
    const std::vector<property_id_t>& columns) {
    rowsInOneColumn(table.numRows, "an index of " + entry.name);
    auto read = columns;
    read.push_back(ID_COLUMN);
    std::vector<std::unique_ptr<cudf::table>> parts;
    for (uint32_t s = 0; s < table.segments.size(); s++) {
        parts.push_back(std::move(readSegmentRows(entry, table, s, read).table));
    }
    std::vector<std::unique_ptr<cudf::column>> all;
    if (parts.empty()) {
        for (auto c : columns) {
            all.push_back(cudf::make_empty_column(toCudfType(entry.findProperty(c)->type)));
        }
        all.push_back(cudf::make_empty_column(cudf::data_type{cudf::type_id::INT64}));
    } else {
        std::unique_ptr<cudf::table> rows;
        if (parts.size() == 1) {
            rows = std::move(parts[0]);
        } else {
            std::vector<cudf::table_view> views;
            for (auto& p : parts) {
                views.push_back(p->view());
            }
            rows = cudf::concatenate(views, gpu::stream(), mr());
        }
        all = rows->release();
        all.back() = toOffsets(all.back()->view());
    }
    return fromRows(columns, cudf::table(std::move(all)).view(), table.version);
}

std::unique_ptr<cudf::column> concatOffsets(const std::vector<cudf::column_view>& parts) {
    if (parts.empty()) {
        return cudf::make_empty_column(cudf::data_type{cudf::type_id::INT64});
    }
    if (parts.size() == 1) {
        return std::make_unique<cudf::column>(parts[0], gpu::stream(), mr());
    }
    return cudf::concatenate(parts, gpu::stream(), mr());
}

// `base` brought up to this version: entries of changed rows leave, the live ones come back with their
// current keys.
std::shared_ptr<SecondaryIndex> derive(const catalog::TableEntry& entry, const TableData& table, const SecondaryIndex& base,
    const Transaction::RowChanges& changes, uint32_t log2) {
    std::vector<std::unique_ptr<cudf::column>> owned;
    std::vector<cudf::column_view> stale, added;
    uint64_t changed = 0;
    for (const auto& [from, to] : changes.inserted) {
        owned.push_back(sequenceColumn(static_cast<int64_t>(from), rowsInOneColumn(to - from, "inserted rows")));
        added.push_back(owned.back()->view());
        changed += to - from;
    }
    for (const auto& d : changes.deleted) {
        stale.push_back(d->view());
        changed += static_cast<uint64_t>(d->size());
    }
    for (const auto& [property, rows] : changes.updated) {
        if (std::find(base.columns.begin(), base.columns.end(), property) != base.columns.end()) {
            added.push_back(rows->view());
            changed += static_cast<uint64_t>(rows->size());
        }
    }
    // When most rows changed, a new sort costs no more than the merge.
    if (changed > static_cast<uint64_t>(base.size()) / 2 + 4096) {
        return build(entry, table, base.columns);
    }
    const auto k = base.columns.size();
    auto entries = [&](const SecondaryIndex& from) {
        std::vector<cudf::column_view> views;
        for (const auto& key : from.keys) {
            views.push_back(key->view());
        }
        views.push_back(from.offsets->view());
        return cudf::table_view(views);
    };
    std::vector<cudf::column_view> touched = stale;
    touched.insert(touched.end(), added.begin(), added.end());
    auto touchedAll = concatOffsets(touched);
    auto gone = cudf::contains(touchedAll->view(), base.offsets->view(), gpu::stream(), mr());
    auto keep = cudf::unary_operation(gone->view(), cudf::unary_operator::NOT, gpu::stream(), mr());
    auto kept = cudf::apply_boolean_mask(entries(base), keep->view(), gpu::stream(), mr());
    auto addedAll = concatOffsets(added);
    auto sortedAdded = dedupLast(addedAll->view()).first;
    if (sortedAdded->size() == 0) {
        auto cols = kept->release();
        auto index = std::make_shared<SecondaryIndex>();
        index->columns = base.columns;
        index->version = table.version;
        for (size_t i = 0; i < k; i++) {
            index->keys.push_back(std::move(cols[i]));
        }
        index->offsets = std::move(cols[k]);
        return index;
    }
    auto live = liveAt(table, sortedAdded->view(), log2);
    auto liveAdded = cudf::apply_boolean_mask(cudf::table_view({sortedAdded->view()}), live->view(), gpu::stream(), mr());
    auto values = gatherRows(entry, table, liveAdded->view().column(0), base.columns, log2);
    auto valueCols = values->release();
    valueCols.push_back(std::move(liveAdded->release()[0]));
    auto fresh = fromRows(base.columns, cudf::table(std::move(valueCols)).view(), table.version);
    std::vector<size_type> keyCols(k + 1);
    std::iota(keyCols.begin(), keyCols.end(), 0);
    auto merged = cudf::merge({kept->view(), entries(*fresh)}, keyCols, ascending(k + 1), nullsAfter(k + 1),
        gpu::stream(), mr());
    auto cols = merged->release();
    auto index = std::make_shared<SecondaryIndex>();
    index->columns = base.columns;
    index->version = table.version;
    for (size_t i = 0; i < k; i++) {
        index->keys.push_back(std::move(cols[i]));
    }
    index->offsets = std::move(cols[k]);
    return index;
}

std::vector<char> toHost(const void* device, size_t bytes) {
    std::vector<char> host(bytes);
    if (bytes > 0) {
        TransferEngine::instance().download(device, bytes, host.data());
    }
    return host;
}

rmm::device_buffer arrayToDevice(const PageFile& file, const DiskArray::Ref& ref) {
    auto bytes = ref.numElements * ref.elementSize;
    rmm::device_buffer buffer(bytes, gpu::stream(), mr());
    if (bytes > 0) {
        std::vector<char> host(bytes);
        DiskArray::read(file, ref, 0, ref.numElements, host.data());
        TransferEngine::instance().upload(host.data(), bytes, buffer.data());
    }
    return buffer;
}

} // namespace

cudf::table_view SecondaryIndex::keyView(size_t count) const {
    std::vector<cudf::column_view> views;
    for (size_t i = 0; i < keys.size() && i < count; i++) {
        views.push_back(keys[i]->view());
    }
    return cudf::table_view(views);
}

bool indexableType(const LogicalType& type) {
    switch (type.id()) {
    case TypeID::INTERVAL:
    case TypeID::UINT128:
    case TypeID::PERIOD:
    case TypeID::UNION:
    case TypeID::LIST:
    case TypeID::ARRAY:
    case TypeID::MAP:
    case TypeID::STRUCT:
    case TypeID::NODE:
    case TypeID::REL:
    case TypeID::PATH: return false;
    default: break;
    }
    auto cudfType = toCudfType(type);
    return cudfType.id() == cudf::type_id::STRING || cudf::is_fixed_width(cudfType);
}

std::optional<Transaction::RowChanges> rowChangesSince(const TableData& data, uint64_t version) {
    Transaction::RowChanges result;
    if (data.version == version) {
        return result;
    }
    for (auto change = data.changes; change; change = change->previous) {
        if (change->insertedTo > change->insertedFrom) {
            result.inserted.emplace_back(change->insertedFrom, change->insertedTo);
        }
        if (change->deleted) {
            result.deleted.push_back(change->deleted);
        }
        if (change->updated) {
            result.updated.emplace_back(change->updatedProperty, change->updated);
        }
        if (change->fromVersion == version) {
            return result;
        }
    }
    return std::nullopt;
}

std::shared_ptr<const SecondaryIndex> secondaryIndexOf(const catalog::TableEntry& entry, const TableData& table,
    const std::vector<property_id_t>& columns, uint32_t log2) {
    std::lock_guard lock(table.cacheMutex);
    gpu::QueryMemoryScope shared(nullptr); // OPS-06, audit X-4: built for every reader, not the statement's memory
    std::shared_ptr<const SecondaryIndex> base;
    if (auto it = table.secondaryIndexes.find(columns); it != table.secondaryIndexes.end()) {
        if (it->second->version == table.version) {
            return it->second;
        }
        base = it->second;
    }
    if (auto it = table.persistedSecondary.find(columns); it != table.persistedSecondary.end()) {
        const auto& persisted = it->second;
        // The pages, when they hold this version, or when nothing in memory is older than them.
        if ((persisted->version == table.version || !base) && !persisted->pagesFreed->load()) {
            try {
                auto loaded = readSecondaryIndex(*persisted);
                if (!persisted->pagesFreed->load()) { // checked again: pages are reused only after the flag
                    base = std::move(loaded);
                }
            } catch (const StorageException&) {
                if (!persisted->pagesFreed->load()) {
                    throw;
                }
            }
        }
    }
    std::shared_ptr<const SecondaryIndex> index;
    if (base && base->version == table.version) {
        index = base;
    } else if (auto changes = base ? rowChangesSince(table, base->version) : std::nullopt) {
        index = derive(entry, table, *base, *changes, log2);
    } else {
        index = build(entry, table, columns);
    }
    gpu::stream().sync(); // other connections read it on their own streams
    table.secondaryIndexes[columns] = index;
    return index;
}

std::unique_ptr<cudf::table> probeIndex(const SecondaryIndex& index, const IndexProbe& probe) {
    const size_type numProbes = probe.numProbes;
    const int64_t n = index.size();
    const size_t equal = static_cast<size_t>(probe.equal.num_columns());
    if ((probe.lower || probe.upper) ? equal + 1 > index.keys.size() : equal > index.keys.size()) {
        throw InternalException("probeIndex: more probe columns than key columns");
    }
    // Positions of the first and past the last match of each probe.
    auto bound = [&](bool upper, const std::optional<cudf::column_view>& extra) {
        std::vector<cudf::column_view> needles(probe.equal.begin(), probe.equal.end());
        if (extra) {
            needles.push_back(*extra);
        }
        for (size_t i = 0; i < needles.size(); i++) {
            if (needles[i].type() != index.keys[i]->type()) {
                throw RuntimeException("Index lookup with values of the wrong type.");
            }
        }
        auto haystack = index.keyView(needles.size());
        return upper ? cudf::upper_bound(haystack, cudf::table_view(needles), ascending(needles.size()),
                           nullsAfter(needles.size()), gpu::stream(), mr())
                     : cudf::lower_bound(haystack, cudf::table_view(needles), ascending(needles.size()),
                           nullsAfter(needles.size()), gpu::stream(), mr());
    };
    std::unique_ptr<cudf::column> lo, hi;
    if (probe.lower) {
        lo = bound(!probe.lowerInclusive, probe.lower);
    } else if (equal > 0) {
        lo = bound(false, std::nullopt);
    }
    if (probe.upper) {
        hi = bound(probe.upperInclusive, probe.upper);
    } else if (equal > 0) {
        hi = bound(true, std::nullopt);
    }
    // A probe with a NULL matches nothing.
    std::vector<cudf::column_view> probeColumns(probe.equal.begin(), probe.equal.end());
    for (const auto* c : {&probe.lower, &probe.upper}) {
        if (*c) {
            probeColumns.push_back(**c);
        }
    }
    rmm::device_buffer validMask;
    if (!probeColumns.empty()) {
        auto [mask, nulls] = cudf::bitmask_and(cudf::table_view(probeColumns), gpu::stream(), mr());
        if (nulls > 0) {
            validMask = std::move(mask);
        }
    }
    const auto* valid = validMask.is_empty() ? nullptr : static_cast<const cudf::bitmask_type*>(validMask.data());
    const auto* loP = lo ? lo->view().data<size_type>() : nullptr;
    const auto* hiP = hi ? hi->view().data<size_type>() : nullptr;
    auto policy = rmm::exec_policy_nosync(gpu::stream(), mr());
    rmm::device_uvector<int64_t> ends(static_cast<size_t>(numProbes), gpu::stream(), mr());
    thrust::transform(policy, thrust::counting_iterator<size_type>(0), thrust::counting_iterator<size_type>(numProbes),
        ends.begin(), [=] __device__(size_type i) -> int64_t {
            if (valid && !cudf::bit_is_set(valid, i)) {
                return 0;
            }
            const int64_t a = loP ? loP[i] : 0;
            const int64_t b = hiP ? hiP[i] : n;
            return b > a ? b - a : 0;
        });
    thrust::inclusive_scan(policy, ends.begin(), ends.end(), ends.begin());
    const int64_t total = numProbes > 0 ? ends.element(static_cast<size_t>(numProbes) - 1, gpu::stream()) : 0;
    const auto rows = rowsInOneColumn(static_cast<uint64_t>(total), "the rows of an index lookup");
    auto probeOut = cudf::make_numeric_column(cudf::data_type{cudf::type_id::INT32}, rows, cudf::mask_state::UNALLOCATED,
        gpu::stream(), mr());
    auto offsetOut = cudf::make_numeric_column(cudf::data_type{cudf::type_id::INT64}, rows,
        cudf::mask_state::UNALLOCATED, gpu::stream(), mr());
    if (rows > 0) {
        const int64_t* endP = ends.data();
        const int64_t* offsets = index.offsets->view().data<int64_t>();
        auto* probeP = probeOut->mutable_view().data<int32_t>();
        auto* offsetP = offsetOut->mutable_view().data<int64_t>();
        thrust::for_each(policy, thrust::counting_iterator<int64_t>(0), thrust::counting_iterator<int64_t>(total),
            [=] __device__(int64_t j) {
                const auto i = static_cast<size_type>(thrust::upper_bound(thrust::seq, endP, endP + numProbes, j) - endP);
                const int64_t before = i > 0 ? endP[i - 1] : 0;
                const int64_t a = loP ? loP[i] : 0;
                probeP[j] = i;
                offsetP[j] = offsets[a + (j - before)];
            });
    }
    std::vector<std::unique_ptr<cudf::column>> out;
    out.push_back(std::move(probeOut));
    out.push_back(std::move(offsetOut));
    return std::make_unique<cudf::table>(std::move(out));
}

std::unique_ptr<cudf::column> countKeys(const SecondaryIndex& index, const cudf::table_view& keys) {
    const auto k = static_cast<size_t>(keys.num_columns());
    auto lo = cudf::lower_bound(index.keyView(k), keys, ascending(k), nullsAfter(k), gpu::stream(), mr());
    auto hi = cudf::upper_bound(index.keyView(k), keys, ascending(k), nullsAfter(k), gpu::stream(), mr());
    const auto m = keys.num_rows();
    auto out = cudf::make_numeric_column(cudf::data_type{cudf::type_id::INT32}, m, cudf::mask_state::UNALLOCATED,
        gpu::stream(), mr());
    if (m > 0) {
        const auto* a = lo->view().data<size_type>();
        const auto* b = hi->view().data<size_type>();
        auto* o = out->mutable_view().data<int32_t>();
        thrust::transform(rmm::exec_policy_nosync(gpu::stream(), mr()), thrust::counting_iterator<size_type>(0),
            thrust::counting_iterator<size_type>(m), o, [=] __device__(size_type i) { return b[i] - a[i]; });
    }
    return out;
}

int64_t firstCountAbove(const cudf::column_view& counts, int32_t limit) {
    const auto m = counts.size();
    if (m == 0) {
        return -1;
    }
    const auto* c = counts.data<int32_t>();
    auto policy = rmm::exec_policy(gpu::stream(), mr());
    auto it = thrust::find_if(policy, thrust::counting_iterator<size_type>(0), thrust::counting_iterator<size_type>(m),
        [=] __device__(size_type i) { return c[i] > limit; });
    const auto pos = *it;
    return pos < m ? pos : -1;
}

// ---------------------------------------------------------------- pages

void PersistedSecondaryIndex::serialize(catalog::BinaryWriter& w) const {
    w.write<uint64_t>(columns.size());
    for (size_t i = 0; i < columns.size(); i++) {
        w.write(columns[i]);
        w.write(keys[i].type.id());
        w.write<int32_t>(keys[i].type.scale());
        keys[i].data.serialize(w);
        keys[i].chars.serialize(w);
    }
    w.write(numKeys);
    offsets.serialize(w);
}

PersistedSecondaryIndex PersistedSecondaryIndex::deserialize(catalog::BinaryReader& r) {
    PersistedSecondaryIndex p;
    auto k = r.read<uint64_t>();
    for (uint64_t i = 0; i < k; i++) {
        p.columns.push_back(r.read<property_id_t>());
        Column c;
        auto type = r.read<cudf::type_id>();
        auto scale = r.read<int32_t>();
        c.type = cudf::is_fixed_point(cudf::data_type{type}) ? cudf::data_type{type, scale} : cudf::data_type{type};
        c.data = DiskArray::Ref::deserialize(r);
        c.chars = DiskArray::Ref::deserialize(r);
        p.keys.push_back(c);
    }
    p.numKeys = r.read<uint64_t>();
    p.offsets = DiskArray::Ref::deserialize(r);
    return p;
}

PersistedSecondaryIndex writeSecondaryIndex(OptimisticAllocator& allocator, const std::shared_ptr<PageFile>& file,
    const SecondaryIndex& index) {
    PersistedSecondaryIndex out;
    out.file = file;
    out.columns = index.columns;
    out.numKeys = static_cast<uint64_t>(index.size());
    out.version = index.version;
    auto writeColumn = [&](const cudf::column_view& c) {
        auto width = static_cast<uint32_t>(cudf::size_of(c.type()));
        auto host = toHost(c.head<char>() + static_cast<size_t>(c.offset()) * width, static_cast<size_t>(c.size()) * width);
        return DiskArray::write(allocator, host.data(), static_cast<uint64_t>(c.size()), width);
    };
    for (const auto& key : index.keys) {
        PersistedSecondaryIndex::Column c;
        auto view = key->view();
        c.type = view.type();
        if (view.type().id() == cudf::type_id::STRING) {
            if (view.size() > 0) {
                cudf::strings_column_view strings(view);
                c.data = writeColumn(strings.offsets());
                auto bytes = static_cast<size_t>(strings.chars_size(gpu::stream()));
                auto chars = toHost(strings.chars_begin(gpu::stream()), bytes);
                c.chars = DiskArray::write(allocator, chars.data(), bytes, 1);
            }
        } else {
            c.data = writeColumn(view);
        }
        out.keys.push_back(c);
    }
    out.offsets = writeColumn(index.offsets->view());
    return out;
}

std::shared_ptr<const SecondaryIndex> readSecondaryIndex(const PersistedSecondaryIndex& p) {
    auto index = std::make_shared<SecondaryIndex>();
    index->columns = p.columns;
    index->version = p.version;
    auto n = rowsInOneColumn(p.numKeys, "an index on pages");
    for (const auto& c : p.keys) {
        if (c.type.id() == cudf::type_id::STRING) {
            if (n == 0) {
                index->keys.push_back(cudf::make_empty_column(c.type));
                continue;
            }
            auto offsetType = c.data.elementSize == 8 ? cudf::type_id::INT64 : cudf::type_id::INT32;
            auto offsets = std::make_unique<cudf::column>(cudf::data_type{offsetType}, n + 1, arrayToDevice(*p.file, c.data),
                rmm::device_buffer{}, 0);
            index->keys.push_back(
                cudf::make_strings_column(n, std::move(offsets), arrayToDevice(*p.file, c.chars), 0, rmm::device_buffer{}));
        } else {
            index->keys.push_back(
                std::make_unique<cudf::column>(c.type, n, arrayToDevice(*p.file, c.data), rmm::device_buffer{}, 0));
        }
    }
    index->offsets = std::make_unique<cudf::column>(cudf::data_type{cudf::type_id::INT64}, n,
        arrayToDevice(*p.file, p.offsets), rmm::device_buffer{}, 0);
    return index;
}

void carrySecondaryIndexes(const TableData& from, const TableData& to) {
    if (&from == &to) {
        return;
    }
    std::scoped_lock lock(from.cacheMutex, to.cacheMutex);
    for (const auto& [key, index] : from.secondaryIndexes) {
        to.secondaryIndexes.emplace(key, index);
    }
    for (const auto& [key, persisted] : from.persistedSecondary) {
        to.persistedSecondary.emplace(key, persisted);
    }
}

} // namespace creekdb::storage
