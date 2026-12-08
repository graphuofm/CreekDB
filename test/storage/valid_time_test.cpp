#include <map>
#include <random>

#include <gtest/gtest.h>

#include "test_util.h"

using namespace creekdb;
using namespace creekdb::storage;
using namespace creekdb::storage::test;

namespace {

struct Account {
    std::unique_ptr<StorageManager> sm;
    std::unique_ptr<Transaction> txn;
    table_id_t table;
    property_id_t id, balance, vf, vt;
};

Account makeAccounts() {
    initGpu();
    Account a;
    StorageConfig config;
    config.segmentSizeLog2 = 3;
    a.sm = StorageManager::open(config);
    a.txn = a.sm->beginWrite();
    catalog::NodeTableDefinition def;
    def.name = "Account";
    def.properties = {catalog::PropertyDefinition("id", TypeID::INT64),
        catalog::PropertyDefinition("balance", TypeID::INT64),
        catalog::PropertyDefinition("vf", TypeID::INT64),
        catalog::PropertyDefinition("vt", TypeID::INT64)};
    def.primaryKey = "id";
    def.validFromColumn = "vf";
    def.validToColumn = "vt";
    def.temporal.withoutOverlaps = true;
    a.table = a.txn->createNodeTable(def);
    auto& e = a.txn->catalog().getTable(a.table);
    a.id = e.findProperty("id")->id;
    a.balance = e.findProperty("balance")->id;
    a.vf = e.findProperty("vf")->id;
    a.vt = e.findProperty("vt")->id;
    return a;
}

// (vf, vt or -1 for unbounded, balance) of every live version of `key`, sorted by vf.
std::vector<std::tuple<int64_t, int64_t, int64_t>> versions(Account& a, int64_t key) {
    auto keys = int64Column({key});
    auto all = a.txn->lookupPrimaryKeyAll(a.table, keys->view());
    auto rows = a.txn->gather(a.table, all->view().column(1), {a.vf, a.vt, a.balance});
    std::vector<std::tuple<int64_t, int64_t, int64_t>> result;
    auto vf = columnToValues(rows.table->view().column(0), TypeID::INT64);
    auto vt = columnToValues(rows.table->view().column(1), TypeID::INT64);
    auto b = columnToValues(rows.table->view().column(2), TypeID::INT64);
    for (size_t i = 0; i < vf.size(); i++) {
        result.emplace_back(vf[i].get<int64_t>(), vt[i].isNull() ? -1 : vt[i].get<int64_t>(),
            b[i].get<int64_t>());
    }
    std::sort(result.begin(), result.end());
    return result;
}

std::unique_ptr<cudf::column> allVersions(Account& a, int64_t key) {
    auto keys = int64Column({key});
    auto all = a.txn->lookupPrimaryKeyAll(a.table, keys->view());
    return std::make_unique<cudf::column>(all->view().column(1));
}

using V = std::vector<std::tuple<int64_t, int64_t, int64_t>>;

} // namespace

TEST(ValidTimeTest, SpecExample) {
    auto a = makeAccounts();
    auto id = int64Column({1});
    auto bal = int64Column({100});
    auto vf = int64Column({0});
    auto vt = valuesToColumn({Value::null(TypeID::INT64)}, TypeID::INT64);
    a.txn->insertNodes(a.table, {a.id, a.balance, a.vf, a.vt},
        cudf::table_view({id->view(), bal->view(), vf->view(), vt->view()})); // TU-01
    EXPECT_EQ(versions(a, 1), (V{{0, -1, 100}}));
    auto afterInsert = a.txn->savepoint();
    // SET balance = 50 FOR PORTION OF VALID TIME FROM 10 TO 20
    auto rows = allVersions(a, 1);
    auto fifty = int64Column(std::vector<int64_t>(rows->size(), 50));
    a.txn->updatePortion(a.table, rows->view(), a.balance, fifty->view(), i64(10), i64(20));
    EXPECT_EQ(versions(a, 1), (V{{0, 10, 100}, {10, 20, 50}, {20, -1, 100}}));
    auto afterFirst = a.txn->savepoint();
    // SET balance = 70 FOR PORTION OF VALID TIME FROM 15 TO 30
    rows = allVersions(a, 1);
    auto seventy = int64Column(std::vector<int64_t>(rows->size(), 70));
    a.txn->updatePortion(a.table, rows->view(), a.balance, seventy->view(), i64(15), i64(30));
    EXPECT_EQ(versions(a, 1),
        (V{{0, 10, 100}, {10, 15, 50}, {15, 20, 70}, {20, 30, 70}, {30, -1, 100}}));
    // On the state after the first SET: DELETE FOR PORTION OF VALID TIME FROM 5 TO 12
    a.txn->rollbackTo(afterFirst);
    rows = allVersions(a, 1);
    a.txn->deletePortion(a.table, rows->view(), i64(5), i64(12));
    EXPECT_EQ(versions(a, 1), (V{{0, 5, 100}, {12, 20, 50}, {20, -1, 100}}));
    (void)afterInsert;
}

TEST(ValidTimeTest, WithoutOverlaps) {
    auto a = makeAccounts();
    auto insert = [&](int64_t key, int64_t from, std::optional<int64_t> to) {
        auto id = int64Column({key});
        auto bal = int64Column({0});
        auto vf = int64Column({from});
        auto vt = valuesToColumn({to ? i64(*to) : Value::null(TypeID::INT64)}, TypeID::INT64);
        a.txn->insertNodes(a.table, {a.id, a.balance, a.vf, a.vt},
            cudf::table_view({id->view(), bal->view(), vf->view(), vt->view()}));
    };
    insert(1, 0, 10);
    insert(1, 10, 20); // meets: allowed
    insert(2, 5, 15);  // other key
    EXPECT_THROW(insert(1, 15, 30), RuntimeException);
    EXPECT_THROW(insert(1, -5, 1), RuntimeException);
    EXPECT_THROW(insert(2, 0, std::nullopt), RuntimeException);
    insert(1, 20, std::nullopt);
    EXPECT_THROW(insert(1, 100, 200), RuntimeException); // inside [20, +inf)
    EXPECT_EQ(versions(a, 1).size(), 3u);
    // A batch overlapping itself.
    auto id = int64Column({3, 3});
    auto bal = int64Column({0, 0});
    auto vf = int64Column({0, 5});
    auto vt = int64Column({10, 20});
    EXPECT_THROW(a.txn->insertNodes(a.table, {a.id, a.balance, a.vf, a.vt},
                     cudf::table_view({id->view(), bal->view(), vf->view(), vt->view()})),
        RuntimeException);
    EXPECT_EQ(versions(a, 3).size(), 0u);
}

// TS-V06: random FOR PORTION OF updates and deletes against pointwise assignment on a time axis.
TEST(ValidTimeTest, RandomAgainstPointwiseModel) {
    auto a = makeAccounts();
    constexpr int64_t T = 40;   // model times 0..T-1; T stands for [T, +inf)
    constexpr int KEYS = 4;
    std::map<int64_t, std::vector<int64_t>> model; // value at each time, -1 = absent
    for (int64_t k = 0; k < KEYS; k++) {
        auto id = int64Column({k});
        auto bal = int64Column({k * 1000});
        auto vf = int64Column({0});
        auto vt = valuesToColumn({Value::null(TypeID::INT64)}, TypeID::INT64);
        a.txn->insertNodes(a.table, {a.id, a.balance, a.vf, a.vt},
            cudf::table_view({id->view(), bal->view(), vf->view(), vt->view()}));
        model[k] = std::vector<int64_t>(T + 1, k * 1000);
    }
    std::mt19937 rng(42);
    for (int step = 0; step < 15; step++) {
        int64_t key = rng() % KEYS;
        int64_t from = rng() % T;
        bool unbounded = rng() % 5 == 0;
        int64_t to = unbounded ? T : from + 1 + rng() % (T - from);
        bool del = rng() % 3 == 0;
        auto rows = allVersions(a, key);
        if (rows->size() == 0) {
            continue;
        }
        if (del) {
            a.txn->deletePortion(a.table, rows->view(), i64(from),
                unbounded ? Value::null(TypeID::INT64) : i64(to));
        } else {
            int64_t value = step;
            auto vals = int64Column(std::vector<int64_t>(rows->size(), value));
            a.txn->updatePortion(a.table, rows->view(), a.balance, vals->view(), i64(from),
                unbounded ? Value::null(TypeID::INT64) : i64(to));
        }
        auto& m = model[key];
        for (int64_t t = from; t < (unbounded ? T + 1 : to); t++) {
            if (m[t] >= 0) {
                m[t] = del ? -1 : step;
            }
        }
        // Compare every key pointwise.
        for (int64_t k = 0; k < KEYS; k++) {
            std::vector<int64_t> got(T + 1, -1);
            for (auto [vf, vt, b] : versions(a, k)) {
                auto end = vt < 0 ? T + 1 : std::min<int64_t>(vt, T);
                for (int64_t t = vf; t < end; t++) {
                    EXPECT_EQ(got[t], -1) << "overlap at key " << k << " t " << t;
                    got[t] = b;
                }
            }
            ASSERT_EQ(got, model[k]) << "step " << step << " key " << k;
        }
    }
}
