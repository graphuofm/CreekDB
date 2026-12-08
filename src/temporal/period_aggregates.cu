// PERIOD aggregates (guide/10 TT-06) registered with the expression module's aggregate extension
// hook (expression/aggregate.h AggregateImpl): COALESCE_PERIODS (LIST of the maximal disjoint
// periods covering the group's periods; touching periods merge), TOTAL_DURATION (INTERVAL length of
// that union; NULL when unbounded), MIN_START, MAX_END (TIMESTAMP; MAX_END NULL when unbounded),
// AVG_DURATION (DOUBLE over the bounded periods). NULL periods are ignored; groups without any give
// NULL (COALESCE_PERIODS: an empty list).
//
// Groups arrive contiguous (rows [offsets[g], offsets[g + 1])). The states of COALESCE_PERIODS and
// TOTAL_DURATION are the coalesced lists themselves, so merging partial states of several chunks
// coalesces again and stays exact.

#include <thrust/binary_search.h>
#include <thrust/for_each.h>
#include <thrust/sequence.h>
#include <thrust/iterator/counting_iterator.h>
#include <thrust/scan.h>

#include <cudf/lists/lists_column_view.hpp>
#include <cudf/reshape.hpp>
#include <cudf/unary.hpp>

#include "common/cudf_types.h"
#include "expression/aggregate.h"
#include "expression/function_registry.h"
#include "temporal/detail/period_columns.cuh"
#include "temporal/time_rule.h"

namespace creekdb::temporal {

using detail::deviceVector;
using detail::policy;
using namespace detail::periods;

namespace {

constexpr int64_t MICROS_PER_DAY = 86'400'000'000;

auto counting(int64_t i = 0) {
    return thrust::make_counting_iterator<int64_t>(i);
}

// Periods with their group, non-NULL rows only (and non-empty ones when dropEmpty).
struct Flat {
    rmm::device_uvector<int32_t> group = deviceVector<int32_t>(0);
    rmm::device_uvector<int64_t> start = deviceVector<int64_t>(0);
    rmm::device_uvector<int64_t> end = deviceVector<int64_t>(0);
};

// rowGroup[i]: group of row i, from INT32 offsets with numGroups + 1 entries.
rmm::device_uvector<int32_t> rowGroups(cudf::column_view offsets, int64_t rows) {
    auto g = deviceVector<int32_t>(rows);
    const int32_t* off = offsets.data<int32_t>();
    const int64_t numGroups = offsets.size() - 1;
    thrust::upper_bound(policy(), off + 1, off + 1 + numGroups, counting(), counting(rows), g.begin());
    return g;
}

Flat flattenRows(cudf::column_view periods, const rmm::device_uvector<int32_t>& groupOfRow, bool dropEmpty) {
    const int64_t n = periods.size();
    const PView pv = periodView(periods);
    const cudf::bitmask_type* mask = periods.nullable() ? periods.null_mask() : nullptr;
    const auto off = periods.offset();
    auto keep = deviceVector<uint8_t>(n);
    uint8_t* kp = keep.data();
    thrust::for_each_n(policy(), counting(), n, [=] __device__(int64_t i) {
        const bool valid = !mask || cudf::bit_is_set(mask, off + static_cast<cudf::size_type>(i));
        const period_t p = pv.at(i);
        kp[i] = valid && (!dropEmpty || p.start < p.end);
    });
    auto pos = detail::keptPositions(keep);
    Flat f;
    const int64_t m = static_cast<int64_t>(pos.size());
    f.group = detail::gather(groupOfRow.data(), pos);
    f.start = deviceVector<int64_t>(m);
    f.end = deviceVector<int64_t>(m);
    const int64_t* pp = pos.data();
    int64_t* sp = f.start.data();
    int64_t* ep = f.end.data();
    thrust::for_each_n(policy(), counting(), m, [=] __device__(int64_t i) {
        const period_t p = pv.at(pp[i]);
        sp[i] = p.start;
        ep[i] = p.end;
    });
    return f;
}

// The elements of LIST<PERIOD> state rows, each with the group of its row.
Flat flattenLists(cudf::column_view lists, cudf::column_view offsets) {
    cudf::lists_column_view lv(lists);
    const auto rows = lists.size();
    auto groupOfRow = rowGroups(offsets, rows);
    const int64_t elems = lv.child().size();
    // Element -> row: upper_bound on the list offsets.
    auto elemRow = deviceVector<int32_t>(elems);
    const int32_t* lo = lv.offsets().data<int32_t>() + lv.offset();
    thrust::upper_bound(policy(), lo + 1, lo + 1 + rows, counting(), counting(elems), elemRow.begin());
    auto groupOfElem = deviceVector<int32_t>(elems);
    const int32_t* er = elemRow.data();
    const int32_t* gr = groupOfRow.data();
    int32_t* ge = groupOfElem.data();
    thrust::for_each_n(policy(), counting(), elems, [=] __device__(int64_t i) { ge[i] = gr[er[i]]; });
    return flattenRows(lv.child(), groupOfElem, true);
}

// Coalesced runs per group as LIST<PERIOD> with one row per group.
std::unique_ptr<cudf::column> coalescedLists(Flat f, int64_t numGroups) {
    const int64_t n = static_cast<int64_t>(f.start.size());
    auto perm = deviceVector<int64_t>(n);
    thrust::sequence(policy(), perm.begin(), perm.end());
    detail::stableSortPass<int64_t>(f.start.data(), perm);
    detail::stableSortPass<uint32_t>(reinterpret_cast<const uint32_t*>(f.group.data()), perm);
    auto g = detail::gather(f.group.data(), perm);
    auto s = detail::gather(f.start.data(), perm);
    auto e = detail::gather(f.end.data(), perm);
    auto prevMax = deviceVector<int64_t>(n);
    thrust::exclusive_scan_by_key(policy(), g.begin(), g.end(), e.begin(), prevMax.begin(), INT64_MIN,
        thrust::equal_to<int32_t>(), thrust::maximum<int64_t>());
    auto newRun = deviceVector<uint8_t>(n);
    const int32_t* gp = g.data();
    const int64_t* sp = s.data();
    const int64_t* pm = prevMax.data();
    uint8_t* nr = newRun.data();
    thrust::for_each_n(policy(), counting(), n, [=] __device__(int64_t i) {
        nr[i] = i == 0 || gp[i] != gp[i - 1] || sp[i] > pm[i];
    });
    auto heads = detail::keptPositions(newRun);
    const int64_t runs = static_cast<int64_t>(heads.size());
    auto runStart = detail::gather(s.data(), heads);
    auto runGroup = detail::gather(g.data(), heads);
    auto runEnd = deviceVector<int64_t>(runs);
    const int64_t* hp = heads.data();
    const int64_t* ep = e.data();
    int64_t* re = runEnd.data();
    thrust::for_each_n(policy(), counting(), runs, [=] __device__(int64_t r) {
        const int64_t last = (r + 1 < runs ? hp[r + 1] : n);
        int64_t mx = INT64_MIN;
        for (int64_t i = hp[r]; i < last; ++i) {
            mx = ep[i] > mx ? ep[i] : mx;
        }
        re[r] = mx;
    });
    auto listOff = deviceVector<int32_t>(numGroups + 1);
    const int32_t* rg = runGroup.data();
    thrust::lower_bound(policy(), rg, rg + runs, thrust::make_counting_iterator<int32_t>(0),
        thrust::make_counting_iterator<int32_t>(static_cast<int32_t>(numGroups + 1)), listOff.begin());
    return periodListColumn(std::move(listOff), std::move(runStart), std::move(runEnd), {});
}

class CoalescePeriods : public AggregateImpl {
public:
    std::vector<std::unique_ptr<cudf::column>> partial(const Expr&, cudf::column_view argument,
        cudf::column_view offsets) const override {
        std::vector<std::unique_ptr<cudf::column>> out;
        out.push_back(coalescedLists(flattenRows(argument, rowGroups(offsets, argument.size()), true),
            offsets.size() - 1));
        return out;
    }
    std::vector<std::unique_ptr<cudf::column>> merge(const Expr&, const std::vector<cudf::column_view>& states,
        cudf::column_view offsets) const override {
        std::vector<std::unique_ptr<cudf::column>> out;
        out.push_back(coalescedLists(flattenLists(states[0], offsets), offsets.size() - 1));
        return out;
    }
    std::unique_ptr<cudf::column> finalize(const Expr&, std::vector<std::unique_ptr<cudf::column>> states) const override {
        return std::move(states[0]);
    }
};

class TotalDuration : public CoalescePeriods {
public:
    std::unique_ptr<cudf::column> finalize(const Expr& aggregate, std::vector<std::unique_ptr<cudf::column>> states) const override {
        cudf::lists_column_view lv(states[0]->view());
        const auto groups = states[0]->size();
        const int32_t* lo = lv.offsets().data<int32_t>();
        cudf::structs_column_view sv(lv.child());
        const int64_t* s = sv.child(0).data<int64_t>();
        const int64_t* e = sv.child(1).data<int64_t>();
        auto months = deviceVector<int32_t>(groups), days = deviceVector<int32_t>(groups);
        auto micros = deviceVector<int64_t>(groups);
        auto valid = deviceVector<bool>(groups);
        int32_t* mo = months.data();
        int32_t* da = days.data();
        int64_t* mi = micros.data();
        bool* va = valid.data();
        thrust::for_each_n(policy(), counting(), groups, [=] __device__(int64_t g) {
            int64_t total = 0;
            bool bounded = lo[g + 1] > lo[g];
            for (int32_t j = lo[g]; j < lo[g + 1]; ++j) {
                const int64_t d = periodDuration(period_t{s[j], e[j]});
                bounded = bounded && d != PERIOD_POS_INF;
                total = bounded ? saturatingAdd(total, d) : total;
            }
            mo[g] = 0;
            da[g] = static_cast<int32_t>(total / MICROS_PER_DAY);
            mi[g] = total % MICROS_PER_DAY;
            va[g] = bounded && total != INT64_MAX; // a saturated sum is no duration (M15)
        });
        auto mask = maskFromBools(valid);
        if (aggregate.type.id() == TypeID::INT64) { // integer periods have no unit (like DURATION)
            auto total = deviceVector<int64_t>(groups);
            int64_t* to = total.data();
            thrust::for_each_n(policy(), counting(), groups, [=] __device__(int64_t g) {
                to[g] = da[g] * MICROS_PER_DAY + mi[g];
            });
            return fixedColumn(cudf::type_id::INT64, total.release(), groups, std::move(mask));
        }
        std::vector<std::unique_ptr<cudf::column>> children;
        children.push_back(fixedColumn(cudf::type_id::INT32, months.release(), groups, {}));
        children.push_back(fixedColumn(cudf::type_id::INT32, days.release(), groups, {}));
        children.push_back(fixedColumn(cudf::type_id::DURATION_MICROSECONDS, micros.release(), groups, {}));
        return cudf::make_structs_column(groups, std::move(children), mask.second, std::move(mask.first),
            cudf::get_default_stream());
    }
};

// MIN_START (min of starts) and MAX_END (max of ends): one INT64 state with validity.
class Extreme : public AggregateImpl {
public:
    explicit Extreme(bool maxEnd) : maxEnd_(maxEnd) {}

    std::vector<std::unique_ptr<cudf::column>> partial(const Expr&, cudf::column_view argument,
        cudf::column_view offsets) const override {
        auto f = flattenRows(argument, rowGroups(offsets, argument.size()), false);
        return reduce(maxEnd_ ? f.end : f.start, f.group, offsets.size() - 1);
    }
    std::vector<std::unique_ptr<cudf::column>> merge(const Expr&, const std::vector<cudf::column_view>& states,
        cudf::column_view offsets) const override {
        // State rows of each group: drop NULL ones, reduce again.
        const auto rows = states[0].size();
        auto groupOfRow = rowGroups(offsets, rows);
        auto keep = deviceVector<uint8_t>(rows);
        const cudf::bitmask_type* mask = states[0].nullable() ? states[0].null_mask() : nullptr;
        uint8_t* kp = keep.data();
        thrust::for_each_n(policy(), counting(), rows, [=] __device__(int64_t i) {
            kp[i] = !mask || cudf::bit_is_set(mask, static_cast<cudf::size_type>(i));
        });
        auto pos = detail::keptPositions(keep);
        auto v = detail::gather(states[0].data<int64_t>(), pos);
        auto g = detail::gather(groupOfRow.data(), pos);
        return reduce(v, g, offsets.size() - 1);
    }
    std::unique_ptr<cudf::column> finalize(const Expr& aggregate, std::vector<std::unique_ptr<cudf::column>> states) const override {
        // MAX_END of an unbounded period is NULL (+infinity is not a timestamp).
        auto c = std::move(states[0]);
        const auto n = c->size();
        auto v = deviceVector<int64_t>(n);
        auto valid = deviceVector<bool>(n);
        const int64_t* src = c->view().data<int64_t>();
        const cudf::bitmask_type* mask = c->nullable() ? c->view().null_mask() : nullptr;
        int64_t* vo = v.data();
        bool* va = valid.data();
        const bool maxEnd = maxEnd_;
        thrust::for_each_n(policy(), counting(), n, [=] __device__(int64_t i) {
            const bool ok = !mask || cudf::bit_is_set(mask, static_cast<cudf::size_type>(i));
            vo[i] = src[i];
            // MAX_END of an unbounded period and MIN_START of one from -infinity are NULL (P4, P12).
            va[i] = ok && !(maxEnd && src[i] == PERIOD_POS_INF) && !(!maxEnd && src[i] == PERIOD_NEG_INF);
        });
        auto out = fixedColumn(cudf::type_id::TIMESTAMP_MICROSECONDS, v.release(), n, maskFromBools(valid));
        if (aggregate.type.id() == TypeID::INT64) {
            return std::make_unique<cudf::column>(cudf::bit_cast(out->view(), cudf::data_type{cudf::type_id::INT64}));
        }
        return aggregate.type.id() == TypeID::TIMESTAMP ? std::move(out) :
                                                          cudf::cast(out->view(), toCudfType(aggregate.type));
    }

    // Per group min (MIN_START) or max (MAX_END) of values sorted by group.
    std::vector<std::unique_ptr<cudf::column>> reduce(const rmm::device_uvector<int64_t>& values,
        const rmm::device_uvector<int32_t>& group, int64_t numGroups) const {
        auto out = deviceVector<int64_t>(numGroups);
        auto valid = deviceVector<bool>(numGroups);
        // values are sorted by group (rows of a group are contiguous): range per group.
        auto lo = deviceVector<int64_t>(numGroups + 1);
        const int32_t* g = group.data();
        thrust::lower_bound(policy(), g, g + group.size(), thrust::make_counting_iterator<int32_t>(0),
            thrust::make_counting_iterator<int32_t>(static_cast<int32_t>(numGroups + 1)), lo.begin());
        const int64_t* l = lo.data();
        const int64_t* v = values.data();
        int64_t* o = out.data();
        bool* va = valid.data();
        const bool maxEnd = maxEnd_;
        thrust::for_each_n(policy(), counting(), numGroups, [=] __device__(int64_t k) {
            int64_t best = maxEnd ? INT64_MIN : INT64_MAX;
            for (int64_t i = l[k]; i < l[k + 1]; ++i) {
                best = maxEnd ? (v[i] > best ? v[i] : best) : (v[i] < best ? v[i] : best);
            }
            o[k] = best;
            va[k] = l[k + 1] > l[k];
        });
        std::vector<std::unique_ptr<cudf::column>> s;
        s.push_back(fixedColumn(cudf::type_id::INT64, out.release(), static_cast<cudf::size_type>(numGroups),
            maskFromBools(valid)));
        return s;
    }

private:
    bool maxEnd_;
};

// AVG_DURATION: states (sum DOUBLE, count INT64) of the bounded periods.
class AvgDuration : public AggregateImpl {
public:
    std::vector<std::unique_ptr<cudf::column>> partial(const Expr&, cudf::column_view argument,
        cudf::column_view offsets) const override {
        auto f = flattenRows(argument, rowGroups(offsets, argument.size()), false);
        const int64_t numGroups = offsets.size() - 1;
        auto lo = deviceVector<int64_t>(numGroups + 1);
        const int32_t* g = f.group.data();
        thrust::lower_bound(policy(), g, g + f.group.size(), thrust::make_counting_iterator<int32_t>(0),
            thrust::make_counting_iterator<int32_t>(static_cast<int32_t>(numGroups + 1)), lo.begin());
        auto sum = deviceVector<double>(numGroups);
        auto count = deviceVector<int64_t>(numGroups);
        const int64_t* l = lo.data();
        const int64_t* s = f.start.data();
        const int64_t* e = f.end.data();
        double* so = sum.data();
        int64_t* co = count.data();
        thrust::for_each_n(policy(), counting(), numGroups, [=] __device__(int64_t k) {
            double acc = 0;
            int64_t c = 0;
            for (int64_t i = l[k]; i < l[k + 1]; ++i) {
                const int64_t d = periodDuration(period_t{s[i], e[i]});
                if (d != PERIOD_POS_INF) {
                    acc += static_cast<double>(d);
                    ++c;
                }
            }
            so[k] = acc;
            co[k] = c;
        });
        return states(std::move(sum), std::move(count));
    }
    std::vector<std::unique_ptr<cudf::column>> merge(const Expr&, const std::vector<cudf::column_view>& st,
        cudf::column_view offsets) const override {
        const int64_t numGroups = offsets.size() - 1;
        auto sum = deviceVector<double>(numGroups);
        auto count = deviceVector<int64_t>(numGroups);
        const int32_t* off = offsets.data<int32_t>();
        const double* s = st[0].data<double>();
        const int64_t* c = st[1].data<int64_t>();
        double* so = sum.data();
        int64_t* co = count.data();
        thrust::for_each_n(policy(), counting(), numGroups, [=] __device__(int64_t k) {
            double acc = 0;
            int64_t n = 0;
            for (int32_t i = off[k]; i < off[k + 1]; ++i) {
                acc += s[i];
                n += c[i];
            }
            so[k] = acc;
            co[k] = n;
        });
        return states(std::move(sum), std::move(count));
    }
    std::unique_ptr<cudf::column> finalize(const Expr&, std::vector<std::unique_ptr<cudf::column>> st) const override {
        const auto n = st[0]->size();
        auto avg = deviceVector<double>(n);
        auto valid = deviceVector<bool>(n);
        const double* s = st[0]->view().data<double>();
        const int64_t* c = st[1]->view().data<int64_t>();
        double* a = avg.data();
        bool* va = valid.data();
        thrust::for_each_n(policy(), counting(), n, [=] __device__(int64_t i) {
            a[i] = c[i] ? s[i] / static_cast<double>(c[i]) : 0;
            va[i] = c[i] > 0;
        });
        return fixedColumn(cudf::type_id::FLOAT64, avg.release(), n, maskFromBools(valid));
    }

private:
    static std::vector<std::unique_ptr<cudf::column>> states(rmm::device_uvector<double> sum,
        rmm::device_uvector<int64_t> count) {
        const auto n = static_cast<cudf::size_type>(sum.size());
        std::vector<std::unique_ptr<cudf::column>> out;
        out.push_back(fixedColumn(cudf::type_id::FLOAT64, sum.release(), n, {}));
        out.push_back(fixedColumn(cudf::type_id::INT64, count.release(), n, {}));
        return out;
    }
};

void registerAggregates(FunctionRegistry& r) {
    auto add = [&](const char* name, TypeID result, std::shared_ptr<const AggregateImpl> impl,
                   std::function<LogicalType(const std::vector<LogicalType>&)> bind = nullptr) {
        AggregateFunction f;
        f.name = name;
        f.params = {TypeID::PERIOD};
        f.result = result;
        f.bindResult = std::move(bind);
        f.impl = std::move(impl);
        r.addAggregate(std::move(f));
    };
    add("COALESCE_PERIODS", TypeID::ANY, std::make_shared<CoalescePeriods>(),
        [](const std::vector<LogicalType>& a) { return LogicalType::list(a.at(0)); });
    add("TOTAL_DURATION", TypeID::ANY, std::make_shared<TotalDuration>(), [](const std::vector<LogicalType>& a) {
        return a.at(0).pointType() == TypeID::INT64 ? LogicalType(TypeID::INT64) : LogicalType(TypeID::INTERVAL);
    });
    auto point = [](const std::vector<LogicalType>& a) { return LogicalType(a.at(0).pointType()); };
    add("MIN_START", TypeID::ANY, std::make_shared<Extreme>(false), point);
    add("MAX_END", TypeID::ANY, std::make_shared<Extreme>(true), point);
    add("AVG_DURATION", TypeID::DOUBLE, std::make_shared<AvgDuration>());
}

[[maybe_unused]] const bool registered = [] {
    registerAggregates(FunctionRegistry::instance());
    return true;
}();

} // namespace

} // namespace creekdb::temporal
