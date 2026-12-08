// FN-SEQ: NEXTVAL / CURRVAL. The engine's SequenceSource reserves a block of values on the host
// (one call per batch); the GPU assigns them to rows in order, cycling when the sequence does.

#include "common/cudf_types.h"
#include "expression/detail/kernels.cuh"
#include "expression/evaluator.h"
#include "expression/functions/builtin.h"
#include "expression/value_conversion.h"
#include "creekdb/exception.h"

namespace creekdb {

namespace {

SequenceSource& source(const ExecContext& ec) {
    if (!ec.eval.sequences) {
        throw RuntimeException("Sequences are not available in this context.");
    }
    return *ec.eval.sequences;
}

const std::string& sequenceName(const Operand& op) {
    if (!op.isConstant() || op.value().isNull()) {
        throw BinderException("The sequence name must be a string literal.");
    }
    return op.value().str();
}

std::unique_ptr<cudf::column> nextval(std::vector<Operand>& args, const ExecContext& ec) {
    const auto n = ec.numRows;
    const auto r = source(ec).reserve(sequenceName(args[0]), n);
    kernels::ErrorFlag flag;
    auto err = flag.ref();
    auto result = kernels::map<int64_t>(cudf::data_type{cudf::type_id::INT64}, n,
        [=] __device__(cudf::size_type i, int64_t& out) {
            const __int128 inc = r.increment;
            __int128 v = static_cast<__int128>(r.start) + inc * i;
            if (v >= r.minValue && v <= r.maxValue) {
                out = static_cast<int64_t>(v);
                return true;
            }
            if (!r.cycle || inc == 0) {
                err.raise(i);
                return false;
            }
            // Values left before wrapping, then whole cycles from the other end.
            const __int128 first = inc > 0 ? (static_cast<__int128>(r.maxValue) - r.start) / inc + 1
                                           : (static_cast<__int128>(r.start) - r.minValue) / -inc + 1;
            const __int128 span = static_cast<__int128>(r.maxValue) - r.minValue;
            const __int128 period = span / (inc > 0 ? inc : -inc) + 1;
            const __int128 j = (static_cast<__int128>(i) - first) % period;
            v = inc > 0 ? r.minValue + j * inc : r.maxValue + j * inc;
            out = static_cast<int64_t>(v);
            return true;
        });
    if (flag.check()) {
        throw RuntimeException("nextval: reached the bound of sequence " + sequenceName(args[0]) + ".");
    }
    return result;
}

std::unique_ptr<cudf::column> currval(std::vector<Operand>& args, const ExecContext& ec) {
    const auto v = source(ec).current(sequenceName(args[0]));
    return makeConstantColumn(Value(v), TypeID::INT64, ec.numRows);
}

} // namespace

void registerSequenceFunctions(FunctionRegistry& r) {
    r.addScalar(makeFunction("NEXTVAL", {TypeID::STRING}, TypeID::INT64, nextval,
        FN_VOLATILE | FN_MAY_THROW | FN_SIDE_EFFECTS));
    r.addScalar(makeFunction("CURRVAL", {TypeID::STRING}, TypeID::INT64, currval,
        FN_VOLATILE | FN_MAY_THROW));
}

} // namespace creekdb
