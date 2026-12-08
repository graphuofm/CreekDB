#pragma once

#include <cstdint>
#include <stdexcept>
#include <string>

namespace creekdb {

// Every error reported to a client is one of these. The message a client sees is
// "<kind> error: <message>", e.g. "Binder error: Variable n is not in scope."
enum class ErrorKind : uint8_t {
    PARSER,
    BINDER,
    CATALOG,
    PLANNER,
    RUNTIME,
    CONVERSION,
    NUMERIC_OVERFLOW,
    COPY,
    STORAGE,
    TRANSACTION,
    INTERRUPT,
    TIMEOUT,
    NOT_IMPLEMENTED,
    INTERNAL,
};

const char* errorKindName(ErrorKind kind);

class Exception : public std::runtime_error {
public:
    Exception(ErrorKind kind, const std::string& message)
        : std::runtime_error(std::string(errorKindName(kind)) + " error: " + message), kind_(kind) {}

    ErrorKind kind() const { return kind_; }

private:
    ErrorKind kind_;
};

#define CREEKDB_DEFINE_EXCEPTION(NAME, KIND)                                                         \
    class NAME : public Exception {                                                                \
    public:                                                                                        \
        explicit NAME(const std::string& message) : Exception(ErrorKind::KIND, message) {}         \
    };

CREEKDB_DEFINE_EXCEPTION(ParserException, PARSER)
CREEKDB_DEFINE_EXCEPTION(BinderException, BINDER)
CREEKDB_DEFINE_EXCEPTION(CatalogException, CATALOG)
CREEKDB_DEFINE_EXCEPTION(PlannerException, PLANNER)
CREEKDB_DEFINE_EXCEPTION(RuntimeException, RUNTIME)
CREEKDB_DEFINE_EXCEPTION(ConversionException, CONVERSION)
CREEKDB_DEFINE_EXCEPTION(OverflowException, NUMERIC_OVERFLOW)
CREEKDB_DEFINE_EXCEPTION(CopyException, COPY)
CREEKDB_DEFINE_EXCEPTION(StorageException, STORAGE)
CREEKDB_DEFINE_EXCEPTION(TransactionException, TRANSACTION)
CREEKDB_DEFINE_EXCEPTION(InterruptException, INTERRUPT)
CREEKDB_DEFINE_EXCEPTION(TimeoutException, TIMEOUT)
CREEKDB_DEFINE_EXCEPTION(NotImplementedException, NOT_IMPLEMENTED)
CREEKDB_DEFINE_EXCEPTION(InternalException, INTERNAL)

#undef CREEKDB_DEFINE_EXCEPTION

} // namespace creekdb
