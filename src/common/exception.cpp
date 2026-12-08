#include "creekdb/exception.h"

namespace creekdb {

const char* errorKindName(ErrorKind kind) {
    switch (kind) {
    case ErrorKind::PARSER: return "Parser";
    case ErrorKind::BINDER: return "Binder";
    case ErrorKind::CATALOG: return "Catalog";
    case ErrorKind::PLANNER: return "Planner";
    case ErrorKind::RUNTIME: return "Runtime";
    case ErrorKind::CONVERSION: return "Conversion";
    case ErrorKind::NUMERIC_OVERFLOW: return "Overflow";
    case ErrorKind::COPY: return "Copy";
    case ErrorKind::STORAGE: return "Storage";
    case ErrorKind::TRANSACTION: return "Transaction";
    case ErrorKind::INTERRUPT: return "Interrupt";
    case ErrorKind::TIMEOUT: return "Timeout";
    case ErrorKind::NOT_IMPLEMENTED: return "Not implemented";
    case ErrorKind::INTERNAL: return "Internal";
    }
    return "Unknown";
}

} // namespace creekdb
