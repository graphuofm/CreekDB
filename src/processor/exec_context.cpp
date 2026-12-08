#include "processor/exec_context.h"

#include "common/issue_ledger.h"
#include "expression/function_registry.h"
#include "extension/attach.h"
#include "creekdb/exception.h"
#include "storage/temporal_timezone.h"

namespace creekdb::processor {

void ExecContext::setTimeout(uint64_t timeoutMs) {
    if (timeoutMs == 0) {
        deadline_.reset();
    } else {
        deadline_ = std::chrono::steady_clock::now() + std::chrono::milliseconds(timeoutMs);
    }
}

void ExecContext::checkInterrupt() const {
    if (interrupt_->interrupted.load(std::memory_order_relaxed)) {
        throw InterruptException("Query was interrupted.");
    }
    if (deadline_ && std::chrono::steady_clock::now() > *deadline_) {
        throw TimeoutException("Query exceeded the timeout.");
    }
}

namespace {
thread_local const StatementControl* statement = nullptr;
} // namespace

bool StatementControl::stop() const {
    return (interrupt && interrupt->interrupted.load(std::memory_order_relaxed)) ||
           (deadline && std::chrono::steady_clock::now() > *deadline);
}

void StatementControl::check() const {
    if (interrupt && interrupt->interrupted.load(std::memory_order_relaxed)) {
        throw InterruptException("Query was interrupted.");
    }
    if (deadline && std::chrono::steady_clock::now() > *deadline) {
        throw TimeoutException("Query exceeded the timeout.");
    }
}

const StatementControl* currentStatement() {
    return statement;
}

void checkStatement() {
    if (statement) {
        statement->check();
    }
}

StatementScope::StatementScope(StatementControl control) : control_(std::move(control)), previous_(statement) {
    statement = &control_;
}

StatementScope::~StatementScope() {
    statement = previous_;
}

StatementThreadContext StatementThreadContext::capture() {
    StatementThreadContext c;
    c.timeZone = storage::sessionTimeZone();
    c.functionScope = FunctionScope::current();
    c.useTarget = extension::UseScope::current();
    if (const auto* s = currentStatement()) {
        c.statement = *s;
    }
    auto ledger = ledger::currentQueryContext();
    c.ledgerQuery = std::move(ledger.query);
    c.ledgerParameters = std::move(ledger.parameters);
    c.ledgerData = std::move(ledger.data);
    return c;
}

struct StatementThreadScope::Scopes {
    explicit Scopes(const StatementThreadContext& c)
        : zone(c.timeZone), functions(c.functionScope), use(c.useTarget),
          ledger(ledger::QueryContext{c.ledgerQuery, c.ledgerParameters, c.ledgerData}) {
        if (c.statement) {
            statement.emplace(*c.statement);
        }
    }
    storage::SessionTimeZoneScope zone;
    FunctionScope functions;
    extension::UseScope use;
    ledger::QueryScope ledger;
    std::optional<StatementScope> statement;
};

StatementThreadScope::StatementThreadScope(const StatementThreadContext& context)
    : scopes_(std::make_unique<Scopes>(context)) {}

StatementThreadScope::~StatementThreadScope() = default;

} // namespace creekdb::processor
