#pragma once

#include <memory>
#include <string>

#include "creekdb/creekdb.h"
#include "main/batch_scheduler.h"
#include "main/settings.h"
#include "processor/table_function.h"
#include "storage/storage_manager.h"

namespace creekdb::main {

class DatabaseImpl {
public:
    DatabaseImpl(std::string path, SystemConfig config);
    ~DatabaseImpl();

    const std::string& path() const { return path_; }
    const SystemConfig& config() const { return config_; }
    bool inMemory() const { return path_.empty() || path_ == ":memory:"; }
    storage::StorageManager& storage() { return *storage_; }
    BatchScheduler& batchScheduler() { return scheduler_; }
    // Modules' per-database state (table functions see it as TableFunctionContext::database).
    processor::DatabaseState& moduleState() { return moduleState_; }
    // The database settings (main/settings.h), one value for all connections.
    const std::shared_ptr<DatabaseSettings>& settings() const { return settings_; }

private:
    std::string path_;
    SystemConfig config_;
    std::unique_ptr<storage::StorageManager> storage_;
    BatchScheduler scheduler_;
    processor::DatabaseState moduleState_;
    std::shared_ptr<DatabaseSettings> settings_ = std::make_shared<DatabaseSettings>();
};

} // namespace creekdb::main
