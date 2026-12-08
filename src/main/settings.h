#pragma once

#include <atomic>
#include <map>
#include <memory>
#include <mutex>
#include <optional>
#include <string>
#include <vector>

#include "creekdb/value.h"

namespace creekdb::main {

// Connection settings (guide/07 §6, CFG rows), set with `CALL name = value` and read with
// CURRENT_SETTING('name'). Names are case-insensitive.
struct SettingDefinition {
    std::string name;
    LogicalType type; // BOOL, INT64, DOUBLE or STRING
    Value defaultValue;
    std::string description;
};

// Settings that act on the database or the process, not on one session (the file I/O pool, the segment
// cache, the checkpoint policy, the CPU write path, logging, admission). Their value is kept once per
// database: every connection reads the same one, so CURRENT_SETTING tells what is in force, and a
// connection of a ConnectionPool cannot change them (G-3, G-17 of the 2026-11-17 review).
bool isDatabaseSetting(const std::string& name);

const std::vector<SettingDefinition>& settingDefinitions();
const SettingDefinition* findSetting(const std::string& name);

class Settings;

// The database's values of the database settings, shared by its connections. Thread-safe.
class DatabaseSettings {
public:
    DatabaseSettings();

private:
    friend class Settings;
    mutable std::mutex mutex_;
    std::map<std::string, Value> values_; // by lower-case name
    std::atomic<uint64_t> version_{0};
};

class Settings {
public:
    // `database`: where the database settings live; without it they are kept here like the others.
    explicit Settings(std::shared_ptr<DatabaseSettings> database = nullptr);
    // Converts value to the setting's type; throws BinderException for unknown settings and
    // values that do not convert or are out of range.
    void set(const std::string& name, const Value& value);
    Value get(const std::string& name) const;
    // The value as CURRENT_SETTING prints it.
    std::string toString(const std::string& name) const;

    bool getBool(const std::string& name) const { return get(name).get<uint8_t>() != 0; }
    int64_t getInt(const std::string& name) const { return get(name).get<int64_t>(); }
    std::string getString(const std::string& name) const { return get(name).str(); }
    // Counts changes: what is derived from the settings is computed again only when it moved.
    uint64_t version() const { return version_ + (database_ ? database_->version_.load() : 0); }

private:
    std::map<std::string, Value> values_; // by lower-case name
    uint64_t version_ = 0;
    std::shared_ptr<DatabaseSettings> database_;
};

} // namespace creekdb::main
