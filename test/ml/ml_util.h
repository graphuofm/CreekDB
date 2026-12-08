#pragma once

// Shared fixture of the ml module's end-to-end tests: an in-memory database capped at 1 GiB of
// device memory, queried through creekdb::Connection.

#include <cmath>
#include <map>
#include <memory>
#include <sstream>
#include <string>
#include <vector>

#include <gtest/gtest.h>

#include "creekdb/creekdb.h"

namespace creekdb::mltest {

class MlE2E : public ::testing::Test {
protected:
    void SetUp() override {
        SystemConfig config;
        config.gpuMemoryLimit = uint64_t{1} << 30;
        db_ = std::make_unique<Database>(":memory:", config);
        conn_ = std::make_unique<Connection>(db_.get());
    }

    // Runs every statement; the last result.
    std::unique_ptr<QueryResult> query(const std::string& text) {
        auto r = conn_->query(text);
        for (QueryResult* x = r.get(); x; x = x->getNextResult()) {
            EXPECT_TRUE(x->isSuccess()) << text << "\n" << x->getErrorMessage();
        }
        return r;
    }
    static QueryResult* last(QueryResult* r) {
        while (r && r->getNextResult()) r = r->getNextResult();
        return r;
    }
    // Rows of the last result as printed values.
    std::vector<std::vector<std::string>> rows(const std::string& text) {
        auto r = query(text);
        auto* x = last(r.get());
        std::vector<std::vector<std::string>> out;
        if (!x || !x->isSuccess()) return {{"ERROR", x ? x->getErrorMessage() : "no result"}};
        for (uint64_t i = 0; i < x->getNumRows(); i++) {
            std::vector<std::string> row;
            for (uint64_t c = 0; c < x->getNumColumns(); c++) row.push_back(x->getValue(i, c).toString());
            out.push_back(row);
        }
        return out;
    }
    std::vector<std::vector<Value>> values(const std::string& text, const std::map<std::string, Value>& params = {}) {
        std::unique_ptr<QueryResult> r;
        if (params.empty()) {
            r = query(text);
        } else {
            auto p = conn_->prepare(text);
            EXPECT_TRUE(p->isSuccess()) << text << "\n" << p->getErrorMessage();
            Parameters ps(params.begin(), params.end());
            r = conn_->execute(p.get(), ps);
            EXPECT_TRUE(r->isSuccess()) << text << "\n" << r->getErrorMessage();
        }
        auto* x = last(r.get());
        std::vector<std::vector<Value>> out;
        if (!x || !x->isSuccess()) return out;
        for (uint64_t i = 0; i < x->getNumRows(); i++) {
            std::vector<Value> row;
            for (uint64_t c = 0; c < x->getNumColumns(); c++) row.push_back(x->getValue(i, c));
            out.push_back(row);
        }
        return out;
    }
    void run(const std::string& text) { query(text); }
    std::string error(const std::string& text) {
        auto r = conn_->query(text);
        for (QueryResult* x = r.get(); x; x = x->getNextResult()) {
            if (!x->isSuccess()) return x->getErrorMessage();
        }
        return "";
    }

    std::unique_ptr<Database> db_;
    std::unique_ptr<Connection> conn_;
};

inline int64_t asInt(const Value& v) {
    switch (v.type().id()) {
    case TypeID::INT32: return v.get<int32_t>();
    case TypeID::INT64: case TypeID::INTERNAL_ID: return v.get<int64_t>();
    case TypeID::UINT64: return static_cast<int64_t>(v.get<uint64_t>());
    default: return std::stoll(v.toString());
    }
}

inline double asDouble(const Value& v) {
    switch (v.type().id()) {
    case TypeID::FLOAT: return v.get<float>();
    case TypeID::DOUBLE: return v.get<double>();
    default: return static_cast<double>(asInt(v));
    }
}

inline std::vector<double> asDoubles(const Value& v) {
    std::vector<double> out;
    for (const auto& c : v.children()) out.push_back(asDouble(c));
    return out;
}

} // namespace creekdb::mltest
