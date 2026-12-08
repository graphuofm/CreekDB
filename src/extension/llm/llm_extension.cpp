// The llm extension (guide/09 XT-50): CREATE_EMBEDDING(text, provider, model [, dimensions]
// [, region or endpoint]) -> FLOAT[]. Built in, loaded with LOAD llm. The texts are copied to the
// host, each distinct text is sent once to the provider (network calls stay on the host; recorded
// in the issue ledger; openai and voyageai get batches of texts per request, RG-02), and the
// embeddings go back to the GPU as one LIST(FLOAT) column, ready for a vector index. Provider
// 'local', model 'hash' (RG-02) embeds on the GPU without a network or a model: ml/text.h.
#include <chrono>
#include <map>
#include <optional>
#include <string>
#include <vector>

#include "common/issue_ledger.h"
#include "expression/evaluator.h"
#include "expression/function_registry.h"
#include "extension/extension.h"
#include "extension/host_columns.h"
#include "extension/llm/embedding.h"
#include "creekdb/exception.h"
#include "ml/text.h"
#include "processor/exec_context.h"

namespace {

using namespace creekdb;

std::string constantString(const Operand& o, const char* what) {
    if (!o.isConstant()) {
        throw RuntimeException(std::string("CREATE_EMBEDDING: the ") + what + " must be a constant.");
    }
    if (o.value().isNull()) {
        throw RuntimeException(std::string("CREATE_EMBEDDING: the ") + what + " is NULL.");
    }
    return o.value().str();
}

std::unique_ptr<cudf::column> createEmbedding(std::vector<Operand>& args, const ExecContext& ec) {
    llm::EmbeddingOptions options;
    options.provider = llm::canonicalProvider(constantString(args[1], "provider"));
    options.model = constantString(args[2], "model");
    for (size_t i = 3; i < args.size(); ++i) {
        if (args[i].type().id() == TypeID::STRING) {
            options.option = constantString(args[i], "region / endpoint");
        } else {
            if (!args[i].isConstant() || args[i].value().isNull()) {
                throw RuntimeException("CREATE_EMBEDDING: the dimensions must be a constant.");
            }
            options.dimensions = args[i].value().get<int64_t>();
        }
    }
    llm::validate(options);
    // The statement's interrupt flag and timeout reach into the requests (review 3, B-H2): through the
    // execution, or, for a call with constant arguments evaluated while the statement is bound, through
    // the statement the connection announced on this thread.
    if (auto* execution = static_cast<processor::ExecContext*>(ec.eval.execution)) {
        options.control.deadline = execution->deadline();
        options.control.stop = [state = execution->sharedInterruptState(), deadline = execution->deadline()] {
            return state->interrupted.load(std::memory_order_relaxed) ||
                   (deadline && std::chrono::steady_clock::now() > *deadline);
        };
        options.control.check = [execution] { execution->checkInterrupt(); };
    } else if (const auto* statement = processor::currentStatement()) {
        options.control.deadline = statement->deadline;
        options.control.stop = [control = *statement] { return control.stop(); };
        options.control.check = [control = *statement] { control.check(); };
    }
    if (options.provider == "local") {
        // RG-02: the local model runs on the GPU, the texts never leave it.
        return ml::hashEmbedding(args[0].materialize(ec.numRows), options.dimensions.value_or(256));
    }
    const auto texts = extension::stringsToHost(args[0].materialize(ec.numRows));
    // Each distinct text once; providers that take several texts per request get them in batches (RG-02).
    std::map<std::string, std::vector<float>> cache;
    std::vector<std::string> distinct;
    for (const auto& t : texts) {
        if (t && cache.emplace(*t, std::vector<float>{}).second) {
            distinct.push_back(*t);
        }
    }
    auto embeddings = llm::embedMany(options, distinct);
    // One statement, one model: every embedding has the length of the first. A vector index would
    // drop the rows of another length without a word (vector_index.h).
    for (size_t i = 0; i < embeddings.size(); ++i) {
        if (embeddings[i].empty() || embeddings[i].size() != embeddings[0].size()) {
            throw RuntimeException("CREATE_EMBEDDING: " + options.provider + " answered an embedding of " +
                                   std::to_string(embeddings[i].size()) + " values for text " + std::to_string(i + 1) +
                                   " of " + std::to_string(embeddings.size()) + ", and one of " +
                                   std::to_string(embeddings[0].size()) + " for the first.");
        }
    }
    for (size_t i = 0; i < distinct.size(); ++i) {
        cache[distinct[i]] = std::move(embeddings[i]);
    }
    std::vector<std::optional<std::vector<float>>> rows(texts.size());
    for (size_t i = 0; i < texts.size(); ++i) {
        if (texts[i]) {
            rows[i] = cache[*texts[i]];
        }
    }
    ledger::cpuFallback("CREATE_EMBEDDING (src/extension/llm/llm_extension.cpp)",
                        "embeddings come from network calls made on the host (guide/09 XT-50)",
                        {{"rows", std::to_string(texts.size())}, {"texts", std::to_string(cache.size())},
                         {"provider", options.provider}});
    return extension::floatListsFromHost(rows);
}

void addCreateEmbedding(FunctionRegistry& registry, std::vector<TypeID> params) {
    ScalarFunction f;
    f.name = "CREATE_EMBEDDING";
    f.params = params;
    f.result = TypeID::ANY;
    f.flags = FN_MAY_THROW | FN_SIDE_EFFECTS; // network calls
    f.bind = [params](const std::vector<ExprPtr>&) {
        std::vector<LogicalType> types;
        for (auto p : params) {
            types.emplace_back(p);
        }
        return BindResult{types, LogicalType::list(LogicalType(TypeID::FLOAT)), nullptr};
    };
    f.exec = createEmbedding;
    registry.addScalar(std::move(f));
}

} // namespace

// The plug-in libcreekdb_llm.so: libcreekdb registers the name and opens this on LOAD (plugin_extensions.cpp).
CREEKDB_EXTENSION_ENTRY {
    using T = creekdb::TypeID;
    auto& r = context.functions();
    addCreateEmbedding(r, {T::STRING, T::STRING, T::STRING});
    addCreateEmbedding(r, {T::STRING, T::STRING, T::STRING, T::INT64});
    addCreateEmbedding(r, {T::STRING, T::STRING, T::STRING, T::STRING});
    addCreateEmbedding(r, {T::STRING, T::STRING, T::STRING, T::INT64, T::STRING});
}
