#pragma once

// Statement text as it may be recorded (QUERY_HISTORY, the slow-query log, the issue ledger, the
// Info / Debug logs, EXPLAIN): the values of password-like keys (password=, sslpassword=, *secret*,
// *token*, *api_key*) and the password of a URL's userinfo are replaced by ***. One helper, so every
// place that keeps a statement redacts the same way.
#include <string>

namespace creekdb {

std::string redactSecrets(const std::string& text);

} // namespace creekdb
