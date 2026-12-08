#pragma once

// libcurl's global state is initialised once per process: curl_easy_init() from two threads before
// any curl_global_init() races. Every extension that uses libcurl calls this before curl_easy_init().
#include <curl/curl.h>

#include <mutex>

namespace creekdb::extension {

inline void ensureCurlInitialized() {
    static std::once_flag once;
    std::call_once(once, [] { curl_global_init(CURL_GLOBAL_DEFAULT); });
}

} // namespace creekdb::extension
