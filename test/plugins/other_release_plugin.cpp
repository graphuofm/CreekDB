// light: stands in for a plug-in of another creekdb release (plugin_loader_test). Built twice: as
// libcreekdb_cugraph.so (the plug-in ABI of plugin_api.h) and as libcreekdb_duckdb.so (the extension entry).
#include "plugins/plugin_api.h"

#define OTHER_RELEASE "0.0.0-other"

#ifdef CREEKDB_OTHER_CUGRAPH
extern "C" __attribute__((visibility("default"))) const void* creekdb_cugraph_plugin(void) {
    static creekdb_cugraph_api table = [] {
        creekdb_cugraph_api t{};
        t.abi = CREEKDB_PLUGIN_ABI;
        t.version = OTHER_RELEASE;
        return t;
    }();
    return &table;
}
#else
extern "C" __attribute__((visibility("default"))) const char* creekdb_extension_version(void) {
    return OTHER_RELEASE;
}
extern "C" __attribute__((visibility("default"))) void creekdb_extension_init(void*) {}
#endif
