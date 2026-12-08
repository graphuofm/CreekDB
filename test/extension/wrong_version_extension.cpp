// An "extension" built for another version: LOAD must refuse it.
extern "C" __attribute__((visibility("default"))) const char* creekdb_extension_version() {
    return "0.0.0-other";
}
extern "C" __attribute__((visibility("default"))) void creekdb_extension_init(void*) {}
