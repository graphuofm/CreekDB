// AP-26: a client program of the C++ and C APIs, run by api_nogpu_test on a machine without a usable GPU.
// It prints what each API says when opening a database, and must not get further.
#include <cstdio>
#include <exception>

#include "creekdb/creekdb.h"
#include "creekdb/creekdb_c.h"

int main() {
    std::printf("loaded %s\n", creekdb::libraryVersion());
    int opened = 0;
    try {
        creekdb::Database database(":memory:");
        opened++;
        std::printf("C++ opened a database\n");
    } catch (const creekdb::Exception& e) {
        std::printf("C++: %s\n", e.what());
    } catch (const std::exception& e) {
        std::printf("C++ (not a creekdb exception): %s\n", e.what());
        return 3;
    }
    creekdb_database* database = nullptr;
    char* message = nullptr;
    if (creekdb_database_open(nullptr, nullptr, &database, &message) == CREEKDB_SUCCESS) {
        opened++;
        std::printf("C opened a database\n");
        creekdb_database_close(database);
    } else {
        std::printf("C: %s\n", message);
        creekdb_free(message);
    }
    return opened;
}
