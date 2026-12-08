#ifndef CREEKDB_VERSION_H
#define CREEKDB_VERSION_H

/* Version of the library, the shell, the C API and the Python module. This is the only place the
 * version is written: CMake reads it from here. Plain C, so C programs can include it. */
#define CREEKDB_VERSION_MAJOR 0
#define CREEKDB_VERSION_MINOR 1
#define CREEKDB_VERSION_PATCH 0
#define CREEKDB_VERSION "0.1.0"

/* For #if: CREEKDB_VERSION_NUMBER >= CREEKDB_MAKE_VERSION(0, 2, 0) */
#define CREEKDB_MAKE_VERSION(major, minor, patch) ((major) * 1000000 + (minor) * 1000 + (patch))
#define CREEKDB_VERSION_NUMBER CREEKDB_MAKE_VERSION(CREEKDB_VERSION_MAJOR, CREEKDB_VERSION_MINOR, CREEKDB_VERSION_PATCH)

/* The storage format this build writes, and the oldest one it opens. A database of an older format
 * in that range is upgraded when it is opened for writing, and read as it is when opened read-only;
 * see src/storage/db_header.h. */
#define CREEKDB_STORAGE_VERSION 5
#define CREEKDB_MIN_STORAGE_VERSION 1

#endif
