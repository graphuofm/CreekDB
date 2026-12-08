# Version policy

This is the working policy. It can still change before 1.0.

**Version numbers.** Semantic versioning, `MAJOR.MINOR.PATCH`, written once in `include/creekdb/version.h`. CreekDB stays at 0.x
for now; there is no date for 1.0.

| Change | 0.x (now) | From 1.0 |
|---|---|---|
| Fixes, including fixes of wrong results | PATCH | PATCH |
| New features, nothing breaks | MINOR | MINOR |
| Anything breaks (API, ABI, Cypher behavior) | MINOR | MAJOR |

A bug fix is PATCH and is named in the changelog, even when someone may depend on the wrong answer. Cypher behavior follows
the same rules as the API.

**C API.** The interface with the ABI promise. From 1.0, a program built against 1.x runs on any later 1.y without
rebuilding: functions are not removed or changed, enum numbers do not change, structs passed by pointer only grow at the
end. The soname is `libcreekdb.so.1`. Before 1.0 the same rules hold within a minor version (`libcreekdb.so.0.1`).

**C++ API.** Source compatibility only: programs recompile for each minor version, and keep compiling within a major. No
ABI promise, because the headers expose `cudf::table` and the standard library, so the ABI moves with the RAPIDS release.

**Storage format.** Each release opens every format of its own major version and of the major version before it. Before
1.0, only formats back to the last minor version; databases older than that go through `EXPORT DATABASE` and
`IMPORT DATABASE`. A format newer than the build is refused, and nothing promises that an older build reads a newer format.

**Upgrading a database.** Only on request. A database of an older format that this build can read:

- opens read-only as it is, with nothing changed on disk;
- fails to open for writing, with an error that names the option;
- is upgraded in place when opened for writing with the option: `SystemConfig::upgradeStorage`, `upgrade_storage` in C and
  Python, `creekdb --upgrade-storage`. This cannot be undone: older versions of CreekDB cannot open it afterwards, so back it up
  first if that matters.

**Extensions.** A binary extension must match the library's exact version.

**Dependencies.** Each minor version names one RAPIDS release and a CUDA major version, in the changelog. Changing them
is not a breaking change in itself for users of the C API; it is for users of the C++ API.

**Deprecation.** From 1.0, a function goes away only in a major version, after a minor version that marks it deprecated
in the changelog and the header.

**Changelog.** [`CHANGELOG.md`](../CHANGELOG.md): what changed for users, per release, naming storage format and ABI when they
change.

## How this is checked

- `CREEKDB_VERSION*` in `creekdb/version.h`, `creekdb::libraryVersion()`, `creekdb_get_version()`, `creekdb --version`. CMake reads the
  version from the header. `find_package(creekdb 0.1)` accepts the same minor version before 1.0, the same major after. The
  soname and the package rule switch by themselves at 1.0.
- `CREEKDB_STORAGE_VERSION` and `CREEKDB_MIN_STORAGE_VERSION`; the upgrade steps in `src/storage/db_header.cpp`; databases of
  formats 1 to 4 frozen in `test/compat/storage_v1` to `storage_v4`, which the `ApiCompat.*` tests open read-only, refuse to
  write to without the option, and upgrade with it. `CALL FILE_INFO()` says which format a database has and which library
  versions created and last wrote it.
- `test/c_api/abi_symbols.txt`: `c_api.abi_symbols` fails when a C function disappears, and `CApiTest.AbiOfStructsAndEnums`
  when a struct or enum changes.
- `CHANGELOG.md` is checked against the version header by `ApiCompat.ChangelogKnowsTheCurrentVersions`.
