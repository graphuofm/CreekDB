#!/usr/bin/env bash
# Builds a package from a build tree, installs it into a private root and runs the installed creekdb on the
# GPU with the conda envs hidden and an empty environment, so that only what is in the package and the
# system can be found.   test_packages.sh <deb|rpm> <build dir>
# Exit status 77 (ctest: skipped) unless CREEKDB_TEST_PACKAGES=1 and the tools are there. Packages stay in
# <build dir>/packages; the rest is removed afterwards. Not run: docker, or an install on a real
# RPM-based system.
#
# With CREEKDB_TEST_ROOTFS=<ubuntu-base tarball> the deb also goes through the steps of the Dockerfile with
# no docker: a clean Ubuntu root in a user namespace, dpkg -i there, the driver files that the NVIDIA
# Container Toolkit would mount, and creekdb running on the GPU inside it.
set -euo pipefail
FORMAT=$1
BUILD=$(cd "$2" && pwd)
HERE=$(cd "$(dirname "$0")" && pwd)
ROOT=$(cd "$HERE/../../.." && pwd)
BIND_ENV=${CREEKDB_BIND_ENV:-${CREEKDB_CONDA_ROOT:-$HOME/miniforge3}/envs/creekdb-bind}

skip() {
    echo "SKIP packaging.$FORMAT: $1"
    exit 77
}

[ "${CREEKDB_TEST_PACKAGES:-0}" = 1 ] || skip "set CREEKDB_TEST_PACKAGES=1 (needs 15 GB of disk)"
[ -x "$BUILD/tools/shell/creekdb" ] || skip "the shell is not built"
[ -x "$BIND_ENV/bin/patchelf" ] || command -v patchelf >/dev/null || skip "no patchelf"
unshare -Urm true 2>/dev/null || skip "user namespaces are not available"
case "$FORMAT" in
deb) command -v dpkg-deb >/dev/null || skip "no dpkg-deb" ;;
rpm) [ -x "$BIND_ENV/bin/rpmbuild" ] || command -v rpmbuild >/dev/null || skip "no rpmbuild" ;;
*) echo "unknown format $FORMAT" >&2; exit 2 ;;
esac

OUT=$BUILD/packages
mkdir -p "$OUT"
WORK=$(mktemp -d "$OUT/work.XXXXXX")
trap 'chmod -R u+w "$WORK" 2>/dev/null; rm -rf "$WORK"' EXIT
STAGE=$WORK/stage
INSTALL=$WORK/root
mkdir -p "$INSTALL"

"$HERE/stage.sh" "$BUILD" "$STAGE"

# No file may still refer to this machine.
for f in "$STAGE"/opt/creekdb/bin/creekdb "$STAGE"/opt/creekdb/lib/*; do
    if readelf -d "$f" | grep -E 'R(UN)?PATH' | grep -qE '/home|/opt|miniforge'; then
        echo "$f has an absolute search path:" >&2
        readelf -d "$f" | grep -E 'R(UN)?PATH' >&2
        exit 1
    fi
done

case "$FORMAT" in
deb)
    PACKAGE=$("$HERE/build_deb.sh" "$STAGE" "$OUT")
    ls -la "$PACKAGE"
    dpkg-deb -I "$PACKAGE" | grep -E '^ (Package|Version|Depends|Architecture)'
    rm -rf "$STAGE"
    # dpkg itself, on a private root; no maintainer scripts run, there are none.
    mkdir -p "$INSTALL/var/lib/dpkg/updates" "$INSTALL/var/lib/dpkg/info" "$INSTALL/var/log"
    : >"$INSTALL/var/lib/dpkg/status"
    dpkg --force-not-root --force-depends --root="$INSTALL" --log=/dev/null -i "$PACKAGE" 2>&1 | tail -2
    dpkg --force-not-root --root="$INSTALL" -s creekdb | grep -E '^(Status|Version)'
    ;;
rpm)
    PACKAGE=$("$HERE/build_rpm.sh" "$STAGE" "$OUT")
    ls -la "$PACKAGE"
    RPM=$(command -v rpm || echo "$BIND_ENV/bin/rpm")
    "$RPM" -qp --qf '%{NAME} %{VERSION}-%{RELEASE} %{ARCH}\n' "$PACKAGE"
    "$RPM" -qp --requires "$PACKAGE" | grep -v '^rpmlib' || true
    rm -rf "$STAGE"
    # rpm chroots into --root, hence the namespace. --nodeps: a private root has no glibc package.
    # --nosignature: the package is not signed, and rpm 6 refuses that by default.
    unshare -Ur "$RPM" --root="$INSTALL" --dbpath=/var/lib/rpm --nodeps --ignorearch --nosignature -i "$PACKAGE"
    unshare -Ur "$RPM" --root="$INSTALL" --dbpath=/var/lib/rpm -q creekdb
    ;;
esac
test -x "$INSTALL/usr/bin/creekdb"
test -f "$INSTALL/opt/creekdb/include/creekdb/creekdb_c.h"

# A C program against the installed header and library, compiled now and run below.
cat >"$WORK/client.c" <<'PROGRAM'
#include <stdio.h>
#include "creekdb/creekdb_c.h"
int main(void) {
    creekdb_system_config config = creekdb_default_system_config();
    creekdb_database* db = NULL;
    creekdb_connection* conn = NULL;
    creekdb_query_result* result = NULL;
    char* text;
    config.gpu_memory_limit = (uint64_t)1 << 30;
    if (creekdb_database_open(":memory:", &config, &db, NULL) != CREEKDB_SUCCESS) return 1;
    if (creekdb_connection_open(db, &conn) != CREEKDB_SUCCESS) return 2;
    if (creekdb_connection_query(conn, "UNWIND [1, 2, 3] AS x RETURN sum(x * x)", &result) != CREEKDB_SUCCESS) return 3;
    text = creekdb_query_result_to_string(result);
    printf("client: %s\n", text);
    creekdb_free(text);
    creekdb_query_result_destroy(result);
    creekdb_connection_close(conn);
    creekdb_database_close(db);
    return 0;
}
PROGRAM
gcc -std=c99 -I"$INSTALL/opt/creekdb/include" "$WORK/client.c" -L"$INSTALL/opt/creekdb/lib" -lcreekdb \
    -Wl,--allow-shlib-undefined -Wl,-rpath,"$INSTALL/opt/creekdb/lib" -o "$WORK/client"

# The statements of the smoke test, on a new database: load, query, reopen read-only. CALL makes the
# engine compile its expression kernel with NVRTC, which reads a library that ldd does not list.
smoke_commands() { # <creekdb> <work dir inside the root> <person.csv>
    cat <<SMOKE
"$1" --version
"$1" --gpu-memory 1GiB -m csv "$2/db" -c "CREATE NODE TABLE Person(id INT64 PRIMARY KEY, name STRING, age INT32, score DOUBLE, born DATE)" \\
    -c "COPY Person FROM '$3' (HEADER=true)" \\
    -c "MATCH (p:Person) WHERE p.age > 30 RETURN p.name, p.age + 1, p.born ORDER BY p.id" | tee "$2/out.csv"
"$1" --gpu-memory 1GiB -m csv --read-only "$2/db" -c "MATCH (p:Person) RETURN count(*), sum(p.age)" | tee -a "$2/out.csv"
LD_DEBUG=files LD_DEBUG_OUTPUT="$2/lddebug" "$1" --gpu-memory 1GiB -m csv --read-only "$2/db" -c "CALL gpu_jit_threshold=0" \\
    -c "MATCH (p:Person) RETURN (p.age + 1) * (p.age + 2) - p.id AS v ORDER BY v" | tee -a "$2/out.csv"
SMOKE
}

check_smoke() { # <work dir>
    local expected
    for expected in 'Ada,37,1990-12-10' 'Cid,42,1984-07-04' '4,136' '928' '1803'; do
        grep -q "$expected" "$1/out.csv" || { echo "$expected is not in the output" >&2; exit 1; }
    done
    # NVRTC ran with the bundled builtins. $ORIGIN keeps the bin/.. of the path the loader came through.
    grep -qhE 'opt/creekdb/(bin/\.\./)?lib/libnvrtc-builtins' "$1"/lddebug.* ||
        { echo "the bundled libnvrtc-builtins was not loaded" >&2; exit 1; }
}

# Hide the conda envs; empty environment.
{
    echo 'set -eu'
    echo "mount --bind '$WORK/empty' '${CREEKDB_CONDA_ROOT:-$HOME/miniforge3}'"
    echo "test ! -e '${CREEKDB_CONDA_ROOT:-$HOME/miniforge3}/envs'"
    smoke_commands "$INSTALL/usr/bin/creekdb" "$WORK" "$ROOT/tools/bindings/testdata/person.csv"
    echo "'$WORK/client'"
} >"$WORK/smoke.sh"
mkdir -p "$WORK/empty"
unshare -Urm env -i PATH=/usr/bin:/bin HOME="$WORK" bash "$WORK/smoke.sh" | tee "$WORK/log"
check_smoke "$WORK"
grep -q 'client: 14' "$WORK/log"

if [ "$FORMAT" = deb ] && [ -n "${CREEKDB_TEST_ROOTFS:-}" ]; then
    chmod -R u+w "$INSTALL"
    rm -rf "$INSTALL" # disk
    R=$WORK/rootfs
    mkdir -p "$R"
    tar -xzf "$CREEKDB_TEST_ROOTFS" -C "$R" --no-same-owner --exclude='./dev/*'
    ln "$PACKAGE" "$R/tmp/creekdb.deb"
    cp "$ROOT/tools/bindings/testdata/person.csv" "$R/tmp/person.csv"
    # What the NVIDIA Container Toolkit puts in a container.
    for lib in libcuda.so.1 libnvidia-ptxjitcompiler.so.1 libnvidia-nvvm.so.4 libnvidia-ml.so.1; do
        [ -e "/lib/x86_64-linux-gnu/$lib" ] && cp -L "/lib/x86_64-linux-gnu/$lib" "$R/usr/lib/x86_64-linux-gnu/$lib"
    done
    { smoke_commands /usr/bin/creekdb /tmp/run /tmp/person.csv; } >"$R/tmp/smoke.sh"
    cat >"$WORK/rootfs.sh" <<ROOTFS
set -eu
for d in dev proc sys; do
    mount --rbind "/\$d" "$R/\$d"
done
grep PRETTY_NAME "$R/etc/os-release"
chroot "$R" dpkg -i /tmp/creekdb.deb 2>&1 | tail -1
chroot "$R" sh -c 'mkdir -p /tmp/run && exec bash -eu /tmp/smoke.sh'
ROOTFS
    unshare -Urm env -i PATH=/usr/sbin:/usr/bin:/sbin:/bin HOME=/root bash "$WORK/rootfs.sh"
    check_smoke "$R/tmp/run"
    echo "the deb works in a clean Ubuntu root"
fi

echo "packaging.$FORMAT passed: $PACKAGE"
