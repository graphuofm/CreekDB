#!/usr/bin/env bash
# Builds one language binding against the libcreekdb of a build tree and runs its driver test on the
# GPU. Called by ctest (tools/bindings/CMakeLists.txt); nothing here is part of the normal build.
#   tools/bindings/run_driver_test.sh <node|java|rust|go|swift> <build dir>
# Exit status 77 (ctest: skipped) when the toolchain is absent. Toolchains come from the conda env
# creekdb-bind, or the one CREEKDB_BIND_ENV names. Output stays under <build dir>/bindings/<language>.
set -euo pipefail
LANGUAGE=$1
BUILD=$(cd "$2" && pwd)
HERE=$(cd "$(dirname "$0")" && pwd)
ROOT=$(cd "$HERE/../.." && pwd)
BIND_ENV=${CREEKDB_BIND_ENV:-${CREEKDB_CONDA_ROOT:-$HOME/miniforge3}/envs/creekdb-bind}

skip() {
    echo "SKIP bindings.$LANGUAGE: $1"
    exit 77
}

[ -f "$BUILD/libcreekdb.so" ] || skip "$BUILD/libcreekdb.so is not built"
export CREEKDB_INCLUDE_DIR=$ROOT/include CREEKDB_LIB_DIR=$BUILD CREEKDB_TEST_DATA=$HERE/testdata
WORK=$BUILD/bindings/$LANGUAGE
mkdir -p "$WORK"
CREEKDB_TEST_DIR=$(mktemp -d "$WORK/test.XXXXXX")
export CREEKDB_TEST_DIR
trap 'rm -rf "$CREEKDB_TEST_DIR"' EXIT

case "$LANGUAGE" in
node)
    [ -x "$BIND_ENV/bin/node" ] || skip "node is not in $BIND_ENV"
    export PATH=$BIND_ENV/bin:$PATH
    # node-gyp writes next to binding.gyp: build a copy, not the source tree.
    rm -rf "$WORK/pkg"
    mkdir -p "$WORK/pkg"
    cp -r "$HERE/node/." "$WORK/pkg/"
    (cd "$WORK/pkg" &&
        CXX=${CXX:-g++} CC=${CC:-gcc} HOME=$WORK/home npm_config_cache=$WORK/npm-cache \
            node "$BIND_ENV/lib/node_modules/npm/node_modules/node-gyp/bin/node-gyp.js" \
            rebuild --nodedir="$BIND_ENV" --silent)
    node "$WORK/pkg/test/driver_test.js"
    ;;
java)
    [ -x "$BIND_ENV/bin/javac" ] || skip "javac is not in $BIND_ENV"
    export PATH=$BIND_ENV/bin:$PATH
    export JAVA_HOME=$BIND_ENV/lib/jvm
    "$HERE/java/build.sh" "$WORK/out"
    java -Djava.library.path="$WORK/out" -cp "$WORK/out/classes:$WORK/out/test-classes" \
        -Xcheck:jni org.creekdb.DriverTest
    ;;
rust)
    export PATH=$HOME/.cargo/bin:$PATH
    command -v cargo >/dev/null || skip "cargo is not installed"
    # Offline: the crate has no dependencies.
    CARGO_TARGET_DIR=$WORK/target cargo test --offline --manifest-path "$HERE/rust/Cargo.toml" \
        -- --nocapture --test-threads=1
    ;;
go)
    [ -x "$BIND_ENV/bin/go" ] || skip "go is not in $BIND_ENV"
    export PATH=$BIND_ENV/bin:$PATH
    export CC=${CC:-gcc} CXX=${CXX:-g++} GOROOT=$(go env GOROOT) GOTOOLCHAIN=local GOFLAGS=-mod=mod
    export GOPATH=$WORK/gopath GOCACHE=$WORK/gocache CGO_ENABLED=1
    export CGO_CFLAGS="-I$CREEKDB_INCLUDE_DIR"
    export CGO_LDFLAGS="-L$CREEKDB_LIB_DIR -lcreekdb -Wl,-rpath,$CREEKDB_LIB_DIR"
    (cd "$HERE/go" && go test -count=1 -v ./...)
    ;;
swift)
    SWIFT_HOME=${CREEKDB_SWIFT_HOME:-$BIND_ENV/opt/swift}
    [ -x "$SWIFT_HOME/usr/bin/swiftc" ] || skip "swiftc is not in $SWIFT_HOME"
    export PATH=$SWIFT_HOME/usr/bin:$PATH
    "$HERE/swift/build.sh" "$WORK/out"
    "$WORK/out/driver_test"
    ;;
*)
    echo "unknown language $LANGUAGE" >&2
    exit 2
    ;;
esac
