#!/usr/bin/env bash
# Builds creekdb-<version>-1.x86_64.rpm from a stage made by stage.sh:  build_rpm.sh <stage root> <out dir>
# Prints the path of the package. Works without root; rpmbuild comes from PATH or CREEKDB_BIND_ENV.
set -euo pipefail
STAGE=$(cd "$1" && pwd)
OUT=$2
HERE=$(cd "$(dirname "$0")" && pwd)
BIND_ENV=${CREEKDB_BIND_ENV:-${CREEKDB_CONDA_ROOT:-$HOME/miniforge3}/envs/creekdb-bind}
RPMBUILD=$(command -v rpmbuild || echo "$BIND_ENV/bin/rpmbuild")
VERSION=$(sed -n 's/^#define CREEKDB_VERSION "\(.*\)"/\1/p' "$HERE/../../../include/creekdb/version.h")
mkdir -p "$OUT"
OUT=$(cd "$OUT" && pwd)
TOP=$(mktemp -d "$OUT/rpmbuild.XXXXXX")
trap 'rm -rf "$TOP"' EXIT
"$RPMBUILD" -bb --quiet --define "_topdir $TOP" --define "_rpmdir $OUT" --define "_build_name_fmt %%{NAME}-%%{VERSION}-%%{RELEASE}.%%{ARCH}.rpm" \
    --define "creekdb_version $VERSION" --define "creekdb_stage $STAGE" "$HERE/creekdb.spec" >&2
echo "$OUT/creekdb-$VERSION-1.x86_64.rpm"
