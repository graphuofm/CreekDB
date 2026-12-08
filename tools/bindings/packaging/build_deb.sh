#!/usr/bin/env bash
# Builds creekdb_<version>_amd64.deb from a stage made by stage.sh:  build_deb.sh <stage root> <out dir>
# Prints the path of the package. Works without root.
set -euo pipefail
STAGE=$1
OUT=$2
HERE=$(cd "$(dirname "$0")" && pwd)
VERSION=$(sed -n 's/^#define CREEKDB_VERSION "\(.*\)"/\1/p' "$HERE/../../../include/creekdb/version.h")
mkdir -p "$STAGE/DEBIAN" "$OUT"
sed -e "s/@VERSION@/$VERSION/" -e "s/@SIZE@/$(du -sk --exclude=DEBIAN "$STAGE" | cut -f1)/" \
    "$HERE/deb_control.in" >"$STAGE/DEBIAN/control"
DEB=$OUT/creekdb_${VERSION}_amd64.deb
# xz, which every dpkg reads, at a low level: most of the time goes into 4 GB of libraries.
dpkg-deb --root-owner-group -Zxz -z3 --build "$STAGE" "$DEB" >/dev/null
rm -rf "$STAGE/DEBIAN"
echo "$DEB"
