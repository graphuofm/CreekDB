#!/usr/bin/env bash
# Builds Apache AGE 1.8.0 (the official release for PostgreSQL 18) from the Apache source tarball
# with the creekdb-pg env's pg_config (PGXS) and installs it into a private extension tree; nothing is
# written into the conda env. The tarball's SHA-512 is checked against the value pinned below
# (from downloads.apache.org/age/PG18/1.8.0/*.sha512, signature checked against the AGE KEYS file
# on 2026-12-06).
#
#   build_age.sh [ext tree]       default: <repo>/build/pgext  -> lib/age.so, share/extension/age*
#
# Needs bison, flex and m4 (not in creekdb-pg): a separate env `creekdb-agebuild`
#   conda create -n creekdb-agebuild -c conda-forge bison flex make
set -euo pipefail
HERE=$(cd "$(dirname "$0")" && pwd)
REPO=$(cd "$HERE/../.." && pwd)
EXT=${1:-$REPO/build/pgext}
PGC=${PG_CONFIG:-$HOME/miniforge3/envs/creekdb-pg/bin/pg_config}
TOOLS=${AGE_BUILD_TOOLS:-$HOME/miniforge3/envs/creekdb-agebuild/bin}
VER=1.8.0
SHA=8103dc6a4daec0441c2bdfe4e456be619d04526efa5c4e1a5148a29d7e6359e5df7d9a1fabbc6a6a08f6229c4d6f8634b7bf3554eca8ffb58550382542279866
URL=https://downloads.apache.org/age/PG18/$VER/apache-age-$VER-src.tar.gz

for t in bison flex m4; do [ -x "$TOOLS/$t" ] || { echo "need $TOOLS/$t (see header)"; exit 1; }; done
WORK=$(mktemp -d "${TMPDIR:-/tmp}/agebuild.XXXXXX")
trap 'case "$WORK" in */agebuild.??????) find "$WORK" -depth -delete ;; esac' EXIT
TAR=${AGE_TARBALL:-}
if [ -z "$TAR" ]; then
    TAR="$WORK/apache-age-$VER-src.tar.gz"
    curl -sSf --max-time 300 -o "$TAR" "$URL"
fi
echo "$SHA  $TAR" | sha512sum -c - >/dev/null || { echo "SHA-512 mismatch for $TAR"; exit 1; }
tar -C "$WORK" -xzf "$TAR"
cd "$WORK/apache-age-$VER"
# The conda server was built with a newer gcc (-Wmissing-variable-declarations) and an old glibc
# (HAVE_XLOCALE_H; shim in pg/compat), and with LLVM bitcode that we do not need.
CF=$("$PGC" --cflags | sed 's/-Wmissing-variable-declarations//; s/-fdebug-prefix-map=[^ ]*//g')
export M4="$TOOLS/m4"
MK=(make with_llvm=no PG_CONFIG="$PGC" CC=gcc PERL=/usr/bin/perl BISON="$TOOLS/bison" FLEX="$TOOLS/flex"
    "CFLAGS=$CF -I$REPO/pg/compat")
"${MK[@]}" -j8 >"$WORK/build.log" 2>&1 || { tail -30 "$WORK/build.log"; exit 1; }
mkdir -p "$EXT/lib" "$EXT/share/extension"
cp age.so "$EXT/lib/"
cp age.control age--*.sql "$EXT/share/extension/"
echo "AGE $VER installed into $EXT"
