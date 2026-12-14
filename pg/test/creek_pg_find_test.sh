#!/usr/bin/env bash
# How try.sh and install.sh find a PostgreSQL that is not on PATH (Debian and Ubuntu's
# /usr/lib/postgresql/<N>/bin, PGDG's /usr/pgsql-<N>/bin) or whose PATH one creek cannot serve, which
# one they take, what they say when there is none or they cannot tell, --uninstall's choice, and the
# driver and GPU check. No PostgreSQL or GPU: stand-in servers (a `postgres` that prints its version,
# plpgsql files) under CREEK_PG_SEARCH_ROOT, a stand-in nvidia-smi and pg_lsclusters, a stand-in release
# tree, all in a mktemp -d directory.
#   creek_pg_find_test.sh
set -u
HERE=$(cd "$(dirname "$0")/.." && pwd)
for p in initdb postgres pg_lsclusters; do
    if PATH=/usr/bin:/bin command -v "$p" >/dev/null 2>&1; then
        echo "SKIP: $p is in /usr/bin or /bin; this test needs a PATH without PostgreSQL"
        exit 77
    fi
done
TMP=$(mktemp -d "${TMPDIR:-/tmp}/creek_pgtest.XXXXXX") || exit 1
SLEEPERS=()
trap '[ ${#SLEEPERS[@]} -eq 0 ] || kill "${SLEEPERS[@]}" 2>/dev/null; case $TMP in */creek_pgtest.??????) find "$TMP" -depth -delete ;; esac' EXIT
FAILS=0
fail() { echo "FAIL: $*"; FAILS=$((FAILS + 1)); }
expect() { # expect <log> <text> <what>
    grep -qF -- "$2" "$1" || { fail "$3: no \"$2\" in:"; sed 's/^/    /' "$1"; }
}

# Stand-in tools: nvidia-smi of a supported driver and GPU (overridden per case), no PostgreSQL.
mkdir -p "$TMP/tools" "$TMP/empty" "$TMP/nosmi"
ln -s "$(command -v grep)" "$(command -v head)" "$TMP/nosmi/" # what the version file is read with
smi() { # smi <driver> <compute capability>
    printf '#!/bin/sh\ncase "$*" in *driver_version*) echo %s ;; *compute_cap*) echo %s ;; *) echo "Old GPU" ;; esac\n' \
        "$1" "$2" >"$TMP/tools/nvidia-smi"
    chmod +x "$TMP/tools/nvidia-smi"
}
smi 560.35.05 8.6
TOOLPATH=$TMP/tools:/usr/bin:/bin

# A server of version $2 at $1 (a bin directory): postgres, initdb, pg_ctl, psql, plpgsql in ../lib, ../share.
server() {
    local b=$1 f
    mkdir -p "$b" "$b/../lib" "$b/../share/extension"
    for f in postgres initdb pg_ctl psql; do
        printf '#!/bin/sh\necho "%s (PostgreSQL) %s.2"\n' "$f" "$2" >"$b/$f"
        chmod +x "$b/$f"
    done
    touch "$b/../lib/plpgsql.so" "$b/../share/extension/plpgsql.control"
}
# A self-contained release tree at $1 with creek.so for the versions after it.
tree() {
    local t=$1 v
    shift
    mkdir -p "$t/lib" "$t/pg/share/extension"
    cp "$HERE/try.sh" "$HERE/install.sh" "$HERE/creek_env.sh" "$t/"
    echo engine >"$t/lib/libcreekdb.so"
    echo "self-contained" >"$t/lib/self-contained"
    for v in "$@"; do mkdir -p "$t/pg/$v/lib" && echo creek >"$t/pg/$v/lib/creek.so"; done
    touch "$t/pg/share/extension/creek.control" "$t/pg/share/extension/creek--0.1.sql"
}
tree "$TMP/rel" 14 15 16 17 18
PREPATH=
run() { # run <search root> <log> <script> [args]: the script of the tree, PATH without PostgreSQL but PREPATH
    local root=$1 log=$2 script=$3
    shift 3
    env -u PGBIN -u CONDA_PREFIX PATH="${PREPATH:+$PREPATH:}$TOOLPATH" CREEK_PG_SEARCH_ROOT="$root" CREEKDB_CONDA_ROOT="$TMP/noconda" \
        TMPDIR="$TMP" bash "$TMP/rel/$script" "$@" >"$log" 2>&1
}

# A process that looks like a server in ps: sleep started as "$1 <args...>" (exec -a).
fake_process() {
    local argv0=$1
    shift
    (exec -a "$argv0" sleep 300 "$@") &
    SLEEPERS+=($!)
}
stop_processes() { [ ${#SLEEPERS[@]} -eq 0 ] || kill "${SLEEPERS[@]}" 2>/dev/null; wait 2>/dev/null; SLEEPERS=(); }
lsclusters() { # lsclusters "<major> <status>"...: a stand-in pg_lsclusters on PATH
    local c
    { echo '#!/bin/sh'; for c in "$@"; do echo "echo '${c% *}  main  5432 ${c#* } postgres /var/lib/postgresql/${c% *}/main /var/log/x.log'"; done; } >"$TMP/tools/pg_lsclusters"
    chmod +x "$TMP/tools/pg_lsclusters"
}
ME=$(id -un)

# 1. try.sh, nothing installed: the install commands, a clean exit.
mkdir -p "$TMP/none"
run "$TMP/none" "$TMP/t1.log" try.sh && fail "try.sh without PostgreSQL succeeded"
expect "$TMP/t1.log" "try.sh: no PostgreSQL 14 to 18 found" "try.sh, none"
expect "$TMP/t1.log" "sudo apt install postgresql" "try.sh, none"
expect "$TMP/t1.log" "pgdg-redhat-repo-latest.noarch.rpm" "try.sh, none"
grep -q "line [0-9]" "$TMP/t1.log" && fail "try.sh, none: a shell error"

# 2. Only PostgreSQL 13: named as unsupported.
server "$TMP/old/usr/lib/postgresql/13/bin" 13
run "$TMP/old" "$TMP/t2.log" try.sh && fail "try.sh with only PostgreSQL 13 succeeded"
expect "$TMP/t2.log" "Found only versions creek does not support" "try.sh, only 13"
expect "$TMP/t2.log" "postgres (PostgreSQL) 13.2" "try.sh, only 13"

# 3. try.sh takes the newest of 13, 15 (Debian) and 16 (PGDG). It stops later (a stand-in initdb makes
#    no cluster), after saying which one it uses.
server "$TMP/deb/usr/lib/postgresql/13/bin" 13
server "$TMP/deb/usr/lib/postgresql/15/bin" 15
server "$TMP/deb/usr/pgsql-16/bin" 16
run "$TMP/deb" "$TMP/t3.log" try.sh
expect "$TMP/t3.log" "try.sh: found PostgreSQL 16 in $TMP/deb/usr/pgsql-16/bin (the newest installed" "try.sh, newest"
expect "$TMP/t3.log" "try.sh: using postgres (PostgreSQL) 16.2 in $TMP/deb/usr/pgsql-16/bin" "try.sh, newest"

# 4. D: initdb on PATH is PostgreSQL 13 (RHEL's AppStream in /usr/bin): try.sh says so and takes PGDG's 16.
server "$TMP/as/usr/bin" 13
PREPATH=$TMP/as/usr/bin run "$TMP/deb" "$TMP/t4.log" try.sh
expect "$TMP/t4.log" "try.sh: the PostgreSQL on PATH ($TMP/as/usr/bin) is postgres (PostgreSQL) 13.2; creek needs 14 to 18, so looking in" "try.sh, 13 on PATH"
expect "$TMP/t4.log" "try.sh: using postgres (PostgreSQL) 16.2 in $TMP/deb/usr/pgsql-16/bin" "try.sh, 13 on PATH"

# 5. The driver and GPU check, before a server is set up: an old driver and no driver only warn (CUDA's
#    forward compatibility; libcuda without nvidia-smi), a GPU older than sm_70 stops it.
smi 470.82.01 8.6
run "$TMP/deb" "$TMP/t5.log" try.sh
expect "$TMP/t5.log" "try.sh: warning: the NVIDIA driver is 470.82.01, older than the 525 creek needs (CUDA 12)" "try.sh, old driver"
expect "$TMP/t5.log" "postgresql.conf" "try.sh, old driver: went on to set up the server"
smi 560.35.05 6.1
run "$TMP/deb" "$TMP/t5b.log" try.sh && fail "try.sh on sm_61 succeeded"
expect "$TMP/t5b.log" "try.sh: the GPU is of architecture sm_61 (Old GPU); creek needs sm_70 (Volta) or newer" "try.sh, sm_61"
grep -q "postgresql.conf" "$TMP/t5b.log" && fail "try.sh, sm_61: went on"
smi 560.35.05 8.6
gpu() { PATH=$1 CREEK_PROC_DRIVER=$2 "$BASH" -c '. "$1"; creek_gpu_problem' _ "$HERE/creek_env.sh"; }
printf '#!/bin/sh\n' >"$TMP/empty/ldconfig" && chmod +x "$TMP/empty/ldconfig"
ln -s "$(command -v grep)" "$TMP/empty/"
MSG=$(gpu "$TMP/empty" "$TMP/none/version")
case $MSG in "warning no NVIDIA driver found"*) ;; *) fail "no driver: \"$MSG\"" ;; esac
mkdir -p "$TMP/withcuda"
printf '#!/bin/sh\necho "\tlibcuda.so.1 (libc6,x86-64) => /usr/lib/x86_64-linux-gnu/libcuda.so.1"\n' >"$TMP/withcuda/ldconfig"
chmod +x "$TMP/withcuda/ldconfig"
ln -s "$(command -v grep)" "$TMP/withcuda/"
MSG=$(gpu "$TMP/withcuda" "$TMP/none/version")
[ -z "$MSG" ] || fail "libcuda.so.1 but no nvidia-smi: \"$MSG\""
printf 'NVRM version: NVIDIA UNIX x86_64 Kernel Module  510.47.03  Mon Jan 24 22:58:54 UTC 2022\n' >"$TMP/version"
MSG=$(gpu "$TMP/nosmi" "$TMP/version")
case $MSG in "warning the NVIDIA driver is 510.47.03, older than the 525"*) ;; *) fail "driver 510 from the version file: \"$MSG\"" ;; esac
MSG=$(gpu "$TOOLPATH" /nonexistent)
[ -z "$MSG" ] || fail "driver 560, sm_86: \"$MSG\""

# 6. install.sh, nothing installed: the install commands.
run "$TMP/none" "$TMP/i1.log" install.sh && fail "install.sh without PostgreSQL succeeded"
expect "$TMP/i1.log" "install.sh: no PostgreSQL 14 to 18 found" "install.sh, none"
expect "$TMP/i1.log" "--pg-bin DIR" "install.sh, none"

# 7. install.sh, one server: installs into it.
server "$TMP/one/usr/lib/postgresql/16/bin" 16
run "$TMP/one" "$TMP/i2.log" install.sh || { fail "install.sh into the only server"; cat "$TMP/i2.log"; }
expect "$TMP/i2.log" "install.sh: found PostgreSQL 16 in $TMP/one/usr/lib/postgresql/16/bin (the only one installed" "install.sh, one"
[ -f "$TMP/one/usr/lib/postgresql/16/lib/creek.so" ] || fail "install.sh, one: no creek.so in PostgreSQL 16's lib"

# 8. Two servers, neither running: lists them, installs nothing.
server "$TMP/two/usr/lib/postgresql/15/bin" 15
server "$TMP/two/usr/lib/postgresql/17/bin" 17
run "$TMP/two" "$TMP/i3.log" install.sh && fail "install.sh with two servers, none running, succeeded"
expect "$TMP/i3.log" "several PostgreSQL installations and none of them running" "install.sh, two"
expect "$TMP/i3.log" "--pg-bin $TMP/two/usr/lib/postgresql/15/bin    PostgreSQL 15, not running" "install.sh, two"
expect "$TMP/i3.log" "--pg-bin $TMP/two/usr/lib/postgresql/17/bin    PostgreSQL 17, not running" "install.sh, two"
[ ! -e "$TMP/two/usr/lib/postgresql/15/lib/creek.so" ] && [ ! -e "$TMP/two/usr/lib/postgresql/17/lib/creek.so" ] ||
    fail "install.sh, two: installed although it could not choose"

# 9. pg_lsclusters (Debian) says 15 is online: installs into 15.
lsclusters "15 online" "17 down"
run "$TMP/two" "$TMP/i4.log" install.sh || { fail "install.sh with pg_lsclusters"; cat "$TMP/i4.log"; }
expect "$TMP/i4.log" "install.sh: found PostgreSQL 15 in $TMP/two/usr/lib/postgresql/15/bin (the one running" "install.sh, pg_lsclusters"
[ -f "$TMP/two/usr/lib/postgresql/15/lib/creek.so" ] || fail "install.sh, pg_lsclusters: no creek.so in PostgreSQL 15's lib"
[ ! -e "$TMP/two/usr/lib/postgresql/17/lib/creek.so" ] || fail "install.sh, pg_lsclusters: creek.so put into PostgreSQL 17"

# 10. A: 13 online, 16 installed but down: the running server is one creek cannot serve; refused, nothing put.
server "$TMP/a/usr/lib/postgresql/13/bin" 13
server "$TMP/a/usr/lib/postgresql/16/bin" 16
lsclusters "13 online" "16 down"
run "$TMP/a" "$TMP/i5.log" install.sh && fail "install.sh with 13 running and 16 idle succeeded"
expect "$TMP/i5.log" "install.sh: the PostgreSQL running is 13 ($TMP/a/usr/lib/postgresql/13/bin); creek needs 14 to 18, so it is not installed there." "install.sh, 13 running"
expect "$TMP/i5.log" "--pg-bin $TMP/a/usr/lib/postgresql/16/bin    PostgreSQL 16, not running" "install.sh, 13 running"
[ ! -e "$TMP/a/usr/lib/postgresql/16/lib/creek.so" ] || fail "install.sh, 13 running: creek.so put into 16"
#     Only 13 and 16 installed, but 13 the only one: also refused.
rm -f "$TMP/tools/pg_lsclusters"
server "$TMP/a13/usr/lib/postgresql/13/bin" 13
run "$TMP/a13" "$TMP/i5b.log" install.sh && fail "install.sh with only 13 succeeded"
expect "$TMP/i5b.log" "install.sh: the only PostgreSQL installed is 13 ($TMP/a13/usr/lib/postgresql/13/bin); creek needs 14 to 18" "install.sh, only 13"
expect "$TMP/i5b.log" "sudo apt install postgresql" "install.sh, only 13"

# 11. C: no pg_lsclusters (Red Hat family). Processes that are not a cluster's server do not count:
#     --single, pg_upgrade's (-b), no -D, try.sh's own server, another account's. Then neither counts.
server "$TMP/rh/usr/pgsql-15/bin" 15
server "$TMP/rh/usr/pgsql-17/bin" 17
P17=$TMP/rh/usr/pgsql-17/bin/postgres
fake_process "$P17 --single -D /var/lib/pgsql/17/data postgres"
fake_process "$P17 -D /var/lib/pgsql/17/data -b -p 50432"
fake_process "$P17 -c config_file=/etc/x.conf"
fake_process "$P17 -D $TMP/creek_try.AbC123/data"
run "$TMP/rh" "$TMP/i6.log" install.sh --pg-user "$ME" && fail "install.sh counted a process that is no cluster's server"
expect "$TMP/i6.log" "none of them running" "install.sh, not servers"
run "$TMP/rh" "$TMP/i6b.log" install.sh && fail "install.sh counted another account's server"
expect "$TMP/i6b.log" "none of them running" "install.sh, another account"
#     A real one (as systemd starts it), of the server's account: installs into 17.
fake_process "$P17 -D /var/lib/pgsql/17/data/"
run "$TMP/rh" "$TMP/i7.log" install.sh --pg-user "$ME" || { fail "install.sh with a running PGDG server"; cat "$TMP/i7.log"; }
expect "$TMP/i7.log" "install.sh: found PostgreSQL 17 in $TMP/rh/usr/pgsql-17/bin (the one running" "install.sh, ps"
[ -f "$TMP/rh/usr/pgsql-17/lib/creek.so" ] || fail "install.sh, ps: no creek.so in PostgreSQL 17's lib"
stop_processes

# 12. D: postgres on PATH is 13 (AppStream, Fedora layout lib64/pgsql), PGDG's 16 installed. 13 running:
#     refused, naming it; 16 running: installed there, saying why the PATH one was passed over.
server "$TMP/d/usr/pgsql-16/bin" 16
fake_process "$TMP/as/usr/bin/postgres -D /var/lib/pgsql/data"
PREPATH=$TMP/as/usr/bin run "$TMP/d" "$TMP/i8.log" install.sh --pg-user "$ME" && fail "install.sh with AppStream 13 running succeeded"
expect "$TMP/i8.log" "install.sh: the postgres on PATH ($TMP/as/usr/bin/postgres) is PostgreSQL 13; creek needs 14 to 18" "install.sh, 13 on PATH running"
expect "$TMP/i8.log" "install.sh: the PostgreSQL running is 13 ($TMP/as/usr/bin); creek needs 14 to 18, so it is not installed there." "install.sh, 13 on PATH running"
expect "$TMP/i8.log" "--pg-bin $TMP/d/usr/pgsql-16/bin    PostgreSQL 16, not running" "install.sh, 13 on PATH running"
[ ! -e "$TMP/d/usr/pgsql-16/lib/creek.so" ] || fail "install.sh, 13 on PATH running: creek.so put into 16"
stop_processes
fake_process "$TMP/d/usr/pgsql-16/bin/postgres -D /var/lib/pgsql/16/data/"
PREPATH=$TMP/as/usr/bin run "$TMP/d" "$TMP/i9.log" install.sh --pg-user "$ME" || { fail "install.sh, 13 on PATH, 16 running"; cat "$TMP/i9.log"; }
expect "$TMP/i9.log" "install.sh: found PostgreSQL 16 in $TMP/d/usr/pgsql-16/bin (the one running" "install.sh, 13 on PATH, 16 running"
stop_processes
#     The Fedora layout itself (pkglibdir lib64/pgsql, sharedir share/pgsql) is understood without pg_config.
mkdir -p "$TMP/f/usr/bin" "$TMP/f/usr/lib64/pgsql" "$TMP/f/usr/share/pgsql/extension"
touch "$TMP/f/usr/lib64/pgsql/plpgsql.so" "$TMP/f/usr/share/pgsql/extension/plpgsql.control"
printf '#!/bin/sh\necho "postgres (PostgreSQL) 15.2"\n' >"$TMP/f/usr/bin/postgres" && chmod +x "$TMP/f/usr/bin/postgres"
run "$TMP/none" "$TMP/i10.log" install.sh --pg-bin "$TMP/f/usr/bin" || { fail "install.sh into the lib64/pgsql layout"; cat "$TMP/i10.log"; }
[ -f "$TMP/f/usr/lib64/pgsql/creek.so" ] && [ -f "$TMP/f/usr/share/pgsql/extension/creek.control" ] ||
    fail "install.sh, lib64/pgsql layout: files not put there"

# 13. B: --uninstall without --pg-bin removes only from the one server that has creek; with none it says
#     nothing was removed; with several it asks.
server "$TMP/u/usr/lib/postgresql/15/bin" 15
server "$TMP/u/usr/lib/postgresql/16/bin" 16
run "$TMP/u" "$TMP/u1.log" install.sh --uninstall || { fail "uninstall with creek nowhere"; cat "$TMP/u1.log"; }
expect "$TMP/u1.log" "install.sh: creek is not installed in any PostgreSQL found; nothing removed" "uninstall, nowhere"
grep -q "creek removed" "$TMP/u1.log" && fail "uninstall, nowhere: says creek removed"
run "$TMP/none" "$TMP/u1b.log" install.sh --uninstall --pg-bin "$TMP/u/usr/lib/postgresql/16/bin" || fail "uninstall --pg-bin of a server without creek"
expect "$TMP/u1b.log" "creek is not installed in PostgreSQL 16 ($TMP/u/usr/lib/postgresql/16/bin); nothing removed" "uninstall --pg-bin, none"
run "$TMP/none" "$TMP/u2.log" install.sh --pg-bin "$TMP/u/usr/lib/postgresql/16/bin" || fail "install into 16 for the uninstall case"
lsclusters "15 online" "16 down" # running or not does not matter for --uninstall
run "$TMP/u" "$TMP/u3.log" install.sh --uninstall || { fail "uninstall from the one server with creek"; cat "$TMP/u3.log"; }
expect "$TMP/u3.log" "install.sh: removing creek from PostgreSQL 16 in $TMP/u/usr/lib/postgresql/16/bin (the only one that has it)" "uninstall, one"
[ ! -e "$TMP/u/usr/lib/postgresql/16/lib/creek.so" ] || fail "uninstall, one: creek.so still in 16"
rm -f "$TMP/tools/pg_lsclusters"
run "$TMP/none" "$TMP/u4.log" install.sh --pg-bin "$TMP/u/usr/lib/postgresql/15/bin" || fail "install into 15"
run "$TMP/none" "$TMP/u5.log" install.sh --pg-bin "$TMP/u/usr/lib/postgresql/16/bin" || fail "install into 16"
run "$TMP/u" "$TMP/u6.log" install.sh --uninstall && fail "uninstall with creek in two servers succeeded"
expect "$TMP/u6.log" "creek is installed in more than one PostgreSQL" "uninstall, two"
expect "$TMP/u6.log" "--pg-bin $TMP/u/usr/lib/postgresql/15/bin    PostgreSQL 15, has creek" "uninstall, two"
[ -e "$TMP/u/usr/lib/postgresql/15/lib/creek.so" ] && [ -e "$TMP/u/usr/lib/postgresql/16/lib/creek.so" ] ||
    fail "uninstall, two: removed something"

[ "$FAILS" = 0 ] || exit 1
echo "find: try.sh and install.sh choose the server or refuse with the list; --uninstall; driver and GPU check"
