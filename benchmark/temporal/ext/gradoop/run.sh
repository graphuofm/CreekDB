#!/usr/bin/env bash
# BM-T03 baseline: Gradoop 0.6.0 (Flink 1.9.3, local environment) on CitiBike trips. Everything but the sources stays in
# $GB. Downloads Maven on first use. Needs a Java 8 runtime; compiles with ECJ, so no JDK.
#   run.sh [trip.csv] [parallelism=16] [input=csv|mem] [repeats=3]
# Environment: STATIONS (station.csv), XMX_MB=16384, MANAGED_MB=8192, NETWORK_MB=1024, WARMUP=2, GB (build dir).
set -euo pipefail
HERE=$(cd "$(dirname "$0")" && pwd)
source "$HERE/../../../../scripts/ref_corpus.sh"
DATA=$CREEKDB_BENCH_DATA/temporal
GB=${GB:-$DATA/build/gradoop}
TRIPS=${1:-$DATA/citibike/data/trip.csv}
P=${2:-16}
INPUT=${3:-csv}
REPEATS=${4:-3}
STATIONS=${STATIONS:-$DATA/citibike/data/station.csv}
XMX_MB=${XMX_MB:-16384}
MANAGED_MB=${MANAGED_MB:-8192}
NETWORK_MB=${NETWORK_MB:-1024}
WARMUP=${WARMUP:-2}
export JAVA_HOME=${JAVA_HOME:-/usr/lib/jvm/java-8-openjdk-amd64}

MVN=$GB/maven/bin/mvn
if [ ! -x "$MVN" ]; then
  mkdir -p "$GB/dl_maven" "$GB/maven"
  curl -sS -fL -o "$GB/dl_maven/maven.tar.gz" \
    https://repo1.maven.org/maven2/org/apache/maven/apache-maven/3.9.9/apache-maven-3.9.9-bin.tar.gz
  tar xzf "$GB/dl_maven/maven.tar.gz" -C "$GB/maven" --strip-components=1
fi
CLS=$GB/target/classes/Driver.class
CP=$GB/classpath.txt
if [ ! -f "$CLS" ] || [ ! -f "$CP" ] || [ "$HERE/Driver.java" -nt "$CLS" ] || [ "$HERE/pom.xml" -nt "$CP" ]; then
  "$MVN" -q -B -f "$HERE/pom.xml" -Dmaven.repo.local="$GB/m2" -DbuildDirectory="$GB/target" compile \
    org.apache.maven.plugins:maven-dependency-plugin:3.1.2:build-classpath -Dmdep.outputFile="$CP" -Dmdep.includeScope=runtime
fi

mkdir -p "$GB/tmp"
LOG=$GB/log4j.properties
cat > "$LOG" <<LOG4J
log4j.rootLogger=WARN, out
log4j.logger.org.apache.flink.runtime.webmonitor.WebMonitorUtils=ERROR
log4j.logger.org.apache.flink.metrics.MetricGroup=ERROR
log4j.logger.org.apache.flink.api.java.operators.GroupReduceOperator=ERROR
log4j.logger.org.apache.flink.runtime.taskexecutor=${FLINK_TM_LOG:-WARN}
log4j.logger.org.apache.flink.runtime.io.network=${FLINK_TM_LOG:-WARN}
log4j.appender.out=org.apache.log4j.ConsoleAppender
log4j.appender.out.Target=System.err
log4j.appender.out.layout=org.apache.log4j.PatternLayout
log4j.appender.out.layout.ConversionPattern=%d{HH:mm:ss} %-5p %c{1} %m%n
LOG4J
echo "RUN trips_file=$TRIPS stations=$STATIONS parallelism=$P input=$INPUT repeats=$REPEATS xmx_mb=$XMX_MB managed_mb=$MANAGED_MB network_mb=$NETWORK_MB uptime=$(uptime | sed 's/.*load/load/')"
exec "$JAVA_HOME/bin/java" -Xms${XMX_MB}m -Xmx${XMX_MB}m -XX:MaxDirectMemorySize=$((NETWORK_MB + 512))m -XX:+UseG1GC \
  -Djava.io.tmpdir="$GB/tmp" -Dlog4j.configuration="file:$LOG" \
  -cp "$GB/target/classes:$(cat "$CP")" Driver "$STATIONS" "$TRIPS" "$P" "$INPUT" "$REPEATS" "$MANAGED_MB" "$NETWORK_MB" "$GB/tmp" "$WARMUP"
