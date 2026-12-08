import java.nio.ByteBuffer;
import java.nio.charset.StandardCharsets;
import java.nio.file.Files;
import java.nio.file.Paths;
import java.time.LocalDateTime;
import java.time.ZoneOffset;
import java.time.temporal.ChronoField;
import java.util.ArrayList;
import java.util.Arrays;
import java.util.Collections;
import java.util.Iterator;
import java.util.List;

import org.apache.flink.api.common.functions.FlatMapFunction;
import org.apache.flink.api.common.functions.MapFunction;
import org.apache.flink.api.common.typeinfo.TypeInformation;
import org.apache.flink.api.java.DataSet;
import org.apache.flink.api.java.ExecutionEnvironment;
import org.apache.flink.api.java.tuple.Tuple2;
import org.apache.flink.api.java.tuple.Tuple3;
import org.apache.flink.api.java.typeutils.ResultTypeQueryable;
import org.apache.flink.configuration.Configuration;
import org.apache.flink.util.Collector;
import org.apache.flink.util.SplittableIterator;
import org.gradoop.common.model.impl.id.GradoopId;
import org.gradoop.common.model.impl.properties.Properties;
import org.gradoop.flink.model.api.functions.AggregateFunction;
import org.gradoop.flink.model.api.functions.KeyFunction;
import org.gradoop.flink.model.impl.operators.aggregation.functions.average.AverageEdgeProperty;
import org.gradoop.flink.model.impl.operators.aggregation.functions.count.Count;
import org.gradoop.flink.model.impl.operators.keyedgrouping.GroupingKeys;
import org.gradoop.flink.model.impl.operators.keyedgrouping.KeyedGrouping;
import org.gradoop.temporal.model.api.TimeDimension;
import org.gradoop.temporal.model.impl.TemporalGraph;
import org.gradoop.temporal.model.impl.TemporalGraphCollection;
import org.gradoop.temporal.model.impl.functions.predicates.AsOf;
import org.gradoop.temporal.model.impl.operators.keyedgrouping.TemporalGroupingKeys;
import org.gradoop.temporal.model.impl.pojo.TemporalEdge;
import org.gradoop.temporal.model.impl.pojo.TemporalEdgeFactory;
import org.gradoop.temporal.model.impl.pojo.TemporalGraphHead;
import org.gradoop.temporal.model.impl.pojo.TemporalVertex;
import org.gradoop.temporal.model.impl.pojo.TemporalVertexFactory;
import org.gradoop.temporal.util.TemporalGradoopConfig;

/**
 * BM-T03 baseline: Gradoop's snapshot, diff and keyed grouping (Rost et al., VLDB J. 2021) on CitiBike trips, one Flink job
 * per operator run.
 *
 * Driver station.csv trip.csv parallelism input [repeats] [managedMB] [networkMB] [tmpDir] [warmup]
 *   input csv: every job reads and parses the CSV files. The DataSet API has no way to keep a data set between jobs.
 *   input mem: the driver parses the CSV once into primitive arrays in the JVM, every job builds its TemporalEdge objects
 *              from those arrays through a parallel source. This only works in a local environment.
 * Either way a job also pays for building the elements, and "read" times a job with no operator (edge count of the input).
 * Each job starts its own local cluster, inside the timed part. The first jobs of a JVM are several times slower than later
 * ones, so [warmup] untimed read jobs (default 2) run first; WARMUP prints them.
 *
 * Stations have no validity in station.csv, so they keep Gradoop's default, [Long.MIN_VALUE, Long.MAX_VALUE). Timestamps
 * are read as UTC. Trips with vt before vf get an empty validity: see makeTrip.
 */
public class Driver {
  static final long T1 = LocalDateTime.of(2017, 7, 1, 8, 30, 0).toInstant(ZoneOffset.UTC).toEpochMilli();
  static final long T2 = LocalDateTime.of(2018, 7, 1, 8, 30, 0).toInstant(ZoneOffset.UTC).toEpochMilli();

  /** 'YYYY-MM-DD HH:MM:SS' as UTC, in epoch milliseconds. Hand parsed: this runs once per trip and per job in csv mode. */
  static long epochMs(String s, int p) {
    int y = dig(s, p, 4), m = dig(s, p + 5, 2), d = dig(s, p + 8, 2);
    int hh = dig(s, p + 11, 2), mm = dig(s, p + 14, 2), ss = dig(s, p + 17, 2);
    // Days from civil (proleptic Gregorian).
    int yy = m <= 2 ? y - 1 : y;
    int era = yy / 400;
    int yoe = yy - era * 400;
    int doy = (153 * (m + (m > 2 ? -3 : 9)) + 2) / 5 + d - 1;
    int doe = yoe * 365 + yoe / 4 - yoe / 100 + doy;
    long days = era * 146097L + doe - 719468L;
    return (days * 86400L + hh * 3600L + mm * 60L + ss) * 1000L;
  }

  static int dig(String s, int p, int n) {
    int v = 0;
    for (int i = 0; i < n; i++) {
      int c = s.charAt(p + i) - '0';
      if (c < 0 || c > 9) {
        throw new IllegalArgumentException("bad timestamp at " + p + " in: " + s);
      }
      v = v * 10 + c;
    }
    return v;
  }

  /** The GradoopId of a station id. Deterministic: 4 fixed bytes, then the id. */
  static GradoopId stationId(long id) {
    return GradoopId.fromByteArray(ByteBuffer.allocate(GradoopId.ID_SIZE).putInt(0x53544154).putLong(id).array());
  }

  /**
   * CitiBike times are local without a zone, so some trips stop before they start. Gradoop refuses vf > vt. Such a row
   * satisfies no vf <= t < vt, and neither does the empty interval [vf, vf), so the clamp keeps every answer here and no trip
   * is dropped. check.py counts these rows.
   */
  static TemporalEdge makeTrip(TemporalEdgeFactory f, long from, long to, long vf, long vtRaw, int bike, int dur) {
    long vt = Math.max(vf, vtRaw);
    Properties p = Properties.create();
    p.set("bike", bike);
    p.set("dur", dur);
    return f.initEdge(GradoopId.get(), "Trip", stationId(from), stationId(to), p, null, vf, vt);
  }

  static TemporalVertex makeStation(TemporalVertexFactory f, long id, String name, double lat, double lon, long cell) {
    Properties p = Properties.create();
    p.set("id", id);
    p.set("name", name);
    p.set("lat", lat);
    p.set("lon", lon);
    p.set("cellId", cell);
    return f.initVertex(stationId(id), "Station", p, null, null, null);
  }

  /** from,to,vf,vt,bike,dur */
  static final class ParseTrip implements FlatMapFunction<String, TemporalEdge>, ResultTypeQueryable<TemporalEdge> {
    private final TemporalEdgeFactory factory = new TemporalEdgeFactory();

    @Override
    public void flatMap(String l, Collector<TemporalEdge> out) {
      if (l.startsWith("from,")) {
        return;
      }
      int a = l.indexOf(',');
      int b = l.indexOf(',', a + 1);
      int c = l.indexOf(',', b + 1);
      int d = l.indexOf(',', c + 1);
      int e = l.indexOf(',', d + 1);
      out.collect(makeTrip(factory, Long.parseLong(l.substring(0, a)), Long.parseLong(l.substring(a + 1, b)),
        epochMs(l, b + 1), epochMs(l, c + 1), Integer.parseInt(l.substring(d + 1, e)),
        Integer.parseInt(l.substring(e + 1).trim())));
    }

    @Override
    public TypeInformation<TemporalEdge> getProducedType() {
      return TypeInformation.of(TemporalEdge.class);
    }
  }

  /** id,name,lat,lon,cellId. prep_citibike.py removes commas and quotes from the names. */
  static final class ParseStation implements FlatMapFunction<String, TemporalVertex>, ResultTypeQueryable<TemporalVertex> {
    private final TemporalVertexFactory factory = new TemporalVertexFactory();

    @Override
    public void flatMap(String l, Collector<TemporalVertex> out) {
      if (l.startsWith("id,")) {
        return;
      }
      String[] c = l.trim().split(",", -1);
      out.collect(makeStation(factory, Long.parseLong(c[0]), c[1], Double.parseDouble(c[2]), Double.parseDouble(c[3]),
        Long.parseLong(c[4])));
    }

    @Override
    public TypeInformation<TemporalVertex> getProducedType() {
      return TypeInformation.of(TemporalVertex.class);
    }
  }

  /** The input of "mem" mode. Static: the local cluster runs in this JVM, tasks reach it without serializing it. */
  static final class Mem {
    static int n;
    static long[] from, to, vf, vt;
    static int[] bike, dur;
    static List<String> stations;

    static void load(String stationFile, String tripFile) throws Exception {
      stations = Files.readAllLines(Paths.get(stationFile), StandardCharsets.UTF_8);
      int cap = 1 << 20;
      from = new long[cap];
      to = new long[cap];
      vf = new long[cap];
      vt = new long[cap];
      bike = new int[cap];
      dur = new int[cap];
      n = 0;
      try (java.io.BufferedReader r = Files.newBufferedReader(Paths.get(tripFile), StandardCharsets.UTF_8)) {
        String l;
        while ((l = r.readLine()) != null) {
          if (l.startsWith("from,")) {
            continue;
          }
          if (n == cap) {
            cap *= 2;
            from = Arrays.copyOf(from, cap);
            to = Arrays.copyOf(to, cap);
            vf = Arrays.copyOf(vf, cap);
            vt = Arrays.copyOf(vt, cap);
            bike = Arrays.copyOf(bike, cap);
            dur = Arrays.copyOf(dur, cap);
          }
          int a = l.indexOf(',');
          int b = l.indexOf(',', a + 1);
          int c = l.indexOf(',', b + 1);
          int d = l.indexOf(',', c + 1);
          int e = l.indexOf(',', d + 1);
          from[n] = Long.parseLong(l.substring(0, a));
          to[n] = Long.parseLong(l.substring(a + 1, b));
          vf[n] = epochMs(l, b + 1);
          vt[n] = epochMs(l, c + 1);
          bike[n] = Integer.parseInt(l.substring(d + 1, e));
          dur[n] = Integer.parseInt(l.substring(e + 1).trim());
          n++;
        }
      }
    }
  }

  /** Rows [lo, hi) of Mem as TemporalEdges. */
  static final class MemTrips extends SplittableIterator<TemporalEdge> {
    private final int lo, hi;
    private int i;
    private transient TemporalEdgeFactory factory;

    MemTrips(int lo, int hi) {
      this.lo = lo;
      this.hi = hi;
      this.i = lo;
    }

    @Override
    public boolean hasNext() {
      return i < hi;
    }

    @Override
    public TemporalEdge next() {
      if (factory == null) {
        factory = new TemporalEdgeFactory();
      }
      int k = i++;
      return makeTrip(factory, Mem.from[k], Mem.to[k], Mem.vf[k], Mem.vt[k], Mem.bike[k], Mem.dur[k]);
    }

    @Override
    public void remove() {
      throw new UnsupportedOperationException();
    }

    @Override
    @SuppressWarnings("unchecked")
    public Iterator<TemporalEdge>[] split(int parts) {
      Iterator<TemporalEdge>[] out = new Iterator[parts];
      long size = hi - lo;
      for (int p = 0; p < parts; p++) {
        out[p] = new MemTrips(lo + (int) (size * p / parts), lo + (int) (size * (p + 1) / parts));
      }
      return out;
    }

    @Override
    public int getMaximumNumberOfSplits() {
      return Math.max(1, hi - lo);
    }
  }

  static TemporalGraph graph(ExecutionEnvironment env, TemporalGradoopConfig cfg, String input, String stations, String trips) {
    DataSet<TemporalVertex> v;
    DataSet<TemporalEdge> e;
    if ("mem".equals(input)) {
      v = env.fromCollection(Mem.stations).flatMap(new ParseStation());
      e = env.fromParallelCollection(new MemTrips(0, Mem.n), TypeInformation.of(TemporalEdge.class));
    } else {
      v = env.readTextFile("file://" + stations).flatMap(new ParseStation());
      e = env.readTextFile("file://" + trips).flatMap(new ParseTrip());
    }
    return cfg.getTemporalGraphFactory().fromDataSets(v, e);
  }

  static final class DiffKey implements MapFunction<TemporalEdge, Tuple2<Integer, Long>> {
    @Override
    public Tuple2<Integer, Long> map(TemporalEdge e) {
      return Tuple2.of(e.getPropertyValue("_diff").getInt(), 1L);
    }
  }

  /** One, count, count * average: their sums give the number of super edges, the trips, the sum of dur. */
  static final class SuperEdgeStats implements MapFunction<TemporalEdge, Tuple3<Long, Long, Double>> {
    @Override
    public Tuple3<Long, Long, Double> map(TemporalEdge e) {
      long c = e.getPropertyValue("count").getLong();
      return Tuple3.of(1L, c, c * e.getPropertyValue("avg_dur").getDouble());
    }
  }

  interface Op {
    String run(TemporalGraph g) throws Exception;
  }

  static String read(TemporalGraph g) throws Exception {
    return "edges=" + g.getEdges().count();
  }

  static String snapshot(TemporalGraph g) throws Exception {
    return "edges=" + g.snapshot(new AsOf(T1)).getEdges().count();
  }

  static String diff(TemporalGraph g) throws Exception {
    List<Tuple2<Integer, Long>> rows = new ArrayList<>(g.diff(new AsOf(T1), new AsOf(T2)).getEdges()
      .map(new DiffKey()).groupBy(0).sum(1).collect());
    long removed = 0, equal = 0, added = 0;
    for (Tuple2<Integer, Long> r : rows) {
      if (r.f0 == -1) {
        removed = r.f1;
      } else if (r.f0 == 0) {
        equal = r.f1;
      } else if (r.f0 == 1) {
        added = r.f1;
      } else {
        throw new IllegalStateException("_diff=" + r.f0);
      }
    }
    return "_diff[-1]=" + removed + ",_diff[0]=" + equal + ",_diff[1]=" + added;
  }

  static String grouping(TemporalGraph g) throws Exception {
    List<KeyFunction<TemporalVertex, ?>> vertexKeys = Arrays.<KeyFunction<TemporalVertex, ?>>asList(
      GroupingKeys.<TemporalVertex>label(), GroupingKeys.<TemporalVertex>property("name"),
      GroupingKeys.<TemporalVertex>property("cellId"));
    List<KeyFunction<TemporalEdge, ?>> edgeKeys = Arrays.<KeyFunction<TemporalEdge, ?>>asList(
      GroupingKeys.<TemporalEdge>label(),
      TemporalGroupingKeys.<TemporalEdge>timeStamp(TimeDimension.VALID_TIME, TimeDimension.Field.FROM,
        ChronoField.MONTH_OF_YEAR));
    List<AggregateFunction> edgeAggregates = Arrays.<AggregateFunction>asList(new Count("count"),
      new AverageEdgeProperty("dur", "avg_dur"));
    TemporalGraph grouped = g.callForGraph(
      new KeyedGrouping<TemporalGraphHead, TemporalVertex, TemporalEdge, TemporalGraph, TemporalGraphCollection>(
        vertexKeys, Collections.<AggregateFunction>emptyList(), edgeKeys, edgeAggregates));
    List<Tuple3<Long, Long, Double>> r = grouped.getEdges().map(new SuperEdgeStats()).sum(0).andSum(1).andSum(2).collect();
    if (r.isEmpty()) {
      return "super_edges=0,sum_count=0,avg_dur=NaN";
    }
    Tuple3<Long, Long, Double> t = r.get(0);
    return "super_edges=" + t.f0 + ",sum_count=" + t.f1 + ",avg_dur=" + String.format("%.4f", t.f2 / t.f1);
  }

  static void time(String name, Op op, TemporalGraph g, long trips, int p, int repeats, String input) throws Exception {
    long[] ms = new long[repeats];
    String answer = null;
    for (int i = 0; i < repeats; i++) {
      long t0 = System.nanoTime();
      String a = op.run(g);
      ms[i] = (System.nanoTime() - t0) / 1000000L;
      if (answer != null && !answer.equals(a)) {
        throw new IllegalStateException(name + ": run " + i + " gave " + a + ", earlier " + answer);
      }
      answer = a;
    }
    long[] sorted = ms.clone();
    Arrays.sort(sorted);
    System.out.println("RESULT " + name + " trips=" + trips + " parallelism=" + p + " median_ms=" + sorted[repeats / 2]
      + " answer=" + answer);
    System.out.println("DETAIL " + name + " input=" + input + " runs_ms=" + Arrays.toString(ms));
    System.out.flush();
  }

  public static void main(String[] args) throws Exception {
    if (args.length < 4) {
      System.err.println("Driver station.csv trip.csv parallelism input(csv|mem) [repeats] [managedMB] [networkMB] [tmpDir] [warmup]");
      System.exit(2);
    }
    String stations = args[0];
    String trips = args[1];
    int p = Integer.parseInt(args[2]);
    String input = args[3];
    int repeats = args.length > 4 ? Integer.parseInt(args[4]) : 3;
    int managedMb = args.length > 5 ? Integer.parseInt(args[5]) : 8192;
    int networkMb = args.length > 6 ? Integer.parseInt(args[6]) : 1024;
    int warmup = args.length > 8 ? Integer.parseInt(args[8]) : 2;
    if (!input.equals("csv") && !input.equals("mem")) {
      throw new IllegalArgumentException("input must be csv or mem: " + input);
    }

    Configuration conf = new Configuration();
    conf.setString("taskmanager.memory.size", managedMb + "m");
    conf.setString("taskmanager.network.memory.min", networkMb + "m");
    conf.setString("taskmanager.network.memory.max", networkMb + "m");
    conf.setInteger("taskmanager.numberOfTaskSlots", p);
    // The machine is shared and loaded: do not let a slow heartbeat fail a run.
    conf.setString("akka.ask.timeout", "600 s");
    conf.setLong("heartbeat.timeout", 600000L);
    if (args.length > 7) {
      conf.setString("io.tmp.dirs", args[7]);
    }
    ExecutionEnvironment env = ExecutionEnvironment.createLocalEnvironment(conf);
    env.setParallelism(p);
    env.getConfig().disableSysoutLogging();
    TemporalGradoopConfig cfg = TemporalGradoopConfig.createConfig(env);

    long n;
    if ("mem".equals(input)) {
      long t0 = System.nanoTime();
      Mem.load(stations, trips);
      n = Mem.n;
      System.out.println("LOAD trips=" + n + " driver_parse_ms=" + (System.nanoTime() - t0) / 1000000L);
    } else {
      n = -1;
    }
    TemporalGraph g = graph(env, cfg, input, stations, trips);
    if (n < 0) {
      // Trips in the file, by a job of its own, untimed.
      n = g.getEdges().count();
    }
    System.out.println("INPUT mode=" + input + " trips=" + n + " parallelism=" + p + " managedMB=" + managedMb
      + " networkMB=" + networkMb + " t1_ms=" + T1 + " t2_ms=" + T2 + (input.equals("csv")
      ? " NOTE every job below includes reading and parsing the CSV" : " NOTE input parsed once; jobs build elements from arrays"));

    long[] warm = new long[warmup];
    for (int i = 0; i < warmup; i++) {
      long t0 = System.nanoTime();
      read(g);
      warm[i] = (System.nanoTime() - t0) / 1000000L;
    }
    System.out.println("WARMUP untimed_read_jobs runs_ms=" + Arrays.toString(warm));
    time("read", Driver::read, g, n, p, repeats, input);
    time("snapshot", Driver::snapshot, g, n, p, repeats, input);
    time("diff", Driver::diff, g, n, p, repeats, input);
    time("grouping", Driver::grouping, g, n, p, repeats, input);
    System.exit(0);
  }
}
