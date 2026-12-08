#!/usr/bin/env python3
"""CitiBike trips of the given raw zips for BM-T03: stations and trips as the TPGM schema of Gradoop's paper: a Station
vertex (id, name, lat, lon, cellId), a Trip edge valid over [start, stop). cellId: a grid of 0.005 degrees, ours; Gradoop's
getGridCellId function is not specified in the paper, so its cell 2883 cannot be named here.
Trips are written in time order, month by month, each month once. Rows without station ids are rejected, and so are the few
whose stop is not after their start (the night the clocks go back); INFO has the counts per month.
  prep_citibike.py <raw dir> <out dir> [--until YYYYMM]
"""
import csv, glob, io, math, os, re, sys, zipfile

raw, out = sys.argv[1], sys.argv[2]
until = sys.argv[sys.argv.index("--until") + 1] if "--until" in sys.argv else "999999"  # last month, YYYYMM
os.makedirs(out, exist_ok=True)


def ts(s):
    s = s.strip().strip('"')
    if "/" in s:  # 1/1/2017 00:00:21, 1/1/2015 0:01
        d, t = s.split(" ")
        m, day, y = d.split("/")
        p = t.split(":")
        sec = p[2][:2] if len(p) > 2 else "00"
        return f"{int(y):04d}-{int(m):02d}-{int(day):02d} {int(p[0]):02d}:{p[1]}:{sec}"
    return s[:19]


stations = {}
n = bad = backwards = 0
files = sorted(glob.glob(raw + "/*.zip"))
MEMBER = re.compile(r"(\d{6})-citibike-tripdata(?:\.csv)?(?:_(\d+))?\.csv$")


def month_members(names):
    """The members that hold each month once, as (month, part, name), in time order. The bundles repeat data: 2018 has every
    month as one root-level file and again as parts in a month directory (April also as root-level parts); 2017 has only the
    month directories, in parts. A month's whole file wins; otherwise its parts, in part order."""
    whole, parts = {}, {}
    for name in names:
        if "MACOSX" in name or not name.endswith(".csv"):
            continue
        m = MEMBER.search(os.path.basename(name))
        if not m:
            raise SystemExit("unknown member " + name)
        month, part = m.group(1), m.group(2)
        if part is None:
            whole[month] = name
        else:
            root = name.count("/") <= 1
            parts.setdefault(month, {}).setdefault(root, []).append((int(part), name))
    out = []
    for month in sorted(set(whole) | set(parts)):
        if month in whole:
            out.append((month, 0, whole[month]))
        else:
            # Parts of one kind only: the month directory's, else the root's.
            chosen = parts[month].get(False) or parts[month][True]
            out += [(month, p, nm) for p, nm in sorted(chosen)]
    return out


def bundle_members(z):
    """(month, part, opener) of a yearly bundle, in time order. A 2020-style bundle holds one zip per month."""
    nested = [n for n in z.namelist() if n.endswith(".zip") and "MACOSX" not in n]
    if nested:
        out = []
        for n in sorted(nested):
            month = os.path.basename(n)[:6]
            if month > until:
                continue
            inner = zipfile.ZipFile(io.BytesIO(z.read(n)))
            for m, p, name in month_members(inner.namelist()):
                out.append((m, p, inner, name))
        return out
    return [(m, p, z, name) for m, p, name in month_members(z.namelist()) if m <= until]


monthly = {}
with open(out + "/trip.csv", "w") as g:
    g.write("from,to,vf,vt,bike,dur\n")
    for f in files:
        with zipfile.ZipFile(f) as z:
            for month, part, holder, name in bundle_members(z):
                before = n
                with holder.open(name) as h:
                    r = csv.reader(io.TextIOWrapper(h, encoding="utf-8", errors="replace", newline=""))
                    head = [c.strip().lower().replace(" ", "") for c in next(r)]
                    idx = {c: i for i, c in enumerate(head)}
                    get = lambda *keys: next(idx[k] for k in keys if k in idx)
                    a, b, s, e = get("startstationid"), get("endstationid"), get("starttime"), get("stoptime")
                    d, bike = get("tripduration"), get("bikeid")
                    an, al, ao = get("startstationname"), get("startstationlatitude"), get("startstationlongitude")
                    bn, bl, bo = get("endstationname"), get("endstationlatitude"), get("endstationlongitude")
                    for row in r:
                        try:
                            u, v = int(row[a]), int(row[b])
                            vf, vt = ts(row[s]), ts(row[e])
                            if u not in stations:
                                stations[u] = (row[an], float(row[al]), float(row[ao]))
                            if v not in stations:
                                stations[v] = (row[bn], float(row[bl]), float(row[bo]))
                            bk, dur = int(row[bike]), int(row[d])
                        except (ValueError, IndexError):
                            bad += 1
                            continue
                        # On the night the clocks go back a stop can read earlier than its start: no valid period.
                        if vt <= vf:
                            backwards += 1
                            continue
                        g.write(f"{u},{v},{vf},{vt},{bk},{dur}\n")
                        n += 1
                monthly[month] = monthly.get(month, 0) + n - before
                print(name, n, flush=True)
with open(out + "/station.csv", "w", newline="") as g:
    w = csv.writer(g)
    w.writerow(["id", "name", "lat", "lon", "cellId"])
    for k, (nm, la, lo) in sorted(stations.items()):
        cell = int(math.floor((la - 40.5) / 0.005)) * 1000 + int(math.floor((lo + 74.2) / 0.005))
        w.writerow([k, nm.replace('"', "").replace(",", " "), la, lo, cell])
print("trips", n, "rejected", bad, "stop_not_after_start", backwards, "stations", len(stations))
with open(out + "/INFO", "w") as g:
    g.write(f"trips {n} rejected {bad} stop_not_after_start {backwards} stations {len(stations)} files {len(files)}\n")
    for k in sorted(monthly):
        g.write(f"{k} {monthly[k]}\n")
