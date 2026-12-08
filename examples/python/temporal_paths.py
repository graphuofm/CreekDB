# %% [markdown]
# # Temporal paths
#
# A path through a timetable only counts if every hop leaves after the previous one arrives. Plain
# reachability does not know that. Here a small flight network shows the difference, the batched
# temporal search, and how the results reach cuDF and pandas without leaving the GPU first.

# %%
import creekdb
import pandas as pd

db = creekdb.Database(gpu_memory_limit=1 << 30)
conn = creekdb.Connection(db)

# %% [markdown]
# ## Load the timetable from pandas
#
# `EVENT TIME (ts)` makes the rel table a temporal graph by itself. `ts` here counts minutes.

# %%
airports = pd.DataFrame({"id": [0, 1, 2, 3, 4], "code": ["SFO", "DEN", "ORD", "JFK", "BOS"]})
flights = pd.DataFrame(
    {
        "src": [0, 1, 1, 2, 2, 3, 0],
        "dst": [1, 2, 3, 3, 4, 4, 3],
        "ts": [100, 250, 90, 300, 700, 800, 600],
        "seats": [180, 150, 120, 200, 90, 70, 220],
    }
)
conn.execute("CREATE NODE TABLE Airport(id INT64 PRIMARY KEY, code STRING)")
conn.execute("CREATE REL TABLE Flight(FROM Airport TO Airport, ts INT64, seats INT64, EVENT TIME (ts))")
conn.copy_from("Airport", airports)
conn.copy_from("Flight", flights)

# %% [markdown]
# ## Reachable, or reachable in time?
#
# `IS_TIME_RESPECTING(p)` tests a path; `ARRIVAL`, `DEPARTURE`, `TRAVEL_TIME` and `WAITS` read its times.

# %%
paths = conn.execute(
    """
    MATCH p = (a:Airport {code: 'SFO'})-[:Flight*1..3]->(b:Airport)
    RETURN b.code AS dest, [n IN nodes(p) | n.code] AS route, DEPARTURE(p) AS leaves, ARRIVAL(p) AS arrives,
           TRAVEL_TIME(p) AS minutes, WAITS(p) AS waits, IS_TIME_RESPECTING(p) AS in_time
    ORDER BY dest, leaves, arrives
    """
).to_pandas()
paths

# %%
# SFO -> DEN at 100, then DEN -> JFK at 90 leaves before the plane lands.
missed = paths[(paths["dest"] == "JFK") & (paths["minutes"] < 0)]
assert not missed["in_time"].any()
assert paths["in_time"].sum() < len(paths)

# %% [markdown]
# ## Earliest arrival, as a path pattern
#
# `TEMPORAL EARLIEST FROM t` keeps the first arrival per destination instead of enumerating paths.

# %%
earliest = conn.execute(
    """
    MATCH p = (a:Airport {code: 'SFO'})-[e:Flight* TEMPORAL EARLIEST FROM 0 1..4]->(b:Airport)
    RETURN b.code AS dest, ARRIVAL(p) AS arrival ORDER BY dest
    """
).get_all()
earliest

# %%
assert dict(map(tuple, earliest)) == {"BOS": 700, "DEN": 100, "JFK": 300, "ORD": 250}

# %% [markdown]
# ## Many searches at once
#
# `T_REACH` answers a batch of seeds in one kernel-driven frontier run. Column `q` says which seed a row
# belongs to, and the result goes to cuDF as it sits on the GPU. A seed reaches itself, at its own time.

# %%
frame = conn.execute(
    """
    CALL T_REACH('Flight', seeds := [{v: 0, t0: 0}, {v: 0, t0: 150}, {v: 1, t0: 0}, {v: 2, t0: 500}])
    RETURN q, node.code AS dest, arrival, hops ORDER BY q, dest
    """
).to_cudf()
frame

# %%
per_seed = frame.groupby("q").agg({"dest": "count", "arrival": "max"}).sort_index()
per_seed

# %%
# The seed leaving SFO at 150 has missed the 100 to DEN; only the direct 600 to JFK is left.
second = frame[(frame["q"] == 1) & (frame["hops"] > 0)].to_pandas()
assert list(second["dest"]) == ["BOS", "JFK"] and list(second["arrival"]) == [800, 600]

# %% [markdown]
# ## A deadline, from Python parameters
#
# Seeds and deadlines are ordinary parameters, so one prepared statement serves a whole batch.

# %%
statement = conn.prepare(
    "CALL T_REACH('Flight', seeds := [{v: 0, t0: 0, deadline: $deadline}], mode := 'DEADLINE') RETURN node.code AS dest"
)
batch = conn.execute_batch(statement, [{"deadline": d} for d in (50, 120, 400, 900)]).to_pandas()
reached = batch.groupby("q")["dest"].apply(sorted).to_dict()
reached

# %%
assert reached[0] == ["SFO"]
assert reached[1] == ["DEN", "SFO"]
assert reached[3] == ["BOS", "DEN", "JFK", "ORD", "SFO"]

# %%
conn.close()
db.close()
print("temporal_paths: ok")
