# Does a write through the exported (shared) topology reach the database file?
import shutil, os, sys
from common import *
path = os.path.join(os.path.dirname(os.path.abspath(__file__)), "inplace_db")
shutil.rmtree(path, ignore_errors=True)
if os.path.exists(path): os.remove(path)
db = creekdb.Database(path, gpu_memory_limit=GPU_MEMORY)
conn = creekdb.Connection(db)
conn.execute("CREATE NODE TABLE N(id INT64 PRIMARY KEY)")
conn.execute("CREATE REL TABLE E(FROM N TO N)")
conn.copy_from("N", pd.DataFrame({"id": list(range(20))}))
conn.copy_from("E", pd.DataFrame({"src": [i for i in range(20) for j in (1, 2, 5)], "dst": [(i + j) % 20 for i in range(20) for j in (1, 2, 5)]}))
conn.execute("CHECKPOINT")
conn.execute("CALL PROJECT_GRAPH('G', ['N'], ['E'])")
q = "MATCH (a:N {id: 0})-[:E]->(b:N) RETURN b.id ORDER BY b.id"
print("before:", conn.execute(q).get_all())
g = conn.export_graph("G")
print("shares_storage", g.shares_storage)
g.to_torch()["indices"][0] = 17
torch.cuda.synchronize()
print("after the tensor write:", conn.execute(q).get_all())
conn.execute("MATCH (a:N {id: 3}), (b:N {id: 4}) CREATE (a)-[:E]->(b)")   # some write, so a checkpoint has work
conn.execute("CHECKPOINT")
del g
conn.close(); db.close()
db = creekdb.Database(path, gpu_memory_limit=GPU_MEMORY)
conn = creekdb.Connection(db)
print("after checkpoint, close and reopen:", conn.execute(q).get_all())
print("backward:", conn.execute("MATCH (a:N)-[:E]->(b:N {id: 17}) RETURN a.id ORDER BY a.id").get_all(), conn.execute("MATCH (a:N)-[:E]->(b:N {id: 1}) RETURN a.id ORDER BY a.id").get_all())
conn.close(); db.close()
shutil.rmtree(path, ignore_errors=True)
if os.path.exists(path): os.remove(path)
