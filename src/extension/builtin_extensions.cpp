// The preinstalled extensions of guide/09 XT-03 that other modules implement: their functions are
// registered by their owners (algo: graph algorithm procedures; fts, vector: index functions), so
// here they are only made known to INSTALL / LOAD / SHOW_OFFICIAL_EXTENSIONS. json lives in
// src/extension/json.
#include "extension/extension.h"

CREEKDB_BUILTIN_EXTENSION(algo, "Graph algorithms on projected graphs (PageRank, WCC, SCC, k-core, Louvain, ...)", true) {}

CREEKDB_BUILTIN_EXTENSION(fts, "Full-text search indexes (BM25)", true) {}

CREEKDB_BUILTIN_EXTENSION(vector, "Vector similarity search indexes", true) {}
