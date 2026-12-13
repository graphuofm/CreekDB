"""creekdb: GPU graph database client.

    import creekdb
    db = creekdb.Database()                      # in-memory; creekdb.Database("path", gpu_memory_limit=1 << 30)
    conn = creekdb.Connection(db)
    result = conn.execute("MATCH (p:Person) WHERE p.age > $a RETURN p.name, p.age", {"a": 30})
    for name, age in result: ...

The C++ binding is `creekdb._creekdb`. This package adds the data interop on top of it:

    Results to frames   to_cudf (zero copy), to_arrow, to_pandas, to_polars, to_torch (zero copy)
    Frames into tables  conn.execute("COPY Person FROM $df", {"df": frame}), conn.copy_from,
                        conn.register + LOAD FROM name
    Graph objects       result.to_networkx, to_cugraph, to_pyg; conn.subgraph; conn.export_graph

pandas, polars, PyArrow, cuDF, cuGraph, NetworkX, PyTorch and PyG are imported only when asked for:
`import creekdb` needs none of them. Run with cuDF, cuGraph or torch in the same process only against
one copy of libcudf and libcuda runtime; `creekdb.check_single_libraries()` verifies it. See
tools/python/README.md.
"""
import atexit as _atexit
from importlib import import_module as _import_module


# The base needs libcudf, RMM and kvikio; every graph algorithm is built in. cuVS is used through a plug-in that
# the engine loads on first use (vector indexes); its wheels come with the extra creekdb[vector] and are loaded
# only then, so `import creekdb` stays small. No query loads the cuGraph plug-in any more (only the comparison
# tests do); the entry for it below stays while the plug-in and the extra creekdb[graph] do.
_BASE_WHEELS = ("rapids_logger", "librmm", "libkvikio", "libcudf")
_PLUGIN_WHEELS = {"cugraph": ("libraft", "libcuvs", "libcugraph"), "cuvs": ("libraft", "libcuvs")}


def _load_rapids_wheels(names):
    # RAPIDS pip wheels keep their libraries inside their own packages, out of the loader's path:
    # asking each for its library lets _creekdb link to the copy cuDF and cuGraph themselves use. Under
    # conda these modules do not exist and the env's lib directory is on the RUNPATH instead.
    for name in names:
        try:
            module = _import_module(name)
        except ModuleNotFoundError:
            continue
        load = getattr(module, "load_library", None)
        if load is not None:
            load()


def _load_nvrtc():
    # libcreekdb links libnvrtc.so.12 (the fused-expression JIT), which conda's libcudf does not, so libcudf's
    # wheel need not load it: load NVIDIA's wheel (nvidia-cuda-nvrtc-cu12, a dependency of creekdb) here, so
    # that the SONAME resolves. libnvrtc finds its builtins library in the same directory by itself.
    import ctypes
    import os
    from importlib.util import find_spec

    try:
        spec = find_spec("nvidia.cuda_nvrtc")
    except (ImportError, ValueError):
        return
    for directory in (spec.submodule_search_locations or []) if spec else []:
        path = os.path.join(directory, "lib", "libnvrtc.so.12")
        if os.path.isfile(path):
            ctypes.CDLL(path, mode=ctypes.RTLD_GLOBAL)
            return


def _preload_plugin(name):
    _load_rapids_wheels(_PLUGIN_WHEELS.get(name, ()))


_load_rapids_wheels(_BASE_WHEELS)
_load_nvrtc()

from ._creekdb import (  # noqa: E402
    Connection,
    Database,
    DeviceArray,
    PreparedStatement,
    QueryResult,
    __version__,
)
from . import frames, graphs  # noqa: E402
from .frames import check_single_libraries  # noqa: E402
from .graphs import CsrGraph, Subgraph  # noqa: E402

from ._creekdb import _add_plugin_path, _set_plugin_preload  # noqa: E402


def _connector_plugins():
    # creekdb[connectors]: the companion wheel creekdb_connectors holds the plug-ins of LOAD duckdb / sqlite /
    # postgres / httpfs / llm. The engine opens them on first use. Only the regular package installed next
    # to this one counts (both wheels install into the same site-packages): not whatever `creekdb_connectors`
    # sys.path finds first, which could be a directory in the working directory (a namespace package).
    import os

    ours = os.path.dirname(os.path.dirname(os.path.realpath(__file__)))
    directory = os.path.join(ours, "creekdb_connectors")
    if os.path.isfile(os.path.join(directory, "__init__.py")):
        _add_plugin_path(directory)


def _clear_plugin_preload():
    # At exit the engine must no longer call into Python to preload a plug-in.
    _set_plugin_preload(None)


_set_plugin_preload(_preload_plugin)
_atexit.register(_clear_plugin_preload)
_connector_plugins()
frames.install(Connection, QueryResult)
graphs.install(Connection, QueryResult)

__all__ = [
    "Connection",
    "CsrGraph",
    "Database",
    "DeviceArray",
    "PreparedStatement",
    "QueryResult",
    "Subgraph",
    "__version__",
    "check_single_libraries",
]
