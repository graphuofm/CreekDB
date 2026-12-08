"""Data frames in and out of the database (guide/05 AP-09).

Out:
    result.to_cudf()     zero copy: the DataFrame's columns are the result's device buffers
    result.to_torch(c)   zero copy over DLPack; numeric, BOOL and fixed-length list columns
    result.to_arrow()    host copy, PyArrow table
    result.to_pandas()   host copy; integers with NULLs keep their exact values (nullable dtypes)
    result.to_polars()   host copy

In:
    conn.execute("COPY Person FROM $df", {"df": frame})    also LOAD FROM $df
    conn.copy_from("Person", frame)
    conn.register("name", frame); conn.execute("LOAD FROM name RETURN *")

A frame is a pandas, polars, PyArrow or cuDF table, or anything with an Arrow PyCapsule method. cuDF
frames stay on the GPU; the others go through Arrow on the host and libcudf copies them to the GPU.
"""
import itertools
import os
import re
from importlib import import_module


def _need(module, what):
    try:
        return import_module(module)
    except ImportError as e:
        raise ImportError(f"{what} needs {module}, which is not installed: {e}") from e


# ------------------------------------------------------------------------------- results out


def to_arrow(self):
    """The result as a pyarrow.Table, copied to the host. The result stays readable. BLOB is binary,
    TIMESTAMP_TZ has zone UTC, a PERIOD is a struct (start, end) with NULL for an unbounded end, an
    INTERVAL a struct (months, days, micros), a MAP a list of (key, value) structs."""
    pa = _need("pyarrow", "to_arrow")
    table = pa.table(self)
    for i, logical in enumerate(self.get_column_data_types()):
        if logical == "TIMESTAMP_TZ":
            # to_arrow_schema has no time zones.
            field = table.schema.field(i)
            table = table.set_column(
                i,
                field.with_type(pa.timestamp(field.type.unit, tz="UTC")),
                table.column(i).cast(pa.timestamp(field.type.unit, tz="UTC")),
            )
        elif logical == "PERIOD":
            table = table.set_column(i, table.schema.field(i), _open_periods(pa, table.column(i)))
    return table


# The end of a PERIOD without one, on the device: INT64_MAX microseconds, which no datetime can hold.
_FOREVER = 2**63 - 1


def _open_periods(pa, column):
    """A PERIOD column with NULL for an unbounded end, as a Python value has None."""
    compute = import_module("pyarrow.compute")

    def fix(chunk):
        end = chunk.field("end")
        forever = pa.scalar(_FOREVER, pa.int64()).cast(end.type)
        fixed = compute.if_else(compute.equal(end, forever), pa.scalar(None, end.type), end)
        valid = compute.is_valid(chunk)
        return pa.StructArray.from_arrays(
            [chunk.field("start"), fixed], fields=[chunk.type.field(0), chunk.type.field(1)], mask=compute.invert(valid)
        )

    return pa.chunked_array([fix(chunk) for chunk in column.chunks], type=column.type)


def to_pandas(self):
    """The result as a pandas.DataFrame, copied to the host. A NULL in an integer column does not
    turn the column into floats: it gets a nullable dtype (Int64, ...). DECIMAL cells are
    decimal.Decimal, DATE cells datetime.date, TIMESTAMP columns datetime64[us], and nested cells
    are dicts and numpy arrays."""
    pd = _need("pandas", "to_pandas")
    pa = _need("pyarrow", "to_pandas")
    table = to_arrow(self)
    nullable = {
        pa.int8(): pd.Int8Dtype(),
        pa.int16(): pd.Int16Dtype(),
        pa.int32(): pd.Int32Dtype(),
        pa.int64(): pd.Int64Dtype(),
        pa.uint8(): pd.UInt8Dtype(),
        pa.uint16(): pd.UInt16Dtype(),
        pa.uint32(): pd.UInt32Dtype(),
        pa.uint64(): pd.UInt64Dtype(),
        pa.bool_(): pd.BooleanDtype(),
    }
    frame = table.to_pandas(integer_object_nulls=True)
    for name, column in zip(table.column_names, table.columns):
        if column.null_count > 0 and column.type in nullable:
            frame[name] = frame[name].astype(nullable[column.type])
    return frame


def to_polars(self):
    """The result as a polars.DataFrame, copied to the host."""
    pl = _need("polars", "to_polars")
    return pl.from_arrow(to_arrow(self))


def to_cudf(self):
    """The result as a cudf.DataFrame without copying: the frame's columns are the result's device
    buffers and keep them alive. BOOL columns are the exception: Arrow booleans are bits and cuDF's
    are bytes, so they are converted on the GPU. Writing into the frame writes into the result."""
    cudf = _need("cudf", "to_cudf")
    plc = _need("pylibcudf", "to_cudf")
    names = self.get_column_names()
    table = plc.Table.from_arrow(self)
    frame = cudf.DataFrame.from_pylibcudf(
        table, {"columns": names, "child_names": dict(zip(names, self._child_names()))}
    )
    return frame


def to_torch(self, column=None, *, device=None):
    """Columns as torch tensors over the same device memory (DLPack), or a dict of all columns when
    no column is given. Numeric, BOOL, DATE, TIMESTAMP and INTERNAL_ID columns give one dimension,
    list columns whose rows all have the same length give two (rows, elements). A column with NULLs
    is an error (a tensor has no validity): use coalesce() in the query. `device` moves the tensor."""
    torch = _need("torch", "to_torch")
    if column is None:
        return {n: to_torch(self, n, device=device) for n in self.get_column_names()}
    tensor = torch.from_dlpack(self.column_array(column))
    return tensor if device is None else tensor.to(device)


# -------------------------------------------------------------------------------- frames in


def _library(data):
    return type(data).__module__.split(".")[0]


def is_frame(data):
    """True for what register() takes: not for plain Python parameter values."""
    if _library(data) in ("pandas", "polars", "pyarrow", "cudf") and type(data).__name__ in (
        "DataFrame",
        "LazyFrame",
        "Series",
        "RecordBatch",
        "Table",
    ):
        return True
    return any(
        hasattr(data, method)
        for method in ("__arrow_c_stream__", "__arrow_c_array__", "__arrow_c_device_array__")
    )


# An Arrow type the engine can read, for one it cannot.
def _engine_arrow_type(pa, t):
    if pa.types.is_dictionary(t):
        return _engine_arrow_type(pa, t.value_type)
    if pa.types.is_fixed_size_list(t) or pa.types.is_large_list(t) or pa.types.is_list_view(t):
        return pa.list_(_engine_arrow_type(pa, t.value_type))
    if pa.types.is_list(t):
        return pa.list_(_engine_arrow_type(pa, t.value_type))
    if pa.types.is_struct(t):
        return pa.struct([f.with_type(_engine_arrow_type(pa, f.type)) for f in t])
    if pa.types.is_map(t):
        entry = pa.struct([("key", _engine_arrow_type(pa, t.key_type)), ("value", _engine_arrow_type(pa, t.item_type))])
        return pa.list_(entry)
    if pa.types.is_large_string(t) or pa.types.is_string_view(t):
        return pa.string()
    if pa.types.is_large_binary(t) or pa.types.is_binary_view(t) or pa.types.is_fixed_size_binary(t):
        return pa.binary()
    if pa.types.is_null(t):
        return pa.string()
    if pa.types.is_date64(t):
        return pa.date32()
    if pa.types.is_time(t):
        raise TypeError(f"a column of type {t} has no database type: cast it to a timestamp or to integers")
    return t


def _host_arrow(data):
    """A pyarrow.Table of the host frame, with types the engine reads."""
    pa = _need("pyarrow", "a frame on the host")
    library = _library(data)
    if library == "pandas":
        if isinstance(data, _need("pandas", "register").Series):
            data = data.to_frame()
        table = pa.Table.from_pandas(data, preserve_index=False)
    elif library == "polars":
        pl = import_module("polars")
        if isinstance(data, pl.LazyFrame):
            data = data.collect()
        if isinstance(data, pl.Series):
            data = data.to_frame()
        table = data.to_arrow()
    elif isinstance(data, pa.RecordBatch):
        table = pa.Table.from_batches([data])
    elif isinstance(data, pa.Table):
        table = data
    elif hasattr(data, "__arrow_c_stream__"):
        table = pa.table(data)
    elif hasattr(data, "__arrow_c_array__"):
        table = pa.Table.from_batches([pa.record_batch(data)])
    else:
        raise TypeError(f"cannot read a {type(data).__name__} as a table")
    wanted = pa.schema([f.with_type(_engine_arrow_type(pa, f.type)) for f in table.schema])
    if wanted != table.schema:
        # Maps have no direct cast: their entries are rebuilt.
        table = pa.table(
            [_conform_array(pa, column, field.type) for column, field in zip(table.columns, wanted)],
            schema=wanted,
        )
    return table


def _conform_array(pa, column, wanted):
    if column.type == wanted:
        return column
    if pa.types.is_map(column.type):
        return pa.chunked_array(
            [pa.array(chunk.to_pylist(), type=wanted) for chunk in column.chunks], type=wanted
        )
    if pa.types.is_dictionary(column.type):
        return _conform_array(pa, column.cast(column.type.value_type), wanted)
    if pa.types.is_null(column.type):
        return pa.nulls(len(column), type=wanted)
    return column.cast(wanted)


def _field_names(cudf, dtype):
    """The names inside a cuDF dtype, nested like a column: a dict for a struct, a one-entry list
    for a list column, None for the rest."""
    if isinstance(dtype, cudf.StructDtype):
        return {name: _field_names(cudf, field) for name, field in dtype.fields.items()}
    if isinstance(dtype, cudf.ListDtype):
        return [_field_names(cudf, dtype.element_type)]
    return None


def register(self, name, frame):
    """Makes a frame readable as `LOAD FROM name` and `COPY t FROM name` on this connection, until
    unregister_table(name) or the same name is registered again. The data is copied once, so the
    frame can change or go away afterwards."""
    library = _library(frame)
    if library == "cudf":
        cudf = _need("cudf", "register")
        if isinstance(frame, cudf.Series):
            frame = frame.to_frame()
        table, _ = frame.to_pylibcudf()
        self._register_device(
            name,
            table,
            [str(c) for c in frame.columns],
            [_field_names(cudf, t) for t in frame.dtypes],
        )
        return
    if hasattr(frame, "__arrow_c_device_array__") and not hasattr(frame, "__arrow_c_stream__"):
        self.register_table(name, frame)
        return
    if isinstance(frame, type(self)._result_type):
        self.register_table(name, frame)
        return
    pa = _need("pyarrow", "register")
    table = _host_arrow(frame)
    if table.num_rows == 0:
        self.register_arrow(name, pa.RecordBatch.from_pylist([], schema=table.schema))
    else:
        self._register_stream(name, table)


_copy_names = (f"_creekdb_copy_{i}" for i in itertools.count())


def copy_from(self, table, frame, **options):
    """COPY table FROM frame, in one statement: the frame's columns in the table's column order, or
    (FROM, TO, properties...) for a rel table. Keyword arguments are the COPY options, for example
    **{"from": "A", "to": "B"} for a rel table with several FROM-TO pairs."""
    name = next(_copy_names)
    register(self, name, frame)
    try:
        text = f"COPY {_table_name(table)} FROM ${name}"
        if options:
            text += " (" + ", ".join(f"{_option_name(k)} = {_option_literal(v)}" for k, v in options.items()) + ")"
        return self.execute(text)
    finally:
        self.unregister_table(name)


_PLAIN_NAME = re.compile(r"[A-Za-z_][A-Za-z0-9_]*\Z")


# A-6: nothing a caller passes is pasted into the statement as it is.
def _table_name(table):
    if not isinstance(table, str):
        raise TypeError("the table name must be a str")
    if _PLAIN_NAME.match(table):
        return table
    return "`" + table.replace("`", "``") + "`"


def _option_name(name):
    if not isinstance(name, str) or not _PLAIN_NAME.match(name):
        raise ValueError(f"not a COPY option name: {name!r}")
    return name


def _option_literal(value):
    if isinstance(value, bool):
        return "true" if value else "false"
    if isinstance(value, str):
        return "'" + value.replace("\\", "\\\\").replace("'", "\\'") + "'"
    if type(value) in (int, float):
        return repr(value)
    raise TypeError(f"a COPY option value must be a bool, int, float or str, not {type(value).__name__}")


def _execute(native):
    def execute(self, query, parameters=None):
        if not parameters or not isinstance(parameters, dict):
            return native(self, query, parameters)
        tables = {k.lstrip("$"): v for k, v in parameters.items() if is_frame(v)}
        if not tables:
            return native(self, query, parameters)
        others = {k: v for k, v in parameters.items() if not is_frame(v)}
        for name, frame in tables.items():
            register(self, name, frame)
        try:
            return native(self, query, others or None)
        finally:
            for name in tables:
                self.unregister_table(name)

    execute.__doc__ = (
        native.__doc__ or ""
    ) + "\nA parameter that is a frame is a client table for this statement: COPY t FROM $df, LOAD FROM $df."
    return execute


# -------------------------------------------------------------------- one copy of each library

# The libraries that must not be loaded twice: two libcudf means two RMM registries and columns one
# cannot free or read through the other.
_SINGLE = ("libcudf", "librmm", "libkvikio", "libcugraph", "libcuda", "libcudart", "libnvcomp", "libstdc++")


def loaded_libraries():
    """{library: [paths mapped into this process]} for the libraries that must be single."""
    paths = {name: set() for name in _SINGLE}
    with open(f"/proc/{os.getpid()}/maps") as maps:
        for line in maps:
            fields = line.split()
            if len(fields) < 6 or not fields[5].startswith("/"):
                continue
            base = fields[5].rsplit("/", 1)[1]
            match = re.match(r"(lib[A-Za-z_+-]*?)(?:\.|-[0-9a-f]{8})", base)
            if match and match.group(1) in paths:
                paths[match.group(1)].add(os.path.realpath(fields[5]))
    return {name: sorted(found) for name, found in paths.items()}


def check_single_libraries():
    """Raises RuntimeError unless every RAPIDS and CUDA library in this process is one file; returns
    {library: path} of those loaded."""
    loaded = loaded_libraries()
    twice = {name: paths for name, paths in loaded.items() if len(paths) > 1}
    if twice:
        raise RuntimeError(f"libraries loaded from more than one file: {twice}")
    return {name: paths[0] for name, paths in loaded.items() if paths}


def install(connection, result):
    connection._result_type = result
    connection.execute = _execute(connection.execute)
    connection.register = register
    connection.copy_from = copy_from
    result.to_arrow = to_arrow
    result.to_pandas = to_pandas
    result.to_polars = to_polars
    result.to_cudf = to_cudf
    result.to_torch = to_torch
    # The names other embedded graph databases use.
    result.get_as_arrow = to_arrow
    result.get_as_df = to_pandas
    result.get_as_pl = to_polars
