"""Tabular, Arrow, DuckDB, DataFrame, and xarray interoperability for `hydro`."""

from __future__ import annotations

from collections import deque
from collections.abc import Mapping
from typing import TYPE_CHECKING, Any, Literal, cast

import numpy as np

from ._core import depth_from_total_area
from ._time import (
    coerce_series_times,
    format_epoch_iso,
    is_datetime_sequence,
    parse_epoch,
    parse_timestamp_array,
)

if TYPE_CHECKING:
    import pandas as pd
    import polars as pl
    import pyarrow as pa
    import xarray as xr

    from . import Network, ReachEnd
    from ._core import Result


def result_to_dict(result: Result) -> dict[str, np.ndarray]:
    """Flatten a `Result` into time-major 1D NumPy columns."""
    time_count, gauge_count = result.stage.shape
    stations = result.stations
    times = np.repeat(np.asarray(result.times, dtype=np.float64), gauge_count)
    gauges = np.tile(np.array([s.name for s in stations], dtype=object), time_count)
    reaches = np.tile(
        np.array([s.location.reach if s.location is not None else None for s in stations], dtype=object),
        time_count,
    )
    distances = np.tile(
        np.array(
            [s.location.distance_m if s.location is not None else np.nan for s in stations],
            dtype=np.float64,
        ),
        time_count,
    )
    beds = np.tile(np.array([s.bed_m for s in stations], dtype=np.float64), time_count)
    out: dict[str, np.ndarray] = {}
    ts = result.timestamps
    if ts is not None:
        out["timestamp"] = np.repeat(ts, gauge_count)
    out.update(
        {
            "time_s": times,
            "gauge": gauges,
            "reach": reaches,
            "distance_m": distances,
            "bed_m": beds,
            "stage_m": np.ascontiguousarray(result.stage, dtype=np.float64).ravel(),
            "depth_m": np.ascontiguousarray(result.depth, dtype=np.float64).ravel(),
            "discharge_m3_s": np.ascontiguousarray(result.discharge, dtype=np.float64).ravel(),
            "velocity_m_s": np.ascontiguousarray(result.velocity, dtype=np.float64).ravel(),
            "froude": np.ascontiguousarray(result.froude, dtype=np.float64).ravel(),
        }
    )
    return out


def result_to_arrow(result: Result) -> pa.Table:
    """Convert a `Result` to a typed PyArrow table with solver run metadata."""
    import pyarrow as pa

    cols = result_to_dict(result)
    time_count = len(result.times)
    dist_null_mask = np.tile(
        np.array([s.location is None for s in result.stations], dtype=bool),
        time_count,
    )
    fields: list[pa.Field] = []
    arrays: list[pa.Array] = []
    if "timestamp" in cols:
        fields.append(pa.field("timestamp", pa.timestamp("ns", tz="UTC"), nullable=False))
        arrays.append(pa.array(cols["timestamp"], type=pa.timestamp("ns", tz="UTC")))
    fields.extend(
        [
            pa.field("time_s", pa.float64(), nullable=False),
            pa.field("gauge", pa.string(), nullable=False),
            pa.field("reach", pa.string(), nullable=True),
            pa.field("distance_m", pa.float64(), nullable=True),
            pa.field("bed_m", pa.float64(), nullable=False),
            pa.field("stage_m", pa.float64(), nullable=False),
            pa.field("depth_m", pa.float64(), nullable=False),
            pa.field("discharge_m3_s", pa.float64(), nullable=False),
            pa.field("velocity_m_s", pa.float64(), nullable=False),
            pa.field("froude", pa.float64(), nullable=False),
        ]
    )
    metadata = {
        "device": result.device,
        "steps": str(result.steps),
        "gpu_seconds": repr(result.gpu_seconds),
        "boundary_volume": repr(result.boundary_volume),
        "gross_boundary_volume": repr(result.gross_boundary_volume),
        "volume_residual": repr(result.volume_residual),
    }
    if result.epoch is not None:
        metadata["epoch"] = format_epoch_iso(result.epoch)
    schema = pa.schema(fields, metadata=metadata)
    arrays.extend(
        [
            pa.array(cols["time_s"], type=pa.float64()),
            pa.array(cols["gauge"], type=pa.string()),
            pa.array(cols["reach"], type=pa.string()),
            pa.array(cols["distance_m"], type=pa.float64(), mask=dist_null_mask),
            pa.array(cols["bed_m"], type=pa.float64()),
            pa.array(cols["stage_m"], type=pa.float64()),
            pa.array(cols["depth_m"], type=pa.float64()),
            pa.array(cols["discharge_m3_s"], type=pa.float64()),
            pa.array(cols["velocity_m_s"], type=pa.float64()),
            pa.array(cols["froude"], type=pa.float64()),
        ]
    )
    return pa.Table.from_arrays(arrays, schema=schema)


def result_to_dataframe(result: Result) -> pd.DataFrame:
    """Convert a `Result` to a tidy Pandas DataFrame."""
    import pandas as pd

    return pd.DataFrame(result_to_dict(result))


def result_to_polars(result: Result) -> pl.DataFrame:
    """Convert a `Result` to a tidy Polars DataFrame via Arrow."""
    import polars as pl

    df = pl.from_arrow(result_to_arrow(result))
    if not isinstance(df, pl.DataFrame):
        raise TypeError(f"expected Polars DataFrame from Arrow table, got {type(df).__name__}")
    return df


def result_to_xarray(result: Result) -> xr.Dataset:
    """Convert a `Result` to an xarray Dataset indexed by `(time, gauge)`."""
    import xarray as xr

    stations = result.stations
    coords: dict[str, Any] = {
        "time": ("time", np.asarray(result.times, dtype=np.float64), {"units": "s"}),
        "gauge": ("gauge", [s.name for s in stations]),
        "bed_m": ("gauge", np.array([s.bed_m for s in stations], dtype=np.float64), {"units": "m"}),
        "width_m": ("gauge", np.array([s.width_m for s in stations], dtype=np.float64), {"units": "m"}),
        "side_slope": ("gauge", np.array([s.side_slope for s in stations], dtype=np.float64)),
    }
    ts = result.timestamps
    if ts is not None:
        coords["timestamp"] = ("time", ts)
    if any(s.location is not None for s in stations):
        coords["reach"] = (
            "gauge",
            np.array([s.location.reach if s.location is not None else None for s in stations], dtype=object),
        )
        coords["distance_m"] = (
            "gauge",
            np.array(
                [s.location.distance_m if s.location is not None else np.nan for s in stations],
                dtype=np.float64,
            ),
            {"units": "m"},
        )
    attrs: dict[str, Any] = {
        "device": result.device,
        "steps": result.steps,
        "gpu_seconds": result.gpu_seconds,
        "boundary_volume": result.boundary_volume,
        "gross_boundary_volume": result.gross_boundary_volume,
        "volume_residual": result.volume_residual,
    }
    if result.epoch is not None:
        attrs["epoch"] = format_epoch_iso(result.epoch)
    return xr.Dataset(
        data_vars={
            "stage": (("time", "gauge"), result.stage, {"units": "m"}),
            "depth": (("time", "gauge"), result.depth, {"units": "m"}),
            "discharge": (("time", "gauge"), result.discharge, {"units": "m3 s-1"}),
            "velocity": (("time", "gauge"), result.velocity, {"units": "m s-1"}),
            "froude": (("time", "gauge"), result.froude, {"units": "1"}),
        },
        coords=coords,
        attrs=attrs,
    )


def _arrow_table_to_columns(pa_table: pa.Table) -> dict[str, np.ndarray]:
    import pyarrow as pa

    cols: dict[str, np.ndarray] = {}
    for name, chunked in zip(pa_table.column_names, pa_table.columns):
        dtype = chunked.type
        if pa.types.is_string(dtype) or pa.types.is_large_string(dtype) or pa.types.is_string_view(dtype):
            arr = np.array(chunked.to_pylist(), dtype=object)
        elif pa.types.is_timestamp(dtype):
            arr = chunked.cast(pa.timestamp("ns")).to_numpy(zero_copy_only=False)
        elif pa.types.is_decimal(dtype):
            arr = chunked.cast(pa.float64()).to_numpy(zero_copy_only=False)
        elif pa.types.is_null(dtype):
            arr = np.array([None] * len(chunked), dtype=object)
        elif pa.types.is_list(dtype) or pa.types.is_large_list(dtype):
            py_vals = chunked.to_pylist()
            arr = np.empty(len(py_vals), dtype=object)
            arr[:] = py_vals
        elif (pa.types.is_integer(dtype) or pa.types.is_boolean(dtype)) and chunked.null_count > 0:
            arr = np.array(chunked.to_pylist(), dtype=object)
        else:
            arr = chunked.to_numpy(zero_copy_only=False)
        cols[name] = arr
    return cols


def _extract_columns(table: Any, label: str) -> dict[str, np.ndarray]:
    """Normalize a mapping, DataFrame, GeoDataFrame, Arrow table, or DuckDB relation into 1D NumPy columns."""
    if isinstance(table, Mapping):
        cols: dict[str, np.ndarray] = {}
        lengths: set[int] = set()
        for key, value in table.items():
            if not isinstance(key, str):
                raise TypeError(f"{label} column names must be str, got {type(key).__name__}")
            if isinstance(value, (list, tuple)) and any(isinstance(v, (list, tuple, np.ndarray)) for v in value):
                arr = np.empty(len(value), dtype=object)
                arr[:] = list(value)
            else:
                arr = np.asarray(value)
            if arr.ndim != 1:
                raise ValueError(f"{label} column {key!r} must be 1D, got shape {arr.shape}")
            lengths.add(len(arr))
            cols[key] = arr
        if len(lengths) > 1:
            raise ValueError(f"{label} columns have inconsistent lengths: {sorted(lengths)}")
        return cols

    # Handle Pandas DataFrame / GeoPandas GeoDataFrame before Arrow PyCapsule so
    # Shapely geometry columns are skipped rather than triggering Arrow conversion errors.
    if hasattr(table, "active_geometry_name") or hasattr(table, "iloc"):
        cols = {}
        for col in table.columns:
            col_name = str(col)
            if col_name == "geometry" or getattr(type(table[col].dtype), "__name__", "") == "GeometryDtype":
                continue
            cols[col_name] = np.asarray(table[col].to_numpy())
        return cols

    if hasattr(table, "__arrow_c_stream__"):
        import pyarrow as pa

        return _arrow_table_to_columns(pa.table(table))

    if hasattr(table, "arrow"):
        import pyarrow as pa

        return _arrow_table_to_columns(pa.table(table.arrow()))

    if hasattr(table, "columns") and hasattr(table, "__getitem__"):
        cols = {}
        for col in table.columns:
            col_name = str(col)
            if col_name == "geometry":
                continue
            cols[col_name] = np.asarray(table[col])
        return cols

    raise TypeError(
        f"{label} must be a mapping, DataFrame, GeoDataFrame, Arrow table, or DuckDB relation; "
        f"got {type(table).__name__}"
    )


def _is_missing(value: Any) -> bool:
    if value is None or type(value).__name__ == "NAType":
        return True
    if isinstance(value, (float, np.floating)):
        return bool(np.isnan(value))
    return False


def _require_columns(cols: dict[str, np.ndarray], required: tuple[str, ...], label: str) -> None:
    missing = [name for name in required if name not in cols]
    if missing:
        raise ValueError(f"{label} table is missing required columns: {missing}")


def _row_count(cols: dict[str, np.ndarray]) -> int:
    if not cols:
        return 0
    return len(next(iter(cols.values())))


def _as_str_list(arr: np.ndarray, col: str, label: str, *, non_empty: bool = True) -> list[str]:
    out: list[str] = []
    for i, val in enumerate(arr.tolist()):
        if not isinstance(val, (str, np.str_)):
            raise ValueError(f"{label} column {col!r} row {i} must be str, got {val!r}")
        text = str(val)
        if non_empty and not text:
            raise ValueError(f"{label} column {col!r} row {i} must be non-empty")
        out.append(text)
    return out


def _as_optional_str_list(arr: np.ndarray, col: str, label: str) -> list[str | None]:
    out: list[str | None] = []
    for i, val in enumerate(arr.tolist()):
        if _is_missing(val):
            out.append(None)
            continue
        if not isinstance(val, (str, np.str_)):
            raise ValueError(f"{label} column {col!r} row {i} must be str, got {val!r}")
        text = str(val)
        if not text:
            raise ValueError(f"{label} column {col!r} row {i} must be non-empty")
        out.append(text)
    return out


def _as_optional_bool_list(arr: np.ndarray, col: str, label: str, *, default: bool = False) -> list[bool]:
    out: list[bool] = []
    for i, val in enumerate(arr.tolist()):
        if _is_missing(val):
            out.append(default)
            continue
        if isinstance(val, (bool, np.bool_)):
            out.append(bool(val))
            continue
        raise ValueError(f"{label} column {col!r} row {i} must be boolean, got {val!r}")
    return out


def _as_reach_end_list(arr: np.ndarray, col: str, label: str) -> list[ReachEnd]:
    out: list[ReachEnd] = []
    for i, val in enumerate(_as_str_list(arr, col, label)):
        if val == "left":
            out.append("left")
        elif val == "right":
            out.append("right")
        else:
            raise ValueError(f"{label} column {col!r} row {i} must be 'left' or 'right', got {val!r}")
    return out


def _as_float64_array(arr: np.ndarray, col: str, label: str) -> np.ndarray:
    if arr.dtype == np.bool_ or any(isinstance(v, (bool, np.bool_)) for v in arr.tolist()):
        raise ValueError(f"{label} column {col!r} must be numeric, not boolean")
    try:
        out = np.asarray(arr, dtype=np.float64)
    except (TypeError, ValueError) as exc:
        raise ValueError(f"{label} column {col!r} must be numeric: {exc}") from exc
    if not np.isfinite(out).all():
        raise ValueError(f"{label} column {col!r} must contain only finite values")
    return out


def _as_optional_float_list(arr: np.ndarray, col: str, label: str) -> list[float | None]:
    out: list[float | None] = []
    for i, val in enumerate(arr.tolist()):
        if _is_missing(val):
            out.append(None)
            continue
        if isinstance(val, (bool, np.bool_)):
            raise ValueError(f"{label} column {col!r} row {i} must be numeric, not boolean")
        try:
            num = float(val)
        except (TypeError, ValueError) as exc:
            raise ValueError(f"{label} column {col!r} row {i} must be numeric: {exc}") from exc
        if not np.isfinite(num):
            raise ValueError(f"{label} column {col!r} row {i} must be finite, got {val!r}")
        out.append(num)
    return out


def _as_int_array(arr: np.ndarray, col: str, label: str) -> np.ndarray:
    if arr.dtype == np.bool_:
        raise ValueError(f"{label} column {col!r} must contain integers, not booleans")
    if np.issubdtype(arr.dtype, np.integer):
        return arr.astype(np.int64, copy=False)
    out = np.empty(len(arr), dtype=np.int64)
    for i, val in enumerate(arr.tolist()):
        if _is_missing(val) or isinstance(val, (bool, np.bool_)):
            raise ValueError(f"{label} column {col!r} row {i} must be an integer, got {val!r}")
        if isinstance(val, (int, np.integer)):
            out[i] = int(val)
        elif isinstance(val, (float, np.floating)):
            if not np.isfinite(val) or float(val) != float(int(val)):
                raise ValueError(f"{label} column {col!r} row {i} must be an integer, got {val!r}")
            out[i] = int(val)
        else:
            raise ValueError(f"{label} column {col!r} row {i} must be an integer, got {val!r}")
    return out


def _endpoint_cell_props(net: Network, reach: str, end: ReachEnd) -> tuple[float, float, float, float, float, float]:
    r_idx = list(net._reaches).index(reach)
    info = net._reaches[reach]
    local_i = 0 if end == "left" else info.count - 1
    c = net._cells[r_idx][local_i]
    st = net._initial[r_idx][local_i]
    dx = float(c["dx"])
    bed = float(c["bed"])
    width = float(c["width"])
    side = float(c["side_slope"])
    s_depth = float(c["storage_depth"])
    s_slope = float(c["storage_slope"])
    area = float(st["area"])
    depth = float(
        depth_from_total_area(
            np.asarray(area, dtype=np.float64),
            np.asarray(width, dtype=np.float64),
            np.asarray(side, dtype=np.float64),
            np.asarray(s_depth, dtype=np.float64),
            np.asarray(s_slope, dtype=np.float64),
        )
    )
    stage = bed + depth
    q = float(st["discharge"])
    return dx, bed, width, side, stage, q


def _wire_node_endpoints(net: Network, node: Any, endpoints: list[tuple[str, ReachEnd]]) -> None:
    degree = len(endpoints)
    if degree == 1:
        return
    if degree == 2:
        (r1, e1), (r2, e2) = endpoints
        if e1 == "right" and e2 == "left":
            net.add_link(r1, r2)
            return
        if e1 == "left" and e2 == "right":
            net.add_link(r2, r1)
            return
        raise ValueError(
            f"node {node!r} has degree 2 with opposing reach orientations {endpoints!r}; "
            "orient serial reaches consistently (upstream 'right' into downstream 'left')"
        )
    if degree == 3:
        (r1, e1), (r2, e2), (r3, e3) = endpoints
        net.add_junction(r1, e1, r2, e2, r3, e3)
        return

    rights = deque(r for r, e in endpoints if e == "right")
    lefts = deque(r for r, e in endpoints if e == "left")
    if not rights or not lefts:
        raise ValueError(
            f"node {node!r} has degree {degree} with all {endpoints[0][1]!r} reach ends; "
            "junctions require both 'left' and 'right' reach ends"
        )

    coupler_dx = min(_endpoint_cell_props(net, r, e)[0] for r, e in endpoints)
    safe_tag = "".join(ch if ch.isalnum() else "_" for ch in str(node)) or "hub"
    coupler_idx = 0

    def next_coupler_name() -> str:
        nonlocal coupler_idx
        while True:
            cand = f"__junction_{safe_tag}_{coupler_idx}"
            coupler_idx += 1
            if cand not in net._reaches:
                return cand

    while len(rights) + len(lefts) > 3:
        c_name = next_coupler_name()
        if len(rights) >= len(lefts):
            r_a = rights.popleft()
            r_b = rights.popleft()
            _, bed_a, w_a, side_a, stg_a, q_a = _endpoint_cell_props(net, r_a, "right")
            _, bed_b, w_b, side_b, stg_b, q_b = _endpoint_cell_props(net, r_b, "right")
            bed_c = min(bed_a, bed_b)
            stg_c = max(bed_c, 0.5 * (stg_a + stg_b))
            q_c = (q_a + q_b) if stg_c > bed_c else 0.0
            net.add_reach(
                c_name,
                dx=coupler_dx,
                bed=bed_c,
                width=w_a + w_b,
                side_slope=0.5 * (side_a + side_b),
                manning=0.0,
                initial_stage=stg_c,
                initial_discharge=q_c,
                cells=1,
            )
            net.add_junction(r_a, "right", r_b, "right", c_name, "left")
            rights.append(c_name)
        else:
            l_a = lefts.popleft()
            l_b = lefts.popleft()
            _, bed_a, w_a, side_a, stg_a, q_a = _endpoint_cell_props(net, l_a, "left")
            _, bed_b, w_b, side_b, stg_b, q_b = _endpoint_cell_props(net, l_b, "left")
            bed_c = min(bed_a, bed_b)
            stg_c = max(bed_c, 0.5 * (stg_a + stg_b))
            q_c = (q_a + q_b) if stg_c > bed_c else 0.0
            net.add_reach(
                c_name,
                dx=coupler_dx,
                bed=bed_c,
                width=w_a + w_b,
                side_slope=0.5 * (side_a + side_b),
                manning=0.0,
                initial_stage=stg_c,
                initial_discharge=q_c,
                cells=1,
            )
            net.add_junction(c_name, "right", l_a, "left", l_b, "left")
            lefts.append(c_name)

    if len(rights) == 2:
        net.add_junction(rights[0], "right", rights[1], "right", lefts[0], "left")
    else:
        net.add_junction(rights[0], "right", lefts[0], "left", lefts[1], "left")


def _apply_pointer_topology(
    net: Network,
    cols: dict[str, np.ndarray],
    ordered_reaches: list[str],
    known_reaches: set[str],
) -> None:
    n_rows = _row_count(cols)
    reach_names = _as_str_list(cols["reach"], "reach", "reaches")
    raw_targets = cols["to_reach"].tolist()

    seen_reaches: set[str] = set()
    directed_edges: list[tuple[str, str]] = []
    seen_edges: set[tuple[str, str]] = set()

    for i in range(n_rows):
        src = reach_names[i]
        if src not in known_reaches:
            raise ValueError(f"unknown reach {src!r} in reaches table")
        seen_reaches.add(src)
        raw_dst = raw_targets[i]
        if _is_missing(raw_dst) or raw_dst == "":
            continue
        if isinstance(raw_dst, (list, tuple, np.ndarray)):
            dst_items = list(raw_dst)
        else:
            dst_items = [raw_dst]

        for item in dst_items:
            if _is_missing(item) or item == "":
                continue
            if not isinstance(item, (str, np.str_)):
                raise ValueError(f"reaches column 'to_reach' row {i} must contain str targets, got {item!r}")
            dst = str(item)
            if dst not in known_reaches:
                raise ValueError(f"unknown to_reach {dst!r} for reach {src!r} in reaches table")
            if dst == src:
                raise ValueError(f"reach {src!r} has self-loop in reaches table")
            edge = (src, dst)
            if edge in seen_edges:
                raise ValueError(f"duplicate directed reach edge {edge!r} in reaches table")
            seen_edges.add(edge)
            seen_reaches.add(dst)
            directed_edges.append(edge)

    missing_reaches = sorted(known_reaches - seen_reaches)
    if missing_reaches:
        raise ValueError(f"reaches missing from reaches table: {missing_reaches}")

    all_endpoints: list[tuple[str, ReachEnd]] = []
    for r in ordered_reaches:
        all_endpoints.append((r, "left"))
        all_endpoints.append((r, "right"))

    parent: dict[tuple[str, ReachEnd], tuple[str, ReachEnd]] = {ep: ep for ep in all_endpoints}

    def find(ep: tuple[str, ReachEnd]) -> tuple[str, ReachEnd]:
        while parent[ep] != ep:
            parent[ep] = parent[parent[ep]]
            ep = parent[ep]
        return ep

    for src, dst in directed_edges:
        ra = find((src, "right"))
        rb = find((dst, "left"))
        if ra != rb:
            parent[rb] = ra

    groups: dict[tuple[str, ReachEnd], list[tuple[str, ReachEnd]]] = {}
    for ep in all_endpoints:
        groups.setdefault(find(ep), []).append(ep)

    for root, endpoints in groups.items():
        _wire_node_endpoints(net, f"{root[0]}:{root[1]}", endpoints)


def _apply_reach_topology(net: Network, reaches: Any, ordered_reaches: list[str]) -> None:
    known_reaches = set(ordered_reaches)
    cols = _extract_columns(reaches, "reaches")
    has_nodes = "from_node" in cols or "to_node" in cols
    has_pointer = "to_reach" in cols
    if has_nodes and has_pointer:
        raise ValueError("reaches table must specify either ('from_node', 'to_node') or 'to_reach', not both")
    if has_pointer:
        _require_columns(cols, ("reach", "to_reach"), "reaches")
        _apply_pointer_topology(net, cols, ordered_reaches, known_reaches)
        return

    _require_columns(cols, ("reach", "from_node", "to_node"), "reaches")
    n_rows = _row_count(cols)
    reach_names = _as_str_list(cols["reach"], "reach", "reaches")
    from_nodes = cols["from_node"].tolist()
    to_nodes = cols["to_node"].tolist()

    seen_reaches: set[str] = set()
    node_endpoints: dict[Any, list[tuple[str, ReachEnd]]] = {}
    for i in range(n_rows):
        reach = reach_names[i]
        if reach not in known_reaches:
            raise ValueError(f"unknown reach {reach!r} in reaches table")
        if reach in seen_reaches:
            raise ValueError(f"duplicate reach {reach!r} in reaches table")
        seen_reaches.add(reach)

        u = from_nodes[i]
        v = to_nodes[i]
        if _is_missing(u) or isinstance(u, (bool, np.bool_)) or (isinstance(u, str) and not u):
            raise ValueError(f"reaches table has invalid from_node {u!r} for reach {reach!r}")
        if _is_missing(v) or isinstance(v, (bool, np.bool_)) or (isinstance(v, str) and not v):
            raise ValueError(f"reaches table has invalid to_node {v!r} for reach {reach!r}")
        if u == v:
            raise ValueError(f"reach {reach!r} has self-loop on node {u!r}")

        node_endpoints.setdefault(u, []).append((reach, "left"))
        node_endpoints.setdefault(v, []).append((reach, "right"))

    missing_reaches = sorted(known_reaches - seen_reaches)
    if missing_reaches:
        raise ValueError(f"reaches missing from reaches table: {missing_reaches}")

    for node, endpoints in node_endpoints.items():
        _wire_node_endpoints(net, node, endpoints)


def _apply_links(net: Network, links: Any) -> None:
    cols = _extract_columns(links, "links")
    _require_columns(cols, ("upstream_reach", "downstream_reach"), "links")
    n_rows = _row_count(cols)
    up = _as_str_list(cols["upstream_reach"], "upstream_reach", "links")
    dn = _as_str_list(cols["downstream_reach"], "downstream_reach", "links")
    for i in range(n_rows):
        net.add_link(up[i], dn[i])


def _apply_junctions(net: Network, junctions: Any) -> None:
    cols = _extract_columns(junctions, "junctions")
    _require_columns(cols, ("reach_1", "end_1", "reach_2", "end_2", "reach_3", "end_3"), "junctions")
    n_rows = _row_count(cols)
    r1 = _as_str_list(cols["reach_1"], "reach_1", "junctions")
    e1 = _as_reach_end_list(cols["end_1"], "end_1", "junctions")
    r2 = _as_str_list(cols["reach_2"], "reach_2", "junctions")
    e2 = _as_reach_end_list(cols["end_2"], "end_2", "junctions")
    r3 = _as_str_list(cols["reach_3"], "reach_3", "junctions")
    e3 = _as_reach_end_list(cols["end_3"], "end_3", "junctions")
    for i in range(n_rows):
        net.add_junction(r1[i], e1[i], r2[i], e2[i], r3[i], e3[i])


def _extract_series_time_seconds(cols: dict[str, np.ndarray], epoch: np.datetime64 | None, label: str) -> np.ndarray:
    has_time_s = "time_s" in cols
    has_ts = "timestamp" in cols
    if has_time_s == has_ts:
        raise ValueError(f"{label} table must contain exactly one of 'time_s' or 'timestamp'")
    if has_ts:
        raw_ts = cols["timestamp"]
        if len(raw_ts) == 0:
            return np.empty(0, dtype=np.float64)
        if not is_datetime_sequence(raw_ts):
            raise ValueError(f"{label} column 'timestamp' must contain datetime or ISO-8601 values")
        return coerce_series_times(raw_ts, epoch, label=f"{label}.timestamp")
    raw_t = cols["time_s"]
    if len(raw_t) > 0 and is_datetime_sequence(raw_t):
        return coerce_series_times(raw_t, epoch, label=f"{label}.time_s")
    return _as_float64_array(raw_t, "time_s", label)


def _series_table_group_min_timestamps(table: Any, label: str, group_keys: tuple[str, ...]) -> list[np.datetime64]:
    cols = _extract_columns(table, label)
    has_time_s = "time_s" in cols
    has_ts = "timestamp" in cols
    if has_time_s == has_ts:
        raise ValueError(f"{label} table must contain exactly one of 'time_s' or 'timestamp'")
    col_name = "timestamp" if has_ts else "time_s"
    raw_vals = cols[col_name]
    if len(raw_vals) == 0:
        return []
    if not is_datetime_sequence(raw_vals):
        if has_ts:
            raise ValueError(f"{label} column 'timestamp' must contain datetime or ISO-8601 values")
        return []
    ts_ns = parse_timestamp_array(raw_vals, label=f"{label}.{col_name}")
    groups: dict[tuple[Any, ...], np.datetime64] = {}
    for i in range(len(ts_ns)):
        key = tuple(cols[k][i] if k in cols else None for k in group_keys)
        val = np.datetime64(ts_ns[i], "ns")
        if key not in groups or val < groups[key]:
            groups[key] = val
    return list(groups.values())


def _resolve_table_epoch(
    epoch: Any,
    primary_table: Any,
    boundary_series: Any,
    source_series: Any,
) -> np.datetime64 | None:
    if epoch is not None:
        return parse_epoch(epoch)
    meta = getattr(getattr(primary_table, "schema", None), "metadata", None)
    if meta and b"epoch" in meta:
        return parse_epoch(meta[b"epoch"].decode("utf-8"))

    mins: list[np.datetime64] = []
    if boundary_series is not None:
        mins.extend(_series_table_group_min_timestamps(boundary_series, "boundary_series", ("reach", "end")))
    if source_series is not None:
        mins.extend(
            _series_table_group_min_timestamps(
                source_series,
                "source_series",
                ("name", "reach", "distance_m", "start_m", "end_m"),
            )
        )
    if mins:
        return max(mins)
    return None


def _apply_boundaries(net: Network, boundaries: Any, boundary_series: Any) -> None:
    boundary_rows: dict[tuple[str, ReachEnd], tuple[str, float | None, float, float, float]] = {}
    if boundaries is not None:
        b_cols = _extract_columns(boundaries, "boundaries")
        _require_columns(b_cols, ("reach", "end", "kind"), "boundaries")
        n_rows = _row_count(b_cols)
        b_reaches = _as_str_list(b_cols["reach"], "reach", "boundaries")
        b_ends = _as_reach_end_list(b_cols["end"], "end", "boundaries")
        b_kinds = _as_str_list(b_cols["kind"], "kind", "boundaries")
        b_base = _as_optional_float_list(b_cols["base"], "base", "boundaries") if "base" in b_cols else [None] * n_rows
        b_amp = (
            _as_optional_float_list(b_cols["amplitude"], "amplitude", "boundaries")
            if "amplitude" in b_cols
            else [0.0] * n_rows
        )
        b_start = (
            _as_optional_float_list(b_cols["start"], "start", "boundaries") if "start" in b_cols else [0.0] * n_rows
        )
        b_dur = (
            _as_optional_float_list(b_cols["duration"], "duration", "boundaries")
            if "duration" in b_cols
            else [0.0] * n_rows
        )
        for i in range(n_rows):
            key = (b_reaches[i], b_ends[i])
            if key in boundary_rows:
                raise ValueError(f"duplicate boundary entry for {key!r}")
            kind = b_kinds[i]
            if kind not in ("wall", "stage", "discharge"):
                raise ValueError(f"boundary {key!r} kind must be 'wall', 'stage', or 'discharge', got {kind!r}")
            amp = b_amp[i]
            start = b_start[i]
            dur = b_dur[i]
            boundary_rows[key] = (
                kind,
                b_base[i],
                0.0 if amp is None else amp,
                0.0 if start is None else start,
                0.0 if dur is None else dur,
            )

    series_groups: dict[tuple[str, ReachEnd], tuple[str | None, list[float], list[float]]] = {}
    if boundary_series is not None:
        s_cols = _extract_columns(boundary_series, "boundary_series")
        _require_columns(s_cols, ("reach", "end", "value"), "boundary_series")
        n_rows = _row_count(s_cols)
        s_reaches = _as_str_list(s_cols["reach"], "reach", "boundary_series")
        s_ends = _as_reach_end_list(s_cols["end"], "end", "boundary_series")
        s_times = _extract_series_time_seconds(s_cols, net.epoch, "boundary_series")
        s_values = _as_float64_array(s_cols["value"], "value", "boundary_series")
        s_kinds = _as_str_list(s_cols["kind"], "kind", "boundary_series") if "kind" in s_cols else None
        for i in range(n_rows):
            key = (s_reaches[i], s_ends[i])
            row_kind: str | None = None
            if s_kinds is not None:
                row_kind = s_kinds[i]
                if row_kind not in ("stage", "discharge"):
                    raise ValueError(f"boundary_series {key!r} kind must be 'stage' or 'discharge', got {row_kind!r}")
            if key not in series_groups:
                series_groups[key] = (row_kind, [], [])
            else:
                prev_kind = series_groups[key][0]
                if prev_kind != row_kind:
                    raise ValueError(f"boundary_series {key!r} has inconsistent kinds: {prev_kind!r} vs {row_kind!r}")
            series_groups[key][1].append(float(s_times[i]))
            series_groups[key][2].append(float(s_values[i]))

    for key, (series_kind, times_list, values_list) in series_groups.items():
        reach, end = key
        b_entry = boundary_rows.get(key)
        if b_entry is not None:
            b_kind, b_base, b_amp, b_start, b_dur = b_entry
            if b_kind == "wall":
                raise ValueError(f"boundary {key!r} cannot be both 'wall' and in boundary_series")
            if series_kind is not None and series_kind != b_kind:
                raise ValueError(f"boundary {key!r} has conflicting kinds: {b_kind!r} vs {series_kind!r}")
            if b_amp != 0.0:
                raise ValueError(f"boundary {key!r} in boundary_series must have pulse amplitude == 0, got {b_amp}")
            if b_start != 0.0 or b_dur != 0.0 or (b_base is not None and b_base != 0.0):
                raise ValueError(
                    f"boundary {key!r} in boundary_series must not specify non-zero pulse base/start/duration"
                )
            resolved_kind = b_kind
        else:
            if series_kind is None:
                raise ValueError(f"boundary_series {key!r} requires a 'kind' column or matching row in boundaries")
            resolved_kind = series_kind

        t_arr = np.asarray(times_list, dtype=np.float64)
        v_arr = np.asarray(values_list, dtype=np.float64)
        order = np.argsort(t_arr, kind="stable")
        net.add_series_boundary(
            reach,
            end,
            cast(Literal["stage", "discharge"], resolved_kind),
            times=t_arr[order],
            values=v_arr[order],
        )

    for key, (b_kind, b_base, b_amp, b_start, b_dur) in boundary_rows.items():
        if key in series_groups:
            continue
        reach, end = key
        if b_kind == "wall":
            if (b_base is not None and b_base != 0.0) or b_amp != 0.0 or b_start != 0.0 or b_dur != 0.0:
                raise ValueError(f"wall boundary {key!r} must not specify non-zero pulse parameters")
            net.add_wall(reach, end)
            continue
        if b_base is None:
            raise ValueError(f"pulse boundary {key!r} requires a finite 'base' value")
        net.add_pulse_boundary(
            reach,
            end,
            cast(Literal["stage", "discharge"], b_kind),
            base=b_base,
            amplitude=b_amp,
            start=b_start,
            duration=b_dur,
        )


def _apply_sources(net: Network, sources: Any, source_series: Any) -> None:
    if sources is not None:
        cols = _extract_columns(sources, "sources")
        _require_columns(cols, ("reach", "base"), "sources")
        n_rows = _row_count(cols)
        reaches = _as_str_list(cols["reach"], "reach", "sources")
        bases = _as_float64_array(cols["base"], "base", "sources")
        names = _as_optional_str_list(cols["name"], "name", "sources") if "name" in cols else [None] * n_rows
        distances = (
            _as_optional_float_list(cols["distance_m"], "distance_m", "sources")
            if "distance_m" in cols
            else [None] * n_rows
        )
        starts_m = (
            _as_optional_float_list(cols["start_m"], "start_m", "sources") if "start_m" in cols else [None] * n_rows
        )
        ends_m = _as_optional_float_list(cols["end_m"], "end_m", "sources") if "end_m" in cols else [None] * n_rows
        per_meters = (
            _as_optional_bool_list(cols["per_meter"], "per_meter", "sources")
            if "per_meter" in cols
            else [False] * n_rows
        )
        amplitudes = (
            _as_optional_float_list(cols["amplitude"], "amplitude", "sources")
            if "amplitude" in cols
            else [0.0] * n_rows
        )
        starts = _as_optional_float_list(cols["start"], "start", "sources") if "start" in cols else [0.0] * n_rows
        durations = (
            _as_optional_float_list(cols["duration"], "duration", "sources") if "duration" in cols else [0.0] * n_rows
        )
        for i in range(n_rows):
            amp = amplitudes[i]
            start = starts[i]
            dur = durations[i]
            net.add_lateral_pulse(
                reaches[i],
                base=float(bases[i]),
                amplitude=0.0 if amp is None else amp,
                start=0.0 if start is None else start,
                duration=0.0 if dur is None else dur,
                distance_m=distances[i],
                start_m=starts_m[i],
                end_m=ends_m[i],
                per_meter=per_meters[i],
                name=names[i],
            )

    if source_series is not None:
        s_cols = _extract_columns(source_series, "source_series")
        _require_columns(s_cols, ("reach", "value"), "source_series")
        n_rows = _row_count(s_cols)
        s_reaches = _as_str_list(s_cols["reach"], "reach", "source_series")
        s_times = _extract_series_time_seconds(s_cols, net.epoch, "source_series")
        s_values = _as_float64_array(s_cols["value"], "value", "source_series")
        s_names = (
            _as_optional_str_list(s_cols["name"], "name", "source_series") if "name" in s_cols else [None] * n_rows
        )
        s_distances = (
            _as_optional_float_list(s_cols["distance_m"], "distance_m", "source_series")
            if "distance_m" in s_cols
            else [None] * n_rows
        )
        s_starts_m = (
            _as_optional_float_list(s_cols["start_m"], "start_m", "source_series")
            if "start_m" in s_cols
            else [None] * n_rows
        )
        s_ends_m = (
            _as_optional_float_list(s_cols["end_m"], "end_m", "source_series") if "end_m" in s_cols else [None] * n_rows
        )
        s_per_meters = (
            _as_optional_bool_list(s_cols["per_meter"], "per_meter", "source_series")
            if "per_meter" in s_cols
            else [False] * n_rows
        )

        series_groups: dict[
            tuple[Any, ...],
            tuple[str | None, str, float | None, float | None, float | None, bool, list[float], list[float]],
        ] = {}
        for i in range(n_rows):
            row_name = s_names[i]
            target = (s_reaches[i], s_distances[i], s_starts_m[i], s_ends_m[i], s_per_meters[i])
            key: tuple[Any, ...] = ("named", row_name) if row_name is not None else ("unnamed", *target)
            if key not in series_groups:
                series_groups[key] = (row_name, *target, [], [])
            else:
                _, prev_r, prev_d, prev_s, prev_e, prev_pm, _, _ = series_groups[key]
                if (prev_r, prev_d, prev_s, prev_e, prev_pm) != target:
                    raise ValueError(f"source_series {row_name!r} has inconsistent target specification")
            series_groups[key][6].append(float(s_times[i]))
            series_groups[key][7].append(float(s_values[i]))

        for group_name, reach, distance_m, start_m, end_m, per_meter, times_list, values_list in series_groups.values():
            t_arr = np.asarray(times_list, dtype=np.float64)
            v_arr = np.asarray(values_list, dtype=np.float64)
            order = np.argsort(t_arr, kind="stable")
            net.add_lateral_series(
                reach,
                times=t_arr[order],
                values=v_arr[order],
                distance_m=distance_m,
                start_m=start_m,
                end_m=end_m,
                per_meter=per_meter,
                name=group_name,
            )


def _apply_gauges(net: Network, gauges: Any) -> None:
    cols = _extract_columns(gauges, "gauges")
    has_name = "name" in cols
    has_gauge = "gauge" in cols
    if has_name == has_gauge:
        raise ValueError("gauges table must contain exactly one of 'name' or 'gauge'")
    name_col = "name" if has_name else "gauge"
    _require_columns(cols, (name_col, "reach", "distance_m"), "gauges")
    n_rows = _row_count(cols)
    names = _as_str_list(cols[name_col], name_col, "gauges")
    reaches = _as_str_list(cols["reach"], "reach", "gauges")
    distances = _as_float64_array(cols["distance_m"], "distance_m", "gauges")
    for i in range(n_rows):
        net.add_gauge(names[i], reaches[i], float(distances[i]))


def network_from_tables(
    cls: type[Network],
    cells: Any,
    *,
    reaches: Any = None,
    junctions: Any = None,
    links: Any = None,
    boundaries: Any = None,
    boundary_series: Any = None,
    gauges: Any = None,
    sources: Any = None,
    source_series: Any = None,
    epoch: Any = None,
) -> Network:
    """Build a validated `Network` from tabular inputs (dicts, DataFrames, Arrow, DuckDB)."""
    if reaches is not None and (junctions is not None or links is not None):
        raise ValueError("specify either reaches (node/pointer topology) or explicit junctions/links, not both")

    resolved_epoch = _resolve_table_epoch(epoch, cells, boundary_series, source_series)

    cell_cols = _extract_columns(cells, "cells")
    _require_columns(cell_cols, ("reach", "dx", "bed", "width"), "cells")
    has_stage = "initial_stage" in cell_cols
    has_area = "initial_area" in cell_cols
    if has_stage == has_area:
        raise ValueError("cells table must contain exactly one of 'initial_stage' or 'initial_area'")

    n_rows = _row_count(cell_cols)
    if n_rows == 0:
        raise ValueError("cells table must not be empty")

    reach_names = _as_str_list(cell_cols["reach"], "reach", "cells")
    dx_col = _as_float64_array(cell_cols["dx"], "dx", "cells")
    bed_col = _as_float64_array(cell_cols["bed"], "bed", "cells")
    width_col = _as_float64_array(cell_cols["width"], "width", "cells")
    side_col = _as_float64_array(cell_cols["side_slope"], "side_slope", "cells") if "side_slope" in cell_cols else None
    manning_col = _as_float64_array(cell_cols["manning"], "manning", "cells") if "manning" in cell_cols else None
    s_depth_col = (
        _as_float64_array(cell_cols["storage_depth"], "storage_depth", "cells")
        if "storage_depth" in cell_cols
        else None
    )
    s_slope_col = (
        _as_float64_array(cell_cols["storage_slope"], "storage_slope", "cells")
        if "storage_slope" in cell_cols
        else None
    )
    q_col = (
        _as_float64_array(cell_cols["initial_discharge"], "initial_discharge", "cells")
        if "initial_discharge" in cell_cols
        else None
    )
    init_col_name = "initial_stage" if has_stage else "initial_area"
    init_col = _as_float64_array(cell_cols[init_col_name], init_col_name, "cells")

    reach_rows: dict[str, list[int]] = {}
    if "cell_index" in cell_cols:
        cell_idx_col = _as_int_array(cell_cols["cell_index"], "cell_index", "cells")
        for i, r in enumerate(reach_names):
            reach_rows.setdefault(r, []).append(i)
        for r, idxs in reach_rows.items():
            idx_arr = cell_idx_col[idxs]
            order = np.argsort(idx_arr, kind="stable")
            if not np.array_equal(idx_arr[order], np.arange(len(idxs), dtype=np.int64)):
                raise ValueError(f"cell_index for reach {r!r} must form 0..{len(idxs) - 1} with no gaps or duplicates")
            reach_rows[r] = [idxs[int(k)] for k in order]
    else:
        prev_reach: str | None = None
        for i, r in enumerate(reach_names):
            if r != prev_reach:
                if r in reach_rows:
                    raise ValueError(
                        f"reach {r!r} rows in cells are not contiguous; provide 'cell_index' or group reach rows"
                    )
                reach_rows[r] = []
                prev_reach = r
            reach_rows[r].append(i)

    net = cls(epoch=resolved_epoch)
    for r, idxs in reach_rows.items():
        sl = np.asarray(idxs, dtype=np.intp)
        net.add_reach(
            r,
            dx=dx_col[sl],
            bed=bed_col[sl],
            width=width_col[sl],
            side_slope=side_col[sl] if side_col is not None else 0.0,
            manning=manning_col[sl] if manning_col is not None else 0.0,
            storage_depth=s_depth_col[sl] if s_depth_col is not None else 0.0,
            storage_slope=s_slope_col[sl] if s_slope_col is not None else 0.0,
            initial_discharge=q_col[sl] if q_col is not None else 0.0,
            initial_stage=init_col[sl] if has_stage else None,
            initial_area=init_col[sl] if has_area else None,
        )

    if reaches is not None:
        _apply_reach_topology(net, reaches, list(reach_rows))
    else:
        if junctions is not None:
            _apply_junctions(net, junctions)
        if links is not None:
            _apply_links(net, links)

    _apply_boundaries(net, boundaries, boundary_series)
    _apply_sources(net, sources, source_series)
    if gauges is not None:
        _apply_gauges(net, gauges)

    net._validate_ports_assigned()
    return net


def network_to_tables(network: Network) -> dict[str, pa.Table]:
    """Export a `Network` into PyArrow tables compatible with `Network.from_tables(**tables)`."""
    import pyarrow as pa

    from ._core import DISCHARGE_BOUNDARY, STAGE_BOUNDARY, WALL_BOUNDARY

    reach_names: list[str] = []
    cell_indices: list[np.ndarray] = []
    port_to_endpoint: dict[int, tuple[str, ReachEnd]] = {}
    for name, info in network._reaches.items():
        reach_names.extend([name] * info.count)
        cell_indices.append(np.arange(info.count, dtype=np.int64))
        port_to_endpoint[info.left_port] = (name, "left")
        port_to_endpoint[info.right_port] = (name, "right")

    if network._cells:
        cells_arr = np.concatenate(network._cells)
        init_arr = np.concatenate(network._initial)
        cell_index_arr = np.concatenate(cell_indices)
    else:
        cells_arr = np.empty(
            0,
            dtype=np.dtype(
                [
                    ("dx", np.float64),
                    ("bed", np.float64),
                    ("width", np.float64),
                    ("side_slope", np.float64),
                    ("manning", np.float64),
                    ("storage_depth", np.float64),
                    ("storage_slope", np.float64),
                ]
            ),
        )
        init_arr = np.empty(0, dtype=np.dtype([("area", np.float64), ("discharge", np.float64)]))
        cell_index_arr = np.empty(0, dtype=np.int64)

    cells_table = pa.table(
        {
            "reach": pa.array(reach_names, type=pa.string()),
            "cell_index": pa.array(cell_index_arr, type=pa.int64()),
            "dx": pa.array(cells_arr["dx"], type=pa.float64()),
            "bed": pa.array(cells_arr["bed"], type=pa.float64()),
            "width": pa.array(cells_arr["width"], type=pa.float64()),
            "side_slope": pa.array(cells_arr["side_slope"], type=pa.float64()),
            "manning": pa.array(cells_arr["manning"], type=pa.float64()),
            "storage_depth": pa.array(cells_arr["storage_depth"], type=pa.float64()),
            "storage_slope": pa.array(cells_arr["storage_slope"], type=pa.float64()),
            "initial_area": pa.array(init_arr["area"], type=pa.float64()),
            "initial_discharge": pa.array(init_arr["discharge"], type=pa.float64()),
        }
    )
    if network.epoch is not None:
        cells_table = cells_table.replace_schema_metadata({"epoch": format_epoch_iso(network.epoch)})

    j_r1, j_e1, j_r2, j_e2, j_r3, j_e3 = [], [], [], [], [], []
    for p1, p2, p3 in network._junctions:
        r1, e1 = port_to_endpoint[p1]
        r2, e2 = port_to_endpoint[p2]
        r3, e3 = port_to_endpoint[p3]
        j_r1.append(r1)
        j_e1.append(e1)
        j_r2.append(r2)
        j_e2.append(e2)
        j_r3.append(r3)
        j_e3.append(e3)

    junctions_table = pa.table(
        {
            "reach_1": pa.array(j_r1, type=pa.string()),
            "end_1": pa.array(j_e1, type=pa.string()),
            "reach_2": pa.array(j_r2, type=pa.string()),
            "end_2": pa.array(j_e2, type=pa.string()),
            "reach_3": pa.array(j_r3, type=pa.string()),
            "end_3": pa.array(j_e3, type=pa.string()),
        }
    )

    kind_names = {
        DISCHARGE_BOUNDARY: "discharge",
        STAGE_BOUNDARY: "stage",
        WALL_BOUNDARY: "wall",
    }
    all_samples = np.concatenate(network._boundary_samples) if network._boundary_samples else None

    b_reach, b_end, b_kind, b_base, b_amp, b_start, b_dur = [], [], [], [], [], [], []
    s_reach, s_end, s_kind, s_time, s_value = [], [], [], [], []
    for port, kind_id, base, amplitude, start, duration, first_sample, sample_count in network._boundaries:
        reach, end = port_to_endpoint[port]
        kind = kind_names[kind_id]
        if sample_count == 0:
            b_reach.append(reach)
            b_end.append(end)
            b_kind.append(kind)
            b_base.append(base)
            b_amp.append(amplitude)
            b_start.append(start)
            b_dur.append(duration)
        else:
            assert all_samples is not None
            chunk = all_samples[first_sample : first_sample + sample_count]
            s_reach.extend([reach] * sample_count)
            s_end.extend([end] * sample_count)
            s_kind.extend([kind] * sample_count)
            s_time.append(chunk["time"])
            s_value.append(chunk["value"])

    boundaries_table = pa.table(
        {
            "reach": pa.array(b_reach, type=pa.string()),
            "end": pa.array(b_end, type=pa.string()),
            "kind": pa.array(b_kind, type=pa.string()),
            "base": pa.array(b_base, type=pa.float64()),
            "amplitude": pa.array(b_amp, type=pa.float64()),
            "start": pa.array(b_start, type=pa.float64()),
            "duration": pa.array(b_dur, type=pa.float64()),
        }
    )
    boundary_series_table = pa.table(
        {
            "reach": pa.array(s_reach, type=pa.string()),
            "end": pa.array(s_end, type=pa.string()),
            "kind": pa.array(s_kind, type=pa.string()),
            "time_s": pa.array(np.concatenate(s_time) if s_time else np.empty(0, dtype=np.float64), type=pa.float64()),
            "value": pa.array(np.concatenate(s_value) if s_value else np.empty(0, dtype=np.float64), type=pa.float64()),
        }
    )

    gauges_table = pa.table(
        {
            "name": pa.array([g.name for g in network._gauges], type=pa.string()),
            "reach": pa.array([g.reach for g in network._gauges], type=pa.string()),
            "distance_m": pa.array([g.distance_m for g in network._gauges], type=pa.float64()),
        }
    )

    out: dict[str, pa.Table] = {
        "cells": cells_table,
        "junctions": junctions_table,
        "boundaries": boundaries_table,
        "boundary_series": boundary_series_table,
        "gauges": gauges_table,
    }
    if network._serial_links:
        out["links"] = pa.table(
            {
                "upstream_reach": pa.array([u for u, _ in network._serial_links], type=pa.string()),
                "downstream_reach": pa.array([d for _, d in network._serial_links], type=pa.string()),
            }
        )
    if not network._lateral_sources:
        return out

    ls_name: list[str] = []
    ls_reach: list[str] = []
    ls_dist: list[float | None] = []
    ls_start_m: list[float | None] = []
    ls_end_m: list[float | None] = []
    ls_per_meter: list[bool] = []
    ls_base: list[float] = []
    ls_amp: list[float] = []
    ls_start: list[float] = []
    ls_dur: list[float] = []

    lss_name: list[str] = []
    lss_reach: list[str] = []
    lss_dist: list[float | None] = []
    lss_start_m: list[float | None] = []
    lss_end_m: list[float | None] = []
    lss_per_meter: list[bool] = []
    lss_time: list[np.ndarray] = []
    lss_value: list[np.ndarray] = []

    for spec in network._lateral_sources:
        dist_val: float | None = spec.start_m if spec.is_point else None
        start_val: float | None = None if spec.is_point else spec.start_m
        end_val: float | None = None if spec.is_point else spec.end_m
        if spec.sample_count == 0:
            ls_name.append(spec.name)
            ls_reach.append(spec.reach)
            ls_dist.append(dist_val)
            ls_start_m.append(start_val)
            ls_end_m.append(end_val)
            ls_per_meter.append(spec.per_meter)
            ls_base.append(spec.base)
            ls_amp.append(spec.amplitude)
            ls_start.append(spec.start)
            ls_dur.append(spec.duration)
        else:
            assert all_samples is not None
            chunk = all_samples[spec.first_sample : spec.first_sample + spec.sample_count]
            lss_name.extend([spec.name] * spec.sample_count)
            lss_reach.extend([spec.reach] * spec.sample_count)
            lss_dist.extend([dist_val] * spec.sample_count)
            lss_start_m.extend([start_val] * spec.sample_count)
            lss_end_m.extend([end_val] * spec.sample_count)
            lss_per_meter.extend([spec.per_meter] * spec.sample_count)
            lss_time.append(chunk["time"])
            lss_value.append(chunk["value"])

    out["sources"] = pa.table(
        {
            "name": pa.array(ls_name, type=pa.string()),
            "reach": pa.array(ls_reach, type=pa.string()),
            "distance_m": pa.array(ls_dist, type=pa.float64()),
            "start_m": pa.array(ls_start_m, type=pa.float64()),
            "end_m": pa.array(ls_end_m, type=pa.float64()),
            "per_meter": pa.array(ls_per_meter, type=pa.bool_()),
            "base": pa.array(ls_base, type=pa.float64()),
            "amplitude": pa.array(ls_amp, type=pa.float64()),
            "start": pa.array(ls_start, type=pa.float64()),
            "duration": pa.array(ls_dur, type=pa.float64()),
        }
    )
    out["source_series"] = pa.table(
        {
            "name": pa.array(lss_name, type=pa.string()),
            "reach": pa.array(lss_reach, type=pa.string()),
            "distance_m": pa.array(lss_dist, type=pa.float64()),
            "start_m": pa.array(lss_start_m, type=pa.float64()),
            "end_m": pa.array(lss_end_m, type=pa.float64()),
            "per_meter": pa.array(lss_per_meter, type=pa.bool_()),
            "time_s": pa.array(
                np.concatenate(lss_time) if lss_time else np.empty(0, dtype=np.float64),
                type=pa.float64(),
            ),
            "value": pa.array(
                np.concatenate(lss_value) if lss_value else np.empty(0, dtype=np.float64),
                type=pa.float64(),
            ),
        }
    )
    return out
