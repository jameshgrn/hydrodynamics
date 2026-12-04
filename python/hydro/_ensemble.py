"""Batched single-dispatch ensemble runner and table-driven parameter sweeps."""

from __future__ import annotations

from collections.abc import Sequence
from dataclasses import dataclass, replace
from pathlib import Path
from typing import TYPE_CHECKING, Any

import numpy as np

from ._core import (
    BOUNDARY_DTYPE,
    BOUNDARY_SAMPLE_DTYPE,
    CELL_DTYPE,
    DISCHARGE_BOUNDARY,
    JUNCTION_DTYPE,
    LATERAL_SOURCE_DTYPE,
    LINKS_DTYPE,
    PORT_BIT,
    PORT_DTYPE,
    STATE_DTYPE,
    WALL_BOUNDARY,
    Backend,
    Case,
    GaugeLocation,
    GaugeStation,
    Result,
    Scheme,
    depth_from_total_area,
    solve,
    total_area_from_depth,
)
from ._tabular import _as_float64_array, _as_str_list, _extract_columns, _row_count
from ._time import coerce_duration_seconds, format_epoch_iso

if TYPE_CHECKING:
    import pandas as pd
    import polars as pl
    import pyarrow as pa
    import xarray as xr

    from . import Network

__all__ = [
    "EnsembleResult",
    "solve_ensemble",
    "sweep_ensemble",
]

_CELL_INDEX_MASK = np.uint32(0x7FFFFFFF)
_PORT_BIT_U32 = np.uint32(PORT_BIT)

# Column validation bounds: (lower_bound, strict_inequality)
_COL_BOUNDS: dict[str, tuple[float | None, bool]] = {
    "manning_scale": (0.0, True),
    "manning": (0.0, False),
    "bed_offset": (None, False),
    "width_scale": (0.0, True),
    "inflow_scale": (0.0, False),
    "boundary_scale": (0.0, False),
    "lateral_scale": (0.0, False),
    "source_scale": (0.0, False),
}


@dataclass(frozen=True, slots=True)
class EnsembleResult:
    """Combined output of a batched multi-network or parameter-sweep simulation."""

    run_ids: tuple[str, ...]
    results: tuple[Result, ...]
    device: str
    steps: int
    gpu_seconds: float
    total_volume_residual: float

    def _stack_3d(self, attr: str) -> np.ndarray:
        if not self.results:
            raise ValueError("ensemble has no results")
        gauge_counts = {r.stage.shape[1] for r in self.results}
        if len(gauge_counts) > 1:
            raise ValueError(
                "3D array view requires uniform gauge count across ensemble members; "
                "use to_arrow() / to_dataframe() or results[i]"
            )
        time_counts = {r.stage.shape[0] for r in self.results}
        if len(time_counts) > 1:
            raise ValueError(
                "3D array view requires uniform time count across ensemble members; "
                "use to_arrow() / to_dataframe() or results[i]"
            )
        stacked = np.stack([getattr(r, attr) for r in self.results], axis=0)
        return np.ascontiguousarray(stacked, dtype=np.float64)

    @property
    def epoch(self) -> np.datetime64 | None:
        return self.results[0].epoch if self.results else None

    @property
    def timestamps(self) -> np.ndarray | None:
        ep = self.epoch
        if ep is None:
            return None
        offsets_ns = np.rint(self.times * 1e9).astype(np.int64).astype("timedelta64[ns]")
        return ep.astype("datetime64[ns]") + offsets_ns

    @property
    def times(self) -> np.ndarray:
        if not self.results:
            raise ValueError("ensemble has no results")
        time_counts = {len(r.times) for r in self.results}
        if len(time_counts) > 1:
            raise ValueError("times requires uniform time count across ensemble members")
        return np.asarray(self.results[0].times, dtype=np.float64)

    @property
    def stage(self) -> np.ndarray:
        return self._stack_3d("stage")

    @property
    def depth(self) -> np.ndarray:
        return self._stack_3d("depth")

    @property
    def discharge(self) -> np.ndarray:
        return self._stack_3d("discharge")

    @property
    def velocity(self) -> np.ndarray:
        return self._stack_3d("velocity")

    @property
    def froude(self) -> np.ndarray:
        return self._stack_3d("froude")

    def to_arrow(self) -> pa.Table:
        """Return a typed PyArrow table concatenating all ensemble member hydrographs."""
        import pyarrow as pa

        from ._tabular import result_to_arrow

        ep = self.epoch
        fields = [pa.field("run_id", pa.string(), nullable=False)]
        if ep is not None:
            fields.append(pa.field("timestamp", pa.timestamp("ns", tz="UTC"), nullable=False))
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
            "device": self.device,
            "steps": str(self.steps),
            "gpu_seconds": repr(self.gpu_seconds),
            "total_volume_residual": repr(self.total_volume_residual),
        }
        if ep is not None:
            metadata["epoch"] = format_epoch_iso(ep)
        schema = pa.schema(fields, metadata=metadata)
        if not self.results:
            return schema.empty_table()

        tables: list[pa.Table] = []
        for run_id, res in zip(self.run_ids, self.results):
            tbl = result_to_arrow(res)
            run_col = pa.array([run_id] * tbl.num_rows, type=pa.string())
            tables.append(pa.Table.from_arrays([run_col, *tbl.columns], schema=schema))
        return pa.concat_tables(tables)

    def __arrow_c_stream__(self, requested_schema: Any = None) -> Any:
        return self.to_arrow().__arrow_c_stream__(requested_schema=requested_schema)

    def to_dataframe(self) -> pd.DataFrame:
        """Return a tidy Pandas DataFrame concatenating all ensemble member hydrographs."""
        import pandas as pd

        from ._tabular import result_to_dict

        if not self.results:
            return pd.DataFrame(
                columns=pd.Index(
                    [
                        "run_id",
                        "time_s",
                        "gauge",
                        "reach",
                        "distance_m",
                        "bed_m",
                        "stage_m",
                        "depth_m",
                        "discharge_m3_s",
                        "velocity_m_s",
                        "froude",
                    ]
                )
            )
        frames: list[pd.DataFrame] = []
        for run_id, res in zip(self.run_ids, self.results):
            cols = result_to_dict(res)
            n_rows = len(cols["time_s"])
            frame_cols: dict[str, Any] = {"run_id": np.full(n_rows, run_id, dtype=object)}
            frame_cols.update(cols)
            frames.append(pd.DataFrame(frame_cols))
        return pd.concat(frames, ignore_index=True)

    def to_polars(self) -> pl.DataFrame:
        """Return a tidy Polars DataFrame via Arrow."""
        import polars as pl

        df = pl.from_arrow(self.to_arrow())
        if not isinstance(df, pl.DataFrame):
            raise TypeError(f"expected Polars DataFrame from Arrow table, got {type(df).__name__}")
        return df

    def to_xarray(self) -> xr.Dataset:
        """Return a 3D xarray Dataset indexed by `(run, time, gauge)`."""
        import xarray as xr

        stage = self.stage
        ref = self.results[0]
        ref_names = ref.gauge_names
        for res in self.results[1:]:
            if res.gauge_names != ref_names:
                raise ValueError(
                    "to_xarray() requires uniform gauge names across ensemble members; "
                    "use to_arrow() or to_dataframe() for heterogeneous gauges"
                )

        coords: dict[str, Any] = {
            "run": ("run", list(self.run_ids)),
            "time": ("time", self.times, {"units": "s"}),
            "gauge": ("gauge", list(ref_names)),
        }
        ts = self.timestamps
        if ts is not None:
            coords["timestamp"] = ("time", ts)
        beds = np.array([[s.bed_m for s in res.stations] for res in self.results], dtype=np.float64)
        widths = np.array([[s.width_m for s in res.stations] for res in self.results], dtype=np.float64)
        slopes = np.array([[s.side_slope for s in res.stations] for res in self.results], dtype=np.float64)

        coords["bed_m"] = (
            ("gauge", beds[0], {"units": "m"}) if np.all(beds == beds[0]) else (("run", "gauge"), beds, {"units": "m"})
        )
        coords["width_m"] = (
            ("gauge", widths[0], {"units": "m"})
            if np.all(widths == widths[0])
            else (("run", "gauge"), widths, {"units": "m"})
        )
        coords["side_slope"] = ("gauge", slopes[0]) if np.all(slopes == slopes[0]) else (("run", "gauge"), slopes)

        if any(s.location is not None for s in ref.stations):
            ref_locs = tuple(s.location for s in ref.stations)
            if all(tuple(s.location for s in res.stations) == ref_locs for res in self.results[1:]):
                coords["reach"] = (
                    "gauge",
                    np.array(
                        [s.location.reach if s.location is not None else None for s in ref.stations], dtype=object
                    ),
                )
                coords["distance_m"] = (
                    "gauge",
                    np.array(
                        [s.location.distance_m if s.location is not None else np.nan for s in ref.stations],
                        dtype=np.float64,
                    ),
                    {"units": "m"},
                )

        attrs: dict[str, Any] = {
            "device": self.device,
            "steps": self.steps,
            "gpu_seconds": self.gpu_seconds,
            "total_volume_residual": self.total_volume_residual,
        }
        if self.epoch is not None:
            attrs["epoch"] = format_epoch_iso(self.epoch)
        return xr.Dataset(
            data_vars={
                "stage": (("run", "time", "gauge"), stage, {"units": "m"}),
                "depth": (("run", "time", "gauge"), self.depth, {"units": "m"}),
                "discharge": (("run", "time", "gauge"), self.discharge, {"units": "m3 s-1"}),
                "velocity": (("run", "time", "gauge"), self.velocity, {"units": "m s-1"}),
                "froude": (("run", "time", "gauge"), self.froude, {"units": "1"}),
            },
            coords=coords,
            attrs=attrs,
        )


def _validate_run_ids(run_ids: Sequence[str] | None, count: int) -> tuple[str, ...]:
    if run_ids is None:
        return tuple(f"run_{i}" for i in range(count))
    resolved = tuple(run_ids)
    if len(resolved) != count:
        raise ValueError(f"run_ids length ({len(resolved)}) must match networks length ({count})")
    for i, rid in enumerate(resolved):
        if not isinstance(rid, str) or not rid:
            raise ValueError(f"run_ids[{i}] must be a non-empty str, got {rid!r}")
    if len(set(resolved)) != len(resolved):
        raise ValueError("run_ids must be unique")
    return resolved


def _pack_cases(cases: Sequence[Case]) -> tuple[Case, list[int], list[int]]:
    """Pack independent validated cases into a single contiguous Case with offset indices."""
    c_off = [0]
    p_off = [0]
    s_off = [0]
    g_off = [0]
    for case in cases:
        c_off.append(c_off[-1] + len(case.cells))
        p_off.append(p_off[-1] + len(case.ports))
        s_off.append(s_off[-1] + len(case.boundary_samples))
        g_off.append(g_off[-1] + len(case.gauges))

    cells = np.concatenate([c.cells for c in cases]) if cases else np.empty(0, dtype=CELL_DTYPE)
    initial = np.concatenate([c.initial for c in cases]) if cases else np.empty(0, dtype=STATE_DTYPE)

    links_parts: list[np.ndarray] = []
    ports_parts: list[np.ndarray] = []
    junc_parts: list[np.ndarray] = []
    bound_parts: list[np.ndarray] = []
    source_parts: list[np.ndarray] = []
    sample_parts: list[np.ndarray] = []
    gauge_parts: list[np.ndarray] = []

    for k, case in enumerate(cases):
        co = np.uint32(c_off[k])
        po = np.uint32(p_off[k])
        so = np.uint32(s_off[k])

        links_k = case.links.copy()
        for col in ("left", "right"):
            vals = links_k[col]
            is_port = (vals & _PORT_BIT_U32) != 0
            links_k[col] = np.where(is_port, _PORT_BIT_U32 | ((vals & _CELL_INDEX_MASK) + po), vals + co)
        links_parts.append(links_k)

        ports_k = case.ports.copy()
        ports_k["cell"] += co
        ports_parts.append(ports_k)

        if len(case.junctions):
            junc_k = case.junctions.copy()
            junc_k["ports"] += po
            junc_parts.append(junc_k)

        if len(case.boundaries):
            b_k = case.boundaries.copy()
            b_k["port"] += po
            has_series = b_k["sample_count"] > 0
            b_k["first_sample"] = np.where(has_series, b_k["first_sample"] + so, b_k["first_sample"])
            bound_parts.append(b_k)

        if len(case.sources):
            src_k = case.sources.copy()
            src_k["cell"] += co
            has_series = src_k["sample_count"] > 0
            src_k["first_sample"] = np.where(has_series, src_k["first_sample"] + so, src_k["first_sample"])
            source_parts.append(src_k)

        if len(case.boundary_samples):
            sample_parts.append(case.boundary_samples)

        if len(case.gauges):
            gauge_parts.append(case.gauges + co)

    packed = Case(
        cells=cells,
        initial=initial,
        links=np.concatenate(links_parts) if links_parts else np.empty(0, dtype=LINKS_DTYPE),
        ports=np.concatenate(ports_parts) if ports_parts else np.empty(0, dtype=PORT_DTYPE),
        junctions=np.concatenate(junc_parts) if junc_parts else np.empty(0, dtype=JUNCTION_DTYPE),
        boundaries=np.concatenate(bound_parts) if bound_parts else np.empty(0, dtype=BOUNDARY_DTYPE),
        gauges=np.concatenate(gauge_parts) if gauge_parts else np.empty(0, dtype=np.uint32),
        boundary_samples=np.concatenate(sample_parts) if sample_parts else np.empty(0, dtype=BOUNDARY_SAMPLE_DTYPE),
        sources=np.concatenate(source_parts) if source_parts else np.empty(0, dtype=LATERAL_SOURCE_DTYPE),
    )
    return packed, c_off, g_off


def _unpack_member_result(
    net: Network,
    case: Case,
    raw: Result,
    raw_stage: np.ndarray,
    raw_discharge: np.ndarray,
    final_area: np.ndarray,
    final_discharge: np.ndarray,
) -> Result:
    from . import _lerp_gauge_series, _lerp_scalar

    stations = tuple(
        GaugeStation(
            name=g.name,
            bed_m=(
                float(case.cells["bed"][g.left_cell])
                if g.right_cell is None
                else _lerp_scalar(
                    float(case.cells["bed"][g.left_cell]),
                    float(case.cells["bed"][g.right_cell]),
                    g.weight,
                )
            ),
            width_m=(
                float(case.cells["width"][g.left_cell])
                if g.right_cell is None
                else _lerp_scalar(
                    float(case.cells["width"][g.left_cell]),
                    float(case.cells["width"][g.right_cell]),
                    g.weight,
                )
            ),
            side_slope=(
                float(case.cells["side_slope"][g.left_cell])
                if g.right_cell is None
                else _lerp_scalar(
                    float(case.cells["side_slope"][g.left_cell]),
                    float(case.cells["side_slope"][g.right_cell]),
                    g.weight,
                )
            ),
            location=GaugeLocation(reach=g.reach, distance_m=g.distance_m),
            storage_depth_m=(
                float(case.cells["storage_depth"][g.left_cell])
                if g.right_cell is None
                else _lerp_scalar(
                    float(case.cells["storage_depth"][g.left_cell]),
                    float(case.cells["storage_depth"][g.right_cell]),
                    g.weight,
                )
            ),
            storage_slope=(
                float(case.cells["storage_slope"][g.left_cell])
                if g.right_cell is None
                else _lerp_scalar(
                    float(case.cells["storage_slope"][g.left_cell]),
                    float(case.cells["storage_slope"][g.right_cell]),
                    g.weight,
                )
            ),
        )
        for g in net._gauges
    )

    stage = np.ascontiguousarray(raw_stage, dtype=np.float64)
    discharge = np.ascontiguousarray(raw_discharge, dtype=np.float64)
    if net._gauges and any(g.right_cell is not None for g in net._gauges):
        left_idx = np.empty(len(net._gauges), dtype=np.intp)
        right_idx = np.empty(len(net._gauges), dtype=np.intp)
        weights = np.empty(len(net._gauges), dtype=np.float64)
        cursor = 0
        for i, g in enumerate(net._gauges):
            left_idx[i] = cursor
            if g.right_cell is None:
                right_idx[i] = cursor
                weights[i] = 0.0
                cursor += 1
            else:
                right_idx[i] = cursor + 1
                weights[i] = g.weight
                cursor += 2
        stage = _lerp_gauge_series(stage, left_idx, right_idx, weights)
        discharge = _lerp_gauge_series(discharge, left_idx, right_idx, weights)

    return replace(
        raw,
        stage=stage,
        discharge=discharge,
        final_area=np.ascontiguousarray(final_area, dtype=np.float64),
        final_discharge=np.ascontiguousarray(final_discharge, dtype=np.float64),
        stations=stations,
        epoch=net.epoch,
    )


def solve_ensemble(
    networks: Sequence[Network],
    *,
    run_ids: Sequence[str] | None = None,
    duration: Any,
    sample_interval: Any,
    max_step: float = 180.0,
    cfl: float = 0.45,
    backend: Backend = "auto",
    scheme: Scheme = "second",
    cpu_threads: int = 0,
    batch_steps: int = 0,
    metallib: str | Path | None = None,
) -> EnsembleResult:
    """Pack independent `Network` realizations into one `Case` and solve in a single dispatch."""
    networks_list = list(networks)
    if not networks_list:
        raise ValueError("networks must not be empty")

    first_epoch = networks_list[0].epoch
    for idx, net_item in enumerate(networks_list[1:], start=1):
        if net_item.epoch != first_epoch:
            raise ValueError(
                f"all networks in solve_ensemble must share the same epoch; "
                f"networks[0].epoch={first_epoch!r} != networks[{idx}].epoch={net_item.epoch!r}"
            )

    dur_s = coerce_duration_seconds(duration, name="duration")
    interval_s = coerce_duration_seconds(sample_interval, name="sample_interval")
    resolved_run_ids = _validate_run_ids(run_ids, len(networks_list))
    cases = [net.to_case() for net in networks_list]
    packed_case, c_off, g_off = _pack_cases(cases)

    raw = solve(
        packed_case,
        duration=dur_s,
        sample_interval=interval_s,
        max_step=max_step,
        cfl=cfl,
        backend=backend,
        scheme=scheme,
        cpu_threads=cpu_threads,
        batch_steps=batch_steps,
        metallib=metallib,
    )

    member_results = tuple(
        _unpack_member_result(
            net=net,
            case=case,
            raw=raw,
            raw_stage=raw.stage[:, g_off[k] : g_off[k + 1]],
            raw_discharge=raw.discharge[:, g_off[k] : g_off[k + 1]],
            final_area=raw.final_area[c_off[k] : c_off[k + 1]],
            final_discharge=raw.final_discharge[c_off[k] : c_off[k + 1]],
        )
        for k, (net, case) in enumerate(zip(networks_list, cases))
    )

    return EnsembleResult(
        run_ids=resolved_run_ids,
        results=member_results,
        device=raw.device,
        steps=raw.steps,
        gpu_seconds=raw.gpu_seconds,
        total_volume_residual=raw.volume_residual,
    )


def _validated_param_array(arr: np.ndarray, col: str, kind: str) -> np.ndarray:
    vals = _as_float64_array(arr, col, "parameters")
    lower, strict = _COL_BOUNDS[kind]
    if lower is not None:
        if strict and (vals <= lower).any():
            raise ValueError(f"parameters column {col!r} must be > {lower}")
        if not strict and (vals < lower).any():
            raise ValueError(f"parameters column {col!r} must be >= {lower}")
    return vals


def _clone_network(base: Network) -> Network:
    from . import Network

    net = Network(epoch=base.epoch)
    net._reaches = dict(base._reaches)
    net._cells = [arr.copy() for arr in base._cells]
    net._initial = [arr.copy() for arr in base._initial]
    net._links = [arr.copy() for arr in base._links]
    net._ports = list(base._ports)
    net._serial_links = list(getattr(base, "_serial_links", ()))
    net._junctions = list(base._junctions)
    net._boundaries = list(base._boundaries)
    net._boundary_samples = [arr.copy() for arr in base._boundary_samples]
    net._boundary_sample_count = base._boundary_sample_count
    net._assigned_ports = set(base._assigned_ports)
    net._gauges = list(base._gauges)
    net._gauge_names = set(base._gauge_names)
    net._lateral_sources = list(getattr(base, "_lateral_sources", ()))
    net._lateral_names = set(getattr(base, "_lateral_names", ()))
    net._cell_count = base._cell_count
    return net


def sweep_ensemble(
    base_network: Network,
    parameters: Any,
    *,
    duration: Any,
    sample_interval: Any,
    max_step: float = 180.0,
    cfl: float = 0.45,
    backend: Backend = "auto",
    scheme: Scheme = "second",
    cpu_threads: int = 0,
    batch_steps: int = 0,
    metallib: str | Path | None = None,
) -> EnsembleResult:
    """Run a table-driven parameter sweep over `base_network` in a single solver dispatch."""
    base_network._validate_ports_assigned()
    cols = _extract_columns(parameters, "parameters")
    n_runs = _row_count(cols)
    if n_runs == 0:
        raise ValueError("parameters table must not be empty")

    port_to_endpoint: dict[int, tuple[str, str]] = {}
    for reach_name, info in base_network._reaches.items():
        port_to_endpoint[info.left_port] = (reach_name, "left")
        port_to_endpoint[info.right_port] = (reach_name, "right")

    boundary_index: dict[tuple[str, str], tuple[int, int, int | None]] = {}
    series_cursor = 0
    for b_idx, entry in enumerate(base_network._boundaries):
        port, kind_id, *_rest, sample_count = entry
        s_idx: int | None = None
        if sample_count > 0:
            s_idx = series_cursor
            series_cursor += 1
        boundary_index[port_to_endpoint[port]] = (b_idx, kind_id, s_idx)

    run_ids: list[str] | None = None
    global_cols: dict[str, np.ndarray] = {}
    reach_cols: dict[tuple[str, str], np.ndarray] = {}
    endpoint_scales: dict[tuple[str, str], np.ndarray] = {}
    source_scales: dict[str, np.ndarray] = {}
    lateral_names = getattr(base_network, "_lateral_names", ())

    for col, raw_arr in cols.items():
        if col == "run_id":
            run_ids = _as_str_list(raw_arr, "run_id", "parameters")
            continue
        if col in _COL_BOUNDS and col not in ("boundary_scale", "source_scale"):
            global_cols[col] = _validated_param_array(raw_arr, col, col)
            continue
        if ":" in col:
            prefix, rest = col.split(":", 1)
            if prefix in ("manning", "bed_offset", "width_scale"):
                if rest not in base_network._reaches:
                    raise ValueError(f"unknown reach {rest!r} in parameters column {col!r}")
                reach_cols[(prefix, rest)] = _validated_param_array(raw_arr, col, prefix)
                continue
            if prefix == "boundary_scale":
                reach, sep, end = rest.rpartition(":")
                if not sep or end not in ("left", "right"):
                    raise ValueError(
                        f"invalid boundary_scale column {col!r}; expected 'boundary_scale:<reach>:<left|right>'"
                    )
                if reach not in base_network._reaches:
                    raise ValueError(f"unknown reach {reach!r} in parameters column {col!r}")
                if (reach, end) not in boundary_index:
                    raise ValueError(f"endpoint ({reach!r}, {end!r}) in column {col!r} is not a boundary")
                if boundary_index[(reach, end)][1] == WALL_BOUNDARY:
                    raise ValueError(f"cannot scale wall boundary ({reach!r}, {end!r}) in column {col!r}")
                endpoint_scales[(reach, end)] = _validated_param_array(raw_arr, col, "boundary_scale")
                continue
            if prefix == "source_scale":
                if rest not in lateral_names:
                    raise ValueError(f"unknown lateral source {rest!r} in {col!r}")
                source_scales[rest] = _validated_param_array(raw_arr, col, "source_scale")
                continue

        raise ValueError(
            f"unsupported parameter column {col!r}; expected 'run_id', 'manning_scale', "
            "'manning[:<reach>]', 'bed_offset[:<reach>]', 'width_scale[:<reach>]', "
            "'inflow_scale', 'boundary_scale:<reach>:<end>', 'lateral_scale', or 'source_scale:<name>'"
        )

    manning_scale = global_cols.get("manning_scale")
    global_manning = global_cols.get("manning")
    global_bed_offset = global_cols.get("bed_offset")
    global_width_scale = global_cols.get("width_scale")
    inflow_scale = global_cols.get("inflow_scale")
    lateral_scale = global_cols.get("lateral_scale")

    reach_names = tuple(base_network._reaches)
    networks: list[Network] = []
    for k in range(n_runs):
        net = _clone_network(base_network)
        for r_idx, r_name in enumerate(reach_names):
            cells_r = net._cells[r_idx]
            init_r = net._initial[r_idx]

            if ("manning", r_name) in reach_cols:
                cells_r["manning"] = float(reach_cols[("manning", r_name)][k])
            elif global_manning is not None:
                cells_r["manning"] = float(global_manning[k])
            if manning_scale is not None:
                cells_r["manning"] *= float(manning_scale[k])

            bed_off = (
                reach_cols[("bed_offset", r_name)][k]
                if ("bed_offset", r_name) in reach_cols
                else (global_bed_offset[k] if global_bed_offset is not None else None)
            )
            if bed_off is not None and bed_off != 0.0:
                cells_r["bed"] += float(bed_off)

            w_scale = (
                reach_cols[("width_scale", r_name)][k]
                if ("width_scale", r_name) in reach_cols
                else (global_width_scale[k] if global_width_scale is not None else None)
            )
            if w_scale is not None and w_scale != 1.0:
                old_w = cells_r["width"]
                side = cells_r["side_slope"]
                s_depth = cells_r["storage_depth"]
                s_slope = cells_r["storage_slope"]
                old_a = init_r["area"]
                depth = depth_from_total_area(old_a, old_w, side, s_depth, s_slope)
                new_w = old_w * float(w_scale)
                cells_r["width"] = new_w
                init_r["area"] = total_area_from_depth(depth, new_w, side, s_depth, s_slope)

        for (r_name, end), (b_idx, kind_id, s_idx) in boundary_index.items():
            b_scale = (
                endpoint_scales[(r_name, end)][k]
                if (r_name, end) in endpoint_scales
                else (inflow_scale[k] if inflow_scale is not None and kind_id == DISCHARGE_BOUNDARY else None)
            )
            if b_scale is not None and b_scale != 1.0:
                scale_f = float(b_scale)
                if s_idx is not None:
                    net._boundary_samples[s_idx]["value"] *= scale_f
                else:
                    port, b_kind, base_v, amp_v, start_v, dur_v, first_s, cnt = net._boundaries[b_idx]
                    net._boundaries[b_idx] = (
                        port,
                        b_kind,
                        base_v * scale_f,
                        amp_v * scale_f,
                        start_v,
                        dur_v,
                        first_s,
                        cnt,
                    )

        if lateral_scale is not None or source_scales:
            scaled_slots: set[int] = set()
            for l_idx, spec in enumerate(getattr(net, "_lateral_sources", ())):
                lat_factor = 1.0
                if lateral_scale is not None:
                    lat_factor *= float(lateral_scale[k])
                if spec.name in source_scales:
                    lat_factor *= float(source_scales[spec.name][k])
                if lat_factor != 1.0:
                    if spec.sample_slot is not None:
                        if spec.sample_slot not in scaled_slots:
                            net._boundary_samples[spec.sample_slot]["value"] *= lat_factor
                            scaled_slots.add(spec.sample_slot)
                    else:
                        net._lateral_sources[l_idx] = replace(
                            spec,
                            base=spec.base * lat_factor,
                            amplitude=spec.amplitude * lat_factor,
                        )

        networks.append(net)

    return solve_ensemble(
        networks,
        run_ids=run_ids,
        duration=duration,
        sample_interval=sample_interval,
        max_step=max_step,
        cfl=cfl,
        backend=backend,
        scheme=scheme,
        cpu_threads=cpu_threads,
        batch_steps=batch_steps,
        metallib=metallib,
    )
