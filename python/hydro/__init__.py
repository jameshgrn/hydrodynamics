"""Pythonic NumPy/ctypes interface to the 1D Saint-Venant hydrodynamic solver."""

from __future__ import annotations

from dataclasses import dataclass, replace
from pathlib import Path
from typing import TYPE_CHECKING, Any, Literal

import numpy as np

from ._bundle import load_network, save_network, schema_spec
from ._core import (
    AUTO_METAL_MIN_CELLS,
    BOUNDARY_DTYPE,
    BOUNDARY_SAMPLE_DTYPE,
    CELL_DTYPE,
    DISCHARGE_BOUNDARY,
    DRY_DEPTH,
    GRAVITY,
    JUNCTION_DTYPE,
    LATERAL_SOURCE_DTYPE,
    LEFT_END,
    LINKS_DTYPE,
    PORT_BIT,
    PORT_DTYPE,
    RIGHT_END,
    SAMPLE_DTYPE,
    STAGE_BOUNDARY,
    STATE_DTYPE,
    WALL_BOUNDARY,
    Backend,
    Case,
    GaugeLocation,
    GaugeStation,
    Result,
    Scheme,
    resolve_backend,
    sample_times,
    solve,
    total_area_from_depth,
)
from ._diagnostics import Diagnostic, inspect_network
from ._ensemble import EnsembleResult, solve_ensemble, sweep_ensemble
from ._hydraulics import FittedSection, fit_transect, transect_properties, warm_start_network
from ._inversion import decompose_macro_edges, eki_update, morozov_inflation, project_swath_observations
from ._time import coerce_duration_seconds, coerce_series_times, parse_epoch

if TYPE_CHECKING:
    import pyarrow as pa

__all__ = [
    "AUTO_METAL_MIN_CELLS",
    "BOUNDARY_DTYPE",
    "BOUNDARY_SAMPLE_DTYPE",
    "CELL_DTYPE",
    "DISCHARGE_BOUNDARY",
    "DRY_DEPTH",
    "GRAVITY",
    "JUNCTION_DTYPE",
    "LATERAL_SOURCE_DTYPE",
    "LEFT_END",
    "LINKS_DTYPE",
    "PORT_BIT",
    "PORT_DTYPE",
    "RIGHT_END",
    "SAMPLE_DTYPE",
    "STAGE_BOUNDARY",
    "STATE_DTYPE",
    "WALL_BOUNDARY",
    "Case",
    "Diagnostic",
    "EnsembleResult",
    "FittedSection",
    "GaugeLocation",
    "GaugeStation",
    "Network",
    "Result",
    "decompose_macro_edges",
    "eki_update",
    "fit_transect",
    "inspect_network",
    "load_network",
    "morozov_inflation",
    "project_swath_observations",
    "resolve_backend",
    "sample_times",
    "save_network",
    "schema_spec",
    "solve",
    "solve_ensemble",
    "sweep_ensemble",
    "transect_properties",
    "warm_start_network",
]

ReachEnd = Literal["left", "right"]
BoundaryKind = Literal["stage", "discharge"]


@dataclass(frozen=True, slots=True)
class _ReachInfo:
    first: int
    count: int
    left_port: int
    right_port: int
    length: float
    centers: np.ndarray


@dataclass(frozen=True, slots=True)
class _GaugeSpec:
    name: str
    reach: str
    distance_m: float
    left_cell: int
    right_cell: int | None
    weight: float


@dataclass(frozen=True, slots=True)
class _LateralSpec:
    name: str
    reach: str
    start_m: float
    end_m: float
    is_point: bool
    per_meter: bool
    base: float
    amplitude: float
    start: float
    duration: float
    first_sample: int
    sample_count: int
    sample_slot: int | None
    cells: tuple[int, ...]
    scales: tuple[float, ...]


def _lerp_scalar(left_val: float, right_val: float, weight: float) -> float:
    return right_val if weight == 1.0 else left_val + weight * (right_val - left_val)


def _lerp_gauge_series(
    values: np.ndarray,
    left_idx: np.ndarray,
    right_idx: np.ndarray,
    weights: np.ndarray,
) -> np.ndarray:
    a = values[:, left_idx]
    b = values[:, right_idx]
    return np.where(weights == 1.0, b, a + weights * (b - a))


class Network:
    """Builder for multi-reach river networks with junctions, boundaries, and gauges."""

    def __init__(self, *, epoch: Any = None) -> None:
        self.epoch: np.datetime64 | None = parse_epoch(epoch) if epoch is not None else None
        self._reaches: dict[str, _ReachInfo] = {}
        self._cells: list[np.ndarray] = []
        self._initial: list[np.ndarray] = []
        self._links: list[np.ndarray] = []
        self._ports: list[tuple[int, int]] = []
        self._serial_links: list[tuple[str, str]] = []
        self._junctions: list[tuple[int, int, int]] = []
        self._boundaries: list[tuple[int, int, float, float, float, float, int, int]] = []
        self._boundary_samples: list[np.ndarray] = []
        self._boundary_sample_count = 0
        self._assigned_ports: set[int] = set()
        self._gauges: list[_GaugeSpec] = []
        self._gauge_names: set[str] = set()
        self._lateral_sources: list[_LateralSpec] = []
        self._lateral_names: set[str] = set()
        self._cell_count = 0

    def add_reach(
        self,
        name: str,
        *,
        dx,
        bed,
        width,
        side_slope=0.0,
        manning=0.0,
        storage_depth=0.0,
        storage_slope=0.0,
        initial_stage=None,
        initial_area=None,
        initial_discharge=0.0,
        cells: int | None = None,
    ) -> None:
        """Append a reach with scalar or per-cell 1D hydraulic geometry and initial state."""
        if not name or name in self._reaches:
            raise ValueError(f"invalid or duplicate reach name {name!r}")
        if (initial_stage is None) == (initial_area is None):
            raise ValueError("specify exactly one of initial_stage or initial_area")

        raw_inputs = {
            "dx": dx,
            "bed": bed,
            "width": width,
            "side_slope": side_slope,
            "manning": manning,
            "storage_depth": storage_depth,
            "storage_slope": storage_slope,
            "initial_discharge": initial_discharge,
            "initial_stage" if initial_stage is not None else "initial_area": (
                initial_stage if initial_stage is not None else initial_area
            ),
        }
        arrays: dict[str, np.ndarray] = {}
        lengths: set[int] = set()
        for key, value in raw_inputs.items():
            arr = np.asarray(value, dtype=np.float64)
            if arr.ndim > 1:
                raise ValueError(f"{key} in reach {name!r} must be scalar or 1D, got shape {arr.shape}")
            if arr.ndim == 1:
                lengths.add(arr.shape[0])
            arrays[key] = arr

        if len(lengths) > 1:
            raise ValueError(f"inconsistent 1D array lengths in reach {name!r}: {sorted(lengths)}")
        if lengths:
            count = next(iter(lengths))
            if cells is not None and cells != count:
                raise ValueError(f"cells={cells} does not match 1D array length {count} in reach {name!r}")
        else:
            if cells is None:
                raise ValueError(
                    f"cannot infer cell count in reach {name!r}; pass cells=... when all inputs are scalar"
                )
            count = int(cells)
        if count < 1:
            raise ValueError(f"reach {name!r} needs at least 1 cell, got {count}")

        bc = {key: np.broadcast_to(arr, (count,)) for key, arr in arrays.items()}
        for key, arr in bc.items():
            if not np.isfinite(arr).all():
                raise ValueError(f"{key} in reach {name!r} must be finite")

        dx_arr = bc["dx"]
        bed_arr = bc["bed"]
        width_arr = bc["width"]
        side_arr = bc["side_slope"]
        manning_arr = bc["manning"]
        s_depth_arr = bc["storage_depth"]
        s_slope_arr = bc["storage_slope"]
        q_arr = bc["initial_discharge"]

        if (dx_arr <= 0.0).any():
            raise ValueError(f"dx in reach {name!r} must be positive")
        if (width_arr <= 0.0).any():
            raise ValueError(f"width in reach {name!r} must be positive")
        if (side_arr < 0.0).any():
            raise ValueError(f"side_slope in reach {name!r} must be non-negative")
        if (manning_arr < 0.0).any():
            raise ValueError(f"manning in reach {name!r} must be non-negative")
        if (s_depth_arr < 0.0).any():
            raise ValueError(f"storage_depth in reach {name!r} must be non-negative")
        if (s_slope_arr < 0.0).any():
            raise ValueError(f"storage_slope in reach {name!r} must be non-negative")

        if initial_stage is not None:
            stage_arr = bc["initial_stage"]
            if (stage_arr < bed_arr).any():
                raise ValueError(f"initial_stage in reach {name!r} must be >= bed")
            depth = stage_arr - bed_arr
            area_arr = total_area_from_depth(depth, width_arr, side_arr, s_depth_arr, s_slope_arr)
        else:
            area_arr = bc["initial_area"]
            if (area_arr < 0.0).any():
                raise ValueError(f"initial_area in reach {name!r} must be non-negative")

        if ((area_arr == 0.0) & (q_arr != 0.0)).any():
            raise ValueError(f"dry cells in reach {name!r} must have zero initial_discharge")

        first = self._cell_count
        left_port = len(self._ports)
        right_port = left_port + 1
        self._ports.append((first, LEFT_END))
        self._ports.append((first + count - 1, RIGHT_END))

        cells_rec = np.empty(count, dtype=CELL_DTYPE)
        cells_rec["bed"] = bed_arr
        cells_rec["width"] = width_arr
        cells_rec["side_slope"] = side_arr
        cells_rec["dx"] = dx_arr
        cells_rec["manning"] = manning_arr
        cells_rec["cfl_dx"] = dx_arr
        cells_rec["storage_depth"] = s_depth_arr
        cells_rec["storage_slope"] = s_slope_arr

        state_rec = np.empty(count, dtype=STATE_DTYPE)
        state_rec["area"] = area_arr
        state_rec["discharge"] = q_arr

        idx = np.arange(first, first + count, dtype=np.uint32)
        links_rec = np.empty(count, dtype=LINKS_DTYPE)
        links_rec["left"] = idx - 1
        links_rec["right"] = idx + 1
        links_rec["left"][0] = PORT_BIT | left_port
        links_rec["right"][-1] = PORT_BIT | right_port

        edges = np.concatenate(([0.0], np.cumsum(dx_arr)))
        centers = edges[:-1] + 0.5 * dx_arr

        self._reaches[name] = _ReachInfo(
            first=first,
            count=count,
            left_port=left_port,
            right_port=right_port,
            length=float(edges[-1]),
            centers=centers,
        )
        self._cells.append(cells_rec)
        self._initial.append(state_rec)
        self._links.append(links_rec)
        self._cell_count += count

    def _resolve_port(self, reach: str, end: ReachEnd) -> int:
        if reach not in self._reaches:
            raise ValueError(f"unknown reach {reach!r}")
        info = self._reaches[reach]
        if end == "left":
            return info.left_port
        if end == "right":
            return info.right_port
        raise ValueError(f"reach end must be 'left' or 'right', got {end!r}")

    def _claim_port(self, reach: str, end: ReachEnd) -> int:
        port = self._resolve_port(reach, end)
        if port in self._assigned_ports:
            raise ValueError(f"endpoint ({reach!r}, {end!r}) is already assigned")
        self._assigned_ports.add(port)
        return port

    def add_link(self, upstream: str, downstream: str) -> None:
        """Connect `(upstream, 'right')` directly to `(downstream, 'left')` as a serial reach link."""
        if upstream not in self._reaches:
            raise ValueError(f"unknown reach {upstream!r}")
        if downstream not in self._reaches:
            raise ValueError(f"unknown reach {downstream!r}")
        if upstream == downstream:
            raise ValueError(f"reach {upstream!r} cannot be serially linked to itself")
        up_port = self._reaches[upstream].right_port
        dn_port = self._reaches[downstream].left_port
        if up_port in self._assigned_ports:
            raise ValueError(f"endpoint ({upstream!r}, 'right') is already assigned")
        if dn_port in self._assigned_ports:
            raise ValueError(f"endpoint ({downstream!r}, 'left') is already assigned")
        self._assigned_ports.add(up_port)
        self._assigned_ports.add(dn_port)
        self._serial_links.append((upstream, downstream))

    def add_junction(
        self,
        reach1: str,
        end1: ReachEnd,
        reach2: str,
        end2: ReachEnd,
        reach3: str,
        end3: ReachEnd,
    ) -> None:
        """Connect three reach endpoints in a three-way junction."""
        endpoints = ((reach1, end1), (reach2, end2), (reach3, end3))
        ports = [self._resolve_port(r, e) for r, e in endpoints]
        if len(set(ports)) != 3:
            raise ValueError("junction endpoints must be distinct")
        for (r, e), p in zip(endpoints, ports):
            if p in self._assigned_ports:
                raise ValueError(f"endpoint ({r!r}, {e!r}) is already assigned")
        right_count = sum(1 for _, e in endpoints if e == "right")
        if right_count == 0 or right_count == 3:
            raise ValueError("a three-way junction needs both left and right reach ends")
        self._assigned_ports.update(ports)
        self._junctions.append((ports[0], ports[1], ports[2]))

    def add_wall(self, reach: str, end: ReachEnd) -> None:
        """Attach a reflecting zero-flux wall boundary at a reach endpoint."""
        port = self._claim_port(reach, end)
        self._boundaries.append((port, WALL_BOUNDARY, 0.0, 0.0, 0.0, 0.0, 0, 0))

    @staticmethod
    def _boundary_kind_id(kind: BoundaryKind) -> int:
        if kind == "discharge":
            return DISCHARGE_BOUNDARY
        if kind == "stage":
            return STAGE_BOUNDARY
        raise ValueError(f"boundary kind must be 'stage' or 'discharge', got {kind!r}")

    def add_pulse_boundary(
        self,
        reach: str,
        end: ReachEnd,
        kind: BoundaryKind,
        *,
        base: float,
        amplitude: float = 0.0,
        start: float = 0.0,
        duration: float = 0.0,
    ) -> None:
        """Attach an analytical cosine-pulse boundary condition at a reach endpoint."""
        kind_id = self._boundary_kind_id(kind)
        values = (float(base), float(amplitude), float(start), float(duration))
        if not all(np.isfinite(values)):
            raise ValueError("boundary pulse parameters must be finite")
        if values[3] < 0.0 or (values[1] != 0.0 and values[3] == 0.0):
            raise ValueError("boundary pulse duration must be >= 0 (and > 0 when amplitude != 0)")
        port = self._claim_port(reach, end)
        self._boundaries.append((port, kind_id, *values, 0, 0))

    def add_series_boundary(
        self,
        reach: str,
        end: ReachEnd,
        kind: BoundaryKind,
        *,
        times,
        values,
    ) -> None:
        """Attach a piecewise-linear time-series boundary condition at a reach endpoint."""
        kind_id = self._boundary_kind_id(kind)
        t_arr = coerce_series_times(times, self.epoch, label="boundary times")
        v_arr = np.asarray(values, dtype=np.float64)
        if t_arr.ndim != 1 or v_arr.ndim != 1 or t_arr.shape != v_arr.shape:
            raise ValueError("boundary times and values must be 1D arrays of equal length")
        if len(t_arr) < 2:
            raise ValueError("boundary series requires at least 2 samples")
        if not (np.isfinite(t_arr).all() and np.isfinite(v_arr).all()):
            raise ValueError("boundary series times and values must be finite")
        if not (np.diff(t_arr) > 0.0).all():
            raise ValueError("boundary series times must be strictly increasing")

        port = self._claim_port(reach, end)
        first_sample = self._boundary_sample_count
        samples = np.empty(len(t_arr), dtype=BOUNDARY_SAMPLE_DTYPE)
        samples["time"] = t_arr
        samples["value"] = v_arr
        self._boundary_samples.append(samples)
        self._boundary_sample_count += len(t_arr)
        self._boundaries.append((port, kind_id, 0.0, 0.0, 0.0, 0.0, first_sample, len(t_arr)))

    def _resolve_lateral_target(
        self,
        reach: str,
        *,
        distance_m: float | None,
        start_m: float | None,
        end_m: float | None,
        per_meter: bool,
        name: str | None,
    ) -> tuple[str, float, float, bool, bool, tuple[int, ...], tuple[float, ...]]:
        if reach not in self._reaches:
            raise ValueError(f"unknown reach {reach!r}")
        info = self._reaches[reach]
        reach_idx = list(self._reaches.keys()).index(reach)
        reach_dx = self._cells[reach_idx]["dx"]

        if name is None:
            k = len(self._lateral_sources)
            resolved_name = f"lateral_{k}"
            while resolved_name in self._lateral_names:
                k += 1
                resolved_name = f"lateral_{k}"
        else:
            if not isinstance(name, str) or not name or name in self._lateral_names:
                raise ValueError(f"invalid or duplicate lateral source name {name!r}")
            resolved_name = name

        if distance_m is not None:
            if start_m is not None or end_m is not None:
                raise ValueError("cannot combine distance_m with start_m/end_m")
            if per_meter:
                raise ValueError("per_meter=True requires an interval [start_m, end_m], not a point distance_m")
            d = float(distance_m)
            if not np.isfinite(d) or d < 0.0 or d > info.length:
                raise ValueError(f"lateral source {resolved_name!r} distance_m {d} must be within [0, {info.length}]")
            edges = np.concatenate(([0.0], np.cumsum(reach_dx)))
            if d >= info.length:
                local_idx = info.count - 1
            else:
                local_idx = int(np.searchsorted(edges[1:], d, side="right"))
                local_idx = max(0, min(local_idx, info.count - 1))
            self._lateral_names.add(resolved_name)
            return (resolved_name, d, d, True, False, (info.first + local_idx,), (1.0,))

        s_m = 0.0 if start_m is None else float(start_m)
        e_m = float(info.length) if end_m is None else float(end_m)
        if not (np.isfinite(s_m) and np.isfinite(e_m)):
            raise ValueError(f"lateral source {resolved_name!r} start_m and end_m must be finite")
        if s_m < 0.0:
            raise ValueError(f"lateral source {resolved_name!r} start_m ({s_m}) must be >= 0")
        if e_m > info.length + 1e-9:
            raise ValueError(
                f"lateral source {resolved_name!r} end_m ({e_m}) exceeds reach {reach!r} length ({info.length})"
            )
        e_m = min(e_m, float(info.length))
        if not (s_m < e_m):
            raise ValueError(f"lateral source {resolved_name!r} interval [{s_m}, {e_m}] must have start_m < end_m")

        edges = np.concatenate(([0.0], np.cumsum(reach_dx)))
        edges[-1] = float(info.length)
        overlaps = np.maximum(0.0, np.minimum(edges[1:], e_m) - np.maximum(edges[:-1], s_m))
        active = np.flatnonzero(overlaps > 1e-12)
        if len(active) == 0:
            raise ValueError(f"lateral source {resolved_name!r} interval [{s_m}, {e_m}] has no cell overlap")
        span = e_m - s_m
        scales = tuple(float(overlaps[i] if per_meter else overlaps[i] / span) for i in active)
        cells = tuple(int(info.first + int(i)) for i in active)
        self._lateral_names.add(resolved_name)
        return (resolved_name, s_m, e_m, False, bool(per_meter), cells, scales)

    def add_lateral_pulse(
        self,
        reach: str,
        *,
        base: float,
        amplitude: float = 0.0,
        start: float = 0.0,
        duration: float = 0.0,
        distance_m: float | None = None,
        start_m: float | None = None,
        end_m: float | None = None,
        per_meter: bool = False,
        name: str | None = None,
    ) -> str:
        """Attach an analytical cosine-pulse lateral inflow or loss along `reach`."""
        values = (float(base), float(amplitude), float(start), float(duration))
        if not all(np.isfinite(values)):
            raise ValueError("lateral pulse parameters must be finite")
        if values[3] < 0.0 or (values[1] != 0.0 and values[3] == 0.0):
            raise ValueError("lateral pulse duration must be >= 0 (and > 0 when amplitude != 0)")

        resolved_name, s_m, e_m, is_point, is_per_meter, cells, scales = self._resolve_lateral_target(
            reach,
            distance_m=distance_m,
            start_m=start_m,
            end_m=end_m,
            per_meter=per_meter,
            name=name,
        )
        self._lateral_sources.append(
            _LateralSpec(
                name=resolved_name,
                reach=reach,
                start_m=s_m,
                end_m=e_m,
                is_point=is_point,
                per_meter=is_per_meter,
                base=values[0],
                amplitude=values[1],
                start=values[2],
                duration=values[3],
                first_sample=0,
                sample_count=0,
                sample_slot=None,
                cells=cells,
                scales=scales,
            )
        )
        return resolved_name

    def add_lateral_series(
        self,
        reach: str,
        *,
        times: Any,
        values: Any,
        distance_m: float | None = None,
        start_m: float | None = None,
        end_m: float | None = None,
        per_meter: bool = False,
        name: str | None = None,
    ) -> str:
        """Attach a piecewise-linear time-series lateral inflow or loss along `reach`."""
        t_arr = coerce_series_times(times, self.epoch, label="lateral series times")
        v_arr = np.asarray(values, dtype=np.float64)
        if t_arr.ndim != 1 or v_arr.ndim != 1 or t_arr.shape != v_arr.shape:
            raise ValueError("lateral series times and values must be 1D arrays of equal length")
        if len(t_arr) < 2:
            raise ValueError("lateral series requires at least 2 samples")
        if not (np.isfinite(t_arr).all() and np.isfinite(v_arr).all()):
            raise ValueError("lateral series times and values must be finite")
        if not (np.diff(t_arr) > 0.0).all():
            raise ValueError("lateral series times must be strictly increasing")

        resolved_name, s_m, e_m, is_point, is_per_meter, cells, scales = self._resolve_lateral_target(
            reach,
            distance_m=distance_m,
            start_m=start_m,
            end_m=end_m,
            per_meter=per_meter,
            name=name,
        )

        first_sample = self._boundary_sample_count
        samples = np.empty(len(t_arr), dtype=BOUNDARY_SAMPLE_DTYPE)
        samples["time"] = t_arr
        samples["value"] = v_arr
        self._boundary_samples.append(samples)
        sample_slot = len(self._boundary_samples) - 1
        self._boundary_sample_count += len(t_arr)

        self._lateral_sources.append(
            _LateralSpec(
                name=resolved_name,
                reach=reach,
                start_m=s_m,
                end_m=e_m,
                is_point=is_point,
                per_meter=is_per_meter,
                base=0.0,
                amplitude=0.0,
                start=0.0,
                duration=0.0,
                first_sample=first_sample,
                sample_count=len(t_arr),
                sample_slot=sample_slot,
                cells=cells,
                scales=scales,
            )
        )
        return resolved_name

    def add_gauge(self, name: str, reach: str, distance_m: float) -> None:
        """Record a gauge at `distance_m` from the left end of `reach`."""
        if not name or name in self._gauge_names:
            raise ValueError(f"invalid or duplicate gauge name {name!r}")
        if reach not in self._reaches:
            raise ValueError(f"unknown reach {reach!r}")
        info = self._reaches[reach]
        dist = float(distance_m)
        if not np.isfinite(dist) or dist < 0.0 or dist > info.length:
            raise ValueError(f"gauge {name!r} distance {dist} must be within [0, {info.length}]")

        centers = info.centers
        pos = int(np.searchsorted(centers, dist, side="left"))
        right = min(pos, len(centers) - 1)
        if centers[right] == dist:
            left = right
        else:
            left = right - 1 if (right > 0 and dist < centers[-1]) else right
        if left == right:
            self._gauges.append(
                _GaugeSpec(
                    name=name,
                    reach=reach,
                    distance_m=dist,
                    left_cell=info.first + left,
                    right_cell=None,
                    weight=0.0,
                )
            )
        else:
            weight = float((dist - centers[left]) / (centers[right] - centers[left]))
            self._gauges.append(
                _GaugeSpec(
                    name=name,
                    reach=reach,
                    distance_m=dist,
                    left_cell=info.first + left,
                    right_cell=info.first + right,
                    weight=weight,
                )
            )
        self._gauge_names.add(name)

    def add_reach_gauges(
        self,
        reach: str,
        distances_m=None,
        prefix: str | None = None,
    ) -> None:
        """Record gauges across `reach` (all cell centers directly if `distances_m` is None)."""
        if reach not in self._reaches:
            raise ValueError(f"unknown reach {reach!r}")
        info = self._reaches[reach]
        name_prefix = f"{reach}_" if prefix is None else prefix
        if distances_m is None:
            for j in range(info.count):
                name = f"{name_prefix}{j}"
                if name in self._gauge_names:
                    raise ValueError(f"duplicate gauge name {name!r}")
                self._gauges.append(
                    _GaugeSpec(
                        name=name,
                        reach=reach,
                        distance_m=float(info.centers[j]),
                        left_cell=info.first + j,
                        right_cell=None,
                        weight=0.0,
                    )
                )
                self._gauge_names.add(name)
            return
        for i, dist in enumerate(distances_m):
            self.add_gauge(f"{name_prefix}{i}", reach, float(dist))

    def _validate_ports_assigned(self) -> None:
        if not self._reaches:
            raise ValueError("network has no reaches")
        if len(self._assigned_ports) != len(self._ports):
            unassigned: list[tuple[str, ReachEnd]] = []
            for name, info in self._reaches.items():
                if info.left_port not in self._assigned_ports:
                    unassigned.append((name, "left"))
                if info.right_port not in self._assigned_ports:
                    unassigned.append((name, "right"))
            raise ValueError(f"unassigned reach endpoints: {unassigned}")

    @classmethod
    def from_tables(
        cls,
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
        """Build a `Network` from dicts, DataFrames, GeoDataFrames, Arrow tables, or DuckDB relations."""
        from ._tabular import network_from_tables

        return network_from_tables(
            cls,
            cells,
            reaches=reaches,
            junctions=junctions,
            links=links,
            boundaries=boundaries,
            boundary_series=boundary_series,
            gauges=gauges,
            sources=sources,
            source_series=source_series,
            epoch=epoch,
        )

    @classmethod
    def from_hydrography(
        cls,
        reaches: Any,
        *,
        max_dx: float = 500.0,
        min_reach_length_m: float = 0.0,
        outlet_bed: float = 0.0,
        default_manning: float = 0.03,
        default_initial_depth: float = 1.0,
        boundaries: Any = None,
        boundary_series: Any = None,
        gauges: Any = None,
        sources: Any = None,
        source_series: Any = None,
        max_snap_distance_m: float | None = None,
        epoch: Any = None,
    ) -> Network:
        """Discretize a 1-row-per-reach hydrography table or GeoDataFrame into a finite-volume `Network`."""
        from ._hydrography import network_from_hydrography

        return network_from_hydrography(
            cls,
            reaches,
            max_dx=max_dx,
            min_reach_length_m=min_reach_length_m,
            outlet_bed=outlet_bed,
            default_manning=default_manning,
            default_initial_depth=default_initial_depth,
            boundaries=boundaries,
            boundary_series=boundary_series,
            gauges=gauges,
            sources=sources,
            source_series=source_series,
            max_snap_distance_m=max_snap_distance_m,
            epoch=epoch,
        )

    def to_tables(self) -> dict[str, pa.Table]:
        """Export this `Network` as PyArrow tables compatible with `Network.from_tables(**tables)`."""
        from ._tabular import network_to_tables

        return network_to_tables(self)

    def inspect(self, *, duration: Any = None) -> tuple[Diagnostic, ...]:
        """Run pre-flight hydraulic and topology checks on this `Network`."""
        return inspect_network(self, duration=duration)

    def warm_start(self, *, t0: Any = 0.0) -> None:
        """Compute steady 1D gradually varied flow initial conditions in place."""
        warm_start_network(self, t0=t0)

    def save(self, directory: str | Path) -> Path:
        """Save this `Network` as a self-contained Parquet + JSON bundle directory."""
        return save_network(self, directory)

    @classmethod
    def load(cls, directory: str | Path) -> Network:
        """Load a `Network` from a saved Parquet + JSON bundle directory."""
        return load_network(directory)

    def to_case(self) -> Case:
        """Assemble contiguous structured array tables and compute CFL neighbor lengths."""
        self._validate_ports_assigned()

        cells = np.concatenate(self._cells)
        initial = np.concatenate(self._initial)
        links = np.concatenate([arr.copy() for arr in self._links])

        linked_ports: set[int] = set()
        for up_name, dn_name in self._serial_links:
            up_info = self._reaches[up_name]
            dn_info = self._reaches[dn_name]
            linked_ports.add(up_info.right_port)
            linked_ports.add(dn_info.left_port)
            up_last = up_info.first + up_info.count - 1
            dn_first = dn_info.first
            links[up_last]["right"] = np.uint32(dn_first)
            links[dn_first]["left"] = np.uint32(up_last)

        port_map: dict[int, int] = {}
        active_ports: list[tuple[int, int]] = []
        for old_port, port_entry in enumerate(self._ports):
            if old_port in linked_ports:
                continue
            new_port = len(active_ports)
            port_map[old_port] = new_port
            active_ports.append(port_entry)
            cell_idx, end_id = port_entry
            end_col = "left" if end_id == LEFT_END else "right"
            links[cell_idx][end_col] = np.uint32(PORT_BIT | new_port)

        ports = np.array(active_ports, dtype=PORT_DTYPE) if active_ports else np.empty(0, dtype=PORT_DTYPE)
        if self._junctions:
            junctions = np.empty(len(self._junctions), dtype=JUNCTION_DTYPE)
            junctions["ports"] = np.asarray(
                [(port_map[p1], port_map[p2], port_map[p3]) for p1, p2, p3 in self._junctions],
                dtype=np.uint32,
            )
        else:
            junctions = np.empty(0, dtype=JUNCTION_DTYPE)
        remapped_boundaries = [
            (port_map[p], kind_id, base, amp, start, dur, first_s, s_cnt)
            for p, kind_id, base, amp, start, dur, first_s, s_cnt in self._boundaries
        ]
        boundaries = (
            np.array(remapped_boundaries, dtype=BOUNDARY_DTYPE)
            if remapped_boundaries
            else np.empty(0, dtype=BOUNDARY_DTYPE)
        )
        boundary_samples = (
            np.concatenate(self._boundary_samples)
            if self._boundary_samples
            else np.empty(0, dtype=BOUNDARY_SAMPLE_DTYPE)
        )

        raw_gauges: list[int] = []
        for g in self._gauges:
            raw_gauges.append(g.left_cell)
            if g.right_cell is not None:
                raw_gauges.append(g.right_cell)
        gauges = np.asarray(raw_gauges, dtype=np.uint32)

        source_rows = [
            (cell, 0, spec.base, spec.amplitude, spec.start, spec.duration, scale, spec.first_sample, spec.sample_count)
            for spec in self._lateral_sources
            for cell, scale in zip(spec.cells, spec.scales)
        ]
        sources = (
            np.array(source_rows, dtype=LATERAL_SOURCE_DTYPE)
            if source_rows
            else np.empty(0, dtype=LATERAL_SOURCE_DTYPE)
        )

        case = Case(
            cells=cells,
            initial=initial,
            links=links,
            ports=ports,
            junctions=junctions,
            boundaries=boundaries,
            gauges=gauges,
            boundary_samples=boundary_samples,
            sources=sources,
        )
        case.compute_cfl_lengths()
        return case

    def solve(
        self,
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
    ) -> Result:
        """Assemble the case, run the C solver in memory, and interpolate spatial gauges."""
        case = self.to_case()
        dur_s = coerce_duration_seconds(duration, name="duration")
        interval_s = coerce_duration_seconds(sample_interval, name="sample_interval")
        raw = solve(
            case,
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
            for g in self._gauges
        )
        if not self._gauges:
            return replace(raw, stations=stations, epoch=self.epoch)

        has_interpolation = any(g.right_cell is not None for g in self._gauges)
        if not has_interpolation:
            return replace(raw, stations=stations, epoch=self.epoch)

        left_idx = np.empty(len(self._gauges), dtype=np.intp)
        right_idx = np.empty(len(self._gauges), dtype=np.intp)
        weights = np.empty(len(self._gauges), dtype=np.float64)
        cursor = 0
        for i, g in enumerate(self._gauges):
            left_idx[i] = cursor
            if g.right_cell is None:
                right_idx[i] = cursor
                weights[i] = 0.0
                cursor += 1
            else:
                right_idx[i] = cursor + 1
                weights[i] = g.weight
                cursor += 2

        stage = _lerp_gauge_series(raw.stage, left_idx, right_idx, weights)
        discharge = _lerp_gauge_series(raw.discharge, left_idx, right_idx, weights)
        return replace(raw, stage=stage, discharge=discharge, stations=stations, epoch=self.epoch)
