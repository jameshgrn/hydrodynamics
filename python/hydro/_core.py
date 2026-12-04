"""Low-level ctypes bindings and NumPy structured arrays for libhydro_c."""

from __future__ import annotations

import ctypes
from dataclasses import dataclass, field
from functools import lru_cache
import os
from pathlib import Path
from typing import TYPE_CHECKING, Any, Literal

import numpy as np

if TYPE_CHECKING:
    import pandas as pd
    import polars as pl
    import pyarrow as pa
    import xarray as xr

GRAVITY = 9.80665
DRY_DEPTH = 1e-5

PORT_BIT = 0x80000000
LEFT_END = 0
RIGHT_END = 1

DISCHARGE_BOUNDARY = 0
STAGE_BOUNDARY = 1
WALL_BOUNDARY = 2

BACKENDS: dict[str, int] = {
    "metal": 0,
    "cpu": 1,
    "cpu-fp32": 2,
}
VALID_BACKENDS: tuple[str, ...] = ("auto", "metal", "cpu", "cpu-fp32")
AUTO_METAL_MIN_CELLS: dict[str, int] = {
    "first": 1024,
    "second": 640,
}
SCHEMES: dict[str, int] = {
    "first": 0,
    "second": 1,
}

Backend = Literal["auto", "metal", "cpu", "cpu-fp32"]
ConcreteBackend = Literal["metal", "cpu", "cpu-fp32"]
Scheme = Literal["first", "second"]

_METAL_DEVICE_UNAVAILABLE = False

CELL_DTYPE = np.dtype(
    [
        ("bed", np.float64),
        ("width", np.float64),
        ("side_slope", np.float64),
        ("dx", np.float64),
        ("manning", np.float64),
        ("cfl_dx", np.float64),
        ("storage_depth", np.float64),
        ("storage_slope", np.float64),
    ],
    align=True,
)
STATE_DTYPE = np.dtype(
    [
        ("area", np.float64),
        ("discharge", np.float64),
    ],
    align=True,
)
LINKS_DTYPE = np.dtype(
    [
        ("left", np.uint32),
        ("right", np.uint32),
    ],
    align=True,
)
PORT_DTYPE = np.dtype(
    [
        ("cell", np.uint32),
        ("end", np.uint32),
    ],
    align=True,
)
JUNCTION_DTYPE = np.dtype(
    [
        ("ports", np.uint32, (3,)),
    ],
    align=True,
)
BOUNDARY_DTYPE = np.dtype(
    [
        ("port", np.uint32),
        ("kind", np.uint32),
        ("base", np.float64),
        ("amplitude", np.float64),
        ("start", np.float64),
        ("duration", np.float64),
        ("first_sample", np.uint32),
        ("sample_count", np.uint32),
    ],
    align=True,
)
BOUNDARY_SAMPLE_DTYPE = np.dtype(
    [
        ("time", np.float64),
        ("value", np.float64),
    ],
    align=True,
)
SAMPLE_DTYPE = np.dtype(
    [
        ("stage", np.float64),
        ("discharge", np.float64),
    ],
    align=True,
)
LATERAL_SOURCE_DTYPE = np.dtype(
    [
        ("cell", np.uint32),
        ("reserved", np.uint32),
        ("base", np.float64),
        ("amplitude", np.float64),
        ("start", np.float64),
        ("duration", np.float64),
        ("scale", np.float64),
        ("first_sample", np.uint32),
        ("sample_count", np.uint32),
    ],
    align=True,
)

_EXPECTED_ITEMSIZES = (64, 16, 8, 8, 12, 48, 16, 16, 56)
_ACTUAL_ITEMSIZES = tuple(
    dt.itemsize
    for dt in (
        CELL_DTYPE,
        STATE_DTYPE,
        LINKS_DTYPE,
        PORT_DTYPE,
        JUNCTION_DTYPE,
        BOUNDARY_DTYPE,
        BOUNDARY_SAMPLE_DTYPE,
        SAMPLE_DTYPE,
        LATERAL_SOURCE_DTYPE,
    )
)
assert _ACTUAL_ITEMSIZES == _EXPECTED_ITEMSIZES, (
    f"ABI struct size mismatch: {_ACTUAL_ITEMSIZES} != {_EXPECTED_ITEMSIZES}"
)

_REPO_ROOT = Path(__file__).resolve().parents[2]
_ERR_BUF_CAP = 1024


class _HydroCaseView(ctypes.Structure):
    _fields_ = [
        ("cells", ctypes.c_void_p),
        ("cell_count", ctypes.c_size_t),
        ("initial", ctypes.c_void_p),
        ("initial_count", ctypes.c_size_t),
        ("links", ctypes.c_void_p),
        ("link_count", ctypes.c_size_t),
        ("ports", ctypes.c_void_p),
        ("port_count", ctypes.c_size_t),
        ("junctions", ctypes.c_void_p),
        ("junction_count", ctypes.c_size_t),
        ("boundaries", ctypes.c_void_p),
        ("boundary_count", ctypes.c_size_t),
        ("gauges", ctypes.c_void_p),
        ("gauge_count", ctypes.c_size_t),
        ("boundary_samples", ctypes.c_void_p),
        ("boundary_sample_count", ctypes.c_size_t),
        ("sources", ctypes.c_void_p),
        ("source_count", ctypes.c_size_t),
    ]


class _HydroSolveOptions(ctypes.Structure):
    _fields_ = [
        ("duration", ctypes.c_double),
        ("sample_interval", ctypes.c_double),
        ("max_step", ctypes.c_double),
        ("cfl", ctypes.c_double),
        ("cpu_threads", ctypes.c_uint32),
        ("batch_steps", ctypes.c_uint32),
        ("backend", ctypes.c_int32),
        ("scheme", ctypes.c_int32),
        ("metallib_path", ctypes.c_char_p),
    ]


class _HydroStats(ctypes.Structure):
    _fields_ = [
        ("steps", ctypes.c_uint64),
        ("gpu_seconds", ctypes.c_double),
        ("boundary_volume", ctypes.c_double),
        ("gross_boundary_volume", ctypes.c_double),
        ("device", ctypes.c_char * 128),
    ]


def _resolve_library_path() -> Path:
    env_lib = os.environ.get("HYDRO_LIB")
    if env_lib:
        path = Path(env_lib)
    else:
        path = _REPO_ROOT / "build" / "libhydro_c.dylib"
    if not path.is_file():
        raise FileNotFoundError(
            f"C solver shared library not found at {path}. Build it with `cmake --build build` or set HYDRO_LIB."
        )
    return path


def _resolve_metallib_path(metallib: str | Path | None) -> bytes | None:
    if metallib is not None:
        raw = os.fspath(metallib)
        return raw.encode("utf-8") if raw else None
    env_metallib = os.environ.get("HYDRO_METALLIB")
    if env_metallib:
        return env_metallib.encode("utf-8")
    default_path = _REPO_ROOT / "build" / "hydro.metallib"
    if default_path.is_file():
        return os.fspath(default_path).encode("utf-8")
    return None


@lru_cache(maxsize=4)
def _load_library_from_path(path_str: str) -> ctypes.CDLL:
    lib = ctypes.CDLL(path_str)
    lib.hydro_sample_times.argtypes = [
        ctypes.c_double,
        ctypes.c_double,
        ctypes.POINTER(ctypes.c_size_t),
        ctypes.c_void_p,
        ctypes.c_char_p,
        ctypes.c_size_t,
    ]
    lib.hydro_sample_times.restype = ctypes.c_int

    lib.hydro_compute_cfl_lengths.argtypes = [
        ctypes.c_size_t,
        ctypes.c_void_p,
        ctypes.c_size_t,
        ctypes.c_void_p,
        ctypes.c_size_t,
        ctypes.c_void_p,
        ctypes.c_size_t,
        ctypes.c_void_p,
        ctypes.c_char_p,
        ctypes.c_size_t,
    ]
    lib.hydro_compute_cfl_lengths.restype = ctypes.c_int

    lib.hydro_solve.argtypes = [
        ctypes.POINTER(_HydroCaseView),
        ctypes.POINTER(_HydroSolveOptions),
        ctypes.c_void_p,
        ctypes.c_size_t,
        ctypes.c_void_p,
        ctypes.c_size_t,
        ctypes.POINTER(_HydroStats),
        ctypes.c_char_p,
        ctypes.c_size_t,
    ]
    lib.hydro_solve.restype = ctypes.c_int
    return lib


def _get_library() -> ctypes.CDLL:
    return _load_library_from_path(os.fspath(_resolve_library_path()))


def _check_status(status: int, err_buf: ctypes.Array[ctypes.c_char]) -> None:
    if status == 0:
        return
    message = err_buf.value.decode("utf-8", errors="replace").strip()
    if status == 1:
        raise ValueError(message or "invalid argument in libhydro_c")
    if status == 2:
        raise RuntimeError(message or "runtime error in libhydro_c")
    raise RuntimeError(message or f"libhydro_c failed with status {status}")


def _contiguous_1d(arr: np.ndarray, dtype: np.dtype, name: str) -> np.ndarray:
    out = np.ascontiguousarray(arr, dtype=dtype)
    if out.ndim != 1:
        raise ValueError(f"{name} must be a 1D array, got shape {out.shape}")
    return out


def _data_ptr(arr: np.ndarray) -> ctypes.c_void_p:
    return ctypes.c_void_p(arr.ctypes.data if len(arr) else 0)


def sample_times(duration: float, sample_interval: float) -> np.ndarray:
    """Compute output sample timestamps matching the C++ solver."""
    lib = _get_library()
    err_buf = ctypes.create_string_buffer(_ERR_BUF_CAP)
    count = ctypes.c_size_t(0)
    status = lib.hydro_sample_times(
        float(duration),
        float(sample_interval),
        ctypes.byref(count),
        None,
        err_buf,
        _ERR_BUF_CAP,
    )
    _check_status(status, err_buf)
    times = np.empty(count.value, dtype=np.float64)
    status = lib.hydro_sample_times(
        float(duration),
        float(sample_interval),
        ctypes.byref(count),
        _data_ptr(times),
        err_buf,
        _ERR_BUF_CAP,
    )
    _check_status(status, err_buf)
    return times


@dataclass(slots=True)
class Case:
    """Zero-copy C-ABI-aligned structured array tables defining a solver case."""

    cells: np.ndarray
    initial: np.ndarray
    links: np.ndarray
    ports: np.ndarray
    junctions: np.ndarray
    boundaries: np.ndarray
    gauges: np.ndarray
    boundary_samples: np.ndarray
    sources: np.ndarray = field(default_factory=lambda: np.empty(0, dtype=LATERAL_SOURCE_DTYPE))

    def __post_init__(self) -> None:
        self.cells = _contiguous_1d(self.cells, CELL_DTYPE, "cells")
        self.initial = _contiguous_1d(self.initial, STATE_DTYPE, "initial")
        self.links = _contiguous_1d(self.links, LINKS_DTYPE, "links")
        self.ports = _contiguous_1d(self.ports, PORT_DTYPE, "ports")
        self.junctions = _contiguous_1d(self.junctions, JUNCTION_DTYPE, "junctions")
        self.boundaries = _contiguous_1d(self.boundaries, BOUNDARY_DTYPE, "boundaries")
        self.gauges = _contiguous_1d(self.gauges, np.dtype(np.uint32), "gauges")
        self.boundary_samples = _contiguous_1d(self.boundary_samples, BOUNDARY_SAMPLE_DTYPE, "boundary_samples")
        self.sources = _contiguous_1d(self.sources, LATERAL_SOURCE_DTYPE, "sources")

    def compute_cfl_lengths(self) -> None:
        """Populate `cells['cfl_dx']` from link and junction adjacency."""
        if not self.cells.flags.writeable:
            self.cells = self.cells.copy()
        lib = _get_library()
        err_buf = ctypes.create_string_buffer(_ERR_BUF_CAP)
        status = lib.hydro_compute_cfl_lengths(
            len(self.cells),
            _data_ptr(self.cells),
            len(self.links),
            _data_ptr(self.links),
            len(self.ports),
            _data_ptr(self.ports),
            len(self.junctions),
            _data_ptr(self.junctions),
            err_buf,
            _ERR_BUF_CAP,
        )
        _check_status(status, err_buf)

    def _to_c_view(self) -> _HydroCaseView:
        return _HydroCaseView(
            cells=_data_ptr(self.cells),
            cell_count=len(self.cells),
            initial=_data_ptr(self.initial),
            initial_count=len(self.initial),
            links=_data_ptr(self.links),
            link_count=len(self.links),
            ports=_data_ptr(self.ports),
            port_count=len(self.ports),
            junctions=_data_ptr(self.junctions),
            junction_count=len(self.junctions),
            boundaries=_data_ptr(self.boundaries),
            boundary_count=len(self.boundaries),
            gauges=_data_ptr(self.gauges),
            gauge_count=len(self.gauges),
            boundary_samples=_data_ptr(self.boundary_samples),
            boundary_sample_count=len(self.boundary_samples),
            sources=_data_ptr(self.sources),
            source_count=len(self.sources),
        )


def conveyance_area_from_depth(
    depth: np.ndarray,
    width: np.ndarray,
    side_slope: np.ndarray,
) -> np.ndarray:
    """Compute active conveyance area `h * (width + side_slope * h)`."""
    return depth * (width + side_slope * depth)


def total_area_from_depth(
    depth: np.ndarray,
    width: np.ndarray,
    side_slope: np.ndarray,
    storage_depth: np.ndarray,
    storage_slope: np.ndarray,
) -> np.ndarray:
    """Compute total cross-sectional area including off-channel dead storage above `storage_depth`."""
    over = np.maximum(0.0, depth - storage_depth)
    return depth * (width + side_slope * depth) + storage_slope * over * over


def depth_from_total_area(
    area: np.ndarray,
    width: np.ndarray,
    side_slope: np.ndarray,
    storage_depth: np.ndarray,
    storage_slope: np.ndarray,
) -> np.ndarray:
    """Invert piecewise quadratic `total_area_from_depth` to water depth `h >= 0`."""
    h_base = 2.0 * area / (width + np.sqrt(width * width + 4.0 * side_slope * area))
    a_thresh = storage_depth * (width + side_slope * storage_depth)
    active = (storage_slope > 0.0) & (area > a_thresh)
    if not np.any(active):
        return h_base
    da = np.maximum(0.0, area - a_thresh)
    b_thresh = width + 2.0 * side_slope * storage_depth
    z_tot = side_slope + storage_slope
    dh = 2.0 * da / (b_thresh + np.sqrt(b_thresh * b_thresh + 4.0 * z_tot * da))
    return np.where(active, storage_depth + dh, h_base)


@dataclass(frozen=True, slots=True)
class GaugeLocation:
    """Spatial position of a gauge along a named reach."""

    reach: str
    distance_m: float


@dataclass(frozen=True, slots=True)
class GaugeStation:
    """Hydraulic cross-section metadata for a sampled gauge station."""

    name: str
    bed_m: float
    width_m: float
    side_slope: float
    location: GaugeLocation | None = None
    storage_depth_m: float = 0.0
    storage_slope: float = 0.0


@dataclass(frozen=True, slots=True)
class Result:
    """Simulation output, timing, and mass-conservation summary."""

    device: str
    steps: int
    gpu_seconds: float
    boundary_volume: float
    gross_boundary_volume: float
    volume_residual: float
    times: np.ndarray
    stage: np.ndarray
    discharge: np.ndarray
    final_area: np.ndarray
    final_discharge: np.ndarray
    stations: tuple[GaugeStation, ...]
    epoch: np.datetime64 | None = None

    @property
    def timestamps(self) -> np.ndarray | None:
        if self.epoch is None:
            return None
        offsets_ns = np.rint(self.times * 1e9).astype(np.int64).astype("timedelta64[ns]")
        return self.epoch.astype("datetime64[ns]") + offsets_ns

    @property
    def gauge_names(self) -> tuple[str, ...]:
        return tuple(s.name for s in self.stations)

    @property
    def depth(self) -> np.ndarray:
        bed_row = np.array([s.bed_m for s in self.stations], dtype=np.float64)
        return np.maximum(0.0, self.stage - bed_row)

    @property
    def conveyance_area(self) -> np.ndarray:
        h = self.depth
        width_row = np.array([s.width_m for s in self.stations], dtype=np.float64)
        side_row = np.array([s.side_slope for s in self.stations], dtype=np.float64)
        return conveyance_area_from_depth(h, width_row, side_row)

    @property
    def area(self) -> np.ndarray:
        h = self.depth
        width_row = np.array([s.width_m for s in self.stations], dtype=np.float64)
        side_row = np.array([s.side_slope for s in self.stations], dtype=np.float64)
        s_depth_row = np.array([s.storage_depth_m for s in self.stations], dtype=np.float64)
        s_slope_row = np.array([s.storage_slope for s in self.stations], dtype=np.float64)
        return total_area_from_depth(h, width_row, side_row, s_depth_row, s_slope_row)

    @property
    def top_width(self) -> np.ndarray:
        h = self.depth
        width_row = np.array([s.width_m for s in self.stations], dtype=np.float64)
        side_row = np.array([s.side_slope for s in self.stations], dtype=np.float64)
        s_depth_row = np.array([s.storage_depth_m for s in self.stations], dtype=np.float64)
        s_slope_row = np.array([s.storage_slope for s in self.stations], dtype=np.float64)
        return width_row + 2.0 * side_row * h + 2.0 * s_slope_row * np.maximum(0.0, h - s_depth_row)

    @property
    def velocity(self) -> np.ndarray:
        h = self.depth
        a_conv = self.conveyance_area
        u = np.divide(self.discharge, a_conv, out=np.zeros_like(self.discharge), where=a_conv > 0.0)
        return np.where(h > DRY_DEPTH, u, 0.0)

    @property
    def froude(self) -> np.ndarray:
        h = self.depth
        a_conv = self.conveyance_area
        width_row = np.array([s.width_m for s in self.stations], dtype=np.float64)
        side_row = np.array([s.side_slope for s in self.stations], dtype=np.float64)
        b_conv = width_row + 2.0 * side_row * h
        u = self.velocity
        c = np.sqrt(GRAVITY * np.divide(a_conv, b_conv, out=np.zeros_like(a_conv), where=b_conv > 0.0))
        return np.divide(np.abs(u), c, out=np.zeros_like(u), where=(h > DRY_DEPTH) & (c > 0.0))

    def to_dict(self) -> dict[str, np.ndarray]:
        """Return time-major 1D NumPy columns for all sampled gauge observations."""
        from ._tabular import result_to_dict

        return result_to_dict(self)

    def to_arrow(self) -> pa.Table:
        """Return a typed PyArrow table with solver run metadata."""
        from ._tabular import result_to_arrow

        return result_to_arrow(self)

    def __arrow_c_stream__(self, requested_schema: Any = None) -> Any:
        return self.to_arrow().__arrow_c_stream__(requested_schema=requested_schema)

    def to_dataframe(self) -> pd.DataFrame:
        """Return a tidy Pandas DataFrame of sampled gauge observations."""
        from ._tabular import result_to_dataframe

        return result_to_dataframe(self)

    def to_polars(self) -> pl.DataFrame:
        """Return a tidy Polars DataFrame of sampled gauge observations."""
        from ._tabular import result_to_polars

        return result_to_polars(self)

    def to_xarray(self) -> xr.Dataset:
        """Return an xarray Dataset indexed by `(time, gauge)`."""
        from ._tabular import result_to_xarray

        return result_to_xarray(self)


def resolve_backend(
    backend: Backend,
    *,
    cell_count: int,
    scheme: Scheme = "second",
    metallib: str | Path | None = None,
) -> ConcreteBackend:
    """Resolve `'auto'` to `'cpu'` below the scheme cell-count crossover and `'metal'` at or above it."""
    if backend not in VALID_BACKENDS:
        raise ValueError(f"unknown backend {backend!r}; expected one of {VALID_BACKENDS}")
    if scheme not in SCHEMES:
        raise ValueError(f"unknown scheme {scheme!r}; expected one of {tuple(SCHEMES)}")
    if cell_count < 0:
        raise ValueError(f"cell_count must be non-negative, got {cell_count}")
    if backend == "metal":
        return "metal"
    if backend == "cpu":
        return "cpu"
    if backend == "cpu-fp32":
        return "cpu-fp32"
    if _METAL_DEVICE_UNAVAILABLE or cell_count < AUTO_METAL_MIN_CELLS[scheme]:
        return "cpu"
    if _resolve_metallib_path(metallib) is None:
        return "cpu"
    return "metal"


def solve(
    case: Case,
    *,
    duration: float,
    sample_interval: float,
    max_step: float = 180.0,
    cfl: float = 0.45,
    backend: Backend = "auto",
    scheme: Scheme = "first",
    cpu_threads: int = 0,
    batch_steps: int = 0,
    metallib: str | Path | None = None,
) -> Result:
    """Solve a prepared `Case` in memory via `libhydro_c`."""
    global _METAL_DEVICE_UNAVAILABLE
    cell_count = len(case.cells)
    effective_backend = resolve_backend(
        backend,
        cell_count=cell_count,
        scheme=scheme,
        metallib=metallib,
    )
    if cpu_threads < 0:
        raise ValueError(f"cpu_threads must be non-negative, got {cpu_threads}")
    if batch_steps < 0:
        raise ValueError(f"batch_steps must be non-negative, got {batch_steps}")

    lib = _get_library()
    times = sample_times(duration, sample_interval)
    time_count = len(times)
    gauge_count = len(case.gauges)

    sample_cap = time_count * gauge_count
    samples_buf = np.empty(sample_cap, dtype=SAMPLE_DTYPE)
    final_buf = np.empty(cell_count, dtype=STATE_DTYPE)

    case_view = case._to_c_view()
    options = _HydroSolveOptions(
        duration=float(duration),
        sample_interval=float(sample_interval),
        max_step=float(max_step),
        cfl=float(cfl),
        cpu_threads=int(cpu_threads),
        batch_steps=int(batch_steps),
        backend=BACKENDS[effective_backend],
        scheme=SCHEMES[scheme],
        metallib_path=_resolve_metallib_path(metallib),
    )
    stats = _HydroStats()
    err_buf = ctypes.create_string_buffer(_ERR_BUF_CAP)

    status = lib.hydro_solve(
        ctypes.byref(case_view),
        ctypes.byref(options),
        _data_ptr(samples_buf),
        sample_cap,
        _data_ptr(final_buf),
        cell_count,
        ctypes.byref(stats),
        err_buf,
        _ERR_BUF_CAP,
    )
    if (
        status == 2
        and backend == "auto"
        and effective_backend == "metal"
        and err_buf.value.decode("utf-8", errors="replace").strip() == "no Metal device available"
    ):
        _METAL_DEVICE_UNAVAILABLE = True
        options.backend = BACKENDS["cpu"]
        status = lib.hydro_solve(
            ctypes.byref(case_view),
            ctypes.byref(options),
            _data_ptr(samples_buf),
            sample_cap,
            _data_ptr(final_buf),
            cell_count,
            ctypes.byref(stats),
            err_buf,
            _ERR_BUF_CAP,
        )
    _check_status(status, err_buf)

    samples_2d = samples_buf.reshape((time_count, gauge_count))
    stage = np.ascontiguousarray(samples_2d["stage"], dtype=np.float64)
    discharge = np.ascontiguousarray(samples_2d["discharge"], dtype=np.float64)
    final_area = np.ascontiguousarray(final_buf["area"], dtype=np.float64)
    final_discharge = np.ascontiguousarray(final_buf["discharge"], dtype=np.float64)

    dx = case.cells["dx"]
    initial_volume = float(np.sum(case.initial["area"] * dx, dtype=np.float64))
    delta_volume = float(np.sum((final_area - case.initial["area"]) * dx, dtype=np.float64))
    denom = max(initial_volume, float(stats.gross_boundary_volume), 1.0)
    volume_residual = abs(delta_volume - float(stats.boundary_volume)) / denom

    device = stats.device.decode("utf-8", errors="replace").rstrip("\x00")
    stations = tuple(
        GaugeStation(
            name=f"cell_{int(cell_idx)}",
            bed_m=float(case.cells["bed"][cell_idx]),
            width_m=float(case.cells["width"][cell_idx]),
            side_slope=float(case.cells["side_slope"][cell_idx]),
            location=None,
            storage_depth_m=float(case.cells["storage_depth"][cell_idx]),
            storage_slope=float(case.cells["storage_slope"][cell_idx]),
        )
        for cell_idx in case.gauges
    )

    return Result(
        device=device,
        steps=int(stats.steps),
        gpu_seconds=float(stats.gpu_seconds),
        boundary_volume=float(stats.boundary_volume),
        gross_boundary_volume=float(stats.gross_boundary_volume),
        volume_residual=volume_residual,
        times=times,
        stage=stage,
        discharge=discharge,
        final_area=final_area,
        final_discharge=final_discharge,
        stations=stations,
    )
