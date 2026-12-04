"""Surveyed cross-section integration, trapezoid fitting, and steady GVF warm-starting."""

from __future__ import annotations

from collections import deque
from dataclasses import dataclass
from typing import TYPE_CHECKING, Any

import numpy as np
from scipy.optimize import brentq, least_squares, minimize_scalar

from ._core import (
    BOUNDARY_SAMPLE_DTYPE,
    DISCHARGE_BOUNDARY,
    GRAVITY,
    LEFT_END,
    RIGHT_END,
    STAGE_BOUNDARY,
    WALL_BOUNDARY,
    total_area_from_depth,
)
from ._time import coerce_t0_seconds

if TYPE_CHECKING:
    from . import Network

__all__ = [
    "FittedSection",
    "fit_transect",
    "transect_properties",
    "warm_start_network",
]

_STAGE_FIT_SAMPLES = 32
_SUBCRITICAL_FROUDE_FLOOR = 1.05
_MIN_WET_DEPTH_M = 1e-3


@dataclass(frozen=True, slots=True)
class FittedSection:
    """Equivalent trapezoidal channel parameters fitted to a surveyed transect."""

    bed_m: float
    width_m: float
    side_slope: float
    manning: float
    max_area_rel_error: float
    max_conveyance_rel_error: float

    def to_dict(self) -> dict[str, float]:
        """Return a plain dictionary representation of the fitted parameters and errors."""
        return {
            "bed_m": self.bed_m,
            "width_m": self.width_m,
            "side_slope": self.side_slope,
            "manning": self.manning,
            "max_area_rel_error": self.max_area_rel_error,
            "max_conveyance_rel_error": self.max_conveyance_rel_error,
        }


def _parse_transect_inputs(
    stations_m: Any,
    elevations_m: Any,
    stages_m: Any,
    manning: Any,
    levee: tuple[float, float] | None,
) -> tuple[np.ndarray, np.ndarray, np.ndarray, np.ndarray, tuple[float, float] | None]:
    stations = np.asarray(stations_m, dtype=np.float64)
    elevations = np.asarray(elevations_m, dtype=np.float64)
    if stations.ndim != 1 or elevations.ndim != 1 or stations.shape != elevations.shape:
        raise ValueError("stations_m and elevations_m must be 1D arrays of equal length")
    if len(stations) < 2:
        raise ValueError("transect requires at least 2 station/elevation points")
    if not (np.isfinite(stations).all() and np.isfinite(elevations).all()):
        raise ValueError("stations_m and elevations_m must be finite")
    if (np.diff(stations) < 0.0).any():
        raise ValueError("stations_m must be monotonically non-decreasing")
    if not stations[-1] > stations[0]:
        raise ValueError("stations_m must span a strictly positive width")

    raw_stages = np.asarray(stages_m, dtype=np.float64)
    if raw_stages.ndim > 1:
        raise ValueError(f"stages_m must be scalar or 1D, got shape {raw_stages.shape}")
    stages = np.atleast_1d(raw_stages)
    if not np.isfinite(stages).all():
        raise ValueError("stages_m must be finite")

    raw_manning = np.asarray(manning, dtype=np.float64)
    if raw_manning.ndim == 0:
        n_val = float(raw_manning)
        if not (np.isfinite(n_val) and n_val > 0.0):
            raise ValueError(f"scalar manning must be finite and positive, got {n_val}")
        roughness = np.array([[float(stations[0]), n_val]], dtype=np.float64)
    elif raw_manning.ndim == 2 and raw_manning.shape[0] >= 1 and raw_manning.shape[1] == 2:
        roughness = raw_manning
        if not np.isfinite(roughness).all():
            raise ValueError("manning subsection table must be finite")
        if (roughness[:, 1] <= 0.0).any():
            raise ValueError("all manning roughness values must be positive")
        if (np.diff(roughness[:, 0]) <= 0.0).any():
            raise ValueError("manning subsection stations must be strictly increasing")
        if roughness[0, 0] > stations[0]:
            raise ValueError("first manning subsection station must be <= stations_m[0]")
    else:
        raise ValueError("manning must be a positive scalar or a (M, 2) array of (left_station_m, manning_n)")

    parsed_levee: tuple[float, float] | None = None
    if levee is not None:
        if len(levee) != 2:
            raise ValueError("levee must be a (levee_station_m, crest_elevation_m) pair")
        levee_station = float(levee[0])
        levee_crest = float(levee[1])
        if not (np.isfinite(levee_station) and np.isfinite(levee_crest)):
            raise ValueError("levee station and crest elevation must be finite")
        parsed_levee = (levee_station, levee_crest)

    return stations, elevations, stages, roughness, parsed_levee


def transect_properties(
    stations_m: Any,
    elevations_m: Any,
    stages_m: Any,
    *,
    manning: Any,
    levee: tuple[float, float] | None = None,
) -> tuple[np.ndarray, np.ndarray, np.ndarray]:
    """Integrate area, top width, and additive Manning conveyance on a surveyed transect."""
    x, bed, stages, roughness, parsed_levee = _parse_transect_inputs(stations_m, elevations_m, stages_m, manning, levee)
    if len(stages) == 0:
        empty = np.empty(0, dtype=np.float64)
        return empty, empty.copy(), empty.copy()

    totals = np.zeros((len(stages), 3), dtype=np.float64)
    x0, x1 = x[:-1], x[1:]
    z0, z1 = bed[:-1], bed[1:]
    run = x1 - x0
    rise_per_m = np.divide(z1 - z0, run, out=np.zeros_like(run), where=run > 0.0)

    if parsed_levee is not None:
        levee_station, crest = parsed_levee
        groups: list[tuple[np.ndarray, float]] = [
            (stages < crest, levee_station),
            (stages >= crest, float(x[-1])),
        ]
    else:
        groups = [(np.ones(len(stages), dtype=bool), float(x[-1]))]

    for active_stages, cutoff in groups:
        if not active_stages.any():
            continue
        levels = stages[active_stages, None]
        for j, (left, n_val) in enumerate(roughness):
            next_station = float(roughness[j + 1, 0]) if j + 1 < len(roughness) else float(x[-1])
            right = min(cutoff, next_station)
            if right <= left:
                continue
            a = np.maximum(x0, left)
            b = np.minimum(x1, right)
            vertical = (run == 0.0) & (x0 >= left) & (x0 < right)
            segments = (b > a) | vertical
            if right == x[-1]:
                segments |= (run == 0.0) & (x0 == right)
            if not segments.any():
                continue

            dx = (b - a)[segments]
            za = (z0 + (a - x0) * rise_per_m)[segments]
            zb = (z1 + (b - x1) * rise_per_m)[segments]
            high = levels - np.minimum(za, zb)
            low = levels - np.maximum(za, zb)
            fraction = np.where(low >= 0.0, 1.0, np.clip(high / np.maximum(high - low, 1e-12), 0.0, 1.0))
            width = fraction * dx
            area = (0.5 * (np.maximum(high, 0.0) + np.maximum(low, 0.0)) * width).sum(axis=1)
            perimeter = (fraction * np.hypot(dx, zb - za)).sum(axis=1)
            radius = np.divide(area, perimeter, out=np.zeros_like(area), where=perimeter > 0.0)
            conveyance = area * np.power(radius, 2.0 / 3.0) / n_val
            totals[active_stages] += np.column_stack((area, width.sum(axis=1), conveyance))

    return totals[:, 0].copy(), totals[:, 1].copy(), totals[:, 2].copy()


def _trapezoid_properties(
    stages: np.ndarray,
    bed: float,
    width: float,
    side_slope: float,
    manning: float,
) -> tuple[np.ndarray, np.ndarray, np.ndarray]:
    depth = np.maximum(stages - bed, 0.0)
    area = depth * (width + side_slope * depth)
    top_width = width + 2.0 * side_slope * depth
    wetted = width + 2.0 * depth * np.hypot(1.0, side_slope)
    radius = np.divide(area, wetted, out=np.zeros_like(area), where=wetted > 0.0)
    conveyance = area * np.power(radius, 2.0 / 3.0) / manning
    return area, top_width, conveyance


def fit_transect(
    stations_m: Any,
    elevations_m: Any,
    *,
    stage_range: tuple[float, float],
    manning: Any,
    levee: tuple[float, float] | None = None,
) -> FittedSection:
    """Fit an equivalent trapezoidal `FittedSection` over `stage_range`."""
    if len(stage_range) != 2:
        raise ValueError("stage_range must be a (low, high) pair")
    stage_lo = float(stage_range[0])
    stage_hi = float(stage_range[1])
    if not (np.isfinite(stage_lo) and np.isfinite(stage_hi) and stage_hi > stage_lo):
        raise ValueError(f"stage_range must satisfy finite low < high, got {stage_range!r}")

    stages = np.linspace(stage_lo, stage_hi, _STAGE_FIT_SAMPLES, dtype=np.float64)
    area, top_width, conveyance = transect_properties(stations_m, elevations_m, stages, manning=manning, levee=levee)
    if (area <= 0.0).any() or (top_width <= 0.0).any() or (conveyance <= 0.0).any():
        raise ValueError("transect is dry or has zero conveyance within stage_range")

    slope_t = float(np.polyfit(stages, top_width, 1)[0])
    side_guess = max(0.0, 0.5 * slope_t)
    mid = len(stages) // 2
    if side_guess > 1e-6:
        disc = float(top_width[mid] ** 2 - 4.0 * side_guess * area[mid])
        h_mid = (
            float(top_width[mid] - np.sqrt(disc)) / (2.0 * side_guess)
            if disc >= 0.0
            else float(area[mid] / top_width[mid])
        )
    else:
        h_mid = float(area[mid] / top_width[mid])

    bed_upper = stage_lo - 0.02 - 1e-6
    elev_min = float(np.min(np.asarray(elevations_m, dtype=np.float64)))
    bed_guess = float(stages[mid] - h_mid)
    bed_lower = min(bed_guess - 50.0, elev_min - 50.0, bed_upper - 50.0)
    width_lower = 0.5
    width_upper = max(5000.0, 5.0 * float(np.max(top_width)))
    side_lower = 0.0
    side_upper = max(500.0, 5.0 * side_guess + 100.0)
    log_n_lower = float(np.log(1e-5))
    log_n_upper = float(np.log(10.0))

    bed_guess = float(np.clip(bed_guess, bed_lower + 1e-3, bed_upper - 1e-3))
    width_guess = float(
        np.clip(float(top_width[mid]) - 2.0 * side_guess * h_mid, width_lower + 1e-3, width_upper - 1e-3)
    )
    side_guess = float(np.clip(side_guess, side_lower + 1e-6, side_upper - 1e-3))
    _, _, k_unit = _trapezoid_properties(stages, bed_guess, width_guess, side_guess, 1.0)
    log_n_guess = float(np.clip(np.median(np.log(k_unit / conveyance)), log_n_lower + 1e-3, log_n_upper - 1e-3))

    def residual(params: np.ndarray) -> np.ndarray:
        a_fit, t_fit, k_fit = _trapezoid_properties(
            stages, float(params[0]), float(params[1]), float(params[2]), float(np.exp(params[3]))
        )
        return np.concatenate(
            (
                np.log(a_fit / area),
                0.35 * np.log(t_fit / top_width),
                np.log(k_fit / conveyance),
            )
        )

    fit = least_squares(
        residual,
        np.array([bed_guess, width_guess, side_guess, log_n_guess], dtype=np.float64),
        bounds=(
            np.array([bed_lower, width_lower, side_lower, log_n_lower], dtype=np.float64),
            np.array([bed_upper, width_upper, side_upper, log_n_upper], dtype=np.float64),
        ),
        x_scale="jac",
        ftol=1e-12,
        xtol=1e-12,
        gtol=1e-12,
        max_nfev=1000,
    )
    if not fit.success:
        raise ValueError(f"trapezoid fit failed: {fit.message}")

    bed_fit = float(fit.x[0])
    width_fit = float(fit.x[1])
    side_fit = float(fit.x[2])
    manning_fit = float(np.exp(fit.x[3]))
    a_fit, _, k_fit = _trapezoid_properties(stages, bed_fit, width_fit, side_fit, manning_fit)

    return FittedSection(
        bed_m=bed_fit,
        width_m=width_fit,
        side_slope=side_fit,
        manning=manning_fit,
        max_area_rel_error=float(np.max(np.abs(a_fit / area - 1.0))),
        max_conveyance_rel_error=float(np.max(np.abs(k_fit / conveyance - 1.0))),
    )


def _evaluate_forcing_at(
    base: float,
    amplitude: float,
    start: float,
    duration: float,
    first_sample: int,
    sample_count: int,
    samples: np.ndarray,
    t0: float,
) -> float:
    if sample_count != 0:
        series = samples[first_sample : first_sample + sample_count]
        return float(np.interp(t0, series["time"], series["value"]))
    if amplitude == 0.0 or t0 <= start or duration <= 0.0:
        return float(base)
    x = (t0 - start) / duration
    if x >= 1.0:
        return float(base)
    shape = 4.0 * x * (1.0 - x)
    return float(base + amplitude * shape * shape)


def _evaluate_boundary_at(
    boundary: tuple[int, int, float, float, float, float, int, int],
    samples: np.ndarray,
    t0: float,
) -> float:
    _, kind_id, base, amplitude, start, duration, first_sample, sample_count = boundary
    if kind_id == WALL_BOUNDARY:
        return 0.0
    return _evaluate_forcing_at(base, amplitude, start, duration, first_sample, sample_count, samples, t0)


def _cell_hydraulics(
    depth: float,
    width: float,
    side_slope: float,
    manning: float,
    discharge: float,
) -> tuple[float, float, float]:
    area = depth * (width + side_slope * depth)
    velocity_head = 0.0 if discharge == 0.0 else (discharge * discharge) / (2.0 * GRAVITY * area * area)
    if manning == 0.0 or discharge == 0.0:
        friction_slope = 0.0
    else:
        perimeter = width + 2.0 * depth * np.hypot(1.0, side_slope)
        radius = area / perimeter
        conveyance = area * (radius ** (2.0 / 3.0)) / manning
        friction_slope = (discharge / conveyance) ** 2
    return area, velocity_head, friction_slope


def _critical_depth(width: float, side_slope: float, abs_discharge: float) -> float:
    if abs_discharge == 0.0:
        return 0.0
    q2 = abs_discharge * abs_discharge

    def f(h: float) -> float:
        area = h * (width + side_slope * h)
        top_width = width + 2.0 * side_slope * h
        return GRAVITY * area * area * area / top_width - q2

    h_hi = max(1.0, (q2 / (GRAVITY * width * width)) ** (1.0 / 3.0))
    while f(h_hi) < 0.0:
        h_hi *= 2.0
    return float(brentq(f, 0.0, h_hi, xtol=1e-12, rtol=1e-12))


def _reach_cell_discharges(q_left: float, r_qlat: np.ndarray) -> np.ndarray:
    cum_before = np.concatenate(([0.0], np.cumsum(r_qlat[:-1])))
    return q_left + cum_before + 0.5 * r_qlat


def _step_gvf(
    z1: float,
    bed1: float,
    width1: float,
    side1: float,
    manning1: float,
    bed2: float,
    width2: float,
    side2: float,
    manning2: float,
    ds: float,
    q1: float,
    q2: float,
    going_upstream: bool,
) -> float:
    abs_q1 = abs(q1)
    abs_q2 = abs(q2)
    hc1 = _critical_depth(width1, side1, abs_q1)
    hc2 = _critical_depth(width2, side2, abs_q2)
    h1_eff = max(z1 - bed1, _SUBCRITICAL_FROUDE_FLOOR * hc1, _MIN_WET_DEPTH_M)
    h2_min = max(_SUBCRITICAL_FROUDE_FLOOR * hc2, _MIN_WET_DEPTH_M)
    z2_min = bed2 + h2_min

    area1, vh1, sf1 = _cell_hydraulics(h1_eff, width1, side1, manning1, abs_q1)
    head1 = (bed1 + h1_eff) + vh1

    # Zero-momentum lateral inflow adds momentum drag (u / (g A)) dQ along the flow;
    # momentum-carrying lateral outflow has zero net drag relative to Bernoulli head.
    if q1 * q2 < 0.0:
        dq_inflow = 0.0
    elif going_upstream:
        dq_inflow = max(0.0, abs_q1 - abs_q2)
    else:
        dq_inflow = max(0.0, abs_q2 - abs_q1)
    u1_over_ga1 = 0.0 if abs_q1 == 0.0 else abs_q1 / (GRAVITY * area1 * area1)

    def inflow_head_loss(area2: float) -> float:
        if dq_inflow == 0.0:
            return 0.0
        u2_over_ga2 = 0.0 if abs_q2 == 0.0 else abs_q2 / (GRAVITY * area2 * area2)
        return 0.5 * (u1_over_ga1 + u2_over_ga2) * dq_inflow

    if going_upstream:
        rhs = head1 + 0.5 * ds * sf1

        def res_up(z2: float) -> float:
            area2, vh2, sf2 = _cell_hydraulics(z2 - bed2, width2, side2, manning2, abs_q2)
            return z2 + vh2 - 0.5 * ds * sf2 - inflow_head_loss(area2) - rhs

        if res_up(z2_min) >= 0.0:
            return z2_min
        step = max(1.0, abs(rhs - z2_min) + 1.0)
        z_hi = z2_min + step
        while res_up(z_hi) < 0.0:
            step *= 2.0
            z_hi = z2_min + step
        return float(brentq(res_up, z2_min, z_hi, xtol=1e-11, rtol=1e-12))

    rhs = head1 - 0.5 * ds * sf1

    def energy_plus_friction(z2: float) -> float:
        area2, vh2, sf2 = _cell_hydraulics(z2 - bed2, width2, side2, manning2, abs_q2)
        return z2 + vh2 + 0.5 * ds * sf2 + inflow_head_loss(area2)

    step = max(1.0, abs(rhs - z2_min) + 1.0)
    z_hi = z2_min + step
    while energy_plus_friction(z_hi) < rhs:
        step *= 2.0
        z_hi = z2_min + step

    eps = 1e-6 * max(1.0, h2_min)
    slope_at_min = (energy_plus_friction(z2_min + eps) - energy_plus_friction(z2_min)) / eps
    if slope_at_min < 0.0:
        opt = minimize_scalar(energy_plus_friction, bounds=(z2_min, z_hi), method="bounded")
        z_star = float(opt.x)
    else:
        z_star = z2_min

    if energy_plus_friction(z_star) >= rhs:
        return z_star
    return float(brentq(lambda z2: energy_plus_friction(z2) - rhs, z_star, z_hi, xtol=1e-11, rtol=1e-12))


def _integrate_reach(
    cells: np.ndarray,
    from_end: int,
    z_port: float,
    q_left: float,
    r_qlat: np.ndarray,
) -> tuple[np.ndarray, float]:
    count = len(cells)
    stages = np.empty(count, dtype=np.float64)
    q_right = q_left + float(np.sum(r_qlat))
    q_cells = _reach_cell_discharges(q_left, r_qlat)

    if from_end == RIGHT_END:
        end_idx = count - 1
        order = range(count - 2, -1, -1)
        prev_offset = 1
        far_idx = 0
        q_port_end = q_right
        q_port_far = q_left
    else:
        end_idx = 0
        order = range(1, count)
        prev_offset = -1
        far_idx = count - 1
        q_port_end = q_left
        q_port_far = q_right

    def is_upstream(q_prev: float, q_curr: float) -> bool:
        q_mid = 0.5 * (q_prev + q_curr)
        return (from_end == RIGHT_END and q_mid >= 0.0) or (from_end == LEFT_END and q_mid < 0.0)

    c_end = cells[end_idx]
    q_end_cell = float(q_cells[end_idx])
    stages[end_idx] = _step_gvf(
        z_port,
        float(c_end["bed"]),
        float(c_end["width"]),
        float(c_end["side_slope"]),
        float(c_end["manning"]),
        float(c_end["bed"]),
        float(c_end["width"]),
        float(c_end["side_slope"]),
        float(c_end["manning"]),
        0.5 * float(c_end["dx"]),
        q_port_end,
        q_end_cell,
        is_upstream(q_port_end, q_end_cell),
    )

    for i in order:
        c_prev = cells[i + prev_offset]
        c_curr = cells[i]
        ds = 0.5 * (float(c_prev["dx"]) + float(c_curr["dx"]))
        q_prev = float(q_cells[i + prev_offset])
        q_curr = float(q_cells[i])
        stages[i] = _step_gvf(
            stages[i + prev_offset],
            float(c_prev["bed"]),
            float(c_prev["width"]),
            float(c_prev["side_slope"]),
            float(c_prev["manning"]),
            float(c_curr["bed"]),
            float(c_curr["width"]),
            float(c_curr["side_slope"]),
            float(c_curr["manning"]),
            ds,
            q_prev,
            q_curr,
            is_upstream(q_prev, q_curr),
        )

    c_far = cells[far_idx]
    q_far_cell = float(q_cells[far_idx])
    z_far_port = _step_gvf(
        stages[far_idx],
        float(c_far["bed"]),
        float(c_far["width"]),
        float(c_far["side_slope"]),
        float(c_far["manning"]),
        float(c_far["bed"]),
        float(c_far["width"]),
        float(c_far["side_slope"]),
        float(c_far["manning"]),
        0.5 * float(c_far["dx"]),
        q_far_cell,
        q_port_far,
        is_upstream(q_far_cell, q_port_far),
    )
    return stages, z_far_port


def _build_spanning_plan(
    reach_nodes: list[tuple[int, int]],
    stage_seeds: dict[int, float],
    discharges: np.ndarray,
    reach_qlats: list[np.ndarray],
) -> tuple[list[tuple[int, int, int, int]], list[int]]:
    adjacency: dict[int, list[tuple[int, int, int]]] = {}
    all_nodes: set[int] = set()
    for r_idx, (n_left, n_right) in enumerate(reach_nodes):
        all_nodes.add(n_left)
        all_nodes.add(n_right)
        adjacency.setdefault(n_left, []).append((r_idx, LEFT_END, n_right))
        adjacency.setdefault(n_right, []).append((r_idx, RIGHT_END, n_left))

    visited_nodes: set[int] = set(stage_seeds)
    tree_reaches: set[int] = set()
    tree_steps: list[tuple[int, int, int, int]] = []
    frontier: deque[tuple[int, int, int, int]] = deque()

    def push_incident(node: int) -> None:
        incident = adjacency.get(node, ())
        up_steps: list[tuple[int, int, int, int]] = []
        dn_steps: list[tuple[int, int, int, int]] = []
        for r_idx, from_end, other_node in incident:
            if r_idx in tree_reaches or other_node in visited_nodes:
                continue
            q_mid = float(discharges[r_idx]) + 0.5 * float(np.sum(reach_qlats[r_idx]))
            going_up = (from_end == RIGHT_END and q_mid >= 0.0) or (from_end == LEFT_END and q_mid < 0.0)
            step_item = (r_idx, from_end, node, other_node)
            if going_up:
                up_steps.append(step_item)
            else:
                dn_steps.append(step_item)
        for step_item in reversed(up_steps):
            frontier.appendleft(step_item)
        for step_item in dn_steps:
            frontier.append(step_item)

    for seed_node in sorted(stage_seeds):
        push_incident(seed_node)

    while frontier:
        r_idx, from_end, u_node, v_node = frontier.popleft()
        if r_idx in tree_reaches or v_node in visited_nodes:
            continue
        visited_nodes.add(v_node)
        tree_reaches.add(r_idx)
        tree_steps.append((r_idx, from_end, u_node, v_node))
        push_incident(v_node)

    if visited_nodes != all_nodes:
        raise ValueError("warm_start could not reach every reach from stage boundaries")

    chords = [r_idx for r_idx in range(len(reach_nodes)) if r_idx not in tree_reaches]
    return tree_steps, chords


def _evaluate_spanning_plan(
    tree_steps: list[tuple[int, int, int, int]],
    chords: list[int],
    reach_cells: list[np.ndarray],
    reach_nodes: list[tuple[int, int]],
    stage_seeds: dict[int, float],
    discharges: np.ndarray,
    reach_qlats: list[np.ndarray],
) -> tuple[list[np.ndarray], np.ndarray]:
    node_stage: dict[int, float] = dict(stage_seeds)
    reach_stages: list[np.ndarray | None] = [None] * len(reach_cells)

    for r_idx, from_end, u_node, v_node in tree_steps:
        stages, z_v = _integrate_reach(
            reach_cells[r_idx], from_end, node_stage[u_node], float(discharges[r_idx]), reach_qlats[r_idx]
        )
        reach_stages[r_idx] = stages
        node_stage[v_node] = z_v

    residuals = np.empty(len(chords), dtype=np.float64)
    for m, r_idx in enumerate(chords):
        n_left, n_right = reach_nodes[r_idx]
        q_left = float(discharges[r_idx])
        q_mid = q_left + 0.5 * float(np.sum(reach_qlats[r_idx]))
        if q_mid >= 0.0:
            stages, z_left_pred = _integrate_reach(
                reach_cells[r_idx], RIGHT_END, node_stage[n_right], q_left, reach_qlats[r_idx]
            )
            residuals[m] = z_left_pred - node_stage[n_left]
        else:
            stages, z_right_pred = _integrate_reach(
                reach_cells[r_idx], LEFT_END, node_stage[n_left], q_left, reach_qlats[r_idx]
            )
            residuals[m] = node_stage[n_right] - z_right_pred
        reach_stages[r_idx] = stages

    return [s for s in reach_stages if s is not None], residuals


def _solve_discharge_and_stages(
    reach_cells: list[np.ndarray],
    reach_nodes: list[tuple[int, int]],
    stage_seeds: dict[int, float],
    a_eq: np.ndarray,
    b_eq: np.ndarray,
    reach_qlats: list[np.ndarray],
) -> tuple[np.ndarray, list[np.ndarray]]:
    n_reaches = len(reach_cells)
    if len(a_eq) == 0:
        rank = 0
        q_part = np.zeros(n_reaches, dtype=np.float64)
        vt = np.eye(n_reaches, dtype=np.float64)
    else:
        _, singular, vt = np.linalg.svd(a_eq, full_matrices=True)
        tol = max(a_eq.shape) * np.finfo(np.float64).eps * (float(singular[0]) if singular[0] > 0.0 else 1.0)
        rank = int(np.sum(singular > tol))
        q_part, _, _, _ = np.linalg.lstsq(a_eq, b_eq, rcond=None)
        res = float(np.max(np.abs(a_eq @ q_part - b_eq)))
        scale = max(1.0, float(np.max(np.abs(q_part))), float(np.max(np.abs(b_eq))))
        if res > 1e-6 * scale:
            raise ValueError(f"inconsistent steady discharge boundaries (residual {res:.3e})")

    tree_steps, chords = _build_spanning_plan(reach_nodes, stage_seeds, q_part, reach_qlats)
    nullity = n_reaches - rank
    if nullity == 0:
        stages, _ = _evaluate_spanning_plan(
            tree_steps, chords, reach_cells, reach_nodes, stage_seeds, q_part, reach_qlats
        )
        return q_part, stages

    null_basis = vt[rank:]
    if len(chords) != nullity:
        raise ValueError(f"steady stage closure count ({len(chords)}) does not match discharge nullity ({nullity})")

    def solve_with_plan(
        plan_tree: list[tuple[int, int, int, int]],
        plan_chords: list[int],
        alpha_init: np.ndarray,
    ) -> tuple[np.ndarray, np.ndarray]:
        def residual_vec(alpha: np.ndarray) -> np.ndarray:
            q_trial = q_part + null_basis.T @ alpha
            _, mismatch = _evaluate_spanning_plan(
                plan_tree, plan_chords, reach_cells, reach_nodes, stage_seeds, q_trial, reach_qlats
            )
            return mismatch

        r0 = residual_vec(alpha_init)
        if float(np.max(np.abs(r0))) <= 1e-10:
            return alpha_init, r0

        fit = least_squares(
            residual_vec,
            alpha_init,
            method="trf",
            x_scale="jac",
            ftol=1e-11,
            xtol=1e-11,
            gtol=1e-11,
            max_nfev=250 * (nullity + 1),
        )
        alpha_best = np.asarray(fit.x, dtype=np.float64)
        r_best = np.asarray(fit.fun, dtype=np.float64)

        if nullity == 1 and float(np.max(np.abs(r_best))) > 1e-8:
            q_scale = max(1.0, float(np.max(np.abs(q_part))), float(np.max(np.abs(b_eq))) if len(b_eq) else 1.0)
            null_vec = null_basis[0]
            candidates = [0.0, float(alpha_best[0])]
            for r_idx in range(n_reaches):
                if abs(float(null_vec[r_idx])) > 1e-12:
                    candidates.append(float(-q_part[r_idx] / null_vec[r_idx]))
            step = 0.05 * q_scale
            for _ in range(14):
                candidates.extend((-step, step))
                step *= 2.0
            evaluated = sorted({c: float(residual_vec(np.array([c]))[0]) for c in candidates}.items())
            for (a0, v0), (a1, v1) in zip(evaluated[:-1], evaluated[1:]):
                if v0 * v1 <= 0.0:
                    root = float(
                        brentq(lambda c: float(residual_vec(np.array([c]))[0]), a0, a1, xtol=1e-10, rtol=1e-12)
                    )
                    alpha_best = np.array([root], dtype=np.float64)
                    r_best = residual_vec(alpha_best)
                    break

        return alpha_best, r_best

    alpha_opt, res_opt = solve_with_plan(tree_steps, chords, np.zeros(nullity, dtype=np.float64))
    q_opt = q_part + null_basis.T @ alpha_opt
    refined_tree, refined_chords = _build_spanning_plan(reach_nodes, stage_seeds, q_opt, reach_qlats)
    if refined_tree != tree_steps:
        alpha_opt, res_opt = solve_with_plan(refined_tree, refined_chords, alpha_opt)
        q_opt = q_part + null_basis.T @ alpha_opt
        tree_steps, chords = refined_tree, refined_chords

    max_res = float(np.max(np.abs(res_opt)))
    if max_res > 1e-3:
        raise ValueError(f"steady network stage closure failed to converge (max residual {max_res:.3e} m)")

    stages, _ = _evaluate_spanning_plan(tree_steps, chords, reach_cells, reach_nodes, stage_seeds, q_opt, reach_qlats)
    return q_opt, stages


def warm_start_network(network: Network, *, t0: Any = 0.0) -> None:
    """Compute steady GVF stage and discharge and update `network` initial states in place."""
    t0_val = coerce_t0_seconds(t0, getattr(network, "epoch", None))
    if not np.isfinite(t0_val):
        raise ValueError(f"t0 must be finite, got {t0}")

    network._validate_ports_assigned()

    all_samples = (
        np.concatenate(network._boundary_samples)
        if network._boundary_samples
        else np.empty(0, dtype=BOUNDARY_SAMPLE_DTYPE)
    )

    total_cells = sum(info.count for info in network._reaches.values())
    cell_q_lat = np.zeros(total_cells, dtype=np.float64)
    for spec in getattr(network, "_lateral_sources", ()):
        raw_val = _evaluate_forcing_at(
            spec.base,
            spec.amplitude,
            spec.start,
            spec.duration,
            spec.first_sample,
            spec.sample_count,
            all_samples,
            t0_val,
        )
        for cell_idx, scale in zip(spec.cells, spec.scales):
            cell_q_lat[cell_idx] += scale * raw_val

    reach_qlats: list[np.ndarray] = []
    q_lat_total = np.empty(len(network._reaches), dtype=np.float64)
    for r_idx, info in enumerate(network._reaches.values()):
        r_qlat = cell_q_lat[info.first : info.first + info.count]
        reach_qlats.append(r_qlat)
        q_lat_total[r_idx] = float(np.sum(r_qlat))

    port_to_reach: dict[int, tuple[int, int]] = {}
    for r_idx, info in enumerate(network._reaches.values()):
        port_to_reach[info.left_port] = (r_idx, LEFT_END)
        port_to_reach[info.right_port] = (r_idx, RIGHT_END)

    port_to_node: dict[int, int] = {}
    next_node = 0
    for p1, p2, p3 in network._junctions:
        port_to_node[p1] = next_node
        port_to_node[p2] = next_node
        port_to_node[p3] = next_node
        next_node += 1
    for up_name, dn_name in getattr(network, "_serial_links", ()):
        port_to_node[network._reaches[up_name].right_port] = next_node
        port_to_node[network._reaches[dn_name].left_port] = next_node
        next_node += 1

    stage_seeds: dict[int, float] = {}
    rows: list[np.ndarray] = []
    rhs: list[float] = []
    n_reaches = len(network._reaches)

    for boundary in network._boundaries:
        port, kind_id = boundary[0], boundary[1]
        r_idx, end_id = port_to_reach[port]
        val = _evaluate_boundary_at(boundary, all_samples, t0_val)
        node_id = next_node
        next_node += 1
        port_to_node[port] = node_id
        if kind_id == STAGE_BOUNDARY:
            stage_seeds[node_id] = val
        elif kind_id in (DISCHARGE_BOUNDARY, WALL_BOUNDARY):
            row = np.zeros(n_reaches, dtype=np.float64)
            row[r_idx] = 1.0
            rows.append(row)
            rhs.append(val - float(q_lat_total[r_idx]) if end_id == RIGHT_END else val)
        else:
            raise ValueError(f"unsupported boundary kind id {kind_id}")

    if not stage_seeds:
        raise ValueError("warm_start requires at least one stage boundary")

    for p1, p2, p3 in network._junctions:
        row = np.zeros(n_reaches, dtype=np.float64)
        j_rhs = 0.0
        for port in (p1, p2, p3):
            r_idx, end_id = port_to_reach[port]
            if end_id == RIGHT_END:
                row[r_idx] += 1.0
                j_rhs -= float(q_lat_total[r_idx])
            else:
                row[r_idx] -= 1.0
        rows.append(row)
        rhs.append(j_rhs)

    for up_name, dn_name in getattr(network, "_serial_links", ()):
        up_idx, _ = port_to_reach[network._reaches[up_name].right_port]
        dn_idx, _ = port_to_reach[network._reaches[dn_name].left_port]
        row = np.zeros(n_reaches, dtype=np.float64)
        row[up_idx] += 1.0
        row[dn_idx] -= 1.0
        rows.append(row)
        rhs.append(-float(q_lat_total[up_idx]))

    a_eq = np.vstack(rows) if rows else np.empty((0, n_reaches), dtype=np.float64)
    b_eq = np.asarray(rhs, dtype=np.float64)
    reach_nodes = [(port_to_node[info.left_port], port_to_node[info.right_port]) for info in network._reaches.values()]

    discharges, reach_stages = _solve_discharge_and_stages(
        network._cells, reach_nodes, stage_seeds, a_eq, b_eq, reach_qlats
    )

    for r_idx, (cells, stages, r_qlat) in enumerate(zip(network._cells, reach_stages, reach_qlats)):
        depth = stages - cells["bed"]
        network._initial[r_idx]["area"] = total_area_from_depth(
            depth,
            cells["width"],
            cells["side_slope"],
            cells["storage_depth"],
            cells["storage_slope"],
        )
        network._initial[r_idx]["discharge"] = _reach_cell_discharges(float(discharges[r_idx]), r_qlat)
