"""Pre-flight physics and configuration diagnostics for `hydro.Network`."""

from __future__ import annotations

from dataclasses import dataclass
from typing import TYPE_CHECKING, Any, Literal

import numpy as np

from ._core import (
    BOUNDARY_SAMPLE_DTYPE,
    DISCHARGE_BOUNDARY,
    DRY_DEPTH,
    GRAVITY,
    RIGHT_END,
    STAGE_BOUNDARY,
    WALL_BOUNDARY,
    conveyance_area_from_depth,
    depth_from_total_area,
)
from ._hydraulics import _evaluate_forcing_at
from ._time import coerce_duration_seconds

if TYPE_CHECKING:
    from . import Network

DiagnosticSeverity = Literal["error", "warning"]
DiagnosticCode = Literal[
    "dry_open_port",
    "supercritical_open_port",
    "near_critical_open_port",
    "stage_below_invert",
    "boundary_series_coverage",
    "lateral_series_coverage",
    "lateral_excess_withdrawal",
    "steep_bed_step",
    "junction_stage_mismatch",
    "junction_flow_imbalance",
]


@dataclass(frozen=True, slots=True)
class Diagnostic:
    """Immutable pre-flight diagnostic finding for a `Network`."""

    severity: DiagnosticSeverity
    code: DiagnosticCode
    reach: str
    message: str
    hint: str
    cell_index: int | None = None
    distance_m: float | None = None

    def to_dict(self) -> dict[str, Any]:
        """Serialize diagnostic fields into a plain dictionary."""
        return {
            "severity": self.severity,
            "code": self.code,
            "reach": self.reach,
            "message": self.message,
            "hint": self.hint,
            "cell_index": self.cell_index,
            "distance_m": self.distance_m,
        }


def _inspect_open_port(
    diagnostics: list[Diagnostic],
    *,
    port_id: int,
    role: str,
    cell_idx: int,
    reach_name: str,
    end_name: str,
    distance_m: float,
    depth_m: float,
    bed_m: float,
    froude: float,
) -> None:
    if depth_m <= DRY_DEPTH:
        diagnostics.append(
            Diagnostic(
                severity="error",
                code="dry_open_port",
                reach=reach_name,
                cell_index=cell_idx,
                distance_m=distance_m,
                message=(
                    f"{role} at reach {reach_name!r} ({end_name} end, port {port_id}, "
                    f"cell {cell_idx}) has dry initial state (depth={depth_m:.6g} m <= "
                    f"{DRY_DEPTH:.0e} m, bed={bed_m:.3f} m)"
                ),
                hint=(
                    "Increase initial stage or area at this open port above bed + 1e-5 m, "
                    "or replace the open boundary with a reflecting wall."
                ),
            )
        )
        return
    if froude >= 1.0:
        diagnostics.append(
            Diagnostic(
                severity="error",
                code="supercritical_open_port",
                reach=reach_name,
                cell_index=cell_idx,
                distance_m=distance_m,
                message=(
                    f"{role} at reach {reach_name!r} ({end_name} end, port {port_id}, "
                    f"cell {cell_idx}) has supercritical initial flow "
                    f"(Fr={froude:.3f} >= 1.0, depth={depth_m:.3f} m)"
                ),
                hint=(
                    "Subcritical open-port closures require Fr < 1.0; reduce initial "
                    "discharge, widen or deepen the channel, or raise tailwater stage."
                ),
            )
        )
    elif froude >= 0.85:
        diagnostics.append(
            Diagnostic(
                severity="warning",
                code="near_critical_open_port",
                reach=reach_name,
                cell_index=cell_idx,
                distance_m=distance_m,
                message=(
                    f"{role} at reach {reach_name!r} ({end_name} end, port {port_id}, "
                    f"cell {cell_idx}) has near-critical initial flow "
                    f"(0.85 <= Fr={froude:.3f} < 1.0, depth={depth_m:.3f} m)"
                ),
                hint=(
                    "Flows near Fr = 1.0 can become supercritical during transients and "
                    "abort the solver; verify boundary stage and discharge forcing."
                ),
            )
        )


def inspect_network(network: Network, *, duration: Any = None) -> tuple[Diagnostic, ...]:
    """Run physics and configuration pre-flight checks on an assembled `Network`."""
    duration_f: float | None = None
    if duration is not None:
        duration_f = coerce_duration_seconds(duration, name="duration")
        if not np.isfinite(duration_f) or duration_f <= 0.0:
            raise ValueError(f"duration must be finite and positive, got {duration!r}")

    network._validate_ports_assigned()

    cells = np.concatenate(network._cells)
    initial = np.concatenate(network._initial)
    bed = cells["bed"]
    width = cells["width"]
    side_slope = cells["side_slope"]
    storage_depth = cells["storage_depth"]
    storage_slope = cells["storage_slope"]
    dx = cells["dx"]
    area = initial["area"]
    discharge = initial["discharge"]

    depth = depth_from_total_area(area, width, side_slope, storage_depth, storage_slope)
    stage = bed + depth
    wet = depth > DRY_DEPTH
    a_conv = conveyance_area_from_depth(depth, width, side_slope)
    top_width = width + 2.0 * side_slope * depth
    celerity = np.sqrt(GRAVITY * np.divide(a_conv, top_width, out=np.zeros_like(a_conv), where=top_width > 0.0))
    velocity = np.divide(discharge, a_conv, out=np.zeros_like(a_conv), where=wet & (a_conv > 0.0))
    froude = np.divide(np.abs(velocity), celerity, out=np.zeros_like(a_conv), where=wet & (celerity > 0.0))

    port_meta: dict[int, tuple[str, str, float]] = {}
    for reach_name, info in network._reaches.items():
        port_meta[info.left_port] = (reach_name, "left", 0.0)
        port_meta[info.right_port] = (reach_name, "right", float(info.length))

    all_samples = (
        np.concatenate(network._boundary_samples)
        if network._boundary_samples
        else np.empty(0, dtype=BOUNDARY_SAMPLE_DTYPE)
    )

    diagnostics: list[Diagnostic] = []
    port_flux_t0: dict[int, tuple[int, float]] = {}

    for b_idx, (port_id, kind, base, amplitude, b_start, b_dur, first_sample, sample_count) in enumerate(
        network._boundaries
    ):
        if kind == WALL_BOUNDARY:
            port_flux_t0[port_id] = (WALL_BOUNDARY, 0.0)
            continue
        if kind == DISCHARGE_BOUNDARY:
            port_flux_t0[port_id] = (
                DISCHARGE_BOUNDARY,
                _evaluate_forcing_at(base, amplitude, b_start, b_dur, first_sample, sample_count, all_samples, 0.0),
            )
        cell_idx = int(network._ports[port_id][0])
        reach_name, end_name, dist_m = port_meta[port_id]
        kind_name = "stage" if kind == STAGE_BOUNDARY else "discharge"
        _inspect_open_port(
            diagnostics,
            port_id=port_id,
            role=f"Boundary {b_idx} ({kind_name})",
            cell_idx=cell_idx,
            reach_name=reach_name,
            end_name=end_name,
            distance_m=dist_m,
            depth_m=float(depth[cell_idx]),
            bed_m=float(bed[cell_idx]),
            froude=float(froude[cell_idx]),
        )

        if kind == STAGE_BOUNDARY:
            if sample_count > 0:
                span = all_samples[first_sample : first_sample + sample_count]
                min_stage = float(np.min(span["value"]))
            else:
                min_stage = min(base, base + amplitude) if amplitude < 0.0 else base
            cell_bed = float(bed[cell_idx])
            if min_stage <= cell_bed + DRY_DEPTH:
                diagnostics.append(
                    Diagnostic(
                        severity="error",
                        code="stage_below_invert",
                        reach=reach_name,
                        cell_index=cell_idx,
                        distance_m=dist_m,
                        message=(
                            f"Stage boundary {b_idx} at reach {reach_name!r} ({end_name} end, "
                            f"cell {cell_idx}) prescribes minimum stage {min_stage:.3f} m <= "
                            f"bed + 1e-5 m ({cell_bed + DRY_DEPTH:.3f} m)"
                        ),
                        hint=(
                            "Raise the prescribed stage hydrograph above bed + 1e-5 m "
                            "or lower the endpoint bed elevation."
                        ),
                    )
                )

        if duration_f is not None and sample_count > 0:
            span = all_samples[first_sample : first_sample + sample_count]
            t_start = float(span["time"][0])
            t_end = float(span["time"][-1])
            if t_start > 0.0 or t_end < duration_f:
                diagnostics.append(
                    Diagnostic(
                        severity="error",
                        code="boundary_series_coverage",
                        reach=reach_name,
                        cell_index=cell_idx,
                        distance_m=dist_m,
                        message=(
                            f"Boundary {b_idx} series at reach {reach_name!r} ({end_name} end) "
                            f"covers [{t_start:g}, {t_end:g}] s, which does not span "
                            f"[0, {duration_f:g}] s"
                        ),
                        hint=(f"Extend the boundary time series so times[0] <= 0.0 and times[-1] >= {duration_f:g}."),
                    )
                )

    lateral_sources = getattr(network, "_lateral_sources", ())
    if lateral_sources:
        cell_q_lat_t0 = np.zeros(len(cells), dtype=np.float64)
        for spec in lateral_sources:
            if duration_f is not None and spec.sample_count > 0:
                span = all_samples[spec.first_sample : spec.first_sample + spec.sample_count]
                t_start = float(span["time"][0])
                t_end = float(span["time"][-1])
                if t_start > 0.0 or t_end < duration_f:
                    diagnostics.append(
                        Diagnostic(
                            severity="error",
                            code="lateral_series_coverage",
                            reach=spec.reach,
                            cell_index=int(spec.cells[0]) if spec.cells else None,
                            distance_m=float(spec.start_m),
                            message=(
                                f"Lateral source {spec.name!r} on reach {spec.reach!r} "
                                f"covers [{t_start:g}, {t_end:g}] s, which does not span "
                                f"[0, {duration_f:g}] s"
                            ),
                            hint=(
                                f"Extend the lateral time series so times[0] <= 0.0 and times[-1] >= {duration_f:g}."
                            ),
                        )
                    )
            raw_t0 = _evaluate_forcing_at(
                spec.base,
                spec.amplitude,
                spec.start,
                spec.duration,
                spec.first_sample,
                spec.sample_count,
                all_samples,
                0.0,
            )
            for c_idx, scale in zip(spec.cells, spec.scales):
                cell_q_lat_t0[c_idx] += scale * raw_t0

        for reach_name, info in network._reaches.items():
            sl = slice(info.first, info.first + info.count)
            r_qlat = cell_q_lat_t0[sl]
            r_depth = depth[sl]
            dry_sink = np.flatnonzero((r_qlat < 0.0) & (r_depth <= DRY_DEPTH))
            if len(dry_sink) > 0:
                local_i = int(dry_sink[0])
                c_idx = info.first + local_i
                diagnostics.append(
                    Diagnostic(
                        severity="warning",
                        code="lateral_excess_withdrawal",
                        reach=reach_name,
                        cell_index=c_idx,
                        distance_m=float(info.centers[local_i]),
                        message=(
                            f"Reach {reach_name!r} cell {c_idx} has negative lateral sink "
                            f"({float(r_qlat[local_i]):.3f} m^3/s) on an initially dry bed "
                            f"(depth={float(r_depth[local_i]):.6g} m <= {DRY_DEPTH:.0e} m)"
                        ),
                        hint=(
                            "Lateral withdrawal will clamp at dry bed once storage is exhausted; "
                            "ensure initial water depth or upstream inflow supports the sink."
                        ),
                    )
                )
                continue

            q_net_t0 = float(np.sum(r_qlat))
            if q_net_t0 < 0.0:
                has_inflow = False
                for port_id, is_left in ((info.left_port, True), (info.right_port, False)):
                    if port_id in port_flux_t0:
                        b_kind, b_val = port_flux_t0[port_id]
                        inflow = (b_val if is_left else -b_val) if b_kind == DISCHARGE_BOUNDARY else 0.0
                    else:
                        p_cell = info.first if is_left else info.first + info.count - 1
                        q_p = float(discharge[p_cell])
                        inflow = q_p if is_left else -q_p
                    if inflow > 0.0:
                        has_inflow = True
                        break
                reach_volume = float(np.sum(area[sl] * dx[sl]))
                if not has_inflow and reach_volume <= abs(q_net_t0) * 60.0:
                    diagnostics.append(
                        Diagnostic(
                            severity="warning",
                            code="lateral_excess_withdrawal",
                            reach=reach_name,
                            cell_index=info.first,
                            distance_m=0.0,
                            message=(
                                f"Reach {reach_name!r} has net lateral withdrawal {q_net_t0:.3f} m^3/s "
                                f"with zero upstream inflow and initial storage {reach_volume:.3f} m^3 "
                                f"(<= 60 s of withdrawal)"
                            ),
                            hint=(
                                "Lateral withdrawal will clamp at dry bed once storage is exhausted; "
                                "increase initial storage, supply upstream inflow, or reduce withdrawal."
                            ),
                        )
                    )

    for reach_name, info in network._reaches.items():
        if info.count < 2:
            continue
        sl = slice(info.first, info.first + info.count)
        r_bed = bed[sl]
        r_depth = depth[sl]
        r_dx = dx[sl]
        steps = np.abs(np.diff(r_bed))
        limits = np.maximum(1.0, 0.5 * np.maximum(r_depth[:-1], r_depth[1:]))
        edges = np.cumsum(r_dx)
        for local_i in np.flatnonzero(steps > limits):
            idx = int(local_i)
            cell_idx = info.first + idx
            diagnostics.append(
                Diagnostic(
                    severity="warning",
                    code="steep_bed_step",
                    reach=reach_name,
                    cell_index=cell_idx,
                    distance_m=float(edges[idx]),
                    message=(
                        f"Steep bed step of {float(steps[idx]):.3f} m between cells "
                        f"{cell_idx} and {cell_idx + 1} in reach {reach_name!r} "
                        f"(threshold {float(limits[idx]):.3f} m)"
                    ),
                    hint=(
                        "Smooth abrupt bed discontinuities or refine dx across the drop "
                        "to avoid spurious wave reflections or drying."
                    ),
                )
            )

    for up_name, dn_name in getattr(network, "_serial_links", ()):
        up_info = network._reaches[up_name]
        dn_info = network._reaches[dn_name]
        up_last = up_info.first + up_info.count - 1
        dn_first = dn_info.first
        step = abs(float(bed[dn_first]) - float(bed[up_last]))
        limit = max(1.0, 0.5 * max(float(depth[up_last]), float(depth[dn_first])))
        if step > limit:
            diagnostics.append(
                Diagnostic(
                    severity="warning",
                    code="steep_bed_step",
                    reach=up_name,
                    cell_index=up_last,
                    distance_m=float(up_info.length),
                    message=(
                        f"Steep bed step of {step:.3f} m across serial link from reach "
                        f"{up_name!r} (cell {up_last}) to {dn_name!r} (cell {dn_first}) "
                        f"(threshold {limit:.3f} m)"
                    ),
                    hint=(
                        "Smooth abrupt bed discontinuities across serial reach seams "
                        "to avoid spurious wave reflections or drying."
                    ),
                )
            )

    for j_idx, ports in enumerate(network._junctions):
        j_cells: list[int] = []
        j_ends: list[int] = []
        j_reaches: list[str] = []
        for port_id in ports:
            cell_idx, end_id = network._ports[port_id]
            reach_name, end_name, dist_m = port_meta[port_id]
            j_cells.append(int(cell_idx))
            j_ends.append(int(end_id))
            j_reaches.append(reach_name)
            _inspect_open_port(
                diagnostics,
                port_id=port_id,
                role=f"Junction {j_idx} port",
                cell_idx=int(cell_idx),
                reach_name=reach_name,
                end_name=end_name,
                distance_m=dist_m,
                depth_m=float(depth[cell_idx]),
                bed_m=float(bed[cell_idx]),
                froude=float(froude[cell_idx]),
            )

        if all(bool(wet[c]) for c in j_cells):
            stages = [float(stage[c]) for c in j_cells]
            spread = max(stages) - min(stages)
            if spread > 0.10:
                diagnostics.append(
                    Diagnostic(
                        severity="warning",
                        code="junction_stage_mismatch",
                        reach=j_reaches[0],
                        message=(
                            f"Junction {j_idx} ({j_reaches[0]}, {j_reaches[1]}, {j_reaches[2]}) "
                            f"has initial water-surface spread of {spread:.3f} m > 0.10 m"
                        ),
                        hint=(
                            "Initialize connected junction port cells to consistent water-surface "
                            "elevations to avoid an initial shock wave."
                        ),
                    )
                )

        qs = [float(discharge[c]) for c in j_cells]
        outs = [(1.0 if e == RIGHT_END else -1.0) * q for e, q in zip(j_ends, qs)]
        imbalance = abs(sum(outs))
        scale = max(abs(qs[0]), abs(qs[1]), abs(qs[2]), 1.0)
        if imbalance > 0.25 * scale:
            diagnostics.append(
                Diagnostic(
                    severity="warning",
                    code="junction_flow_imbalance",
                    reach=j_reaches[0],
                    message=(
                        f"Junction {j_idx} ({j_reaches[0]}, {j_reaches[1]}, {j_reaches[2]}) "
                        f"has initial outward flow imbalance of {imbalance:.3f} m^3/s "
                        f"(> 25% of {scale:.3f} m^3/s)"
                    ),
                    hint=(
                        "Balance initial discharges across the three junction branches "
                        "(sum of outward flows near zero)."
                    ),
                )
            )

    return tuple(diagnostics)
