"""Reach-level hydrography discretization, topological bed conditioning, and linear referencing."""

from __future__ import annotations

from collections.abc import Mapping
from typing import TYPE_CHECKING, Any

import numpy as np
from shapely.geometry import LineString, MultiLineString, Point
from shapely.ops import linemerge

from ._tabular import (
    _apply_boundaries,
    _apply_gauges,
    _apply_reach_topology,
    _apply_sources,
    _as_float64_array,
    _as_int_array,
    _as_optional_float_list,
    _as_optional_str_list,
    _as_str_list,
    _extract_columns,
    _is_missing,
    _require_columns,
    _resolve_table_epoch,
    _row_count,
)

if TYPE_CHECKING:
    from . import Network, ReachEnd


def _is_geographic_crs(table: Any) -> bool:
    crs = getattr(table, "crs", None)
    return bool(crs is not None and getattr(crs, "is_geographic", False))


def _extract_raw_geometries(table: Any) -> list[Any] | None:
    if isinstance(table, Mapping):
        if "geometry" not in table:
            return None
        raw = table["geometry"]
        return list(raw) if not isinstance(raw, np.ndarray) else raw.tolist()
    if hasattr(table, "columns") and "geometry" in table.columns:
        col = table["geometry"]
        return col.tolist() if hasattr(col, "tolist") else list(col)
    return None


def _extract_reach_linestrings(reaches: Any, reach_names: list[str]) -> tuple[dict[str, LineString], bool]:
    is_geo = _is_geographic_crs(reaches)
    raw_geoms = _extract_raw_geometries(reaches)
    if raw_geoms is None:
        return {}, is_geo
    if len(raw_geoms) != len(reach_names):
        raise ValueError(f"reaches geometry length ({len(raw_geoms)}) does not match row count ({len(reach_names)})")

    out: dict[str, LineString] = {}
    for i, (r_name, geom) in enumerate(zip(reach_names, raw_geoms)):
        if geom is None or getattr(geom, "is_empty", False):
            raise ValueError(f"reach {r_name!r} (row {i}) has missing or empty geometry")
        if isinstance(geom, MultiLineString):
            merged = linemerge(geom)
            if not isinstance(merged, LineString):
                raise ValueError(
                    f"reach {r_name!r} (row {i}) MultiLineString is disconnected and cannot merge to a single LineString"
                )
            line = merged
        elif isinstance(geom, LineString):
            line = geom
        else:
            raise ValueError(f"reach {r_name!r} (row {i}) geometry must be a LineString, got {type(geom).__name__}")
        if not (np.isfinite(line.length) and line.length > 0.0):
            raise ValueError(f"reach {r_name!r} (row {i}) LineString must have positive finite length")
        out[r_name] = line
    return out, is_geo


def _build_reach_node_pairs(cols: dict[str, np.ndarray], reach_names: list[str]) -> list[tuple[Any, Any]]:
    n_rows = len(reach_names)
    known_reaches = set(reach_names)
    has_nodes = "from_node" in cols or "to_node" in cols
    has_pointer = "to_reach" in cols
    if has_nodes and has_pointer:
        raise ValueError("reaches table must specify either ('from_node', 'to_node') or 'to_reach', not both")

    if not has_nodes and not has_pointer:
        if n_rows > 1:
            raise ValueError(
                "multi-reach hydrography requires topology columns: ('from_node', 'to_node') or 'to_reach'"
            )
        return [(0, 1)]

    if has_nodes:
        _require_columns(cols, ("from_node", "to_node"), "reaches")
        from_nodes = cols["from_node"].tolist()
        to_nodes = cols["to_node"].tolist()
        pairs: list[tuple[Any, Any]] = []
        for i, r_name in enumerate(reach_names):
            u = from_nodes[i]
            v = to_nodes[i]
            if _is_missing(u) or isinstance(u, (bool, np.bool_)) or (isinstance(u, str) and not u):
                raise ValueError(f"reaches table has invalid from_node {u!r} for reach {r_name!r}")
            if _is_missing(v) or isinstance(v, (bool, np.bool_)) or (isinstance(v, str) and not v):
                raise ValueError(f"reaches table has invalid to_node {v!r} for reach {r_name!r}")
            if u == v:
                raise ValueError(f"reach {r_name!r} has self-loop on node {u!r}")
            pairs.append((u, v))
        return pairs

    raw_targets = cols["to_reach"].tolist()
    all_endpoints: list[tuple[str, ReachEnd]] = []
    for r_name in reach_names:
        all_endpoints.append((r_name, "left"))
        all_endpoints.append((r_name, "right"))
    parent: dict[tuple[str, ReachEnd], tuple[str, ReachEnd]] = {ep: ep for ep in all_endpoints}

    def find(ep: tuple[str, ReachEnd]) -> tuple[str, ReachEnd]:
        while parent[ep] != ep:
            parent[ep] = parent[parent[ep]]
            ep = parent[ep]
        return ep

    seen_edges: set[tuple[str, str]] = set()
    for i, src in enumerate(reach_names):
        raw_dst = raw_targets[i]
        if _is_missing(raw_dst) or raw_dst == "":
            continue
        dst_items = list(raw_dst) if isinstance(raw_dst, (list, tuple, np.ndarray)) else [raw_dst]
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
            ra = find((src, "right"))
            rb = find((dst, "left"))
            if ra != rb:
                parent[rb] = ra

    return [(find((r_name, "left")), find((r_name, "right"))) for r_name in reach_names]


def _integrate_slope_beds(
    node_pairs: list[tuple[Any, Any]],
    lengths_m: np.ndarray,
    slopes: np.ndarray,
    dn_bed_overrides: list[float | None] | None,
    outlet_bed: float,
) -> tuple[np.ndarray, np.ndarray]:
    if (slopes < 0.0).any():
        raise ValueError("reaches column 'slope' must be non-negative; pass ('up_bed', 'dn_bed') for adverse slopes")

    all_nodes: list[Any] = []
    seen_nodes: set[Any] = set()
    outgoing_nodes: set[Any] = set()
    for u, v in node_pairs:
        outgoing_nodes.add(u)
        for n in (u, v):
            if n not in seen_nodes:
                seen_nodes.add(n)
                all_nodes.append(n)

    node_elev: dict[Any, float] = {n: (outlet_bed if n not in outgoing_nodes else -np.inf) for n in all_nodes}
    if dn_bed_overrides is not None:
        for (_, v), z_dn in zip(node_pairs, dn_bed_overrides):
            if z_dn is not None:
                node_elev[v] = z_dn if node_elev[v] == -np.inf else max(node_elev[v], z_dn)

    n_nodes = len(all_nodes)
    drops = lengths_m * slopes
    for _ in range(n_nodes):
        changed = False
        for i, (u, v) in enumerate(node_pairs):
            zv = node_elev[v]
            if zv == -np.inf:
                continue
            cand = zv + float(drops[i])
            if cand > node_elev[u] + 1e-12:
                node_elev[u] = cand
                changed = True
        if not changed:
            break

    for i, (u, v) in enumerate(node_pairs):
        zv = node_elev[v]
        if zv != -np.inf and zv + float(drops[i]) > node_elev[u] + 1e-9:
            raise ValueError(
                "directed cycle in reaches topology prevents slope-based bed integration; "
                "remove the cycle or supply ('up_bed', 'dn_bed')"
            )

    if any(z == -np.inf for z in node_elev.values()):
        raise ValueError(
            "directed cycle without an outlet prevents slope-based bed integration; "
            "supply ('up_bed', 'dn_bed') or 'bed'"
        )

    up_beds = np.array([node_elev[u] for u, _ in node_pairs], dtype=np.float64)
    dn_beds = np.array([node_elev[v] for _, v in node_pairs], dtype=np.float64)
    return up_beds, dn_beds


def _resolve_point_table(
    table: Any,
    label: str,
    reach_geoms: dict[str, LineString],
    reach_lengths: dict[str, float],
    is_geo_reaches: bool,
    max_snap_distance_m: float | None,
    *,
    allow_interval: bool,
) -> dict[str, Any]:
    if _is_geographic_crs(table):
        raise ValueError(f"{label} GeoDataFrame has a geographic CRS (degrees); reproject to match reaches")

    raw_geoms = _extract_raw_geometries(table)
    cols = _extract_columns(table, label)
    n_rows = _row_count(cols)
    if n_rows == 0 and raw_geoms is not None:
        n_rows = len(raw_geoms)

    has_xy = "x" in cols or "y" in cols
    if has_xy:
        _require_columns(cols, ("x", "y"), label)
        xs = _as_optional_float_list(cols["x"], "x", label)
        ys = _as_optional_float_list(cols["y"], "y", label)
    else:
        xs = None
        ys = None

    has_points = raw_geoms is not None or has_xy
    reaches_opt = _as_optional_str_list(cols["reach"], "reach", label) if "reach" in cols else [None] * n_rows
    dists_opt = (
        _as_optional_float_list(cols["distance_m"], "distance_m", label) if "distance_m" in cols else [None] * n_rows
    )
    starts_opt = (
        _as_optional_float_list(cols["start_m"], "start_m", label)
        if (allow_interval and "start_m" in cols)
        else [None] * n_rows
    )
    ends_opt = (
        _as_optional_float_list(cols["end_m"], "end_m", label)
        if (allow_interval and "end_m" in cols)
        else [None] * n_rows
    )

    resolved_reaches: list[str] = []
    resolved_dists: list[float | None] = []

    for i in range(n_rows):
        r_val = reaches_opt[i]
        d_val = dists_opt[i]
        has_span = allow_interval and (starts_opt[i] is not None or ends_opt[i] is not None)

        if d_val is not None or has_span:
            if r_val is None:
                raise ValueError(f"{label} row {i} requires a 'reach' name")
            resolved_reaches.append(r_val)
            resolved_dists.append(d_val)
            continue

        # If neither distance_m nor point coordinates are provided on a source, whole-reach distributed source applies.
        if allow_interval and not has_points:
            if r_val is None:
                raise ValueError(f"{label} row {i} requires a 'reach' name")
            resolved_reaches.append(r_val)
            resolved_dists.append(None)
            continue

        pt: Point | None = None
        if raw_geoms is not None and raw_geoms[i] is not None:
            g = raw_geoms[i]
            if not isinstance(g, Point) or g.is_empty:
                raise ValueError(f"{label} row {i} geometry must be a non-empty Point, got {type(g).__name__}")
            pt = g
        elif xs is not None and ys is not None:
            xv, yv = xs[i], ys[i]
            if (xv is None) != (yv is None):
                raise ValueError(f"{label} row {i} must specify both 'x' and 'y' or neither")
            if xv is not None and yv is not None:
                pt = Point(xv, yv)

        if pt is None:
            if allow_interval and r_val is not None:
                resolved_reaches.append(r_val)
                resolved_dists.append(None)
                continue
            raise ValueError(f"{label} row {i} requires 'distance_m' or Point coordinates ('geometry' or 'x'/'y')")

        if not reach_geoms:
            raise ValueError(f"snapping {label} row {i} point coordinates requires LineString 'geometry' on reaches")
        if is_geo_reaches:
            raise ValueError(
                f"cannot snap {label} point coordinates onto geographic (degree) reach geometries; "
                "reproject reaches and points to a metric CRS"
            )

        if r_val is not None:
            if r_val not in reach_geoms:
                raise ValueError(f"unknown reach {r_val!r} in {label} row {i}")
            target_reach = r_val
            snap_dist = float(reach_geoms[target_reach].distance(pt))
        else:
            target_reach = min(reach_geoms, key=lambda name: float(reach_geoms[name].distance(pt)))
            snap_dist = float(reach_geoms[target_reach].distance(pt))

        if max_snap_distance_m is not None and snap_dist > max_snap_distance_m:
            raise ValueError(
                f"{label} row {i} is {snap_dist:.2f} m from nearest reach {target_reach!r}, "
                f"exceeding max_snap_distance_m={max_snap_distance_m:.2f} m"
            )

        line = reach_geoms[target_reach]
        frac = float(np.clip(line.project(pt, normalized=True), 0.0, 1.0))
        resolved_reaches.append(target_reach)
        resolved_dists.append(frac * reach_lengths[target_reach])

    out_cols: dict[str, Any] = {k: v for k, v in cols.items() if k not in ("x", "y")}
    out_cols["reach"] = np.array(resolved_reaches, dtype=object)
    if not allow_interval:
        out_cols["distance_m"] = np.array([0.0 if d is None else d for d in resolved_dists], dtype=np.float64)
    elif any(d is not None for d in resolved_dists) or "distance_m" in cols:
        out_cols["distance_m"] = np.array(resolved_dists, dtype=object)
    return out_cols


def network_from_hydrography(
    cls: type[Network],
    reaches: Any,
    *,
    max_dx: float = 500.0,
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
    """Discretize a 1-row-per-reach hydrography table or GeoDataFrame into a validated `Network`."""
    max_dx_f = float(max_dx)
    outlet_bed_f = float(outlet_bed)
    default_n_f = float(default_manning)
    default_h_f = float(default_initial_depth)
    if not (np.isfinite(max_dx_f) and max_dx_f > 0.0):
        raise ValueError(f"max_dx must be finite and positive, got {max_dx!r}")
    if not np.isfinite(outlet_bed_f):
        raise ValueError(f"outlet_bed must be finite, got {outlet_bed!r}")
    if not (np.isfinite(default_n_f) and default_n_f >= 0.0):
        raise ValueError(f"default_manning must be finite and non-negative, got {default_manning!r}")
    if not (np.isfinite(default_h_f) and default_h_f >= 0.0):
        raise ValueError(f"default_initial_depth must be finite and non-negative, got {default_initial_depth!r}")
    snap_limit: float | None = None
    if max_snap_distance_m is not None:
        snap_limit = float(max_snap_distance_m)
        if not (np.isfinite(snap_limit) and snap_limit >= 0.0):
            raise ValueError(f"max_snap_distance_m must be finite and non-negative, got {max_snap_distance_m!r}")

    cols = _extract_columns(reaches, "reaches")
    _require_columns(cols, ("reach", "width"), "reaches")
    n_reaches = _row_count(cols)
    if n_reaches == 0:
        raise ValueError("reaches table must not be empty")

    reach_names = _as_str_list(cols["reach"], "reach", "reaches")
    if len(set(reach_names)) != n_reaches:
        seen: set[str] = set()
        for r_name in reach_names:
            if r_name in seen:
                raise ValueError(f"duplicate reach {r_name!r} in reaches table")
            seen.add(r_name)

    reach_geoms, is_geo_reaches = _extract_reach_linestrings(reaches, reach_names)

    if "length_m" in cols:
        lengths_m = _as_float64_array(cols["length_m"], "length_m", "reaches")
        if (lengths_m <= 0.0).any():
            raise ValueError("reaches column 'length_m' must be strictly positive")
    elif reach_geoms:
        if is_geo_reaches:
            raise ValueError(
                "reaches GeoDataFrame has a geographic CRS (degrees); "
                "reproject to a metric CRS or provide a 'length_m' column"
            )
        lengths_m = np.array([reach_geoms[r].length for r in reach_names], dtype=np.float64)
    else:
        raise ValueError("reaches table requires either 'length_m' or projected LineString 'geometry'")

    if "cells" in cols and "dx" in cols:
        raise ValueError("reaches table must specify at most one of 'cells' or 'dx'")
    if "cells" in cols:
        cell_counts = _as_int_array(cols["cells"], "cells", "reaches")
        if (cell_counts < 1).any():
            raise ValueError("reaches column 'cells' must be >= 1")
    elif "dx" in cols:
        dx_targets = _as_float64_array(cols["dx"], "dx", "reaches")
        if (dx_targets <= 0.0).any():
            raise ValueError("reaches column 'dx' must be strictly positive")
        cell_counts = np.maximum(1, np.ceil(lengths_m / dx_targets - 1e-12).astype(np.int64))
    else:
        cell_counts = np.maximum(1, np.ceil(lengths_m / max_dx_f - 1e-12).astype(np.int64))

    widths = _as_float64_array(cols["width"], "width", "reaches")
    side_slopes = (
        _as_float64_array(cols["side_slope"], "side_slope", "reaches")
        if "side_slope" in cols
        else np.zeros(n_reaches, dtype=np.float64)
    )
    mannings = (
        _as_float64_array(cols["manning"], "manning", "reaches")
        if "manning" in cols
        else np.full(n_reaches, default_n_f, dtype=np.float64)
    )
    init_qs = (
        _as_float64_array(cols["initial_discharge"], "initial_discharge", "reaches")
        if "initial_discharge" in cols
        else np.zeros(n_reaches, dtype=np.float64)
    )

    node_pairs = _build_reach_node_pairs(cols, reach_names)

    has_up_bed = "up_bed" in cols
    has_dn_bed = "dn_bed" in cols
    has_slope = "slope" in cols
    has_flat_bed = "bed" in cols
    bed_modes = int(has_up_bed) + int(has_slope) + int(has_flat_bed)
    if bed_modes != 1:
        if has_dn_bed and not has_up_bed and not has_slope:
            raise ValueError("reaches column 'dn_bed' requires either 'up_bed' or 'slope'")
        raise ValueError("reaches table must specify exactly one bed mode: ('up_bed', 'dn_bed'), 'slope', or 'bed'")
    if has_up_bed and not has_dn_bed:
        raise ValueError("reaches column 'up_bed' requires matching 'dn_bed'")
    if has_flat_bed and has_dn_bed:
        raise ValueError("cannot combine 'bed' with 'dn_bed'; use ('up_bed', 'dn_bed') instead")

    up_beds: np.ndarray | None = None
    dn_beds: np.ndarray | None = None
    flat_beds: np.ndarray | None = None
    if has_up_bed:
        up_beds = _as_float64_array(cols["up_bed"], "up_bed", "reaches")
        dn_beds = _as_float64_array(cols["dn_bed"], "dn_bed", "reaches")
    elif has_slope:
        slopes = _as_float64_array(cols["slope"], "slope", "reaches")
        dn_overrides = _as_optional_float_list(cols["dn_bed"], "dn_bed", "reaches") if has_dn_bed else None
        up_beds, dn_beds = _integrate_slope_beds(node_pairs, lengths_m, slopes, dn_overrides, outlet_bed_f)
    else:
        flat_beds = _as_float64_array(cols["bed"], "bed", "reaches")

    if "initial_stage" in cols and "initial_depth" in cols:
        raise ValueError("reaches table must specify at most one of 'initial_stage' or 'initial_depth'")
    reach_init_stage = (
        _as_float64_array(cols["initial_stage"], "initial_stage", "reaches") if "initial_stage" in cols else None
    )
    reach_init_depth = (
        _as_float64_array(cols["initial_depth"], "initial_depth", "reaches") if "initial_depth" in cols else None
    )

    reach_length_map = {r_name: float(lengths_m[i]) for i, r_name in enumerate(reach_names)}
    resolved_sources = (
        _resolve_point_table(
            sources,
            "sources",
            reach_geoms,
            reach_length_map,
            is_geo_reaches,
            snap_limit,
            allow_interval=True,
        )
        if sources is not None
        else None
    )
    resolved_source_series = (
        _resolve_point_table(
            source_series,
            "source_series",
            reach_geoms,
            reach_length_map,
            is_geo_reaches,
            snap_limit,
            allow_interval=True,
        )
        if source_series is not None
        else None
    )
    resolved_gauges = (
        _resolve_point_table(
            gauges,
            "gauges",
            reach_geoms,
            reach_length_map,
            is_geo_reaches,
            snap_limit,
            allow_interval=False,
        )
        if gauges is not None
        else None
    )

    resolved_epoch = _resolve_table_epoch(epoch, reaches, boundary_series, resolved_source_series)
    net = cls(epoch=resolved_epoch)

    for i, r_name in enumerate(reach_names):
        n_c = int(cell_counts[i])
        len_m = reach_length_map[r_name]
        dx_val = len_m / n_c
        if up_beds is not None and dn_beds is not None:
            frac = (np.arange(n_c, dtype=np.float64) + 0.5) / n_c
            bed_arr = float(up_beds[i]) + frac * (float(dn_beds[i]) - float(up_beds[i]))
        else:
            assert flat_beds is not None
            bed_arr = np.full(n_c, float(flat_beds[i]), dtype=np.float64)

        if reach_init_stage is not None:
            stg_arr = np.full(n_c, float(reach_init_stage[i]), dtype=np.float64)
        elif reach_init_depth is not None:
            h_i = float(reach_init_depth[i])
            if h_i < 0.0:
                raise ValueError(f"initial_depth for reach {r_name!r} must be non-negative, got {h_i}")
            stg_arr = bed_arr + h_i
        else:
            stg_arr = bed_arr + default_h_f

        net.add_reach(
            r_name,
            dx=dx_val,
            bed=bed_arr,
            width=float(widths[i]),
            side_slope=float(side_slopes[i]),
            manning=float(mannings[i]),
            initial_stage=stg_arr,
            initial_discharge=float(init_qs[i]) if (stg_arr > bed_arr).all() else 0.0,
            cells=n_c,
        )

    if "from_node" in cols or "to_node" in cols or "to_reach" in cols:
        _apply_reach_topology(net, cols, reach_names)

    _apply_boundaries(net, boundaries, boundary_series)
    _apply_sources(net, resolved_sources, resolved_source_series)
    if resolved_gauges is not None:
        _apply_gauges(net, resolved_gauges)

    net._validate_ports_assigned()
    return net
