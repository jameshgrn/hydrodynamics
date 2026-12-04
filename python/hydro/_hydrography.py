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
    _as_reach_end_list,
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


def _collect_boundary_ports(boundaries: Any, boundary_series: Any) -> set[tuple[str, ReachEnd]]:
    ports: set[tuple[str, ReachEnd]] = set()
    for table, label in ((boundaries, "boundaries"), (boundary_series, "boundary_series")):
        if table is None:
            continue
        cols = _extract_columns(table, label)
        if "reach" in cols and "end" in cols:
            r_list = _as_str_list(cols["reach"], "reach", label)
            e_list = _as_reach_end_list(cols["end"], "end", label)
            ports.update(zip(r_list, e_list))
    return ports


def _remap_boundary_table(
    table: Any,
    label: str,
    port_remap: dict[tuple[str, ReachEnd], tuple[str, ReachEnd]],
) -> Any:
    if table is None or not port_remap:
        return table
    cols = _extract_columns(table, label)
    if "reach" not in cols or "end" not in cols:
        return table
    r_list = _as_str_list(cols["reach"], "reach", label)
    e_list = _as_reach_end_list(cols["end"], "end", label)
    new_r: list[str] = []
    new_e: list[str] = []
    changed = False
    for r_val, e_val in zip(r_list, e_list):
        mapped = port_remap.get((r_val, e_val))
        if mapped is not None:
            new_r.append(mapped[0])
            new_e.append(mapped[1])
            changed = True
        else:
            new_r.append(r_val)
            new_e.append(e_val)
    if not changed:
        return table
    out = dict(cols)
    out["reach"] = np.array(new_r, dtype=object)
    out["end"] = np.array(new_e, dtype=object)
    return out


def _remap_resolved_locations(
    resolved: dict[str, Any] | None,
    label: str,
    orig_to_merged: dict[str, tuple[str, float, float, bool]],
    *,
    allow_interval: bool,
) -> dict[str, Any] | None:
    if resolved is None or not orig_to_merged:
        return resolved
    n_rows = _row_count(resolved)
    if n_rows == 0:
        return resolved

    r_list = _as_str_list(resolved["reach"], "reach", label)
    dists_opt = (
        _as_optional_float_list(resolved["distance_m"], "distance_m", label)
        if "distance_m" in resolved
        else [None] * n_rows
    )
    starts_opt = (
        _as_optional_float_list(resolved["start_m"], "start_m", label)
        if (allow_interval and "start_m" in resolved)
        else [None] * n_rows
    )
    ends_opt = (
        _as_optional_float_list(resolved["end_m"], "end_m", label)
        if (allow_interval and "end_m" in resolved)
        else [None] * n_rows
    )

    new_reaches: list[str] = []
    new_dists: list[float | None] = []
    new_starts: list[float | None] = []
    new_ends: list[float | None] = []
    any_span = allow_interval and ("start_m" in resolved or "end_m" in resolved)

    for i in range(n_rows):
        orig_r = r_list[i]
        info = orig_to_merged.get(orig_r)
        if info is None:
            new_reaches.append(orig_r)
            new_dists.append(dists_opt[i])
            new_starts.append(starts_opt[i])
            new_ends.append(ends_opt[i])
            continue

        merged_r, offset_m, orig_len_m, is_coalesced = info
        new_reaches.append(merged_r)
        d_val = dists_opt[i]
        s_val = starts_opt[i]
        e_val = ends_opt[i]

        if d_val is not None:
            new_dists.append(offset_m + d_val)
            new_starts.append(None)
            new_ends.append(None)
        elif allow_interval and (s_val is not None or e_val is not None):
            new_dists.append(None)
            new_starts.append(offset_m + (0.0 if s_val is None else s_val))
            new_ends.append(offset_m + (orig_len_m if e_val is None else e_val))
            any_span = True
        elif allow_interval and is_coalesced:
            # Localize whole-reach lateral inflow onto the original reach's sub-span
            new_dists.append(None)
            new_starts.append(offset_m)
            new_ends.append(offset_m + orig_len_m)
            any_span = True
        else:
            new_dists.append(None)
            new_starts.append(None)
            new_ends.append(None)

    out = dict(resolved)
    out["reach"] = np.array(new_reaches, dtype=object)
    if not allow_interval:
        out["distance_m"] = np.array([0.0 if d is None else d for d in new_dists], dtype=np.float64)
    else:
        if any(d is not None for d in new_dists) or "distance_m" in out:
            out["distance_m"] = np.array(new_dists, dtype=object)
        if any_span:
            out["start_m"] = np.array(new_starts, dtype=object)
            out["end_m"] = np.array(new_ends, dtype=object)
    return out


def _coalesce_serial_reaches(
    reach_names: list[str],
    node_pairs: list[tuple[Any, Any]],
    lengths_m: np.ndarray,
    min_reach_length_m: float,
    boundary_ports: set[tuple[str, ReachEnd]],
) -> tuple[
    list[tuple[str, list[int], tuple[Any, Any]]],
    dict[str, tuple[str, float, float, bool]],
    dict[tuple[str, ReachEnd], tuple[str, ReachEnd]],
]:
    # Active reach state: [surviving_name, ordered_orig_indices, (u, v), total_length_m]
    active: list[list[Any]] = [
        [reach_names[i], [i], node_pairs[i], float(lengths_m[i])] for i in range(len(reach_names))
    ]

    while len(active) > 1:
        in_edges: dict[Any, list[int]] = {}
        out_edges: dict[Any, list[int]] = {}
        for idx, entry in enumerate(active):
            u, v = entry[2]
            out_edges.setdefault(u, []).append(idx)
            in_edges.setdefault(v, []).append(idx)

        best_pair: tuple[float, float, int, int] | None = None
        for idx, entry in enumerate(active):
            cur_len = float(entry[3])
            if cur_len >= min_reach_length_m:
                continue
            u, v = entry[2]
            members: list[int] = entry[1]

            # Candidate 1: merge upstream across serial node u (pred -> idx)
            if len(in_edges.get(u, ())) == 1 and len(out_edges.get(u, ())) == 1:
                pred_idx = in_edges[u][0]
                if pred_idx != idx:
                    pred_members: list[int] = active[pred_idx][1]
                    u_pred, _ = active[pred_idx][2]
                    last_pred_name = reach_names[pred_members[-1]]
                    first_cur_name = reach_names[members[0]]
                    if (
                        u_pred != v
                        and (last_pred_name, "right") not in boundary_ports
                        and (first_cur_name, "left") not in boundary_ports
                    ):
                        cand = (cur_len, float(active[pred_idx][3]), pred_idx, idx)
                        if best_pair is None or cand[:2] < best_pair[:2]:
                            best_pair = cand

            # Candidate 2: merge downstream across serial node v (idx -> succ)
            if len(in_edges.get(v, ())) == 1 and len(out_edges.get(v, ())) == 1:
                succ_idx = out_edges[v][0]
                if succ_idx != idx:
                    succ_members: list[int] = active[succ_idx][1]
                    _, v_succ = active[succ_idx][2]
                    last_cur_name = reach_names[members[-1]]
                    first_succ_name = reach_names[succ_members[0]]
                    if (
                        u != v_succ
                        and (last_cur_name, "right") not in boundary_ports
                        and (first_succ_name, "left") not in boundary_ports
                    ):
                        cand = (cur_len, float(active[succ_idx][3]), idx, succ_idx)
                        if best_pair is None or cand[:2] < best_pair[:2]:
                            best_pair = cand

        if best_pair is None:
            break

        _, _, up_i, dn_i = best_pair
        up_entry = active[up_i]
        dn_entry = active[dn_i]
        up_name, up_mem, (u_up, _), up_len = up_entry
        dn_name, dn_mem, (_, v_dn), dn_len = dn_entry

        up_has_b = (reach_names[up_mem[0]], "left") in boundary_ports
        dn_has_b = (reach_names[dn_mem[-1]], "right") in boundary_ports
        if up_has_b and not dn_has_b:
            surv_name = up_name
        elif dn_has_b and not up_has_b:
            surv_name = dn_name
        else:
            surv_name = up_name if float(up_len) >= float(dn_len) else dn_name

        active[up_i] = [surv_name, up_mem + dn_mem, (u_up, v_dn), float(up_len) + float(dn_len)]
        del active[dn_i]

    groups: list[tuple[str, list[int], tuple[Any, Any]]] = []
    orig_to_merged: dict[str, tuple[str, float, float, bool]] = {}
    port_remap: dict[tuple[str, ReachEnd], tuple[str, ReachEnd]] = {}

    for surv_name, members, uv, _ in active:
        s_name = str(surv_name)
        mem_list = list(members)
        is_coal = len(mem_list) > 1
        groups.append((s_name, mem_list, uv))
        offset = 0.0
        for m_idx in mem_list:
            o_name = reach_names[m_idx]
            o_len = float(lengths_m[m_idx])
            orig_to_merged[o_name] = (s_name, offset, o_len, is_coal)
            offset += o_len
        first_o = reach_names[mem_list[0]]
        last_o = reach_names[mem_list[-1]]
        if first_o != s_name:
            port_remap[(first_o, "left")] = (s_name, "left")
        if last_o != s_name:
            port_remap[(last_o, "right")] = (s_name, "right")

    return groups, orig_to_merged, port_remap


def network_from_hydrography(
    cls: type[Network],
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
    """Discretize a 1-row-per-reach hydrography table or GeoDataFrame into a validated `Network`."""
    max_dx_f = float(max_dx)
    min_len_f = float(min_reach_length_m)
    outlet_bed_f = float(outlet_bed)
    default_n_f = float(default_manning)
    default_h_f = float(default_initial_depth)
    if not (np.isfinite(max_dx_f) and max_dx_f > 0.0):
        raise ValueError(f"max_dx must be finite and positive, got {max_dx!r}")
    if not (np.isfinite(min_len_f) and min_len_f >= 0.0):
        raise ValueError(f"min_reach_length_m must be finite and non-negative, got {min_reach_length_m!r}")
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

    has_cells_col = "cells" in cols
    has_dx_col = "dx" in cols
    if has_cells_col and has_dx_col:
        raise ValueError("reaches table must specify at most one of 'cells' or 'dx'")
    dx_targets: np.ndarray | None = None
    if has_cells_col:
        cell_counts = _as_int_array(cols["cells"], "cells", "reaches")
        if (cell_counts < 1).any():
            raise ValueError("reaches column 'cells' must be >= 1")
    elif has_dx_col:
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
    storage_depths = (
        _as_float64_array(cols["storage_depth"], "storage_depth", "reaches")
        if "storage_depth" in cols
        else np.zeros(n_reaches, dtype=np.float64)
    )
    storage_slopes = (
        _as_float64_array(cols["storage_slope"], "storage_slope", "reaches")
        if "storage_slope" in cols
        else np.zeros(n_reaches, dtype=np.float64)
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

    if reach_init_depth is not None:
        for i, r_name in enumerate(reach_names):
            h_i = float(reach_init_depth[i])
            if h_i < 0.0:
                raise ValueError(f"initial_depth for reach {r_name!r} must be non-negative, got {h_i}")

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

    topology_table: Any = cols if ("from_node" in cols or "to_node" in cols or "to_reach" in cols) else None

    if min_len_f > 0.0 and n_reaches > 1:
        boundary_ports = _collect_boundary_ports(boundaries, boundary_series)
        groups, orig_to_merged, port_remap = _coalesce_serial_reaches(
            reach_names,
            node_pairs,
            lengths_m,
            min_len_f,
            boundary_ports,
        )
        if len(groups) < n_reaches:
            boundaries = _remap_boundary_table(boundaries, "boundaries", port_remap)
            boundary_series = _remap_boundary_table(boundary_series, "boundary_series", port_remap)
            resolved_sources = _remap_resolved_locations(
                resolved_sources,
                "sources",
                orig_to_merged,
                allow_interval=True,
            )
            resolved_source_series = _remap_resolved_locations(
                resolved_source_series,
                "source_series",
                orig_to_merged,
                allow_interval=True,
            )
            resolved_gauges = _remap_resolved_locations(
                resolved_gauges,
                "gauges",
                orig_to_merged,
                allow_interval=False,
            )

            m_names: list[str] = []
            m_from: list[Any] = []
            m_to: list[Any] = []
            m_lengths = np.empty(len(groups), dtype=np.float64)
            m_cells = np.empty(len(groups), dtype=np.int64)
            m_widths = np.empty(len(groups), dtype=np.float64)
            m_sides = np.empty(len(groups), dtype=np.float64)
            m_mannings = np.empty(len(groups), dtype=np.float64)
            m_storage_depths = np.empty(len(groups), dtype=np.float64)
            m_storage_slopes = np.empty(len(groups), dtype=np.float64)
            m_init_qs = np.empty(len(groups), dtype=np.float64)
            m_up_beds = np.empty(len(groups), dtype=np.float64) if up_beds is not None else None
            m_dn_beds = np.empty(len(groups), dtype=np.float64) if dn_beds is not None else None
            m_flat_beds = np.empty(len(groups), dtype=np.float64) if flat_beds is not None else None
            m_init_stage = np.empty(len(groups), dtype=np.float64) if reach_init_stage is not None else None
            m_init_depth = np.empty(len(groups), dtype=np.float64) if reach_init_depth is not None else None

            for g_i, (s_name, mem_idx, (u_g, v_g)) in enumerate(groups):
                idx_arr = np.asarray(mem_idx, dtype=np.int64)
                seg_lens = lengths_m[idx_arr]
                tot_len = float(np.sum(seg_lens))
                w_frac = seg_lens / tot_len

                m_names.append(s_name)
                m_from.append(u_g)
                m_to.append(v_g)
                m_lengths[g_i] = tot_len

                if len(mem_idx) == 1:
                    m_cells[g_i] = int(cell_counts[mem_idx[0]])
                else:
                    max_by_min = max(1, int(np.floor(tot_len / min_len_f + 1e-12)))
                    if has_cells_col:
                        raw_c = int(np.sum(cell_counts[idx_arr]))
                    elif has_dx_col:
                        assert dx_targets is not None
                        raw_c = max(1, int(np.ceil(float(np.sum(seg_lens / dx_targets[idx_arr])) - 1e-12)))
                    else:
                        raw_c = max(1, int(np.ceil(tot_len / max_dx_f - 1e-12)))
                    m_cells[g_i] = min(raw_c, max_by_min)

                m_widths[g_i] = float(np.sum(w_frac * widths[idx_arr]))
                m_sides[g_i] = float(np.sum(w_frac * side_slopes[idx_arr]))
                m_mannings[g_i] = float(np.sum(w_frac * mannings[idx_arr]))
                m_storage_depths[g_i] = float(np.sum(w_frac * storage_depths[idx_arr]))
                m_storage_slopes[g_i] = float(np.sum(w_frac * storage_slopes[idx_arr]))
                m_init_qs[g_i] = float(np.sum(w_frac * init_qs[idx_arr]))

                if m_up_beds is not None and m_dn_beds is not None:
                    assert up_beds is not None and dn_beds is not None
                    m_up_beds[g_i] = float(up_beds[mem_idx[0]])
                    m_dn_beds[g_i] = float(dn_beds[mem_idx[-1]])
                elif m_flat_beds is not None:
                    assert flat_beds is not None
                    m_flat_beds[g_i] = float(np.sum(w_frac * flat_beds[idx_arr]))

                if m_init_stage is not None:
                    assert reach_init_stage is not None
                    m_init_stage[g_i] = float(np.sum(w_frac * reach_init_stage[idx_arr]))
                if m_init_depth is not None:
                    assert reach_init_depth is not None
                    m_init_depth[g_i] = float(np.sum(w_frac * reach_init_depth[idx_arr]))

            reach_names = m_names
            lengths_m = m_lengths
            cell_counts = m_cells
            widths = m_widths
            side_slopes = m_sides
            mannings = m_mannings
            storage_depths = m_storage_depths
            storage_slopes = m_storage_slopes
            init_qs = m_init_qs
            up_beds = m_up_beds
            dn_beds = m_dn_beds
            flat_beds = m_flat_beds
            reach_init_stage = m_init_stage
            reach_init_depth = m_init_depth
            reach_length_map = {r_name: float(lengths_m[i]) for i, r_name in enumerate(reach_names)}
            if topology_table is not None:
                topology_table = {
                    "reach": np.array(reach_names, dtype=object),
                    "from_node": np.array(m_from, dtype=object),
                    "to_node": np.array(m_to, dtype=object),
                }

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
            stg_arr = bed_arr + float(reach_init_depth[i])
        else:
            stg_arr = bed_arr + default_h_f

        net.add_reach(
            r_name,
            dx=dx_val,
            bed=bed_arr,
            width=float(widths[i]),
            side_slope=float(side_slopes[i]),
            manning=float(mannings[i]),
            storage_depth=float(storage_depths[i]),
            storage_slope=float(storage_slopes[i]),
            initial_stage=stg_arr,
            initial_discharge=float(init_qs[i]) if (stg_arr > bed_arr).all() else 0.0,
            cells=n_c,
        )

    if topology_table is not None:
        _apply_reach_topology(net, topology_table, reach_names)

    _apply_boundaries(net, boundaries, boundary_series)
    _apply_sources(net, resolved_sources, resolved_source_series)
    if resolved_gauges is not None:
        _apply_gauges(net, resolved_gauges)

    net._validate_ports_assigned()
    return net
